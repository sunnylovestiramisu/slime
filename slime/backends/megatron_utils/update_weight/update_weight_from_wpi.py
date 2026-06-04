import logging
import os
import time
from argparse import Namespace
from collections.abc import Callable, Mapping, Sequence

import ray
import torch
import torch.distributed as dist
from megatron.core import mpu
from ray.actor import ActorHandle
from tqdm import tqdm

from slime.backends.megatron_utils.megatron_to_hf import convert_to_hf
from slime.backends.megatron_utils.update_weight.common import all_gather_param, named_params_and_buffers
from slime.utils.distributed_utils import get_gloo_group

logger = logging.getLogger(__name__)

def _import_wpi_client():
    """Lazily import WPIClient."""
    try:
        from wpi_client.client import WPIClient
        return WPIClient
    except ImportError:
        raise ImportError(
            "WPI weight transfer requires the `wpi_client` package. "
            "Please install it."
        ) from None

class UpdateWeightFromWPI:
    """Update rollout engines using WPI (Weight Propagation Interface).
    
    Packs weights on the trainer side (Megatron) into a shared VRAM buffer,
    triggers WPI driver to broadcast via NCCL, and sends metadata via HTTP.
    """

    def __init__(
        self,
        args: Namespace,
        model: Sequence[torch.nn.Module],
        weights_getter: Callable[[], Mapping[str, torch.Tensor]],
        *,
        model_name: str,
        quantization_config: dict[str, int | str | list[str]] | None,
    ) -> None:
        self.args = args
        self.model = model
        self.model_name = model_name
        self.quantization_config = quantization_config
        self.weight_version = 0
        self.client = None
        self.vram_buffer = None
        self.target_node_ids = []
        self.rollout_engines = None
        self.rollout_engine_lock = None
        
        self._is_pp_src_rank = (
            mpu.get_data_parallel_rank(with_context_parallel=True) == 0 and mpu.get_tensor_model_parallel_rank() == 0
        )

    def connect_rollout_engines(
        self,
        rollout_engines: Sequence[ActorHandle],
        rollout_engine_lock: ActorHandle,
        engine_gpu_counts: Sequence[int] | None = None,
        engine_gpu_offsets: Sequence[int] | None = None,
    ) -> None:
        """Initialize WPI client and stage buffer."""
        self.rollout_engines = rollout_engines
        self.rollout_engine_lock = rollout_engine_lock
        
        if not self._is_pp_src_rank:
            return

        # Get target node IPs from rollout engines
        # In a real setup, we might need a more robust way to get IPs.
        # Here we assume we can get it via Ray actor state or a remote call.
        # Let's try to get it from Ray actor node IP.
        self.target_node_ids = []
        for engine in rollout_engines:
            try:
                # SGLangEngine inherits from RayActor, we might need to add get_ip method
                # or use ray.state.actors() to find its node IP.
                # For now, let's assume we can call get_url and parse IP, or add a get_ip method.
                # Let's try to call get_url which returns http://host:port
                node_ip = ray.get(engine.get_node_ip.remote())
                if node_ip:
                    self.target_node_ids.append(node_ip)
            except Exception as e:
                logger.warning(f"WPI: Failed to get IP from engine: {e}")
                
        self.target_node_ids = list(set(self.target_node_ids))
        my_node_ip = os.environ.get("MY_NODE_IP")
        if my_node_ip and my_node_ip in self.target_node_ids:
            self.target_node_ids.remove(my_node_ip)
            logger.info(f"WPI: Removed local node IP {my_node_ip} from targets")
        logger.info(f"WPI: Discovered target node IDs: {self.target_node_ids}")

        WPIClient = _import_wpi_client()
        
        socket_dir = getattr(self.args, "wpi_socket_dir", "/run/wpi/sockets")
        driver_port = getattr(self.args, "wpi_driver_port", 50051)
        self.buffer_id = getattr(self.args, "wpi_buffer_id", "slime-weights")
        self.buffer_size = getattr(self.args, "update_weight_buffer_size", 20 * 1024**3) # Default 20GB
        
        self.client = WPIClient(
            socket_dir=socket_dir,
            driver_port=driver_port,
        )
        
        # Stage the source buffer on the trainer's WPI driver
        self.client.stage_weight(
            buffer_id=self.buffer_id,
            size_bytes=self.buffer_size,
            claim_id=f"{self.buffer_id}-trainer-claim",
        )
        
        # Receive FD and import CUDA memory on trainer GPU
        gpu_id = torch.cuda.current_device()
        fd = self.client.receive_fd(self.buffer_id, gpu_id=gpu_id)
        device_ptr = self.client.import_cuda_memory(fd, self.buffer_size, device_id=gpu_id)
        self.vram_buffer = self.client.wrap_as_buffer(device_ptr, self.buffer_size)
        
        logger.info(f"WPI: Trainer buffer staged and mapped. Size: {self.buffer_size} bytes")

    @torch.no_grad()
    def update_weights(self) -> None:
        """Pack weights and trigger WPI broadcast."""
        self.weight_version += 1

        # Pause and flush engines (only rank 0 triggers Ray calls)
        if dist.get_rank() == 0:
            ray.get([engine.pause_generation.remote() for engine in self.rollout_engines])
            ray.get([engine.flush_cache.remote() for engine in self.rollout_engines])
        dist.barrier(group=get_gloo_group())

        names: list[str] = []
        dtype_names: list[str] = []
        shapes: list[list[int]] = []
        offsets: list[int] = []
        offset = 0

        pbar = tqdm(desc="[WPI] Update weights", total=0) if self._is_pp_src_rank else None

        for name, param in named_params_and_buffers(self.args, self.model):
            # all_gather is collective, must be called by all ranks in TP group
            param = all_gather_param(name, param)
            
            if not self._is_pp_src_rank:
                continue

            # Convert to HF format on rank 0
            converted_tensors = convert_to_hf(self.args, self.model_name, name, param, self.quantization_config)
            
            for hf_name, hf_tensor in converted_tensors:
                hf_tensor = hf_tensor.detach().contiguous()
                nbytes = hf_tensor.nbytes
                
                if offset + nbytes > self.buffer_size:
                    raise RuntimeError(
                        f"WPI: Weight {hf_name} exceeds buffer size. "
                        f"Offset: {offset}, size: {nbytes}, buffer: {self.buffer_size}"
                    )
                    
                names.append(hf_name)
                dtype_names.append(str(hf_tensor.dtype).split(".")[-1])
                shapes.append(list(hf_tensor.shape))
                offsets.append(offset)
                
                # Copy into shared VRAM buffer
                self.vram_buffer[offset:offset + nbytes].copy_(
                    hf_tensor.view(-1).view(torch.uint8), non_blocking=True
                )
                offset += nbytes
                
            if pbar:
                pbar.update(1)

        if self._is_pp_src_rank:
            torch.cuda.synchronize()
            total_bytes = offset
            logger.info(f"WPI: Packed {len(names)} params ({total_bytes} bytes)")

            is_vllm = getattr(self.args, "inference_backend", "sglang") == "vllm"

            # 1. Tell SGLang to prepare WPI (allocate buffer) - Skip for vLLM
            if not is_vllm:
                import requests
                for engine in self.rollout_engines:
                    url = ray.get(engine.get_url.remote())
                    if not url:
                        continue
                    endpoint = f"{url}/update_weights_from_wpi"
                    payload = {
                        "update_info": {},
                        "prepare_only": True,
                        "buffer_id": self.buffer_id,
                        "buffer_size": self.buffer_size,
                    }
                    logger.info(f"WPI: Sending prepare request to {endpoint}")
                    response = requests.post(endpoint, json=payload, timeout=300)
                    response.raise_for_status()

            # 2. Trigger NCCL transfer via WPI driver
            use_scatter = os.environ.get("WPI_USE_SCATTER", "0") == "1"
            
            if use_scatter:
                from wpi_client.proto import wpi_pb2
                
                shard_assignments = []
                num_shards = getattr(self.args, "tensor_model_parallel_size", 1)
                shard_size = self.buffer_size // num_shards
                
                logger.info(f"WPI: SCATTER mode enabled. Splitting {self.buffer_size} bytes into {num_shards} shards of {shard_size} bytes.")
                
                for i in range(num_shards):
                    # Distribute shards across target nodes (round-robin)
                    target_node = self.target_node_ids[i % len(self.target_node_ids)]
                    
                    assignment = wpi_pb2.ShardAssignment(
                        target_node_id=target_node,
                        shard_index=i,
                        offset_bytes=i * shard_size,
                        length_bytes=shard_size,
                    )
                    shard_assignments.append(assignment)
                
                self.client.propagate(
                    buffer_id=self.buffer_id,
                    target_node_ids=self.target_node_ids,
                    mode=1, # SCATTER
                    shard_assignments=shard_assignments,
                )
                logger.info("WPI: SCATTER Propagation triggered")
            else:
                self.client.propagate(
                    buffer_id=self.buffer_id,
                    target_node_ids=self.target_node_ids,
                    mode=0, # BROADCAST
                )
                logger.info("WPI: BROADCAST Propagation triggered")

            # Send metadata via HTTP
            import requests
            
            update_info = {
                "names": names,
                "dtype_names": dtype_names,
                "shapes": shapes,
                "offsets": offsets,
                "total_bytes": total_bytes,
            }
            
            for engine in self.rollout_engines:
                url = ray.get(engine.get_url.remote())
                if not url:
                    continue
                
                if is_vllm:
                    endpoint = f"{url}/update_weights"
                    payload = {"update_info": update_info}
                else:
                    endpoint = f"{url}/update_weights_from_wpi"
                    payload = {
                        "update_info": update_info,
                        "weight_version": str(self.weight_version),
                    }
                    
                logger.info(f"WPI: Sending metadata to {endpoint}")
                response = requests.post(endpoint, json=payload, timeout=300)
                response.raise_for_status()
                
            logger.info("WPI: Metadata sent to all engines")

        dist.barrier(group=get_gloo_group())
        
        # Continue generation
        if dist.get_rank() == 0:
            ray.get([engine.continue_generation.remote() for engine in self.rollout_engines])
        dist.barrier(group=get_gloo_group())
