#!/bin/bash

# Qwen3.5-35B-A3B Training with WPI and SGLang (Multi-Node)
# This script sets up an off-policy RL job with the trainer on one node and the sampler on another.

# Clean up previous runs
pkill -9 sglang
sleep 3
ray stop --force
pkill -9 ray
pkill -9 python
sleep 3

set -ex

# Prevent ray from buffering stdout/stderr
export PYTHONBUFFERED=1

# Detect NVLink
NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
HAS_NVLINK=$([ "$NVLINK_COUNT" -gt 0 ] && echo 1 || echo 0)
echo "HAS_NVLINK: $HAS_NVLINK"

# Source the model configuration
source "scripts/models/qwen3.5-35B-A3B.sh"

# Generate timestamp suffix for save path
TIMESTAMP_SUFFIX=$(date +%Y%m%d_%H%M%S)

CKPT_ARGS=(
   --hf-checkpoint /path/to/Qwen3.5-35B-A3B
   --ref-load /path/to/Qwen3.5-35B-A3B_torch_dist
   --save /path/to/save/Qwen3.5-35B-A3B_rl_${TIMESTAMP_SUFFIX}
   --save-interval 20
)

ROLLOUT_ARGS=(
   --prompt-data /path/to/prompt-data.jsonl
   --input-key prompt
   --label-key label
   --rollout-shuffle
   --num-rollout 3000
   --rollout-batch-size 16
   --n-samples-per-prompt 8
   --rollout-max-response-len 2048
   --rollout-temperature 1
   --global-batch-size 128
   --balance-data
)

EVAL_ARGS=(
   --eval-interval 20
   --eval-prompt-data benchmark_name /path/to/eval-data.jsonl
   --n-samples-per-eval-prompt 1
   --eval-max-response-len 2048
)

# Parallelism settings for 35B MoE model
PERF_ARGS=(
   --tensor-model-parallel-size 4
   --expert-model-parallel-size 2
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-tensor-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   --use-dynamic-batch-size
   --max-tokens-per-gpu 4096
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --use-kl-loss
   --kl-loss-coef 0.00
   --eps-clip 0.2
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --weight-decay 0.1
)

WANDB_ARGS=(
   --use-wandb
   --wandb-project slime-wpi
   --wandb-group Qwen3.5-35B-WPI-MultiNode
)

# Multi-node specific settings
# We assume nodes have 8 GPUs each.
# Trainer takes 1 node (8 GPUs).
# Rollout takes 1 node (8 GPUs).
SGLANG_ARGS=(
   --rollout-num-gpus 8              # Total GPUs for rollout
   --rollout-num-gpus-per-engine 8   # 1 engine using all 8 GPUs on the second node
   --sglang-mem-fraction-static 0.4
)

WPI_ARGS=(
   --use-wpi
   --update-weight-buffer-size 10737418240 # 10 GiB
)

# Launch Ray head node (assume running on the head node of the cluster)
# If running on GKE with KubeRay, you would submit to the existing RayCluster instead of starting Ray here.
export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus 8 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

# Build the runtime environment JSON
RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"/sgl-workspace/sglang/python:$(pwd):$(pwd)/Megatron-LM\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\"
  }
}"

# Submit the job
# Note: We removed --colocate to allow separate node placement.
ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 8 \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${GRPO_ARGS[@]}" \
   "${WANDB_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${EVAL_ARGS[@]}" \
   "${SGLANG_ARGS[@]}" \
   "${WPI_ARGS[@]}"
