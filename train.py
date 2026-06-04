import ray

from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
import slime.utils.arguments
from slime.utils.logging_utils import configure_logger, finish_tracking, init_tracking, update_tracking_open_metrics
from slime.utils.misc import should_run_periodic_action

# Monkey patch Megatron argument validation to bypass world_size check on submitter pod
import slime.backends.megatron_utils.arguments
def dummy_validate_args(args):
    pass
slime.backends.megatron_utils.arguments.validate_args = dummy_validate_args


def train(args):
    configure_logger()
    # allocate the GPUs
    pgs = create_placement_groups(args)
    init_tracking(args)

    # create the rollout manager, with sglang engines inside.
    # need to initialize rollout manager first to calculate num_rollout
    rollout_manager, num_rollout_per_epoch = create_rollout_manager(args, pgs["rollout"])

    # Update primary W&B with SGLang metrics endpoint now that servers are up.
    router_addr = ray.get(rollout_manager.get_metrics_router_addr.remote())
    update_tracking_open_metrics(args, router_addr)

    # create the actor and critic models
    actor_model, critic_model = create_training_models(args, pgs, rollout_manager)

    if args.offload_rollout:
        ray.get(rollout_manager.onload_weights.remote())

    # Always push actor weights to rollout once weights are loaded.
    actor_model.update_weights()

    if args.check_weight_update_equal:
        ray.get(rollout_manager.check_weights.remote(action="compare"))

    if args.offload_rollout:
        ray.get(rollout_manager.onload_kv.remote())

    # special case for eval-only
    if args.num_rollout == 0 and args.eval_interval is not None:
        ray.get(rollout_manager.eval.remote(rollout_id=0))

    def offload_train(actor_trains_this_step):
        # Each model auto-offloads after train() when offload_train is set,
        # so we only need clear_memory for the non-offload case.
        if not args.offload_train:
            if not args.use_critic or actor_trains_this_step:
                actor_model.clear_memory()
            else:
                critic_model.clear_memory()

    def save(rollout_id):
        actor_trains_this_step = (not args.use_critic) or rollout_id >= args.num_critic_only_steps
        if actor_trains_this_step:
            actor_model.save_model(
                rollout_id,
                force_sync=rollout_id == args.num_rollout - 1,
            )
        if args.use_critic:
            critic_model.save_model(
                rollout_id,
                force_sync=rollout_id == args.num_rollout - 1,
            )
        if args.rollout_global_dataset:
            ray.get(rollout_manager.save.remote(rollout_id))

    # train loop.
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        if args.eval_interval is not None and rollout_id == 0 and not args.skip_eval_before_train:
            ray.get(rollout_manager.eval.remote(rollout_id))

        rollout_data_ref = ray.get(rollout_manager.generate.remote(rollout_id))

        if args.offload_rollout:
            ray.get(rollout_manager.offload.remote())

        actor_trains_this_step = (not args.use_critic) or rollout_id >= args.num_critic_only_steps

        if args.use_critic:
            value_refs = critic_model.async_train(rollout_id, rollout_data_ref)
            if actor_trains_this_step:
                ray.get(actor_model.async_train(rollout_id, rollout_data_ref, external_data=value_refs))
            else:
                ray.get(value_refs)
        else:
            ray.get(actor_model.async_train(rollout_id, rollout_data_ref))

        if should_run_periodic_action(rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout):
            save(rollout_id)

        offload_train(actor_trains_this_step)
        if args.offload_rollout:
            ray.get(rollout_manager.onload_weights.remote())
        actor_model.update_weights()

        if args.offload_rollout:
            ray.get(rollout_manager.onload_kv.remote())

        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
            ray.get(rollout_manager.eval.remote(rollout_id))

    ray.get(rollout_manager.dispose.remote())
    finish_tracking(args)


if __name__ == "__main__":
    args = slime.utils.arguments.parse_args()
    
    if not hasattr(args, 'virtual_pipeline_model_parallel_size'):
        args.virtual_pipeline_model_parallel_size = None
        
    if not hasattr(args, 'data_parallel_size'):
        args.data_parallel_size = getattr(args, 'world_size', 1) // (
            getattr(args, 'tensor_model_parallel_size', 1) * 
            getattr(args, 'pipeline_model_parallel_size', 1) * 
            getattr(args, 'context_parallel_size', 1)
        )
        
    import torch
    dtype_map = {
        'fp32': torch.float32,
        'float32': torch.float32,
        'fp16': torch.float16,
        'float16': torch.float16,
        'bf16': torch.bfloat16,
        'bfloat16': torch.bfloat16,
    }
    
    if not hasattr(args, 'params_dtype'):
        args.params_dtype = torch.float16
    if getattr(args, 'main_grads_dtype', None) is None:
        args.main_grads_dtype = torch.float32
        
    for attr in ['main_grads_dtype', 'params_dtype', 'main_params_dtype', 'exp_avg_dtype', 'exp_avg_sq_dtype']:
        val = getattr(args, attr, None)
        if isinstance(val, str) and val.lower() in dtype_map:
            setattr(args, attr, dtype_map[val.lower()])
            
    if getattr(args, 'start_weight_decay', None) is None:
        args.start_weight_decay = getattr(args, 'weight_decay', 0.0)
        if args.start_weight_decay is None:
            args.start_weight_decay = 0.0
    if getattr(args, 'end_weight_decay', None) is None:
        args.end_weight_decay = getattr(args, 'weight_decay', 0.0)
        if args.end_weight_decay is None:
            args.end_weight_decay = 0.0
        
    train(args)
