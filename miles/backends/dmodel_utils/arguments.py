from dataclasses import dataclass

from miles.backends.fsdp_utils.arguments import FSDPArgs, build_dataclass_parser, load_args_from_parser


@dataclass
class DModelArgs(FSDPArgs):
    """Miles arguments that select an external DModel runtime configuration."""

    dmodel_config: str | None = None
    dmodel_cache_dir: str | None = None
    dmodel_freeze_router_gate: bool = False
    dmodel_freeze_expert_bias: bool = False
    dmodel_gpu_update_offload: bool = False
    dmodel_gpu_update_bucket_mb: int = 512
    dmodel_muon_prefetch: bool = False
    dmodel_publish_max_tensor_mb: int = 8192


def build_dmodel_parser(extra_args_provider=None):
    return build_dataclass_parser(DModelArgs, "DModel RL Training (miles)", extra_args_provider)


def load_dmodel_args(extra_args_provider=None):
    return load_args_from_parser(build_dmodel_parser(extra_args_provider))


def bind_dmodel_hf_args(args, hf_config) -> None:
    """Expose DModel architecture fields consumed by shared Miles rollout code."""
    getter = getattr(hf_config, "get_text_config", None)
    text_config = (getter() if callable(getter) else getattr(hf_config, "text_config", None)) or hf_config
    topk = getattr(text_config, "num_experts_per_tok", None)
    if topk is not None:
        args.moe_router_topk = int(topk)


_UNSUPPORTED_FLAGS = (
    "calculate_per_token_loss",
    "use_critic",
    "use_opd",
    "use_sampling_support_replay",
    "use_indexer_replay",
    "use_rollout_indexer_replay",
    "offload_train",
)


def validate_dmodel_args(args) -> None:
    if not args.dmodel_config:
        raise ValueError("--dmodel-config is required with --train-backend dmodel")
    if args.loss_type != "policy_loss" or args.qkv_format != "thd" or not args.bf16 or args.fp16:
        raise ValueError("DModel backend requires bf16, --qkv-format thd, and --loss-type policy_loss")
    if args.optimizer not in {"adam", "muon"}:
        raise ValueError("DModel backend requires --optimizer adam or muon")
    enabled_unsupported = [name for name in _UNSUPPORTED_FLAGS if getattr(args, name, False)]
    if getattr(args, "use_routing_replay", False) and not getattr(args, "use_rollout_routing_replay", False):
        enabled_unsupported.append("use_routing_replay without use_rollout_routing_replay")
    if getattr(args, "ref_update_interval", None) is not None:
        enabled_unsupported.append("ref_update_interval")
    if enabled_unsupported:
        raise ValueError(f"Unsupported DModel backend options: {', '.join(enabled_unsupported)}")
    if not args.debug_train_only:
        if not getattr(args, "fully_async", False) and not (args.colocate and args.offload_rollout):
            raise ValueError("DModel online training requires fully async or colocated inference offload")
        if getattr(args, "lora_rank", 0) > 0:
            raise ValueError("DModel online publication does not support LoRA")
    if getattr(args, "dmodel_muon_prefetch", False) and (
        not args.dmodel_gpu_update_offload or getattr(args, "fsdp_cpu_offload", False) or args.optimizer != "muon"
    ):
        raise ValueError("--dmodel-muon-prefetch requires Muon, --dmodel-gpu-update-offload and CUDA parameters")
