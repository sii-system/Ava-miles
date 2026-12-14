from contextlib import nullcontext
from copy import deepcopy
import logging

import torch
from torch import nn
from torch.distributed.tensor import DTensor
from torch.overrides import TorchFunctionMode

from miles.backends.dmodel_utils.config import load_dmodel_config
from miles.backends.dmodel_utils.optimizer import create_dmodel_optimizer_and_scheduler
from miles.backends.dmodel_utils.patches import apply_dmodel_dev_patches
from miles.backends.dmodel_utils.policy_scores import install_rl_output_head
from miles.backends.dmodel_utils.routing_replay import DModelRoutingReplay

logger = logging.getLogger(__name__)


class _OffloadedShardRNG(TorchFunctionMode):
    """Use the CUDA mesh RNG for CPU parameter shards during native model initialization."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in (
            nn.init.normal_,
            nn.init.uniform_,
            nn.init.trunc_normal_,
            torch.Tensor.normal_,
            torch.Tensor.uniform_,
        ):
            tensor = args[0] if args else kwargs["tensor"]
            if (
                isinstance(tensor, DTensor)
                and tensor.device.type == "cpu"
                and tensor.device_mesh.device_type == "cuda"
            ):
                temporary = torch.empty_like(
                    tensor, device=torch.device("cuda", torch.cuda.current_device())
                )
                if args:
                    func(temporary, *args[1:], **kwargs)
                else:
                    func(**(kwargs | {"tensor": temporary}))
                tensor.to_local().copy_(temporary.to_local())
                return tensor
        return func(*args, **kwargs)


def _freeze_moe_routing(model: nn.Module, *, freeze_gate: bool, freeze_bias: bool) -> None:
    """Freeze MoE gate weights and/or correction-bias updates before creating the optimizer."""
    if not (freeze_gate or freeze_bias):
        return
    from dmodel.models.layers.moe import _iter_moe_layers

    found_gate = found_bias = False
    for layer in _iter_moe_layers(model):
        moe = layer.moe
        if freeze_gate:
            moe.router.gate.weight.requires_grad_(False)
            found_gate = True
        if freeze_bias and getattr(moe, "expert_bias", None) is not None:
            moe.expert_bias_coeff = None
            found_bias = True
    if freeze_gate and not found_gate:
        raise ValueError("No MoE router gate weights to freeze")
    if freeze_bias and not found_bias:
        raise ValueError("No MoE correction-bias buffer to freeze")


def _disable_explicit_fsdp_prefetch(model: nn.Module) -> None:
    """Clear DModel's explicit EP FSDP prefetch plans so native implicit ordering is used."""
    cleared = 0
    for module in model.modules():
        fwd = getattr(module, "set_modules_to_forward_prefetch", None)
        bwd = getattr(module, "set_modules_to_backward_prefetch", None)
        if callable(fwd) and callable(bwd):
            fwd([])
            bwd([])
            cleared += 1
    if cleared and torch.distributed.get_rank() == 0:
        logger.info("FSDP: cleared explicit EP prefetch on %d module(s); using native implicit order", cleared)


class DModelEngine:
    """Construct DModel through its native `dev` assembly with Miles RL adapters."""

    def __init__(self, args):
        apply_dmodel_dev_patches()

        import dmodel.operators as op_glue
        from dmodel.parallelism.compile import configure_compile, maybe_compile_muon
        from dmodel.train import apply_config_overrides, resolve_model_config
        from dmodel.training.chunked_loss import get_chunked_cross_entropy_head
        from dmodel.utils.train_utils import configure_determinism, set_seed

        self.config = load_dmodel_config(args)
        configure_determinism(self.config.system.deterministic)
        set_seed(self.config.training.seed)
        configure_compile(self.config.compile)

        device = f"cuda:{torch.cuda.current_device()}"
        op_glue.load_dispatch(
            self.config.get("operators", None),
            context={
                "device": device,
                "backend": self.config.compile.backend,
                "tp": self.config.parallelism.tp,
            },
            logger=logger if torch.distributed.get_rank() == 0 else None,
        )

        self.family, self.model_config = resolve_model_config(self.config)
        self.model_config = apply_config_overrides(self.config, self.model_config)
        self.routing_replay = None
        self.model, self.parallelism = self._build_policy(
            self.config,
            disable_prefetch=not getattr(args, "_dmodel_fsdp_explicit_prefetch", True),
            replay_layers=args.num_layers if args.use_rollout_routing_replay else None,
        )
        op_glue.refresh_report()
        if torch.distributed.get_rank() == 0:
            logger.info("DModel operator binding report:\n%s", op_glue.report().describe())

        _freeze_moe_routing(
            self.model,
            freeze_gate=args.dmodel_freeze_router_gate,
            freeze_bias=args.dmodel_freeze_expert_bias,
        )
        self.model.train()
        self.output_head = get_chunked_cross_entropy_head(self.model)
        if self.output_head is None:
            raise RuntimeError("DModel chunked output head was not installed")
        self.optimizer, self.scheduler = create_dmodel_optimizer_and_scheduler(
            model=self.model,
            config=self.config.optimizer,
            foreach=False,
            parallelism_config=self.parallelism,
            total_steps=self.config.training.max_steps,
            cpu_state_bucket_bytes=(
                (args.dmodel_gpu_update_bucket_mb << 20)
                if getattr(args, "dmodel_gpu_update_offload", False)
                else None
            ),
            muon_prefetch=getattr(args, "dmodel_muon_prefetch", False),
        )
        maybe_compile_muon(self.optimizer, self.config.compile)

    def _build_policy(self, config, *, disable_prefetch=False, parallelism=None, replay_layers: int | None = None):
        import dmodel.train as dmodel_train

        device = f"cuda:{torch.cuda.current_device()}"
        model = dmodel_train.build_meta_model(config, self.family, self.model_config)
        if replay_layers is not None:
            self.routing_replay = DModelRoutingReplay(model, num_layers=replay_layers)
        install_rl_output_head(model)
        if parallelism is None:
            model, parallelism = dmodel_train.apply_parallelism(model, config, torch.distributed.get_world_size())
        else:
            model = _shard_reference(model, config, parallelism)
        if disable_prefetch:
            _disable_explicit_fsdp_prefetch(model)
        with _OffloadedShardRNG() if config.parallelism.fsdp_cpu_offload else nullcontext():
            dmodel_train.materialise_and_init_weights(model, config, device, self.family, self.model_config)
        return model, parallelism

    def build_reference(self, checkpoint):
        from dmodel.training.chunked_loss import get_chunked_cross_entropy_head

        config = deepcopy(self.config)
        config.model.path = checkpoint
        config.system.resume_from = None
        config.ac.mode = "none"
        config.compile.enable = False
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            model, _ = self._build_policy(config, parallelism=self.parallelism)
        model.requires_grad_(False).eval()
        return model, get_chunked_cross_entropy_head(model)


def _shard_reference(model, config, parallelism):
    """Reuse the actor's existing process groups for a frozen forward-only model."""
    from dmodel.parallelism.context_parallel import apply_context_parallel
    from dmodel.parallelism.data_parallel import apply_fsdp
    from dmodel.parallelism.expert_parallel import apply_expert_parallel
    from dmodel.utils.config import TORCH_DTYPE_MAP

    # DModel RL validates TP=PP=1. The reference has no activation checkpointing or gradient updates.
    model = apply_context_parallel(model, parallelism)
    if parallelism.enable_ep:
        model = apply_expert_parallel(model, parallelism)
    return apply_fsdp(
        model,
        parallelism,
        reshard_after_forward=config.parallelism.fsdp_reshard_after_forward,
        set_unshard_in_current_stream=config.parallelism._set_unshard_async_op,
        param_dtype=TORCH_DTYPE_MAP[config.training.param_mixed_precision],
        reduce_dtype=TORCH_DTYPE_MAP[config.training.reduce_mixed_precision],
        cpu_offload=config.parallelism.fsdp_cpu_offload,
        router_dtype=TORCH_DTYPE_MAP.get(config.training.router_dtype),
    )
