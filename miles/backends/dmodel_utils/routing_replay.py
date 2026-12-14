"""Replay rollout expert selections in DModel's native routers."""

from contextlib import contextmanager
from functools import wraps

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from miles.backends.training_utils.data.context_parallel import slice_with_cp


def pack_router_indices(
    records: list[torch.Tensor],
    samples: list[torch.Tensor],
    *,
    local_tokens: int,
    num_layers: int,
    top_k: int,
    num_experts: int,
    context_layout=None,
    layer_ids: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Use the same token ownership as the DModel input, including CP and packing padding."""
    parts = []
    for record, sample in zip(records, samples, strict=True):
        want = (sample.numel() - 1, num_layers, top_k)
        if tuple(record.shape) != want or record.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"Expected integer rollout expert IDs of shape {want}, got {record.shape} {record.dtype}")
        if layer_ids is not None:
            # Dense layers have no expert selections in the rollout capture.
            record = record[:, layer_ids]
        if record.numel() and ((record < 0).any() or (record >= num_experts).any()):
            raise ValueError(f"Rollout expert IDs must be in [0, {num_experts})")
        # The final input token has no corresponding prediction row in rollout data.
        parts.append(F.pad(record, (0, 0, 0, 0, 0, 1), value=-1))

    if context_layout is None:
        packed = torch.cat([slice_with_cp(part, -1) for part in parts])
        packed_length = local_tokens
    else:
        # Ulysses uses a single zigzag shard of the whole pack, not slices per document.
        packed = torch.cat(parts)
        packed_length = context_layout.global_sequence_length
    tail = packed_length - packed.shape[0]
    if tail < 0:
        raise ValueError(f"Rollout expert IDs exceed DModel packed length: {packed.shape[0]} > {packed_length}")
    if tail:
        packed = F.pad(packed, (0, 0, 0, 0, 0, tail), value=-1)
    if context_layout is not None:
        packed = context_layout.shard(packed, sequence_dim=0)
    if packed.shape[0] != local_tokens:
        raise ValueError(f"DModel token count {local_tokens} does not match routed expert rows {packed.shape[0]}")
    return packed


class _ReplayTopK(TorchFunctionMode):
    """Replace just the router's expert selection, preserving its scores and aux losses."""

    def __init__(self, indices: torch.Tensor, num_experts: int, topk_fn):
        self.indices = indices
        self.num_experts = num_experts
        self.topk_fn = topk_fn
        self.used = False

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        # Later top-k calls can compute native auxiliary loss statistics.
        if func is self.topk_fn and not self.used:
            scores = args[0]
            top_k = kwargs["k"] if "k" in kwargs else args[1]
            if scores.shape == (self.indices.shape[0], self.num_experts) and top_k == self.indices.shape[1]:
                self.used = True
                return torch.return_types.topk((scores.gather(1, self.indices), self.indices))
        return func(*args, **kwargs)


class DModelRoutingReplay:
    """Bind one microbatch's expert IDs to forward and checkpoint recomputation."""

    def __init__(self, model: torch.nn.Module, *, num_layers: int):
        from dmodel.models.deepseek_v4_flash.model import DeepSeekV4FlashRouter
        from dmodel.models.glm5_3.ops.moe import Glm53Router
        from dmodel.models.layers.moe import TokenChoiceTopKRouter

        self._indices_by_layer = None
        if getattr(model, "mtp", None) is not None:
            raise ValueError("DModel rollout routing replay does not support MTP routers")
        layers = dict(model.layers.named_children())
        if layers.keys() != {str(i) for i in range(num_layers)}:
            raise ValueError("DModel rollout routing replay requires globally numbered decoder layers")
        routers = {}
        for layer_id in range(num_layers):
            moe = getattr(layers[str(layer_id)], "moe", None)
            if moe is not None:
                routers[layer_id] = getattr(moe, "router", None)
        topk_fns = {
            TokenChoiceTopKRouter: torch.topk,
            DeepSeekV4FlashRouter: torch.Tensor.topk,
            Glm53Router: torch.Tensor.topk,
        }
        if not routers or any(type(router) not in topk_fns for router in routers.values()):
            raise ValueError("DModel rollout routing replay requires supported native MoE routers")
        self.num_layers = num_layers
        self.layer_ids = tuple(routers)
        first_router = next(iter(routers.values()))
        self.top_k = first_router.top_k
        self.num_experts = first_router.num_experts
        for router in routers.values():
            if (router.top_k, router.num_experts) != (self.top_k, self.num_experts):
                raise ValueError("DModel rollout routing replay requires equal expert counts and top-k across layers")
        for stream, (layer_id, router) in enumerate(routers.items()):
            if type(router) is DeepSeekV4FlashRouter and router.hash_routing:
                router._hash_indices = self._bind_hash_router(router._hash_indices, stream)
            else:
                router.forward = self._bind_router(router.forward, stream, layer_id, topk_fns[type(router)])

    def _bind_router(self, forward, stream: int, layer_id: int, topk_fn):
        # The mode intercepts one Python-level topk call. Keep it eager inside compiled MoE blocks.
        @torch.compiler.disable
        @wraps(forward)
        def replay_forward(*args, **kwargs):
            if self._indices_by_layer is None:
                return forward(*args, **kwargs)
            with _ReplayTopK(self._indices_by_layer[stream], self.num_experts, topk_fn) as selection:
                result = forward(*args, **kwargs)
            if not selection.used:
                raise RuntimeError(f"DModel router at layer {layer_id} did not consume replayed expert IDs")
            return result

        return replay_forward

    def _bind_hash_router(self, lookup, stream: int):
        @torch.compiler.disable
        @wraps(lookup)
        def replay_hash_indices(scores, input_ids):
            if self._indices_by_layer is None:
                return lookup(scores, input_ids)
            indices = self._indices_by_layer[stream]
            if indices.shape[0] != scores.shape[0]:
                raise ValueError("DModel hash router token count does not match rollout expert IDs")
            return indices

        return replay_hash_indices

    @contextmanager
    def microbatch(self, batch: dict, *, tokens: torch.Tensor, context_layout=None):
        if self._indices_by_layer is not None:
            raise RuntimeError("DModel rollout routing replay microbatches must not overlap")
        records = batch.get("rollout_routed_experts")
        if records is None:
            raise ValueError("DModel rollout routing replay requires rollout_routed_experts for every microbatch")
        indices = pack_router_indices(
            records,
            batch["unconcat_tokens"],
            local_tokens=tokens.numel(),
            num_layers=self.num_layers,
            top_k=self.top_k,
            num_experts=self.num_experts,
            context_layout=context_layout,
            layer_ids=self.layer_ids if len(self.layer_ids) != self.num_layers else None,
        )
        indices = indices.to(device=tokens.device, dtype=torch.long)
        # Padding rows have no rollout decision. Pick distinct, valid IDs for dispatch.
        padding_ids = torch.arange(self.top_k, device=tokens.device)
        self._indices_by_layer = torch.where(indices == -1, padding_ids, indices).movedim(1, 0).contiguous()
        try:
            yield
        finally:
            self._indices_by_layer = None
