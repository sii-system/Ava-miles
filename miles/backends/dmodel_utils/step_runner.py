import math
from collections.abc import Callable, Iterable
from contextlib import nullcontext

import torch
import torch.distributed as dist

from miles.backends.dmodel_utils.batch import dmodel_forward_kwargs
from miles.backends.dmodel_utils.policy_scores import DModelPolicyScores
from miles.backends.dmodel_utils.routing_replay import DModelRoutingReplay
from miles.backends.training_utils.torch_native.step_runner import StepMetrics
from miles.utils.distributed_utils import get_gloo_group


def prepare_gradient_accumulation(
    model: torch.nn.Module,
    microbatch_index: int,
    num_microbatches: int,
    *,
    sync_every_microbatch: bool = False,
) -> bool:
    """Prepare DModel FSDP/HSDP wrappers for one microbatch backward."""
    if num_microbatches <= 0:
        raise ValueError(f"num_microbatches must be positive, got {num_microbatches}")
    if not 0 <= microbatch_index < num_microbatches:
        raise ValueError(f"microbatch_index {microbatch_index} is outside [0, {num_microbatches})")

    is_last_microbatch = microbatch_index == num_microbatches - 1
    should_sync_grad = sync_every_microbatch or is_last_microbatch
    setter = getattr(model, "set_requires_gradient_sync", None)
    if setter is not None:
        setter(should_sync_grad)
    prepare = getattr(model, "prepare_all_reduce_after_backward", None)
    if prepare is not None:
        # set_requires_gradient_sync(True) restores the default HSDP all-reduce mode.
        prepare()
    reshard = getattr(model, "set_reshard_after_backward", None)
    if reshard is not None:
        reshard(should_sync_grad)
    last_backward = getattr(model, "set_is_last_backward", None)
    if last_backward is not None:
        last_backward(is_last_microbatch)
    return should_sync_grad


def finish_gradient_accumulation(model: torch.nn.Module) -> None:
    """Flush deferred reductions after all microbatch backward calls."""
    flush = getattr(model, "flush_all_reduce_after_backward", None)
    if flush is not None:
        flush()


class DModelStepRunner:
    """Drive RL forwards/backwards while preserving DModel FSDP sync semantics."""

    def __init__(
        self,
        model,
        optimizer,
        scheduler,
        output_head,
        *,
        max_grad_norm: float,
        sync_every_microbatch: bool = False,
        parallelism=None,
        keep_train_mode: bool = False,
        routing_replay: DModelRoutingReplay | None = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.output_head = output_head
        self.parallelism = parallelism
        self.routing_replay = routing_replay
        self.max_grad_norm = max_grad_norm
        self.sync_every_microbatch = sync_every_microbatch
        self.keep_train_mode = keep_train_mode

    def _context_layout(self, batch: dict):
        if self.parallelism is None or not self.parallelism.ulysses_enabled:
            return None
        from dmodel.parallelism.context_parallel.context_layout import ContextShardLayout

        length = batch["tokens"].numel() * self.parallelism.context_parallel_size
        return ContextShardLayout.from_parallelism(self.parallelism, length)

    def _forward(self, batch: dict) -> DModelPolicyScores:
        layout = self._context_layout(batch)
        hidden = self.model(**dmodel_forward_kwargs(batch, context_layout=layout))
        if not isinstance(hidden, torch.Tensor):
            raise TypeError(f"DModel policy forward must return hidden states, got {type(hidden).__name__}")
        return DModelPolicyScores(hidden, self.output_head, context_layout=layout)

    def _replay_microbatch(self, batch: dict):
        if self.routing_replay is None:
            return nullcontext()
        return self.routing_replay.microbatch(batch, tokens=batch["tokens"], context_layout=self._context_layout(batch))

    def forward_only_step(self, batches: Iterable[dict], compute: Callable) -> list:
        was_training = self.model.training
        if not self.keep_train_mode:
            self.model.eval()
        try:
            results = []
            for batch in batches:
                with self._replay_microbatch(batch):
                    results.append(compute(self._forward(batch), batch))
            return results
        finally:
            self.model.train(was_training)

    def forward_backward_step(self, batches: Iterable[dict], loss_closure: Callable) -> list[dict]:
        batches = list(batches)
        logs = []
        for index, batch in enumerate(batches):
            prepare_gradient_accumulation(
                self.model, index, len(batches), sync_every_microbatch=self.sync_every_microbatch
            )
            with self._replay_microbatch(batch):
                loss, log_dict = loss_closure(self._forward(batch), batch)
                loss.backward()
            logs.append(log_dict)
        finish_gradient_accumulation(self.model)
        return logs

    def zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)

    def apply_step(self) -> StepMetrics:
        from dmodel.utils.grad_clip import clip_grad_norm_mixed_

        grad_norm = clip_grad_norm_mixed_(self.model.parameters(), self.max_grad_norm)
        value = grad_norm.item() if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
        finite = torch.tensor(int(math.isfinite(value)), dtype=torch.int32)
        if dist.is_initialized():
            dist.all_reduce(finite, op=dist.ReduceOp.MIN, group=get_gloo_group())
        if not finite.item():
            raise FloatingPointError(
                "DModel gradient norm is non-finite; optimizer and scheduler were not stepped"
            )
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        lrs = self.scheduler.get_last_lr() if self.scheduler is not None else []
        return StepMetrics(
            grad_norm=value,
            extra_metrics={f"lr/group_{index}": lr for index, lr in enumerate(lrs)},
        )
