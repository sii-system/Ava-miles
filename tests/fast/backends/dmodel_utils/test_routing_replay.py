from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from dmodel.models.deepseek_v4_flash.model import DeepSeekV4FlashRouter
from dmodel.models.glm5_3.ops.moe import Glm53Router
from dmodel.models.layers.moe import TokenChoiceTopKRouter
from dmodel.models.n266.config import get_config
from dmodel.models.n266.model import N266Model
from dmodel.parallelism.context_parallel.context_layout import ContextShardLayout
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from miles.backends.dmodel_utils.routing_replay import DModelRoutingReplay, pack_router_indices
from miles.backends.dmodel_utils.step_runner import DModelStepRunner
from miles.backends.training_utils import parallel
from miles.backends.training_utils.data import context_parallel


@pytest.fixture
def single_cp(monkeypatch):
    monkeypatch.setattr(parallel, "_parallel_state", SimpleNamespace(cp=SimpleNamespace(size=1, rank=0)))


@pytest.fixture
def router_policy(single_cp):
    router = TokenChoiceTopKRouter(2, 3, 2, "softmax", route_norm=False, route_scale=1.0)
    router.gate.weight.data.copy_(torch.tensor([[3.0, 0.0], [2.0, 0.0], [0.0, 0.0]]))
    policy = nn.Module()
    layer = nn.Module()
    layer.moe = nn.Module()
    layer.moe.router = router
    policy.layers = nn.ModuleList([layer])
    return policy, router


@pytest.mark.parametrize("compiled", [False, True])
def test_router_replays_during_activation_recomputation(router_policy, compiled):
    policy, router = router_policy
    replay = DModelRoutingReplay(policy, num_layers=1)
    tokens = torch.tensor([[10, 11]])
    x = torch.tensor([[1.0, 0.0], [1.0, 0.0]], requires_grad=True)
    captured = []

    def forward(activations):
        scores, indices, histogram = router(activations)
        captured.append(indices)
        return scores, histogram

    if compiled:
        forward = torch.compile(forward, backend="eager")

    batch = {
        "unconcat_tokens": [tokens[0]],
        "rollout_routed_experts": [torch.tensor([[[2, 1]]], dtype=torch.int32)],
    }
    with replay.microbatch(batch, tokens=tokens):
        scores, histogram = checkpoint(forward, x, use_reentrant=True)
        scores[0, 0].backward()

    assert len(captured) == 2
    assert all(torch.equal(indices, torch.tensor([[2, 1], [0, 1]])) for indices in captured)
    torch.testing.assert_close(histogram, torch.tensor([1.0, 2.0, 1.0]))
    probabilities = router.gate(x.detach()).softmax(dim=-1)
    torch.testing.assert_close(scores.detach()[0], probabilities[0, [2, 1]])
    assert router.gate.weight.grad[2, 0] > 0
    assert 2 not in router(x.detach())[1][0]


@pytest.mark.parametrize("ulysses", [False, True])
@pytest.mark.parametrize("rank", [0, 1])
def test_replay_alignment_matches_packed_token_ownership(monkeypatch, ulysses, rank):
    state = SimpleNamespace(cp=SimpleNamespace(size=2, rank=rank))
    monkeypatch.setattr(context_parallel, "get_parallel_state", lambda: state)
    samples = [torch.tensor([11, 12, 13]), torch.tensor([21, 22, 23, 24, 25])]
    records = [torch.tensor([[[11]], [[12]]]), torch.tensor([[[21]], [[22]], [[23]], [[24]]])]
    layout = ContextShardLayout(12, 1, 2, 0, rank) if ulysses else None
    if ulysses:
        expected = [[11, 12, -1, -1, -1, -1], [21, 22, 23, 24, -1, -1]][rank]
    else:
        expected = [[11, -1, 21, 22, -1, -1], [12, -1, 23, 24, -1, -1]][rank]
    packed = pack_router_indices(
        records,
        samples,
        local_tokens=6,
        num_layers=1,
        top_k=1,
        num_experts=30,
        context_layout=layout,
    )
    assert packed.flatten().tolist() == expected


def test_out_of_range_expert_is_rejected(router_policy):
    policy, _ = router_policy
    replay = DModelRoutingReplay(policy, num_layers=1)
    tokens = torch.tensor([[10, 11]])
    batch = {"unconcat_tokens": [tokens[0]], "rollout_routed_experts": [torch.tensor([[[3, 1]]])]}
    with pytest.raises(ValueError, match="Rollout expert IDs must"):
        with replay.microbatch(batch, tokens=tokens):
            pytest.fail("Invalid rollout IDs must fail before DModel runs")


def test_n266_reads_global_layer_ids_in_forward_and_recomputation(single_cp):
    config = replace(get_config("n266-tiny"), score_func="softmax")
    model = N266Model(config)
    router = model.layers["3"].moe.router
    with torch.no_grad():
        router.gate.weight.zero_()
        router.gate.weight[:, 0] = torch.arange(4, 0, -1)
    replay = DModelRoutingReplay(model, num_layers=4)
    assert replay.layer_ids == (3,)

    tokens = torch.tensor([[10, 11]])
    x = torch.ones((2, config.dim), requires_grad=True)
    batch = {
        "unconcat_tokens": [tokens[0]],
        "rollout_routed_experts": [torch.tensor([[[-1, -1], [-1, -1], [-1, -1], [3, 2]]])],
    }
    routed = []

    def forward(activations):
        scores, ids, counts = router(activations)
        routed.append(ids)
        return scores, counts

    with replay.microbatch(batch, tokens=tokens):
        scores, counts = checkpoint(forward, x, use_reentrant=True)
        scores[0, 0].backward()

    expected_ids = torch.tensor([[3, 2], [0, 1]])
    assert len(routed) == 2
    for ids in routed:
        torch.testing.assert_close(ids, expected_ids)
    torch.testing.assert_close(counts, torch.ones(4, dtype=counts.dtype))
    assert router.gate.weight.grad[3, 0] > 0
    torch.testing.assert_close(router(x.detach())[1][0], torch.tensor([0, 1]))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_n266_step_runner_preserves_replay_across_log_probs_and_backward(single_cp, device):
    config = replace(get_config("n266-tiny"), score_func="softmax")
    model = N266Model(config).to(device)
    model.init_weights()
    router = model.layers["3"].moe.router
    replay = DModelRoutingReplay(model, num_layers=4)
    model.layers["3"] = checkpoint_wrapper(model.layers["3"])
    runner = DModelStepRunner(model, None, None, None, max_grad_norm=1, routing_replay=replay)

    tokens = torch.arange(8, device=device).unsqueeze(0)
    records = torch.full((7, 4, 2), -1, dtype=torch.int32)
    records[:, 3] = torch.tensor([3, 2], dtype=torch.int32)
    batch = {
        "tokens": tokens,
        "position_ids": tokens,
        "unconcat_tokens": [tokens[0]],
        "rollout_routed_experts": [records],
    }
    routed = []
    router.register_forward_hook(lambda _router, _inputs, output: routed.append(output[1].detach().clone()))

    with torch.no_grad():
        runner.forward_only_step([batch], lambda scores, _: scores.hidden)
    with set_checkpoint_early_stop(False):
        runner.forward_backward_step([batch], lambda scores, _: (scores.hidden[..., 0].sum(), {}))

    expected_ids = torch.cat((records[:, 3].long(), torch.tensor([[0, 1]]))).to(device)
    assert len(routed) == 3
    for ids in routed:
        torch.testing.assert_close(ids, expected_ids)
    assert router.gate.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("router_name", ["hash", "glm"])
def test_additional_native_routers_use_rollout_expert_ids(router_policy, router_name):
    policy, _ = router_policy
    if router_name == "hash":
        config = get_config("n266-tiny")
        router = DeepSeekV4FlashRouter(config, hash_routing=True)
        router.tid2eid[:] = torch.tensor([0, 1])
        kwargs = {"input_ids": torch.tensor([[10, 11]])}
        activations = torch.ones(2, config.dim)
    else:
        router = Glm53Router(2, 4, 2, "sigmoid", route_norm=True, route_scale=1.0)
        kwargs = {}
        activations = torch.ones(2, 2)
    policy.layers[0].moe.router = router
    replay = DModelRoutingReplay(policy, num_layers=1)
    tokens = torch.tensor([[10, 11]])
    batch = {
        "unconcat_tokens": [tokens[0]],
        "rollout_routed_experts": [torch.tensor([[[3, 2]]])],
    }

    with replay.microbatch(batch, tokens=tokens):
        _, ids, counts = router(activations, **kwargs)

    torch.testing.assert_close(ids, torch.tensor([[3, 2], [0, 1]]))
    torch.testing.assert_close(counts, torch.ones(4, dtype=counts.dtype))
