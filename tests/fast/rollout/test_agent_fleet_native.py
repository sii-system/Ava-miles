"""Native AvaCore integration tests; skip explicitly when its runtime is absent."""

import asyncio
from argparse import Namespace
from copy import deepcopy

import pytest

pytest.importorskip("ava_core", reason="native AvaCore is not installed; protocol tests are separate")

from ava_core.core.message import ChatMessage
from ava_core.core.segment import ChatSegment
from ava_core.core.trace import Trace
from miles.rollout.agent_fleet import FleetRollout, _assemble_episode
from miles.rollout.avacore_rollout import conversation_tips, filled
from miles.utils.types import Sample


class Tokenizer:
    def encode(self, *args, **kwargs):
        raise AssertionError("recorded training tokens must not be re-tokenized")

    def decode(self, tokens, **kwargs):
        return " ".join(map(str, tokens))


def native_traces():
    tokenizer = Tokenizer()

    def node(prev, prompt, output):
        return Trace(
            prev=prev,
            generated=True,
            message=ChatMessage(
                role="assistant",
                content="recorded",
                metadata={"finish_reason": {"type": "stop"}, "weight_version": "7"},
            ),
            segments=(
                ChatSegment(tokens=tuple(prompt), is_generated=False, tokenizer=tokenizer),
                ChatSegment(
                    tokens=tuple(output),
                    is_generated=True,
                    tokenizer=tokenizer,
                    _log_probs=tuple(-0.01 * token for token in output),
                ),
            ),
        )

    shared = node(None, [10, 11], [20, 21])
    return node(shared, [30], [31]), node(shared, [40], [41, 42])


@pytest.mark.parametrize(
    ("enabled", "sampling_params", "expected"),
    [
        (
            True,
            {"temperature": 0.7, "return_routed_experts": False},
            {"temperature": 0.7, "return_routed_experts": True},
        ),
        (False, {"temperature": 0.7}, {"temperature": 0.7}),
    ],
)
def test_fleet_rollout_passes_routed_experts_in_sampling_params(enabled, sampling_params, expected):
    traces = native_traces()

    async def generate(_row, *, sampling_params):
        assert sampling_params == expected
        return traces

    rollout = FleetRollout.__new__(FleetRollout)
    rollout.args = Namespace(use_rollout_routing_replay=enabled)
    rollout.generate_fn = generate
    original = sampling_params.copy()

    _, returned, _ = asyncio.run(rollout.rollout(Sample(index=1), sampling_params, evaluation=False))

    assert returned == traces
    assert sampling_params == original


def test_native_trace_to_miles_to_episode_owns_each_generated_token_once():
    traces = native_traces()
    args = Namespace(
        sglang_speculative_algorithm=None,
        use_rollout_routing_replay=False,
        rollout_top_logprobs_num=0,
    )
    original = Sample(index=1, group_index=2, rollout_id=3)
    owned, samples = set(), []
    for trace in conversation_tips(traces):
        samples.append(filled(args, deepcopy(original), trace, 1.0, owned=set(owned)))
        owned.update(node for node in trace.prefixes if node.generated)
    episode = _assemble_episode(
        original,
        samples,
        {
            "source": "fresh_agent_fleet",
            "reward": 1.0,
            "expected_weight_version": "7",
            "identity": {"index": 1, "group_index": 2, "rollout_id": 3},
        },
    )
    assert sum(sum(s.loss_mask) for s in [episode, *episode.branches]) == 5
    assert episode.tokens == [10, 11, 20, 21, 30, 31]
    assert episode.branches[0].tokens == [10, 11, 20, 21, 40, 41, 42]
