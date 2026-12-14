"""Native AvaCore integration tests; skip explicitly when its runtime is absent."""

import asyncio
import hashlib
from argparse import Namespace
from dataclasses import replace

import numpy as np
import pybase64
import pytest

pytest.importorskip("ava_core", reason="native AvaCore is not installed; protocol tests are separate")

from ava_core.core.message import ChatMessage
from ava_core.core.segment import ChatSegment
from ava_core.core.trace import Trace
from miles.ray.rollout.episode_conversion import convert_episodes
from miles.rollout.agent_fleet import FleetRollout, _assemble_episode
from miles.rollout.avacore_rollout import conversation_tips, filled
from miles.rollout.errors import FatalRolloutError, RolloutSampleError
from miles.utils.sampling_mask import RolloutSamplingMask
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
        samples.extend(filled(args, original, trace, 1.0, owned=set(owned)))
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


def replay_args():
    return Namespace(
        sglang_speculative_algorithm=None,
        use_rollout_routing_replay=True,
        rollout_top_logprobs_num=0,
        num_layers=2,
        moe_router_topk=2,
        advantage_estimator="grpo",
        train_backend="dmodel",
        use_dynamic_global_batch_size=True,
        global_batch_size=2,
        rollout_batch_size=1,
        n_samples_per_prompt=2,
        rewards_normalization=True,
        grpo_std_normalization=True,
        quantile_k=None,
        reward_key=None,
        multi_lora_n_adapters=0,
    )


def routed_turn(node, rows, prev=None, *, patch=False):
    prompt, output = node.segments
    start = prev.start_len if prev else 0
    digests = "".join(hashlib.sha256(rows[i : i + 256]).hexdigest() for i in range(0, len(rows), 256))
    span = {"start": start, "end": len(rows), "digests": digests, "patches": []}
    if patch:
        span["patches"].append({"start": 0, "end": start, "experts": pybase64.b64encode(rows[:start]).decode()})
    meta = {"routed_experts": pybase64.b64encode(rows[start:]).decode(), "routed_experts_span": span}
    return replace(node, prev=prev, segments=(prompt, replace(output, metadata=meta)))


@pytest.mark.parametrize(
    "case", ["hit", "recomputed", "identical-patch", "bad-size", "bad-patch", "missing-patch", "legacy"]
)
def test_filled_checks_each_routed_expert_span(case):
    branch, _ = native_traces()
    rows = np.arange(20, dtype="<i4").reshape(5, 2, 2)
    first = routed_turn(branch.prev, rows[:3])
    branch = routed_turn(branch, rows, first, patch=case in ("bad-patch", "identical-patch"))
    meta = branch.segments[-1].metadata
    span = meta["routed_experts_span"]
    if case == "legacy":
        del meta["routed_experts_span"]
        with pytest.raises(FatalRolloutError, match="requires routed_experts_span"):
            filled(replay_args(), Sample(index=1), branch, 1.0)
        return
    if case == "bad-size":
        first.segments[-1].metadata["routed_experts"] = rows[:2].tobytes()
        meta["routed_experts"] = rows[2:].tobytes()
    if case == "bad-patch":
        span["patches"][0]["end"] = 4
    if case == "missing-patch":
        span["digests"] = "0" * 64
    if case in ("bad-size", "bad-patch", "missing-patch"):
        with pytest.raises(RolloutSampleError):
            filled(replay_args(), Sample(index=1), branch, 1.0)
        return
    if case == "recomputed":
        span["recomputed_start"] = 0
    (sample,) = filled(replay_args(), Sample(index=1), branch, 1.0)
    np.testing.assert_array_equal(sample.rollout_routed_experts, rows)


def test_changed_routing_preserves_old_and_new_losses_and_episode_weight():
    args = replay_args()
    branch, _ = native_traces()
    old = np.arange(12, dtype="<i4").reshape(3, 2, 2)
    new = np.arange(20, dtype="<i4").reshape(5, 2, 2) + 1
    first = routed_turn(branch.prev, old)
    second = routed_turn(branch, new, first, patch=True)
    episodes = []
    for i in range(2):
        original = Sample(index=i, group_index=0, rollout_id=i)
        samples = filled(args, original, second, float(i), turn_scores={first: 0.1, second: 0.2})
        for sample in samples:
            sample.rollout_sampling_mask = RolloutSamplingMask.from_mask_list(
                [[token] for token in sample.tokens[-sample.response_length :]]
            )
        assert [s.loss_mask for s in samples] == [[1, 1], [0, 0, 0, 1]]
        np.testing.assert_array_equal(samples[0].rollout_routed_experts, old)
        np.testing.assert_array_equal(samples[1].rollout_routed_experts, new)
        episodes.append(_assemble_episode(original, samples, {"reward": float(i)}))
    data = convert_episodes(args, episodes)
    assert data["raw_reward"] == [0.0, 1.0]
    assert data["turn_advantage_weights"] == [[0.1, 0.1], [0.2], [1.1, 1.1], [1.2]]
    assert [ids.tolist() for ids in data["rollout_sampling_mask_ids"]] == [[20, 21], [31]] * 2
    assert data["rollout_mask_sums"] == [2, 1, 2, 1]
    assert data["sample_weights"] == pytest.approx([4 / 3, 2 / 3] * 2)
    assert data["training_token_counts"]["supervised_tokens"] == 6
    assert [len(rows) for rows in data["rollout_routed_experts"]] == [3, 5, 3, 5]
    # A sibling branch must inherit the patch without training a shared turn twice.
    (sibling,) = filled(args, original, second, 1.0, owned={first})
    assert sibling.loss_mask == [0, 0, 0, 1]
    np.testing.assert_array_equal(sibling.rollout_routed_experts, new)


def test_multiple_routing_changes_keep_compatible_turns_together():
    branch, _ = native_traces()
    rows = np.arange(36, dtype="<i4").reshape(9, 2, 2)
    first = routed_turn(branch.prev, rows[:3])
    second = routed_turn(branch, rows[:5] + 1, first, patch=True)
    third = routed_turn(branch, rows[:7] + 1, second)
    fourth = routed_turn(branch, rows + 2, third, patch=True)
    samples = filled(replay_args(), Sample(index=1), fourth, 1.0)
    assert [sum(s.loss_mask) for s in samples] == [2, 2, 1]
    for i, length in enumerate((3, 7, 9)):
        np.testing.assert_array_equal(samples[i].rollout_routed_experts, rows[:length] + i)
