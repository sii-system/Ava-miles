from argparse import Namespace

import numpy as np
import pytest
import torch
from miles.backends.training_utils.data.context_parallel import (
    get_sum_of_sample_mean,
    slice_log_prob_with_cp,
)
from miles.backends.training_utils.data.rollout import DataIterator, _get_batch_data
from miles.backends.training_utils.parallel import ParallelState, set_parallel_state
from miles.ray.rollout.train_data_conversion import (
    ROLLOUT_DATA_VALUE_SPEC,
    process_rollout_data_shard,
    split_train_data_by_dp_raw,
    split_train_data_by_dp_scheduled_raw,
)
from miles.utils.ft_utils.process_group_utils import GroupInfo
from miles.utils.types import Sample, WeightVersionsPerCall

from miles.ray.rollout.episode_conversion import convert_episodes


def options(backend: str, *, num_layers: int = 2, moe_router_topk: int = 3) -> Namespace:
    return Namespace(
        advantage_estimator="grpo",
        train_backend=backend,
        use_dynamic_global_batch_size=True,
        global_batch_size=4,
        rollout_batch_size=1,
        n_samples_per_prompt=4,
        rewards_normalization=True,
        grpo_std_normalization=True,
        quantile_k=None,
        reward_key=None,
        rollout_top_logprobs_num=0,
        multi_lora_n_adapters=0,
        num_layers=num_layers,
        moe_router_topk=moe_router_topk,
        agent_fleet_segment_max_tokens=0,
    )


def episode(index: int, lengths: list[int], *, routed: bool = False, versioned: bool = False) -> Sample:
    branches = [
        Sample(
            index=index, group_index=0, reward=float(index % 2), status=Sample.Status.COMPLETED,
            tokens=[100 + branch_id, *([200 + index] * length)], response_length=length,
            loss_mask=[1] * length, rollout_log_probs=[-0.2] * length,
            rollout_routed_experts=(
                np.arange(length * 2 * 3, dtype=np.int32).reshape(length, 2, 3) if routed else None
            ),
            weight_versions=[WeightVersionsPerCall.from_dicts(
                [{"version": "1", "abs_start": 1, "abs_end": length + 1}] if versioned else []
            )],
        )
        for branch_id, length in enumerate(lengths)
    ]
    first = branches[0]
    first.branches = branches[1:]
    return first


@pytest.mark.parametrize("backend", ["megatron", "dmodel"])
def test_episode_segments_and_weights_are_backend_neutral(backend: str) -> None:
    samples = [
        episode(0, [2]),
        episode(1, [3, 5]),
        episode(2, [1, 4, 2]),
        episode(3, [7]),
    ]

    data = convert_episodes(options(backend), samples)

    assert data["dynamic_global_batch_size"] == 8
    assert len(data["tokens"]) == 8
    assert sum(map(len, data["tokens"])) == 33
    assert sum(map(sum, data["loss_masks"])) == 24
    assert data["loss_masks"][-1] == [0]
    assert data["sample_weights"][-1] == 0.0
    assert data["sample_weights"] == pytest.approx([2, 0.75, 1.25, 2 / 7, 8 / 7, 4 / 7, 2, 0])
    assert sum(data["sample_weights"]) == pytest.approx(8.0)
    assert data["rollout_mask_sums"] == [2, 3, 5, 1, 4, 2, 7, 0]
    assert data["training_token_counts"] == {
        "model_input_tokens": 31, "supervised_tokens": 24, "dummy_tokens": 2,
    }


def test_unknown_backend_fails_closed() -> None:
    with pytest.raises(ValueError, match="require GRPO or GSPO on megatron or dmodel"):
        convert_episodes(options("unknown"), [episode(index, [2]) for index in range(4)])


@pytest.mark.parametrize("backend", ["megatron", "dmodel"])
@pytest.mark.parametrize("prune", [False, True])
def test_segmented_gspo_requires_complete_episode_batch(backend, prune):
    args = options(backend)
    args.advantage_estimator = "gspo"
    args.agent_fleet_prune_zero_advantage = prune
    with pytest.raises(ValueError, match="one complete episode batch"):
        convert_episodes(args, [])


def test_segmented_gspo_preserves_episode_ids():
    args = options("dmodel")
    args.advantage_estimator = "gspo"
    converted = convert_episodes(args, [episode(0, [2, 3]), *[episode(i, [2]) for i in range(1, 4)]])
    assert converted["sequence_group_ids"] == [0, 0, 1, 2, 3, -1, -1, -1]
    assert converted["sample_weights"][:2] == pytest.approx([0.8, 1.2])


def test_dmodel_routing_replay_uses_bound_model_shape() -> None:
    data = convert_episodes(
        options("dmodel", num_layers=2, moe_router_topk=3),
        [episode(index, [2], routed=True) for index in range(4)],
    )

    assert len(data["rollout_routed_experts"]) == 4
    assert all(value.shape == (2, 2, 3) for value in data["rollout_routed_experts"])


@pytest.mark.parametrize("backend", ["megatron", "dmodel"])
def test_segment_windows_preserve_targets_replay_and_episode_weight(backend: str) -> None:
    args = options(backend, num_layers=2, moe_router_topk=3)
    args.agent_fleet_segment_max_tokens = 4
    samples = [episode(index, [9], routed=True, versioned=True) for index in range(4)]

    data = convert_episodes(args, samples)

    real = [index for index, weight in enumerate(data["sample_weights"]) if weight]
    assert len(real) == 12
    assert all(len(data["tokens"][index]) <= 4 for index in real)
    assert sum(len(data["tokens"][index]) for index in real) == 48
    assert sum(data["rollout_mask_sums"][index] for index in real) == 36
    assert sum(data["sample_weights"][index] for index in real) == pytest.approx(12.0)
    assert data["training_token_counts"] == {
        "model_input_tokens": 48, "supervised_tokens": 36, "dummy_tokens": 0,
    }
    for episode_index in range(4):
        rows = real[episode_index * 3 : (episode_index + 1) * 3]
        replay = np.concatenate([data["rollout_routed_experts"][index] for index in rows])
        expected = np.arange(9 * 2 * 3, dtype=np.int32).reshape(9, 2, 3)
        np.testing.assert_array_equal(replay, expected)
        assert data["weight_versions"][rows[0]] == [
            [{"version": "1", "abs_start": 1, "abs_end": 4}]
        ]
        assert data["weight_versions"][rows[1]] == [
            [{"version": "1", "abs_start": 1, "abs_end": 4}]
        ]
        assert data["weight_versions"][rows[2]] == [
            [{"version": "1", "abs_start": 1, "abs_end": 4}]
        ]


def _set_parallel_state(dp_rank=0, dp_size=1, cp_rank=0, cp_size=1):
    one = GroupInfo(rank=0, size=1, group=None)
    set_parallel_state(ParallelState(
        intra_dp=GroupInfo(rank=dp_rank, size=dp_size, group=None),
        intra_dp_cp=GroupInfo(rank=dp_rank * cp_size + cp_rank, size=dp_size * cp_size, group=None),
        cp=GroupInfo(rank=cp_rank, size=cp_size, group=None),
        tp=one, pp=one, ep=one, etp=one, indep_dp=one,
    ))


@pytest.mark.parametrize("scheduled", [False, True])
@pytest.mark.parametrize("balance", [False, True])
@pytest.mark.parametrize("cp_size", [1, 2])
def test_episode_mean_survives_dp_shards_and_microbatches(scheduled, balance, cp_size):
    args = options("dmodel")
    args.balance_data = balance
    args.use_dynamic_batch_size = True
    args.max_tokens_per_gpu = 6
    data = convert_episodes(args, [
        episode(0, [2]), episode(1, [3, 5]), episode(2, [1, 4, 2]), episode(3, [7]),
    ])
    counts = dict(data["training_token_counts"])
    dp_size = 2
    if scheduled:
        shards = split_train_data_by_dp_scheduled_raw(args, data, train_parallel_config={
            "dp_size": dp_size, "cp_size": cp_size, "vpp_size": 1, "microbatch_group_size_per_vp_stage": 1,
        })
    else:
        shards = split_train_data_by_dp_raw(args, data, dp_size=dp_size)
    values = torch.arange(1, sum(data["response_lengths"]) + 1, dtype=torch.float64, requires_grad=True)
    parts = values.split(data["response_lengths"])
    expected = sum(torch.cat([parts[i] for i in group]).mean() for group in ([0], [1, 2], [3, 4, 5], [6])) / 4
    actual = values.new_zeros(())
    for dp_rank, raw_shard in enumerate(shards):
        partition = list(raw_shard["partition"])
        assert raw_shard["sample_weights"] == [data["sample_weights"][i] for i in partition]
        shard = process_rollout_data_shard(args, dict(raw_shard))
        shard["loss_masks"] = [torch.tensor(mask) for mask in shard["loss_masks"]]
        shard["rollout_mask_sums"] = torch.tensor(shard["rollout_mask_sums"])
        shard["values"] = [parts[i] for i in partition]
        for cp_rank in range(cp_size):
            _set_parallel_state(dp_rank, dp_size, cp_rank, cp_size)
            if scheduled:
                iterator = DataIterator(shard, micro_batch_indices=shard["micro_batch_indices"])
                steps = len(shard["micro_batch_indices"])
            else:
                iterator = DataIterator(shard, micro_batch_size=1)
                steps = len(partition)
            for _ in range(steps):
                batch = _get_batch_data(iterator, ["tokens", "total_lengths", "response_lengths", "loss_masks", "values"])
                local = torch.cat([
                    slice_log_prob_with_cp(value, total, response)
                    for value, total, response in zip(
                        batch["values"], batch["total_lengths"], batch["response_lengths"], strict=True
                    )
                ])
                reducer = get_sum_of_sample_mean(
                    batch["total_lengths"], batch["response_lengths"], batch["loss_masks"],
                    denominators=batch["rollout_mask_sums"], sample_weights=batch["sample_weights"],
                )
                # Match the shared objective's scaling, then the DP gradient average.
                rank_loss = reducer(local) * dp_size / batch["dynamic_global_batch_size"]
                actual = actual + rank_loss / dp_size
                assert "training_token_counts" not in batch
            assert shard["training_token_counts"] == counts
    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual, values)[0]
    torch.testing.assert_close(actual_grad, torch.autograd.grad(expected, values)[0])
    assert actual_grad[-1].item() == 0
    assert data["sample_weights"][-1] == 0
    assert ROLLOUT_DATA_VALUE_SPEC["sample_weights"].dtype == "float32"


def test_pruning_keeps_original_episode_denominator_and_zero_dummy_weights():
    args = options("dmodel")
    args.global_batch_size = 8
    args.rollout_batch_size = 2
    args.agent_fleet_prune_zero_advantage = True
    samples = [episode(i, [2, 3]) for i in range(8)]
    for i, sample in enumerate(samples):
        sample.group_index = i // 4
        if i < 4:
            sample.reward = 0.0
    data = convert_episodes(args, samples)
    assert data["dynamic_global_batch_size"] == 16
    assert data["sample_weights"][:8] == pytest.approx([0.8, 1.2] * 4)
    assert data["sample_weights"][8:] == [0.0] * 8
    assert data["training_token_counts"] == {
        "model_input_tokens": 28, "supervised_tokens": 20, "dummy_tokens": 16,
    }
    _set_parallel_state()
    reducer = get_sum_of_sample_mean(
        list(map(len, data["tokens"])), data["response_lengths"],
        [torch.tensor(mask) for mask in data["loss_masks"]], sample_weights=data["sample_weights"],
    )
    # Four retained episodes contribute to the original eight-episode mean.
    assert (reducer(torch.ones(sum(data["response_lengths"]))) / 16).item() == pytest.approx(0.5)
