"""Convert Miles episodes into weighted GRPO training windows for Megatron or DModel."""

import logging
from copy import copy
from dataclasses import replace
from math import ceil

import numpy as np

from miles.ray.rollout.train_data_conversion import build_train_data, post_process_rewards
from miles.utils.types import WeightVersionsPerCall

REPLAY_FIELDS = ("rollout_routed_experts", "rollout_indexer_topk")

logger = logging.getLogger(__name__)
SUPPORTED_BACKENDS = {"megatron", "dmodel"}


def _response_slice(branch, first: int, end: int):
    """Keep per-response metadata aligned when earlier routing versions own the prefix loss."""
    sample = copy(branch)
    sample.branches = []
    if first == 0 and end == branch.response_length:
        return sample
    sample.response_length = end - first
    for field in (
        "loss_mask",
        "rollout_log_probs",
        "turn_advantage_offsets",
        "rollout_topk_token_ids",
        "rollout_topk_log_probs",
        "teacher_log_probs",
        "opd_reverse_kl",
    ):
        if (values := getattr(branch, field, None)) is not None:
            setattr(sample, field, values[first:end])
    if (mask := branch.rollout_sampling_mask) is not None:
        ids, offsets = mask._as_tensors()
        sample.rollout_sampling_mask = type(mask)(
            ids=ids[offsets[first] : offsets[end]], offsets=offsets[first : end + 1] - offsets[first]
        )
    return sample


def _windows(branch, width: int):
    n = len(branch.tokens)
    prompt = n - branch.response_length
    if not width or n <= width:
        first = branch.loss_mask.index(1)
        # Keep the response coordinates of every candidate row, including masked tool text.
        if branch.rollout_topk_token_ids is not None:
            first = 0
        yield _response_slice(branch, first, branch.response_length)
        return
    for start in range(0, n - 1, width - 1):
        end = min(start + width, n)
        lo, hi = max(start + 1 - prompt, 0), end - prompt
        if hi <= lo:
            continue
        try:
            first = branch.loss_mask.index(1, lo, hi)
        except ValueError:
            continue
        sample = _response_slice(branch, first, hi)
        sample.tokens = branch.tokens[start:end]
        sample.weight_versions = [
            WeightVersionsPerCall(
                [
                    replace(
                        span,
                        abs_start=max(span.abs_start, start + 1) - start,
                        abs_end=min(span.abs_end, end) - start,
                    )
                    for span in call.spans
                    if max(span.abs_start, start + 1) < min(span.abs_end, end)
                ]
            )
            for call in branch.weight_versions
        ]
        for field in REPLAY_FIELDS:
            if (values := getattr(branch, field)) is not None:
                setattr(sample, field, values[start : end - 1].copy())
        yield sample


def convert_episodes(args, samples):
    """Preserve episode-level GRPO and GSPO while scheduling independent segments."""
    if args.advantage_estimator not in {"grpo", "gspo"} or getattr(args, "train_backend", "megatron") not in SUPPORTED_BACKENDS:
        raise ValueError("Segmented episodes require GRPO or GSPO on megatron or dmodel backend")
    if args.advantage_estimator == "gspo" and (getattr(args, "use_tis", False) or len(samples) != args.global_batch_size):
        raise ValueError("Segmented GSPO requires one complete episode batch without TIS")
    if not args.use_dynamic_global_batch_size or getattr(args, "ppo_epochs", 1) != 1:
        raise ValueError("Segmented episodes require dynamic_global_batch_size and ppo_epochs=1")

    group_size = args.n_samples_per_prompt
    max_segment_tokens = getattr(args, "agent_fleet_segment_max_tokens", 0)
    prune = getattr(args, "agent_fleet_prune_zero_advantage", False)

    raw_rewards, advantages = post_process_rewards(args, samples, None)
    segments, weights, rewards, group_ids = [], [], [], []
    for episode_id, (episode, advantage) in enumerate(zip(samples, advantages, strict=True)):
        branches = [episode, *getattr(episode, "branches", ())]
        windows = [window for branch in branches for window in _windows(branch, max_segment_tokens)]
        counts = [sum(window.loss_mask) for window in windows]
        total = sum(counts)
        if not total:
            raise ValueError("Episode contains no supervised tokens")
        for segment, count in zip(windows, counts, strict=True):
            segment.status = episode.status
            segment.multimodal_inputs = None
            segment.metadata = episode.metadata
            segments.append(segment)
            weights.append(count / total)
            rewards.append(advantage)
            group_ids.append(episode_id)

    if max_segment_tokens:
        logger.info(
            "Split training episodes (max_tokens=%d): episodes=%d, segments=%d, input_tokens=%d, supervised=%d",
            max_segment_tokens,
            len(samples),
            len(segments),
            sum(len(s.tokens) for s in segments),
            sum(sum(s.loss_mask) for s in segments),
        )

    batch_size = ceil(len(segments) / args.global_batch_size) * args.global_batch_size
    if prune:
        keep_groups = [
            any(value != 0 for value in advantages[start : start + group_size])
            for start in range(0, len(samples), group_size)
        ]
        kept = [
            row
            for row in zip(segments, weights, rewards, group_ids, strict=True)
            if keep_groups[row[3] // group_size]
        ]
        if kept:
            segments, weights, rewards, group_ids = map(list, zip(*kept, strict=True))

    while len(segments) < batch_size:
        padding = _response_slice(segments[0], 0, 1)
        padding.tokens = padding.tokens[:2]
        padding.response_length = 1
        padding.loss_mask = [0]
        padding.rollout_log_probs = [0.0]
        padding.reward = 0.0
        padding.index = -1
        padding.remove_sample = True
        padding.weight_versions = []
        if k := args.rollout_top_logprobs_num:
            padding.rollout_topk_token_ids = np.full((1, k), -1, dtype=np.int32)
            padding.rollout_topk_log_probs = np.full((1, k), -np.inf, dtype=np.float32)
        for name in REPLAY_FIELDS:
            if (value := getattr(padding, name)) is not None:
                setattr(padding, name, value[:1].copy())
        segments.append(padding)
        weights.append(0.0)
        rewards.append(0.0)
        group_ids.append(-1)

    data = build_train_data(
        args,
        segments,
        {"dynamic_global_batch_size": batch_size},
        [segment.get_reward_value(args) for segment in segments],
        rewards,
    )
    # The shared loss divides by batch_size; retain the original episode mean.
    data["sample_weights"] = [weight * batch_size / len(samples) for weight in weights]
    data["rollout_ids"] = list(range(batch_size))
    data["rollout_mask_sums"] = [sum(mask) for mask in data["loss_masks"]]
    if args.advantage_estimator == "gspo":
        data["sequence_group_ids"] = group_ids
    data["raw_reward"] = raw_rewards
    data["training_token_counts"] = {
        "model_input_tokens": sum(len(s.tokens) for s, g in zip(segments, group_ids, strict=True) if g >= 0),
        "supervised_tokens": sum(sum(s.loss_mask) for s, g in zip(segments, group_ids, strict=True) if g >= 0),
        "dummy_tokens": sum(len(s.tokens) for s, g in zip(segments, group_ids, strict=True) if g < 0),
    }
    return data
