"""Build Miles training episodes from Harbor trial traces recorded through AvaCore.

Agent Fleet dispatches the task to Harbor. AvaCore records the trial's model
calls through its proxy. Miles converts those calls into branch samples and
groups the samples under the trial's verifier reward.
"""

from copy import copy
from dataclasses import replace

from ava_core.core.proxy.session import SessionProxyError
from ava_core.core.trace import iter_trace_nodes
from ava_core.generate.agent_fleet import FleetTrialFailed, FleetTrialUnknown
from miles.rollout.avacore_rollout import AvaCoreRollout, generate as native_generate
from miles.rollout.errors import FatalRolloutError, RolloutSampleError
from miles.rollout.inference_rollout.inference_rollout_common import InferenceRolloutFn


def _assemble_episode(original, samples: list, receipt: dict):
    """Group the Miles branch samples from one Harbor trial into a single GRPO episode."""
    if not samples:
        raise ValueError("Episode assembly requires at least one branch sample")
    episode = copy(samples[0])
    episode.rollout_id = original.rollout_id
    episode.reward = receipt["reward"]
    if receipt.get("agent_stop_reason") or any(sample.status == sample.Status.TRUNCATED for sample in samples):
        episode.status = episode.Status.TRUNCATED
    episode.metadata = {**original.metadata, "agent_fleet_result": dict(receipt)}
    episode.branches = samples[1:]
    return episode


class FleetRollout(AvaCoreRollout):
    async def finish(self, sample, row, traces, reward, sampling_params, *, evaluation):
        version = getattr(self.args, "fleet_weight_version", None)
        async_sampling = getattr(self.args, "fully_async", False)

        def valid_version(recorded):
            return str(recorded).isdigit() if async_sampling else str(recorded) == version

        for node in iter_trace_nodes(traces):
            if not node.generated:
                continue
            meta = node.message.metadata
            reason = meta["finish_reason"]["type"]
            if reason == "repeat":
                raise RolloutSampleError("Model generation stopped on a repeated sequence")
            if reason not in {"stop", "length"}:
                raise ValueError(f"Unexpected model finish reason: {reason!r}")
            spans = meta.get("weight_versions")
            if spans is None:
                matches = valid_version(meta.get("weight_version"))
            else:
                count = sum(len(segment.tokens) for segment in node.segments if segment.is_generated)
                offset = 0
                for span in spans:
                    if not valid_version(span["version"]) or span["start"] != offset or span["end"] <= offset:
                        raise ValueError("Unexpected policy version or token offset in the recorded trace")
                    offset = span["end"]
                matches = offset == count
            if not matches:
                raise ValueError(f"Recorded generation does not match published policy {version}")
        branches = await super().finish(sample, row, traces, reward, sampling_params, evaluation=evaluation)
        receipt = {
            **reward.metadata,
            "identity": row["agent_fleet_identity"],
            "expected_weight_version": version,
        }
        return [_assemble_episode(sample, branches, receipt)]


class FleetOnlineRolloutFn(InferenceRolloutFn):
    """Forward the published weight version to FleetRollout without extra state machines."""

    def __init__(self, input):
        super().__init__(input)
        self.state.args = copy(self.state.args)

    def set_weight_version(self, weight_version, trainer_model_id=None):
        self.state.args.fleet_weight_version = str(weight_version)


async def generate(input):
    sample = input.sample
    if getattr(input.state, "avacore", None) is None:
        input.state.avacore = FleetRollout(input.args, input.args.avacore_config)
    fresh = replace(
        sample,
        metadata={
            **sample.metadata,
            "agent_fleet_identity": {
                "index": sample.index,
                "group_index": sample.group_index,
                "rollout_id": sample.rollout_id,
            },
        },
    )
    try:
        return await native_generate(replace(input, sample=fresh))
    except (FleetTrialUnknown, SessionProxyError) as error:
        raise FatalRolloutError(str(error)) from error
    except FleetTrialFailed as error:
        raise RolloutSampleError(str(error)) from error
