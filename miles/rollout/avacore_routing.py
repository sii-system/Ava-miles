"""Build immutable replay snapshots for consecutive compatible AvaCore turns."""

import hashlib
import logging
from collections.abc import Iterator

import numpy as np
import pybase64
from ava_core.core import Trace

from miles.rollout.errors import FatalRolloutError, RolloutSampleError

logger = logging.getLogger(__name__)
_BLOCK_ROWS = 256


def _decode(value, expected_bytes: int) -> bytes:
    if isinstance(value, str):
        try:
            value = pybase64.b64decode(value, validate=True)
        except ValueError as error:
            raise RolloutSampleError("Malformed routed expert payload") from error
    if not isinstance(value, bytes) or len(value) != expected_bytes:
        raise RolloutSampleError("Incorrect routed expert payload size")
    return value


def _patches(patches, start: int, row_bytes: int) -> Iterator[tuple[int, int, bytes]]:
    previous_end = 0
    for patch in patches:
        if not isinstance(patch, dict):
            raise RolloutSampleError("Malformed routed expert patch")
        left, right = patch.get("start"), patch.get("end")
        if (
            type(left) is not int
            or type(right) is not int
            or not previous_end <= left < start
            or left % _BLOCK_ROWS
            or right != min(left + _BLOCK_ROWS, start)
        ):
            raise RolloutSampleError(f"Invalid routed expert patch [{left}, {right}) for prefix {start}")
        yield left, right, _decode(patch.get("experts"), (right - left) * row_bytes)
        previous_end = right


def _validate_digests(data: bytearray, row_bytes: int, dirty: set[int], previous: str, reported: str) -> None:
    # Rehash only changed and appended blocks, including the growing partial tail.
    digests = [previous[i : i + 64] for i in range(0, len(previous), 64)]
    block_bytes = _BLOCK_ROWS * row_bytes
    with memoryview(data) as rows:
        for index in sorted(dirty):
            digest = hashlib.sha256(rows[index * block_bytes : (index + 1) * block_bytes]).hexdigest()
            if index == len(digests):
                digests.append(digest)
            else:
                digests[index] = digest
    if "".join(digests) != reported:
        raise RolloutSampleError("Expert rows after applying patches do not match SGLang's block digests")


def routing_versions(
    trace: Trace, owned: set[Trace], num_layers: int, top_k: int
) -> Iterator[tuple[Trace, np.ndarray]]:
    """Yield the last turn and its replay rows before each actual prefix change."""
    row_bytes = num_layers * top_k * np.dtype("<i4").itemsize
    data = bytearray()
    previous = ""
    offset = covered = 0
    calls = recomputed = changed = patch_bytes = splits = extra_tokens = 0
    pending = None
    for node in trace.prefixes:
        offset += sum(len(segment.tokens) for segment in node.segments)
        if not node.generated:
            continue
        segment = node.segments[-1]
        span = segment.metadata.get("routed_experts_span")
        if (
            not isinstance(span, dict)
            or not isinstance(span.get("patches"), list)
            or not isinstance(span.get("digests"), str)
        ):
            raise FatalRolloutError(
                "Routing replay requires routed_experts_span with patches and digests from SGLang via AvaCore"
            )
        end = offset - 1
        start, stop = span.get("start"), span.get("end")
        if type(start) is not int or type(stop) is not int or (start, stop) != (covered, end) or end < start:
            raise RolloutSampleError(f"Expected routed expert rows [{covered}, {end}), got [{start}, {stop})")
        calls += 1
        recomputed += span.get("recomputed_start") is not None
        dirty = set()
        for left, right, patch in _patches(span["patches"], start, row_bytes):
            patch_bytes += len(patch)
            if data[left * row_bytes : right * row_bytes] == patch:
                continue
            if not dirty:
                changed += 1
                if pending is not None:
                    # The old array owns the old buffer. Only the new version is mutable.
                    yield pending, np.frombuffer(data, dtype="<i4").reshape(covered, num_layers, top_k)
                    data = data.copy()
                    pending = None
                    splits += 1
                    extra_tokens += covered + 1
            data[left * row_bytes : right * row_bytes] = patch
            dirty.add(left // _BLOCK_ROWS)

        data.extend(_decode(segment.metadata.get("routed_experts"), (end - start) * row_bytes))
        dirty.update(range(start // _BLOCK_ROWS, (end + _BLOCK_ROWS - 1) // _BLOCK_ROWS))
        _validate_digests(data, row_bytes, dirty, previous, span["digests"])
        previous = span["digests"]
        covered = end
        if node not in owned and segment.tokens:
            pending = node

    if pending is not None:
        yield pending, np.frombuffer(data, dtype="<i4").reshape(covered, num_layers, top_k)
    logger.info(
        "Routing replay path: calls=%d routing_prefix_recompute_rate=%.6f routing_prefix_mismatch_rate=%.6f "
        "routing_patch_bytes=%d routing_split_count=%d routing_extra_training_tokens=%d",
        calls,
        recomputed / max(calls - 1, 1),
        changed / max(calls - 1, 1),
        patch_bytes,
        splits,
        extra_tokens,
    )
