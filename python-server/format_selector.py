"""The selector's rules: choose an arm for a result from its size hints and the optimization target.

- FORMAT_SELECT_TARGET: min_bytes, min_latency (default) or min_time_to_first_rows.
- FORMAT_LATENCY_NETWORK_MBPS: with a link speed, min_latency scores each arm as transfer time plus decode time; at 0
  it takes the smallest arm.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, Optional

import link_estimator
import settings

FormatName = Literal[
    "json",
    "parquet_blob",
    "parquet_stream",
    "arrow_ipc_blob",
    "arrow_ipc_stream",
    "json_zstd_blob",  # the JSON records under zstd; a candidate only when the hints carry json_zstd_bytes
    # Unstructured payload arms (text/blob)
    "text_inline",
    "raw_blob",
    "gzip_blob",
    "zstd_blob",
    "brotli_blob",
]

# Hints from describe_result_formats: json_bytes, parquet_bytes, optional stream first chunks, IPC
HintsDict = dict[str, Any]


class OptimizationTarget(str, Enum):
    """What we optimize for when choosing format (AdaEdge: workload/target)."""

    MIN_BYTES = "min_bytes"  # Minimize payload size (bandwidth-limited)
    MIN_LATENCY = "min_latency"  # Minimize end-to-end time (default)
    MIN_TIME_TO_FIRST_ROWS = "min_time_to_first_rows"  # Streaming / agentic speculation


@dataclass
class SelectionContext:
    """Input to format selection: data shape, target, optional constraints."""

    n_rows: int
    n_cols: int
    target: OptimizationTarget = OptimizationTarget.MIN_LATENCY
    prefer_streaming: bool = False  # Hint: client wants early rows / early termination


# min_time_to_first_rows streams a table of more than CELLS_SMALL cells when the caller prefers streaming or the table
# has at least ROWS_STREAM_FAVOR rows.
CELLS_SMALL = 50_000
ROWS_STREAM_FAVOR = 50_000

# The inline cutoff: a result whose JSON is at or below this many bytes goes into the reply under MIN_LATENCY
# and MIN_BYTES without a look at the Parquet and Arrow sizes. FORMAT_HINTS_JSON_OBVIOUS_WINNER_BYTES overrides it.
INLINE_CUTOFF_BYTES = 4096


def inline_cutoff_bytes() -> int:
    return settings.env_int("FORMAT_HINTS_JSON_OBVIOUS_WINNER_BYTES", INLINE_CUTOFF_BYTES, minimum=0)


def _min_blob_format(
    json_bytes: int,
    parquet_bytes: int,
    arrow_ipc_bytes: Optional[int],
    json_zstd_bytes: Optional[int] = None,
) -> FormatName:
    """Pick the blob arm with the smallest hinted size (tie: json < json_zstd < parquet < ipc)."""
    candidates: list[tuple[int, int, FormatName]] = [
        (json_bytes, 0, "json"),
        (parquet_bytes, 2, "parquet_blob"),
    ]
    if json_zstd_bytes is not None:
        candidates.append((json_zstd_bytes, 1, "json_zstd_blob"))
    if arrow_ipc_bytes is not None:
        candidates.append((arrow_ipc_bytes, 3, "arrow_ipc_blob"))
    return min(candidates, key=lambda t: (t[0], t[1]))[2]


def network_mbps() -> float:
    """Link speed for the transfer-time term: FORMAT_LATENCY_NETWORK_MBPS, else what clients have reported
    (FORMAT_LEARN_LINK), else 0, at which min_latency takes the smallest arm."""
    mbps = settings.env_float("FORMAT_LATENCY_NETWORK_MBPS", 0.0, minimum=0.0)
    if mbps <= 0.0 and link_estimator.enabled():
        mbps = link_estimator.estimate_mbps() or 0.0
    return mbps


# Decode time per byte of each blob, as min_latency charges it.
DECODE_NS_PER_BYTE = {"json": 1.0, "parquet_blob": 4.0, "arrow_ipc_blob": 0.5}


def decode_ns_per_byte(fmt: Literal["json", "parquet_blob", "arrow_ipc_blob"]) -> float:
    return DECODE_NS_PER_BYTE[fmt]


def _estimated_e2e_latency_seconds(blob_bytes: int, fmt: Literal["json", "parquet_blob", "arrow_ipc_blob"]) -> float:
    """transfer(bytes/BW) + decode_proxy(ns/B * bytes); BW from FORMAT_LATENCY_NETWORK_MBPS."""
    mbps = network_mbps()
    decode_s = blob_bytes * decode_ns_per_byte(fmt) / 1e9
    if mbps <= 0.0:
        return decode_s
    transfer_s = (blob_bytes * 8.0) / (mbps * 1_000_000.0)
    return transfer_s + decode_s


def _min_blob_format_latency(
    json_bytes: int,
    parquet_bytes: int,
    arrow_ipc_bytes: Optional[int],
    json_zstd_bytes: Optional[int] = None,
) -> FormatName:
    """
    Minimize ACE-style score when FORMAT_LATENCY_NETWORK_MBPS > 0; with no link speed, the smallest blob.
    """
    mbps = network_mbps()
    if mbps <= 0.0:
        return _min_blob_format(json_bytes, parquet_bytes, arrow_ipc_bytes, json_zstd_bytes)

    candidates: list[tuple[float, int, FormatName]] = [
        (_estimated_e2e_latency_seconds(json_bytes, "json"), 0, "json"),
        (_estimated_e2e_latency_seconds(parquet_bytes, "parquet_blob"), 2, "parquet_blob"),
    ]
    if json_zstd_bytes is not None:
        # The compressed bytes cross the link; the client then parses the whole JSON (zstd decompression is not modelled).
        seconds = (json_zstd_bytes * 8.0) / (mbps * 1_000_000.0) + json_bytes * decode_ns_per_byte("json") / 1e9
        candidates.append((seconds, 1, "json_zstd_blob"))
    if arrow_ipc_bytes is not None:
        candidates.append(
            (_estimated_e2e_latency_seconds(arrow_ipc_bytes, "arrow_ipc_blob"), 3, "arrow_ipc_blob")
        )
    return min(candidates, key=lambda t: (t[0], t[1]))[2]


def select_format_with_hints(context: SelectionContext, hints: HintsDict) -> FormatName:
    """Choose an arm from the optimization target and the size hints: raw_bytes and the codec sizes for text and bytes,
    json_bytes and parquet_bytes (with the Arrow and stream sizes when known) for tables."""
    if "raw_bytes" in hints or "text_inline_bytes" in hints:
        raw_b = hints.get("raw_bytes")
        if raw_b is None:
            raise ValueError("hints for text or bytes need raw_bytes")
        raw_bytes = int(raw_b)
        # Like the JSON short-circuit for tables: a tiny text is returned inline, since a descriptor costs a round trip.
        inline_hint = hints.get("text_inline_bytes")
        if (
            context.target in (OptimizationTarget.MIN_LATENCY, OptimizationTarget.MIN_BYTES)
            and inline_hint is not None
            and int(inline_hint) <= inline_cutoff_bytes()
        ):
            return "text_inline"
        # arm, hint key, tie-break rank: on equal cost prefer inline text, then cheaper decoders, then raw.
        arms: tuple[tuple[FormatName, str, int], ...] = (
            ("text_inline", "text_inline_bytes", 0),
            ("zstd_blob", "zstd_bytes", 1),
            ("gzip_blob", "gzip_bytes", 2),
            ("brotli_blob", "brotli_bytes", 3),
        )

        def pick(cost) -> FormatName:
            candidates: list[tuple[float, int, FormatName]] = [(cost("raw_blob", raw_bytes), 4, "raw_blob")]
            for arm, key, rank in arms:
                size = hints.get(key)
                if size is not None:
                    candidates.append((cost(arm, int(size)), rank, arm))
            return min(candidates, key=lambda t: (t[0], t[1]))[2]

        def min_unstructured_bytes() -> FormatName:
            return pick(lambda arm, n: n)

        if context.target == OptimizationTarget.MIN_BYTES:
            return min_unstructured_bytes()

        # For unstructured payloads, both min_latency and min_time_to_first_rows are
        # approximated as transfer-time dominated; decode is negligible (raw) or small (gzip).
        if network_mbps() <= 0.0:
            return min_unstructured_bytes()

        def transfer_seconds(num_bytes: int) -> float:
            mbps = network_mbps()
            if mbps <= 0.0:
                return float(num_bytes)
            return (num_bytes * 8.0) / (mbps * 1_000_000.0)

        # Cost-aware hints (cost_model.estimate_hints) add compress + decompress time to the transfer time.
        compute_s = hints.get("compute_s") or {}
        return pick(lambda arm, n: compute_s.get(arm, 0.0) + transfer_seconds(n))

    json_b = hints.get("json_bytes")
    parquet_b = hints.get("parquet_bytes")
    if json_b is None or parquet_b is None:
        raise ValueError("hints for a table need json_bytes and parquet_bytes")
    json_bytes = int(json_b)
    parquet_bytes = int(parquet_b)
    arrow_ipc_b = hints.get("arrow_ipc_bytes")
    arrow_ipc_bytes = int(arrow_ipc_b) if arrow_ipc_b is not None else None

    first_chunk_b = hints.get("parquet_stream_first_chunk_bytes")
    first_chunk_bytes = int(first_chunk_b) if first_chunk_b is not None else None
    ipc_fc_b = hints.get("arrow_ipc_stream_first_chunk_bytes")
    arrow_ipc_first_chunk = int(ipc_fc_b) if ipc_fc_b is not None else None

    n_rows = context.n_rows
    target = context.target
    cells = n_rows * context.n_cols

    # Under the inline cutoff (most BIRD results) JSON goes into the reply and the other sizes are not looked at.
    # MIN_TIME_TO_FIRST_ROWS is left out so that a streaming preference can still apply.
    if (
        target in (OptimizationTarget.MIN_LATENCY, OptimizationTarget.MIN_BYTES)
        and json_bytes <= inline_cutoff_bytes()
    ):
        return "json"

    json_zstd_b = hints.get("json_zstd_bytes")
    json_zstd_bytes = int(json_zstd_b) if json_zstd_b is not None else None

    if target == OptimizationTarget.MIN_BYTES:
        return _min_blob_format(json_bytes, parquet_bytes, arrow_ipc_bytes, json_zstd_bytes)

    if target == OptimizationTarget.MIN_TIME_TO_FIRST_ROWS:
        want_stream = context.prefer_streaming or n_rows >= ROWS_STREAM_FAVOR
        if want_stream and cells > CELLS_SMALL:
            if first_chunk_bytes is not None and arrow_ipc_first_chunk is not None:
                if network_mbps() <= 0.0:
                    pick_pq = first_chunk_bytes <= arrow_ipc_first_chunk
                else:
                    pq_s = _estimated_e2e_latency_seconds(first_chunk_bytes, "parquet_blob")
                    ipc_s = _estimated_e2e_latency_seconds(arrow_ipc_first_chunk, "arrow_ipc_blob")
                    pick_pq = pq_s <= ipc_s
                return "parquet_stream" if pick_pq else "arrow_ipc_stream"
            if first_chunk_bytes is not None:
                return "parquet_stream"
            if arrow_ipc_first_chunk is not None:
                return "arrow_ipc_stream"
        return _min_blob_format_latency(json_bytes, parquet_bytes, arrow_ipc_bytes)

    # MIN_LATENCY: min-bytes proxy, or ACE-style transfer+decode when FORMAT_LATENCY_NETWORK_MBPS > 0.
    return _min_blob_format_latency(json_bytes, parquet_bytes, arrow_ipc_bytes, json_zstd_bytes)


def get_default_target() -> OptimizationTarget:
    """FORMAT_SELECT_TARGET, min_latency when unset or unknown."""
    return OptimizationTarget(settings.env_choice("FORMAT_SELECT_TARGET", [t.value for t in OptimizationTarget], "min_latency"))

