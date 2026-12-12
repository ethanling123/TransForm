"""One cost model for how a result reaches the client (off unless FORMAT_DELIVERY_COST=1).

The selector's rules decide in three places: a fixed byte cutoff below which a table goes inline as JSON, a comparison of
blob sizes (or transfer plus decode times) above it, and a separate rule for putting a chosen blob in the tool result's
`_meta`. Here every way of delivering the table is one option with the same three numbers, and the target picks the least:

    transport     what it costs
    inline        JSON records in the tool result: no extra round trip, the JSON crosses the link and is built and parsed
    inline_meta   a blob arm base64-encoded in `_meta`: no extra round trip, a third more bytes
    link          a descriptor, then one request for the blob: one round trip, the blob's bytes
    stream        a descriptor, then chunks: one round trip to the first chunk, the rest behind it

min_latency takes the least time to the whole table, min_time_to_first_rows the least time to the first rows, and
min_bytes the fewest bytes on the wire, where a link pays for its descriptor and request. Round-trip time and link speed
come from the configuration or from what clients reported (link_estimator); without both, the time targets fall back to the
selector's rules.

Text and other bytes (`text_options`) are priced the same way: the text itself in the tool result, or the payload raw,
gzip, zstd or brotli in `_meta` or behind a link.

This module does not import ``server_app``; the server calls into it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import cost_model
from format_selector import OptimizationTarget, _decode_ns_per_byte

BASE64 = 4.0 / 3.0
# Bytes besides the payload (estimates): a blob arm's descriptor in the tool result, which an inline blob still carries;
# the GET and the response headers of a link; the `_meta` wrapper with its digest.
DESCRIPTOR_BYTES = 500
LINK_REQUEST_BYTES = 300
META_WRAPPER_BYTES = 150
# Building, framing and parsing an inline payload, per byte on the wire, on top of its transfer. From the shaped-link
# testbed: 840 KB of JSON records took 130 ms longer than a link on a LAN, and a base64 blob in `_meta` stopped beating a
# link near 500 KB there. JSON records cost far more per byte than a base64 string.
INLINE_JSON_NS_PER_BYTE = 150.0
INLINE_META_NS_PER_BYTE = 1.0
# Text in the tool result is a JSON string with escapes: writing and parsing it took about a fifth longer per byte than a
# base64 string (3.1 against 2.5 ns per byte in Python's json), so it is priced a fifth above INLINE_META_NS_PER_BYTE.
INLINE_TEXT_NS_PER_BYTE = 1.2
TEXT_INLINE_OVERHEAD_BYTES = 250  # the structured content around an inline text
TEXT_ARMS = (("raw_blob", "raw_bytes"), ("zstd_blob", "zstd_bytes"), ("gzip_blob", "gzip_bytes"), ("brotli_blob", "brotli_bytes"))
BLOBS = (("json_zstd_blob", "json_zstd_bytes"), ("parquet_blob", "parquet_bytes"), ("arrow_ipc_blob", "arrow_ipc_bytes"))
STREAMS = (("parquet_stream", "parquet_stream_first_chunk_bytes", "parquet_bytes", "parquet_blob"),
           ("arrow_ipc_stream", "arrow_ipc_stream_first_chunk_bytes", "arrow_ipc_bytes", "arrow_ipc_blob"))
RANK = {"inline": 0, "inline_meta": 1, "link": 2, "stream": 3}


def enabled() -> bool:
    return os.environ.get("FORMAT_DELIVERY_COST", "").strip().lower() in ("1", "true", "yes")


def _env_float(name: str, default: float) -> float:
    try:
        return max(0.0, float(os.environ.get(name, "").strip() or default))
    except ValueError:
        return default


def descriptor_bytes() -> int:
    """FORMAT_DELIVERY_DESCRIPTOR_BYTES: what a blob arm's descriptor adds to the tool result (default DESCRIPTOR_BYTES;
    the gateway's slim form, TRANSFORM_GATEWAY_SLIM, is about 100)."""
    return int(_env_float("FORMAT_DELIVERY_DESCRIPTOR_BYTES", DESCRIPTOR_BYTES))


def link_overhead_bytes() -> int:
    return descriptor_bytes() + LINK_REQUEST_BYTES


def meta_overhead_bytes() -> int:
    return descriptor_bytes() + META_WRAPPER_BYTES


def inline_max_bytes() -> int:
    """FORMAT_DELIVERY_INLINE_MAX_BYTES: no inline option may put more than this in a tool result (default 1 MB)."""
    return int(_env_float("FORMAT_DELIVERY_INLINE_MAX_BYTES", 1_000_000))


@dataclass(frozen=True)
class Option:
    arm: str
    transport: str  # inline | inline_meta | link | stream
    wire_bytes: int  # everything this option puts on the wire for the table
    total_s: float  # until the whole table is decoded
    first_rows_s: float  # until the first rows are decoded


def _decode_s(arm: str, encoded_bytes: int, json_bytes: int) -> float:
    if arm == "json_zstd_blob":  # the client parses the whole JSON after decompressing
        return json_bytes * _decode_ns_per_byte("json") / 1e9
    return encoded_bytes * _decode_ns_per_byte(arm) / 1e9


def options(hints: Dict[str, Any], mbps: float, rtt_s: float, n_rows: int = 0) -> List[Option]:
    """Every way to deliver the table the hints describe. Times are 0 when the link is unknown (mbps or rtt_s not positive)."""
    timed = mbps > 0 and rtt_s > 0
    tx = (lambda b: b * 8.0 / (mbps * 1e6)) if timed else (lambda b: 0.0)
    rtt = rtt_s if timed else 0.0
    cap = inline_max_bytes()
    json_bytes = int(hints["json_bytes"])
    encode_s = hints.get("encode_s") or {}
    json_ns = _env_float("FORMAT_DELIVERY_INLINE_JSON_NS_PER_BYTE", INLINE_JSON_NS_PER_BYTE)
    meta_ns = _env_float("FORMAT_DELIVERY_INLINE_META_NS_PER_BYTE", INLINE_META_NS_PER_BYTE)

    out: List[Option] = []
    if json_bytes <= cap:
        seconds = tx(json_bytes) + json_bytes * json_ns / 1e9
        out.append(Option("json", "inline", json_bytes, seconds, seconds))
    for arm, key in BLOBS:
        if hints.get(key) is None:
            continue
        size = int(hints[key])
        work = _decode_s(arm, size, json_bytes) + float(encode_s.get(arm, 0.0))
        seconds = rtt + tx(size + link_overhead_bytes()) + work
        out.append(Option(arm, "link", size + link_overhead_bytes(), seconds, seconds))
        inline_size = int(size * BASE64) + meta_overhead_bytes()
        if inline_size <= cap:
            seconds = tx(inline_size) + inline_size * meta_ns / 1e9 + work
            out.append(Option(arm, "inline_meta", inline_size, seconds, seconds))
    chunk_rows = int(hints.get("stream_chunk_rows") or 0)
    for arm, first_key, blob_key, blob in STREAMS:
        if hints.get(first_key) is None or hints.get(blob_key) is None or not 0 < chunk_rows < n_rows:
            continue  # a table of one chunk is the blob
        first = int(hints[first_key])
        whole = max(int(hints[blob_key]), int(first * n_rows / chunk_rows))
        work = float(encode_s.get(blob, 0.0))
        out.append(Option(arm, "stream", whole + link_overhead_bytes(),
                          rtt + tx(whole + link_overhead_bytes()) + _decode_s(blob, whole, json_bytes) + work,
                          rtt + tx(first + link_overhead_bytes()) + _decode_s(blob, first, json_bytes) + work * chunk_rows / n_rows))
    return out


def text_options(hints: Dict[str, Any], mbps: float, rtt_s: float) -> List[Option]:
    """Every way to deliver the text or bytes the unstructured hints describe: the text itself in the tool result, and
    the payload raw or under each codec whose size is known, in `_meta` or behind a link.

    With sizes estimated from a sample (FORMAT_COST_AWARE) the hints carry `compute_s`, compression plus decompression per
    arm, and nothing is compressed until an arm is chosen. With exact sizes every codec has already run, so only the
    decompression is left to pay."""
    timed = mbps > 0 and rtt_s > 0
    tx = (lambda b: b * 8.0 / (mbps * 1e6)) if timed else (lambda b: 0.0)
    rtt = rtt_s if timed else 0.0
    cap = inline_max_bytes()
    raw_bytes = int(hints["raw_bytes"])
    compute = hints.get("compute_s")
    text_ns = _env_float("FORMAT_DELIVERY_INLINE_TEXT_NS_PER_BYTE", INLINE_TEXT_NS_PER_BYTE)
    meta_ns = _env_float("FORMAT_DELIVERY_INLINE_META_NS_PER_BYTE", INLINE_META_NS_PER_BYTE)

    def work(arm: str) -> float:
        if compute is not None:
            return float(compute.get(arm, 0.0))
        return raw_bytes * cost_model.calibrate()[arm][1] if arm in cost_model.CODECS else 0.0

    out: List[Option] = []
    if hints.get("text_inline_bytes") is not None and raw_bytes <= cap:
        seconds = tx(raw_bytes + TEXT_INLINE_OVERHEAD_BYTES) + raw_bytes * text_ns / 1e9
        out.append(Option("text_inline", "inline", raw_bytes + TEXT_INLINE_OVERHEAD_BYTES, seconds, seconds))
    for arm, key in TEXT_ARMS:
        if hints.get(key) is None:
            continue
        size = int(hints[key])
        seconds = rtt + tx(size + link_overhead_bytes()) + work(arm)
        out.append(Option(arm, "link", size + link_overhead_bytes(), seconds, seconds))
        inline_size = int(size * BASE64) + meta_overhead_bytes()
        if inline_size <= cap:
            seconds = tx(inline_size) + inline_size * meta_ns / 1e9 + work(arm)
            out.append(Option(arm, "inline_meta", inline_size, seconds, seconds))
    return out


def choose(target: OptimizationTarget, hints: Dict[str, Any], mbps: float, rtt_s: float, n_rows: int = 0) -> Optional[Option]:
    """The cheapest option for the target, or None when a time target has no link to price (the caller keeps the selector's rules).
    Hints with `raw_bytes` describe text or bytes (`text_options`); any others describe a table (`options`)."""
    if target != OptimizationTarget.MIN_BYTES and not (mbps > 0 and rtt_s > 0):
        return None
    candidates = text_options(hints, mbps, rtt_s) if "raw_bytes" in hints else options(hints, mbps, rtt_s, n_rows)
    if target == OptimizationTarget.MIN_BYTES:
        key = lambda o: (o.wire_bytes, RANK[o.transport])
    elif target == OptimizationTarget.MIN_TIME_TO_FIRST_ROWS:
        key = lambda o: (o.first_rows_s, o.total_s, RANK[o.transport])
    else:
        key = lambda o: (o.total_s, RANK[o.transport])
    return min(candidates, key=key) if candidates else None
