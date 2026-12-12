"""Choosing how a registered result reaches the client, and building the reply that says so.

`deliver` is `large_result_auto`: it sizes the arms of a result, lets the selector's rules or the delivery cost model
choose one, and returns the result in the reply, in the reply's `_meta`, or as a descriptor of a link or a stream.
`deliver_query` does the same for a SQL result without registering it when it goes out as JSON, and `deliver_result`
for any value a tool returns.
"""

from __future__ import annotations

import base64
import hashlib
from io import BytesIO
from typing import Any, Callable, Dict, List, Optional

import pyarrow as pa
import pyarrow.parquet as pq
from mcp.types import CallToolResult, TextContent  # type: ignore

import arms
import bird
import cost_model
import delivery_cost
import generic_result
import hints
import link_estimator
import registration
import results
import settings
from arms import REGISTRY
from format_selector import (
    OptimizationTarget,
    SelectionContext,
    get_default_target,
    inline_cutoff_bytes,
    network_mbps,
    select_format_with_hints,
)
from results import ResultConfig

# Where a blob carried in the tool result sits in its `_meta`.
INLINE_META_KEY = "transform/inline"
# The inline rule's estimate of what base64 adds to a blob: a third, rounded up.
INLINE_BASE64_EXTRA = 0.34

TABLE_ROUTES = {"parquet_blob": "/blobs/{}.parquet", "parquet_stream": "/streams/{}",
                "arrow_ipc_blob": "/ipc-blobs/{}.arrow", "arrow_ipc_stream": "/ipc-streams/{}"}
TABLE_LABELS = {"parquet_blob": "Parquet blob", "parquet_stream": "Parquet stream", "arrow_ipc_blob": "Arrow IPC blob",
                "arrow_ipc_stream": "Arrow IPC stream"}
BLOB_MIME = {"parquet_blob": "application/octet-stream", "arrow_ipc_blob": "application/vnd.apache.arrow.file"}
BYTE_LABELS = {"raw_blob": "raw", "gzip_blob": "gzip", "zstd_blob": "zstd", "brotli_blob": "brotli"}


def parse_target(value: Optional[str]) -> OptimizationTarget:
    """The caller's optimization target, or FORMAT_SELECT_TARGET when it gives none or one that does not exist."""
    if value:
        try:
            return OptimizationTarget(value.strip().lower())
        except ValueError:
            pass
    return get_default_target()


def selector_hints(size_hints: Dict[str, Any]) -> Dict[str, Any]:
    """The table sizes the selector compares."""
    return {key: int(size_hints[key]) for key in hints.SELECTOR_KEYS}


def text_arm_applies(json_bytes: int, target: OptimizationTarget) -> bool:
    """Compressed JSON may compete for this table: a blob target, over the inline cutoff and under the size limit."""
    return (settings.text_arms_enabled() and target != OptimizationTarget.MIN_TIME_TO_FIRST_ROWS
            and inline_cutoff_bytes() < json_bytes <= settings.text_arms_max_json_bytes())


# ----- Inline transport --------------------------------------------------------------------------------------------
# A blob arm normally costs the tool call plus a second request for the bytes. A small payload can ride in the tool
# result instead, in `_meta` (not in the content a host shows the model), saving that round trip. Under the selector's
# rules this is the inline rule, off unless FORMAT_INLINE_MAX_BYTES > 0; the delivery cost model decides it itself.


def rtt_ms() -> float:
    """The round-trip time to plan with: FORMAT_LATENCY_RTT_MS, else what clients have reported, else 0 (unknown)."""
    value = settings.rtt_ms_configured()
    if value <= 0 and link_estimator.enabled():
        value = link_estimator.estimate_rtt_ms() or 0.0
    return value


def should_inline(encoded_bytes: int) -> bool:
    """The inline rule: at most FORMAT_INLINE_MAX_BYTES, and with a known link only while the extra base64 transfer costs
    less than the round trip it saves."""
    limit = settings.inline_limit_bytes()
    if limit <= 0 or encoded_bytes > limit:
        return False
    rtt = rtt_ms()
    mbps = network_mbps()
    if rtt > 0 and mbps > 0:
        return INLINE_BASE64_EXTRA * encoded_bytes * 8 / (mbps * 1e6) < rtt / 1000
    return True


def maybe_inline(result: CallToolResult, get_data: Callable[[], Optional[bytes]], size_hint: Optional[int], mime: str,
                 decision: Optional[bool] = None) -> CallToolResult:
    """*result* with the payload bytes attached in `_meta` when they should be, else unchanged.

    *decision* is the delivery cost model's answer when it made the choice (True: attach, False: leave the link); None
    applies the inline rule.
    """
    if decision is False:
        return result
    if decision is None:
        if size_hint is not None and not should_inline(int(size_hint)):
            return result
        if size_hint is None and settings.inline_limit_bytes() <= 0:
            return result
    data = get_data()
    if data is None or (decision is None and not should_inline(len(data))):
        return result
    structured = dict(result.structured_content or {})
    structured["decode"] = {**structured.get("decode", {}), "transport": "inline_meta", "meta_key": INLINE_META_KEY,
                            "bytes": len(data)}
    meta = {INLINE_META_KEY: {"encoding": "base64", "mime_type": mime, "bytes": len(data),
                              "sha256": hashlib.sha256(data).hexdigest(), "data": base64.b64encode(data).decode("ascii")}}
    return CallToolResult(content=result.content, structured_content=structured, _meta=meta)


# ----- Plans -------------------------------------------------------------------------------------------------------


def delivery_plan(target: OptimizationTarget, hints_for_select: Dict[str, Any], size_hints: Dict[str, Any], n_rows: int,
                  rows_per_chunk: int) -> Optional[delivery_cost.Option]:
    """The delivery cost model's choice of arm and transport for a table, or None to keep the selector's rules
    (FORMAT_DELIVERY_COST off, or a time target with no link speed or round-trip time)."""
    if not delivery_cost.enabled():
        return None
    priced = {**hints_for_select, "stream_chunk_rows": min(rows_per_chunk, n_rows), "encode_s": size_hints.get("encode_s")}
    return delivery_cost.choose(target, priced, network_mbps(), rtt_ms() / 1000.0, n_rows)


def bytes_delivery_plan(target: OptimizationTarget, size_hints: Dict[str, Any],
                        config: ResultConfig) -> Optional[delivery_cost.Option]:
    """The delivery cost model's choice for text or other bytes, or None to keep the selector's rules. Only UTF-8 text
    and JSON can be returned as inline text; other payloads keep their blob options."""
    if not delivery_cost.enabled():
        return None
    priced = size_hints if _is_utf8_text(config) else {**size_hints, "text_inline_bytes": None}
    return delivery_cost.choose(target, priced, network_mbps(), rtt_ms() / 1000.0)


def _is_utf8_text(config: ResultConfig) -> bool:
    mime = (config.raw_mime_type or "").lower()
    utf8 = (config.raw_charset or "utf-8").lower().replace("-", "") == "utf8"
    return (mime.startswith("text/") or mime == "application/json") and utf8


def _read_parquet(data: bytes) -> pa.Table:
    return pq.read_table(BytesIO(data))


def _read_arrow_ipc(data: bytes) -> pa.Table:
    return pa.ipc.open_file(pa.BufferReader(data)).read_all()


def table_arm_candidates(config: ResultConfig, container: str):
    """(arm, encode, decode, already_encoded) for the container's default and its registered codec arms."""
    strategy = config.encoding_strategy or settings.encoding_strategy()
    codec_arms = [a for a in REGISTRY.for_modality("table")
                  if a.container == container and a.transport == "blob" and not a.selectable]
    if container == "parquet":
        codec = config.compression or settings.parquet_compression()
        default = ("parquet_blob", lambda t: arms.encode_parquet(t, codec, None, strategy), _read_parquet,
                   config.cached_parquet_blob_bytes is not None)
        others = [(a.name, (lambda t, a=a: arms.encode_parquet(t, a.codec, a.level, strategy)), _read_parquet, False)
                  for a in codec_arms]
    else:
        codec = config.ipc_compression or settings.arrow_ipc_compression()
        default = ("arrow_ipc_blob", lambda t: arms.encode_arrow_ipc(t, codec), _read_arrow_ipc,
                   config.cached_arrow_ipc_blob_bytes is not None)
        others = [(a.name, (lambda t, a=a: arms.encode_arrow_ipc(t, a.codec)), _read_arrow_ipc, False) for a in codec_arms]
    return [default, *others]


def cost_aware_table_arm(result_id: Optional[str], chosen: str, default_bytes: int,
                         target: OptimizationTarget) -> Optional[str]:
    """Registered table codec arm that beats the default for this result on this link, or None to keep the default.

    Only with FORMAT_COST_AWARE=1, the latency target, a known link speed and a registered table; a default that crosses
    the link in a few milliseconds is kept without trying anything.
    """
    mbps = network_mbps()
    if not (cost_model.enabled() and target == OptimizationTarget.MIN_LATENCY and mbps > 0 and result_id):
        return None
    config = results.RESULT_REGISTRY.get(result_id)
    if config is None or config.payload_kind != "tabular":
        return None
    if config.materialized_path is None and config.cached_arrow_table is None:
        return None
    transfer_s = default_bytes * 8.0 / (mbps * 1e6)
    if transfer_s <= cost_model.TABLE_SKIP_TRANSFER_S:
        return None
    table = results.resolve_arrow_table(config)
    container = "parquet" if chosen == "parquet_blob" else "arrow_ipc"
    best, _ = cost_model.choose_table_arm(table, table.num_rows, table_arm_candidates(config, container), mbps,
                                          budget_s=cost_model.TABLE_TRIAL_SHARE * transfer_s)
    return None if best == chosen else best


def encode_chosen_blob(config: ResultConfig, chosen: str, comp: str, enc_strat: str, ipc_comp: str) -> None:
    """Sizes came from a sample, so no body exists yet: encode the chosen blob arm once and keep it for the data plane."""
    if chosen == "parquet_blob" and config.cached_parquet_codec != (comp, enc_strat):
        config.cached_parquet_blob_bytes = arms.encode_parquet(results.resolve_arrow_table(config), comp, None, enc_strat)
        config.cached_parquet_codec = (comp, enc_strat)
    elif chosen == "arrow_ipc_blob" and config.cached_arrow_ipc_codec != ipc_comp:
        config.cached_arrow_ipc_blob_bytes = arms.encode_arrow_ipc(results.resolve_arrow_table(config), ipc_comp)
        config.cached_arrow_ipc_codec = ipc_comp


# ----- Descriptors -------------------------------------------------------------------------------------------------


def add_arm_fields(descriptor: Dict[str, Any], arm: str) -> Dict[str, Any]:
    """Add the registry fields to a descriptor in place; existing fields are left alone.

    size and digest are included only when the encoded bytes are already in memory, so a tool call never encodes.
    """
    spec = REGISTRY.get(arm)
    config = results.RESULT_REGISTRY[descriptor["id"]]
    descriptor.setdefault("format", arm)
    descriptor.setdefault("modality", spec.modality)
    descriptor.setdefault("mime_type", spec.mime_type)
    descriptor["codec"] = results.arm_codec(spec, config)
    descriptor["data_url"] = settings.url(f"/data/{descriptor['id']}")
    cached = results.cached_blob(spec, config)
    if cached is not None:
        descriptor["size"] = len(cached)
        descriptor["digest"] = hashlib.sha256(cached).hexdigest()
    return descriptor


def prepare_table_arm(arm: str, result_id: Optional[str], *, rows_per_chunk: Optional[int] = None,
                      compression: Optional[str] = None, encoding_strategy: Optional[str] = None,
                      ipc_compression: Optional[str] = None) -> CallToolResult:
    """A handle and a descriptor for a registered table through one of the four columnar arms (the large_* tools)."""
    spec = REGISTRY.get(arm)
    stream = spec.transport == "stream"
    if stream and rows_per_chunk <= 0:
        raise ValueError("rows_per_chunk must be positive")
    src = results.get(result_id)
    config = ResultConfig(n_rows=src.n_rows, n_cols=src.n_cols, rows_per_chunk=rows_per_chunk if stream else None,
                          materialized_path=src.materialized_path, arm=arm)
    if spec.container == "parquet":
        config.compression = compression or settings.parquet_compression()
        config.encoding_strategy = encoding_strategy or settings.encoding_strategy()
        codec_fields = {"compression": config.compression, "encoding_strategy": config.encoding_strategy}
    else:
        config.ipc_compression = results.ipc_codec(ipc_compression)
        codec_fields = {"ipc_compression": config.ipc_compression}
    new_id = results.add(config)
    results.inherit_caches(new_id, result_id)

    chunking = {"rows_per_chunk": rows_per_chunk} if stream else {}
    descriptor = {"mode": arm, "id": new_id, "url": settings.url(TABLE_ROUTES[arm].format(new_id)), "n_rows": config.n_rows,
                  "n_cols": config.n_cols, **chunking, **codec_fields}
    add_arm_fields(descriptor, arm)
    details = ", ".join(f"{key}={value}" for key, value in {"rows": config.n_rows, "cols": config.n_cols, **chunking,
                                                             **codec_fields}.items())
    return CallToolResult(
        content=[TextContent(type="text", text=f"{TABLE_LABELS[arm]} prepared with id={new_id}, {details}")],
        structured_content=descriptor,
        _meta={"result_id": new_id},
    )


def fetch_arm(arm: str, result_id: str) -> CallToolResult:
    """A descriptor for a registered result delivered through a specific blob arm, selectable or not."""
    try:
        spec = REGISTRY.get(arm)
    except KeyError:
        raise ValueError(f"Unknown arm: {arm}") from None
    if spec.transport != "blob":
        raise ValueError(f"{arm} is a {spec.transport} arm; fetch_arm serves blob arms (use the large_* tools for streams)")
    src = results.RESULT_REGISTRY.get(result_id)
    if src is None:
        raise ValueError(f"Unknown result_id: {result_id}")
    if (spec.modality == "table") != (src.payload_kind == "tabular"):
        raise ValueError(f"{arm} is a {spec.modality} arm but {result_id} is {src.payload_kind}")
    if arm in ("parquet_blob", "arrow_ipc_blob"):
        return prepare_table_arm(arm, result_id)

    if spec.modality == "table":
        new_id = results.add(ResultConfig(
            n_rows=src.n_rows,
            n_cols=src.n_cols,
            compression=spec.codec if spec.container == "parquet" else None,
            encoding_strategy=settings.encoding_strategy() if spec.container == "parquet" else None,
            ipc_compression=spec.codec if spec.container == "arrow_ipc" else None,
            materialized_path=src.materialized_path,
            arm=arm,
        ))
        results.inherit_caches(new_id, result_id)
        descriptor: Dict[str, Any] = {"mode": arm, "id": new_id, "url": settings.url(f"/data/{new_id}"),
                                      "n_rows": src.n_rows, "n_cols": src.n_cols}
    else:
        new_id = _mint_bytes_handle(src, arm)
        descriptor = {"mode": arm, "id": new_id, "url": settings.url(f"/{results.RAW_ROUTES[arm]}/{new_id}"),
                      "mime_type": src.raw_mime_type or "application/octet-stream"}
    add_arm_fields(descriptor, arm)
    return CallToolResult(
        content=[TextContent(type="text", text=f"{arm} descriptor: {descriptor['data_url']}")],
        structured_content=descriptor,
        _meta={"result_id": new_id},
    )


def _mint_bytes_handle(src: ResultConfig, arm: str) -> str:
    return results.add(ResultConfig(
        n_rows=0,
        n_cols=0,
        payload_kind="unstructured",
        raw_path=src.raw_path,
        raw_mime_type=src.raw_mime_type,
        raw_charset=src.raw_charset,
        raw_gzip_path=src.raw_gzip_path,
        raw_codec_paths=src.raw_codec_paths,
        arm=arm,
    ))


# ----- Replies -----------------------------------------------------------------------------------------------------


def _reply(text: str, structured: Dict[str, Any]) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=structured)


def records_reply(records: List[Dict[str, Any]], target: OptimizationTarget) -> CallToolResult:
    return _reply("Returning JSON records (json).", {
        "payload_kind": "tabular",
        "chosen_format": "json",
        "optimization_target": target.value,
        "payload": {"kind": "json", "records": records},
        "decode": {"encoding": "json_records", "transport": "inline"},
    })


def _descriptor_reply(payload_kind: str, chosen: str, target: OptimizationTarget, descriptor: Dict[str, Any],
                      decode: Dict[str, Any], text: str) -> CallToolResult:
    return _reply(text, {
        "payload_kind": payload_kind,
        "chosen_format": chosen,
        "optimization_target": target.value,
        "payload": {"kind": "descriptor", **descriptor},
        "decode": decode,
    })


def table_records(result_id: Optional[str]) -> List[Dict[str, Any]]:
    """A registered table as JSON records, refused over the JSON cell cap."""
    config = results.get(result_id)
    if config.cached_json_records is not None:
        results.touch_payload(result_id)
        return config.cached_json_records
    df = results.resolve_dataframe(config)
    cells = len(df) * len(df.columns)
    cap = settings.json_cells_cap()
    if cap is not None and cells > cap:
        raise ValueError(f"Result too large for JSON ({cells} cells > {cap})")
    return df.to_dict(orient="records")


# ----- Delivering a registered result ------------------------------------------------------------------------------


def deliver(result_id: Optional[str], *, n_rows: int = 0, n_cols: int = 0,
            rows_per_chunk: int = settings.DEFAULT_ROWS_PER_CHUNK, optimization_target: Optional[str] = None,
            prefer_streaming: bool = False) -> CallToolResult:
    """Choose the best way to send a registered result and return it, or its descriptor, in one MCP round trip."""
    config = results.get(result_id)
    target = parse_target(optimization_target)
    if config.payload_kind == "unstructured":
        return _deliver_bytes(config, result_id, target, prefer_streaming)
    return _deliver_table(result_id, target, n_rows=n_rows, n_cols=n_cols, rows_per_chunk=rows_per_chunk,
                          prefer_streaming=prefer_streaming)


def _deliver_bytes(config: ResultConfig, result_id: str, target: OptimizationTarget,
                   prefer_streaming: bool) -> CallToolResult:
    if config.raw_path is None or not config.raw_path.is_file():
        raise ValueError(f"Unstructured result_id missing file: {result_id}")
    # Sizes are estimated (not computed exactly) only for the latency target with a known link speed; min_bytes keeps
    # exact sizes because it asks for the smallest payload.
    cost_aware = cost_model.enabled() and target == OptimizationTarget.MIN_LATENCY
    size_hints = hints.bytes_hints(config, result_id, cost_aware_mbps=network_mbps() if cost_aware else 0.0)
    chosen = select_format_with_hints(SelectionContext(n_rows=0, n_cols=0, target=target, prefer_streaming=prefer_streaming),
                                      size_hints)
    plan = bytes_delivery_plan(target, size_hints, config)
    if plan is not None:
        chosen = plan.arm
    in_meta = None if plan is None else plan.transport == "inline_meta"

    if chosen == "text_inline":
        try:
            text = config.raw_path.read_bytes().decode(config.raw_charset or "utf-8")
        except (UnicodeDecodeError, LookupError):  # bytes that are not text in that charset go as a blob
            chosen = "raw_blob"
        else:
            return _reply("Returning inline text payload (text_inline).", {
                "payload_kind": "unstructured",
                "chosen_format": "text_inline",
                "optimization_target": target.value,
                "payload": {"kind": "text", "text": text},
                "decode": {"encoding": "text", "transport": "inline", "mime_type": config.raw_mime_type or "text/plain",
                           "charset": config.raw_charset or "utf-8"},
            })

    new_id = _mint_bytes_handle(config, chosen)
    url = settings.url(f"/{results.RAW_ROUTES[chosen]}/{new_id}")
    mime = config.raw_mime_type or "application/octet-stream"
    descriptor = add_arm_fields({"mode": chosen, "id": new_id, "url": url, "mime_type": mime}, chosen)
    decode: Dict[str, Any] = {"encoding": "raw_bytes", "transport": "http_blob", "url": url, "mime_type": mime}
    if chosen in results.RAW_BYTE_CODECS:
        decode.update(codec=results.RAW_BYTE_CODECS[chosen][0], uncompressed_bytes=int(size_hints["raw_bytes"]))
        data, size_hint = (lambda: results.raw_codec_blob(config, result_id, chosen)), None
    elif chosen == "gzip_blob":
        decode["content_encoding"] = "gzip"
        data, size_hint = (lambda: results.raw_gzip_blob(config, result_id)), None
    else:
        data, size_hint = (lambda: config.raw_path.read_bytes()), int(size_hints["raw_bytes"])
    reply = _descriptor_reply("unstructured", chosen, target, descriptor, decode,
                              f"Returning {BYTE_LABELS[chosen]} blob descriptor ({chosen}): {url}")
    return maybe_inline(reply, data, size_hint, mime, in_meta)


def _deliver_table(result_id: str, target: OptimizationTarget, *, n_rows: int, n_cols: int, rows_per_chunk: int,
                   prefer_streaming: bool) -> CallToolResult:
    comp, enc_strat, ipc_comp = settings.default_codecs()
    size_hints = hints.registered_table_hints(result_id, rows_per_chunk=rows_per_chunk, comp=comp, enc_strat=enc_strat,
                                              ipc_comp=ipc_comp)
    rows = int(size_hints.get("resolved_n_rows") or n_rows)
    cols = int(size_hints.get("resolved_n_cols") or n_cols)
    hints_for_select = selector_hints(size_hints)

    # Compressed JSON competes like any other blob arm: its size goes in as a hint.
    config = results.RESULT_REGISTRY[result_id]
    if text_arm_applies(hints_for_select["json_bytes"], target):
        if config.cached_text_body is None and "json_zstd_bytes" in size_hints:
            # Sized from a sample; encoded only if chosen.
            hints_for_select["json_zstd_bytes"] = int(size_hints["json_zstd_bytes"])
        else:
            if config.cached_text_body is None:  # kept so the data plane serves these bytes instead of encoding them again
                config.cached_text_body = arms.encode_table_text(results.resolve_arrow_table(config), "json", "zstd", 3)
            hints_for_select["json_zstd_bytes"] = len(config.cached_text_body[0])

    plan = delivery_plan(target, hints_for_select, size_hints, rows, rows_per_chunk)
    if plan is not None:
        chosen = plan.arm
    else:
        chosen = select_format_with_hints(SelectionContext(n_rows=rows, n_cols=cols, target=target,
                                                           prefer_streaming=prefer_streaming), hints_for_select)
    in_meta = None if plan is None else plan.transport == "inline_meta"

    if chosen == "json_zstd_blob" and "json_zstd_bytes" in hints_for_select:
        return _compressed_json_reply(result_id, config, target, in_meta)
    if chosen == "json":
        try:
            return records_reply(table_records(result_id), target)
        except ValueError:  # over the JSON cell cap
            chosen = "parquet_blob"
    if chosen in ("parquet_stream", "arrow_ipc_stream"):
        if chosen == "parquet_stream":
            codecs = {"compression": comp, "encoding_strategy": enc_strat}
        else:
            codecs = {"ipc_compression": ipc_comp}
        descriptor = prepare_table_arm(chosen, result_id, rows_per_chunk=rows_per_chunk, **codecs).structured_content
        return _table_descriptor_reply(chosen, target, descriptor, {"transport": "http_length_prefixed_stream",
                                                                    "url": descriptor.get("url"),
                                                                    "rows_per_chunk": descriptor.get("rows_per_chunk")})

    if chosen in ("parquet_blob", "arrow_ipc_blob"):
        default_bytes = hints_for_select["parquet_bytes" if chosen == "parquet_blob" else "arrow_ipc_bytes"]
        alt_arm = cost_aware_table_arm(result_id, chosen, int(default_bytes), target)
        if alt_arm is not None:
            return _codec_arm_reply(alt_arm, chosen, result_id, target, in_meta)
    if size_hints.get("sampled_rows"):
        encode_chosen_blob(config, chosen, comp, enc_strat, ipc_comp)

    blob = "arrow_ipc_blob" if chosen == "arrow_ipc_blob" else "parquet_blob"
    if blob == "arrow_ipc_blob":
        descriptor = prepare_table_arm(blob, result_id, ipc_compression=ipc_comp).structured_content
        blob_data, size_hint = results.ipc_blob_data, hints_for_select["arrow_ipc_bytes"]
    else:
        descriptor = prepare_table_arm(blob, result_id, compression=comp, encoding_strategy=enc_strat).structured_content
        blob_data, size_hint = results.parquet_blob_data, hints_for_select["parquet_bytes"]
    reply = _table_descriptor_reply(blob, target, descriptor, {"transport": "http_blob", "url": descriptor.get("url")})
    handle = descriptor["id"]
    return maybe_inline(reply, lambda: blob_data(results.RESULT_REGISTRY[handle], handle), size_hint, BLOB_MIME[blob],
                        in_meta)


def _table_descriptor_reply(arm: str, target: OptimizationTarget, descriptor: Dict[str, Any],
                            decode: Dict[str, Any]) -> CallToolResult:
    encoding = "parquet" if arm.startswith("parquet") else "arrow_ipc"
    return _descriptor_reply("tabular", arm, target, descriptor, {"encoding": encoding, **decode},
                             f"Returning {TABLE_LABELS[arm]} descriptor ({arm}): {descriptor.get('url')}")


def _compressed_json_reply(result_id: str, config: ResultConfig, target: OptimizationTarget,
                           in_meta: Optional[bool]) -> CallToolResult:
    if config.cached_text_body is None:
        config.cached_text_body = arms.encode_table_text(results.resolve_arrow_table(config), "json", "zstd", 3)
    body, raw_bytes = config.cached_text_body
    descriptor = fetch_arm("json_zstd_blob", result_id).structured_content or {}
    reply = _descriptor_reply("tabular", "json_zstd_blob", target, descriptor, {
        "encoding": "json_records", "transport": "http_blob", "url": descriptor.get("url"), "content_codec": "zstd",
        "uncompressed_bytes": raw_bytes, "bytes": len(body),
    }, f"Returning compressed JSON descriptor (json_zstd_blob): {descriptor.get('url')}")
    return maybe_inline(reply, lambda: body, len(body), "application/zstd", in_meta)


def _codec_arm_reply(alt_arm: str, chosen: str, result_id: str, target: OptimizationTarget,
                     in_meta: Optional[bool] = None) -> CallToolResult:
    """The chosen container under another registered codec, which the codec trial found cheaper on this link. The reply
    keeps the container's arm as chosen_format and names the codec arm in decode.arm."""
    spec = REGISTRY.get(alt_arm)
    descriptor = fetch_arm(alt_arm, result_id).structured_content or {}
    reply = _descriptor_reply("tabular", chosen, target, descriptor, {
        "encoding": "parquet" if spec.container == "parquet" else "arrow_ipc", "transport": "http_blob",
        "url": descriptor.get("url"), "arm": alt_arm, "codec": spec.codec, "level": spec.level,
    }, f"Returning {alt_arm} descriptor (cost-aware codec choice for {chosen}): {descriptor.get('url')}")
    cfg = results.RESULT_REGISTRY[descriptor["id"]]

    def encode_alt() -> Optional[bytes]:
        table = results.resolve_arrow_table(cfg)
        if spec.container == "parquet":
            data = arms.encode_parquet(table, spec.codec, spec.level, cfg.encoding_strategy or settings.encoding_strategy())
        else:
            data = arms.encode_arrow_ipc(table, spec.codec)
        if in_meta is True and int(len(data) * delivery_cost.BASE64) + delivery_cost.meta_overhead_bytes() > delivery_cost.inline_max_bytes():
            return None
        return data

    return maybe_inline(reply, encode_alt, None, BLOB_MIME[chosen], in_meta)


# ----- SQL results -------------------------------------------------------------------------------------------------


def deliver_query(db_id: str, sql: str, *, optimization_target: Optional[str] = None,
                  rows_per_chunk: int = settings.DEFAULT_ROWS_PER_CHUNK, prefer_streaming: bool = False,
                  max_rows: int = settings.DEFAULT_MAX_ROWS) -> CallToolResult:
    """Run a BIRD query, choose how to send its result and send it, in one MCP round trip.

    The size hints are built in memory and go through the same choice as `deliver`. JSON (most BIRD results) goes into
    the reply with nothing written to disk; anything else is registered first and sent by `deliver`.
    """
    df = bird.run(db_id, sql, max_rows)
    if df.empty:
        raise ValueError("Empty result")
    comp, enc_strat, ipc_comp = settings.default_codecs()
    table = pa.Table.from_pandas(df, preserve_index=False)
    size_hints = hints.table_hints(df, rows_per_chunk=rows_per_chunk, comp=comp, enc_strat=enc_strat, ipc_comp=ipc_comp,
                                   table=table)
    rows = int(size_hints.get("resolved_n_rows") or len(df))
    cols = int(size_hints.get("resolved_n_cols") or len(df.columns))
    target = parse_target(optimization_target)
    hints_for_select = selector_hints(size_hints)
    text_body = None
    if text_arm_applies(hints_for_select["json_bytes"], target):
        if "json_zstd_bytes" in size_hints:  # sized from a sample; encoded only if chosen
            hints_for_select["json_zstd_bytes"] = int(size_hints["json_zstd_bytes"])
        else:
            text_body = arms.encode_table_text(table, "json", "zstd", 3)
            hints_for_select["json_zstd_bytes"] = len(text_body[0])
    plan = delivery_plan(target, hints_for_select, size_hints, rows, rows_per_chunk)
    chosen = plan.arm if plan is not None else select_format_with_hints(
        SelectionContext(n_rows=rows, n_cols=cols, target=target, prefer_streaming=prefer_streaming), hints_for_select)

    cap = settings.json_cells_cap()
    if chosen == "json" and (cap is None or rows * cols <= cap):
        return records_reply(df.to_dict(orient="records"), target)
    result_id = registration.register_query_result(df, table, size_hints, text_body)
    return deliver(result_id, n_rows=rows, n_cols=cols, rows_per_chunk=rows_per_chunk,
                   optimization_target=optimization_target, prefer_streaming=prefer_streaming)


# ----- Any value a tool returns ------------------------------------------------------------------------------------


def generic_extract_mode() -> str:
    """FORMAT_GENERIC_EXTRACT: off by default (on recorded tool results the split is smaller for 0.3% of the results it
    applies to); `smaller` splits a record array out of a JSON result only when that sends fewer bytes than the whole
    result compressed, `always` whenever the split is exact."""
    return settings.env_choice("FORMAT_GENERIC_EXTRACT", ("smaller", "always"), "off")


def _split_is_smaller(split: generic_result.Extraction, raw: bytes) -> bool:
    """Whether the envelope plus the array in its smallest table arm is fewer bytes than the whole result in its smallest
    codec arm. On recorded tool results it rarely is: their tables are small and compress about as well as text."""
    sizes = [len(arms.encode_parquet(split.table, settings.parquet_compression(), None, settings.encoding_strategy())),
             len(arms.encode_arrow_ipc(split.table, settings.arrow_ipc_compression()))]
    if settings.text_arms_enabled() and split.array_bytes <= settings.text_arms_max_json_bytes():
        sizes.append(len(arms.encode_table_text(split.table, "json", "zstd", 3)[0]))
    whole = min(len(arms.encode_raw(raw, codec, level)) for codec, level, _, _ in results.RAW_BYTE_CODECS.values())
    return split.envelope_bytes + min(sizes) < whole


def deliver_result(value: Any, optimization_target: Optional[str] = None, prefer_streaming: bool = False,
                   result_id: Optional[str] = None) -> CallToolResult:
    """Send whatever a tool returns through the selector: a str (text) or any JSON-serialisable value.

    At most the inline cutoff (4,096 bytes) it stays inline. Above that, a JSON result that is mostly one array of flat
    records can have the array sent through the table arms (Parquet, Arrow IPC, compressed JSON) and the rest inline in
    `generic.envelope`, when putting the array back at `generic.pointer` gives the result back exactly and, unless
    FORMAT_GENERIC_EXTRACT=always, the split is fewer bytes than the whole result compressed. Everything else is
    registered as bytes and goes through the byte arms. The structured content is that of `deliver` for the part that
    went through the selector, plus `generic`, which says how to rebuild the result. Pass `result_id` when the bytes are
    already registered.
    """
    cutoff = inline_cutoff_bytes()
    mode = generic_extract_mode()
    found = generic_result.inspect(value, cutoff, extracting=mode != "off")
    info: Dict[str, Any] = {"kind": found.kind, "shape": found.shape, "bytes": len(found.raw)}
    if len(found.raw) <= cutoff:
        as_text = found.kind == "text"
        return _reply(f"Returning inline {'text' if as_text else 'JSON'} ({len(found.raw)} bytes).", {
            "payload_kind": "unstructured",
            "chosen_format": "text_inline" if as_text else "json",
            "payload": {"kind": "text", "text": value} if as_text else {"kind": "json", "records": value},
            "decode": {"encoding": "text" if as_text else "json", "transport": "inline"},
            "generic": info,
        })

    def with_info(result: CallToolResult, generic: Dict[str, Any]) -> CallToolResult:
        structured = {**(result.structured_content or {}), "generic": generic}
        return CallToolResult(content=result.content, structured_content=structured, _meta=result.meta)

    split = found.extraction
    if split is not None and (mode == "always" or _split_is_smaller(split, found.raw)):
        part = deliver(registration.register_arrow_table(split.table), optimization_target=optimization_target,
                       prefer_streaming=prefer_streaming)
        # The inline json arm builds its records with pandas, where a null in a float column becomes NaN: then the
        # result goes whole.
        if (part.structured_content or {}).get("chosen_format") != "json":
            return with_info(part, {
                **info, "kind": "json_records", "pointer": split.pointer, "rows": split.table.num_rows,
                "envelope": {"kind": "json", "records": split.envelope}, "text_style": split.style,
                "array_bytes": split.array_bytes, "envelope_bytes": split.envelope_bytes,
            })
    if result_id is None:
        mime = "text/plain" if found.kind == "text" else "application/json"
        result_id = registration.register_bytes(found.raw, mime, "utf-8")
    return with_info(deliver(result_id, optimization_target=optimization_target, prefer_streaming=prefer_streaming), info)


def deliver_registered_value(result_id: str, optimization_target: Optional[str] = None,
                             prefer_streaming: bool = False) -> CallToolResult:
    """`deliver_result` for bytes registered with POST /materialized-raw: `application/json` is delivered as the JSON
    value it holds, `text/*` as that exact text. Other types, and bytes that do not decode, go to `deliver` unchanged."""
    config = results.RESULT_REGISTRY.get(result_id)
    if config is None or config.payload_kind != "unstructured" or config.raw_path is None:
        raise ValueError(f"result_id is not a registered raw payload: {result_id}")
    text = None
    if _is_utf8_text(config):
        try:
            text = config.raw_path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            text = None
    if text is None:
        return deliver(result_id, optimization_target=optimization_target, prefer_streaming=prefer_streaming)
    parsed = generic_result.parse(text) if (config.raw_mime_type or "").lower() == "application/json" else None
    return deliver_result(text if parsed is None else parsed, optimization_target, prefer_streaming, result_id=result_id)
