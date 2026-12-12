"""The MCP tools. Each is a thin wrapper; its docstring is the description clients see."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pydantic_core
from mcp.server.mcpserver import MCPServer  # type: ignore
from mcp.types import CallToolResult, TextContent  # type: ignore

import bird
import delivery
import hints
import link_estimator
import results
import settings
from arms import REGISTRY
from format_selector import SelectionContext, select_format_with_hints

mcp = MCPServer(name="TransForm")

ROWS_PER_CHUNK = settings.DEFAULT_ROWS_PER_CHUNK
MAX_ROWS = settings.DEFAULT_MAX_ROWS


def _records_text(records: List[Dict[str, Any]]) -> str:
    return pydantic_core.to_json(records, fallback=str).decode()


# ----- SQL ---------------------------------------------------------------------------------------------------------


@mcp.tool()
def bird_query_json(db_id: str, sql: str, max_rows: int = MAX_ROWS) -> List[Dict[str, Any]]:
    """Run BIRD SQL on the server and return the result as JSON records (the baseline)."""
    return bird.query_records(db_id, sql, max_rows)


@mcp.tool(structured_output=False)
def bird_query_json_once(db_id: str, sql: str, max_rows: int = MAX_ROWS) -> str:
    """bird_query_json with the records in the reply once, as compact JSON text and no structured content."""
    return _records_text(bird.query_records(db_id, sql, max_rows))


@mcp.tool()
def bird_query_run_inline(
    db_id: str,
    sql: str,
    optimization_target: Optional[str] = None,
    rows_per_chunk: int = ROWS_PER_CHUNK,
    prefer_streaming: bool = False,
    max_rows: int = MAX_ROWS,
) -> CallToolResult:
    """Run BIRD SQL, choose how to send the result and send it in one MCP round trip. JSON (most BIRD results) goes
    into the reply; anything else is returned as `large_result_auto` returns it."""
    return delivery.deliver_query(db_id, sql, optimization_target=optimization_target, rows_per_chunk=rows_per_chunk,
                                  prefer_streaming=prefer_streaming, max_rows=max_rows)


# ----- Registered tables, one arm at a time ------------------------------------------------------------------------


@mcp.tool()
def large_json(n_rows: int, n_cols: int, result_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return a registered table as JSON records (the baseline). n_rows and n_cols are informational."""
    return delivery.table_records(result_id)


@mcp.tool(structured_output=False)
def large_json_once(n_rows: int, n_cols: int, result_id: Optional[str] = None) -> str:
    """large_json with the records in the reply once, as compact JSON text and no structured content."""
    return _records_text(delivery.table_records(result_id))


@mcp.tool()
def large_parquet_blob(
    n_rows: int,
    n_cols: int,
    compression: Optional[str] = None,
    encoding_strategy: Optional[str] = None,
    result_id: Optional[str] = None,
) -> CallToolResult:
    """Prepare a registered table as one Parquet file and return a descriptor with its URL."""
    return delivery.prepare_table_arm("parquet_blob", result_id, compression=compression,
                                      encoding_strategy=encoding_strategy)


@mcp.tool()
def large_parquet_stream(
    n_rows: int,
    n_cols: int,
    rows_per_chunk: int,
    compression: Optional[str] = None,
    encoding_strategy: Optional[str] = None,
    result_id: Optional[str] = None,
) -> CallToolResult:
    """Prepare a registered table as a stream of length-prefixed Parquet chunks and return a descriptor."""
    return delivery.prepare_table_arm("parquet_stream", result_id, rows_per_chunk=rows_per_chunk, compression=compression,
                                      encoding_strategy=encoding_strategy)


@mcp.tool()
def large_arrow_ipc_blob(
    n_rows: int,
    n_cols: int,
    ipc_compression: Optional[str] = None,
    result_id: Optional[str] = None,
) -> CallToolResult:
    """Prepare a registered table as one Arrow IPC file and return a descriptor with its URL."""
    return delivery.prepare_table_arm("arrow_ipc_blob", result_id, ipc_compression=ipc_compression)


@mcp.tool()
def large_arrow_ipc_stream(
    n_rows: int,
    n_cols: int,
    rows_per_chunk: int,
    ipc_compression: Optional[str] = None,
    result_id: Optional[str] = None,
) -> CallToolResult:
    """Prepare a registered table as a stream of length-prefixed Arrow IPC files and return a descriptor."""
    return delivery.prepare_table_arm("arrow_ipc_stream", result_id, rows_per_chunk=rows_per_chunk,
                                      ipc_compression=ipc_compression)


@mcp.tool()
def fetch_arm(arm: str, result_id: str) -> CallToolResult:
    """Return a descriptor for *result_id* delivered through a specific blob arm, selectable or not."""
    return delivery.fetch_arm(arm, result_id)


@mcp.tool()
def list_arms() -> CallToolResult:
    """List every registered arm: modality, container, codec, level and whether the selector may choose it."""
    arm_list = [spec.describe() for spec in REGISTRY.all()]
    return CallToolResult(content=[TextContent(type="text", text=f"{len(arm_list)} arms registered")],
                          structured_content={"arms": arm_list})


# ----- Selection ---------------------------------------------------------------------------------------------------


@mcp.tool()
def large_result_auto(
    n_rows: int,
    n_cols: int,
    rows_per_chunk: int = ROWS_PER_CHUNK,
    result_id: Optional[str] = None,
    optimization_target: Optional[str] = None,
    prefer_streaming: bool = False,
) -> CallToolResult:
    """Choose how to send a registered result (min_bytes, min_latency or min_time_to_first_rows) and return it in the
    reply, or a descriptor of where to fetch it, with chosen_format and how to decode it."""
    return delivery.deliver(result_id, n_rows=n_rows, n_cols=n_cols, rows_per_chunk=rows_per_chunk,
                            optimization_target=optimization_target, prefer_streaming=prefer_streaming)


@mcp.tool()
def generic_result_auto(result_id: str, optimization_target: Optional[str] = None,
                        prefer_streaming: bool = False) -> CallToolResult:
    """Send a payload registered with POST /materialized-raw as the value it holds: `application/json` as its JSON value,
    `text/*` as its exact text. Other types, and bytes that do not decode, are sent as `large_result_auto` sends them."""
    return delivery.deliver_registered_value(result_id, optimization_target, prefer_streaming)


@mcp.tool()
def describe_result_formats(
    n_rows: int,
    n_cols: int,
    rows_per_chunk: int = ROWS_PER_CHUNK,
    result_id: Optional[str] = None,
    optimization_target: Optional[str] = None,
    prefer_streaming: bool = False,
) -> CallToolResult:
    """Return the size of each arm for a registered result and the arm the selector would recommend for the target
    (FORMAT_SELECT_TARGET when none is given)."""
    config = results.get(result_id)
    target = delivery.parse_target(optimization_target)
    if config.payload_kind == "unstructured":
        return _describe_bytes(config, result_id, target, prefer_streaming)

    comp, enc_strat, ipc_comp = settings.default_codecs()
    size_hints = hints.registered_table_hints(result_id, rows_per_chunk=rows_per_chunk, comp=comp, enc_strat=enc_strat,
                                              ipc_comp=ipc_comp)
    n_rows = int(size_hints.get("resolved_n_rows") or n_rows)
    n_cols = int(size_hints.get("resolved_n_cols") or n_cols)
    sizes = delivery.selector_hints(size_hints)
    recommended = select_format_with_hints(SelectionContext(n_rows=n_rows, n_cols=n_cols, target=target,
                                                            prefer_streaming=prefer_streaming), sizes)
    structured = {
        "approx_rows": n_rows,
        "approx_cols": n_cols,
        "parquet_compression": comp,
        "parquet_encoding_strategy": enc_strat,
        "arrow_ipc_compression": ipc_comp,
        "recommended_format": recommended,
        "recommendation_target": target.value,
        "recommendation_prefer_streaming": prefer_streaming,
        "formats": {
            "json": {"supported": True, "approx_bytes": sizes["json_bytes"]},
            "parquet_blob": {"supported": True, "approx_bytes": sizes["parquet_bytes"]},
            "parquet_stream": {"supported": True, "approx_bytes": sizes["parquet_bytes"],
                               "approx_first_chunk_bytes": sizes["parquet_stream_first_chunk_bytes"]},
            "arrow_ipc_blob": {"supported": True, "approx_bytes": sizes["arrow_ipc_bytes"]},
            "arrow_ipc_stream": {"supported": True, "approx_bytes": sizes["arrow_ipc_bytes"],
                                 "approx_first_chunk_bytes": sizes["arrow_ipc_stream_first_chunk_bytes"]},
        },
    }
    text = (f"Format hints: json={sizes['json_bytes']} B, parquet_blob={sizes['parquet_bytes']} B, "
            f"parquet stream first_chunk={sizes['parquet_stream_first_chunk_bytes']} B, "
            f"arrow_ipc_blob={sizes['arrow_ipc_bytes']} B, "
            f"arrow_ipc stream first_chunk={sizes['arrow_ipc_stream_first_chunk_bytes']} B "
            f"(parquet codec={comp}, encoding={enc_strat}, ipc={ipc_comp}); "
            f"recommended_format={recommended} (target={target.value}, prefer_streaming={prefer_streaming})")
    return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=structured)


def _describe_bytes(config: results.ResultConfig, result_id: str, target, prefer_streaming: bool) -> CallToolResult:
    if config.raw_path is None or not config.raw_path.is_file():
        raise ValueError(f"Unstructured result_id missing file: {result_id}")
    sizes = hints.bytes_hints(config, result_id)
    recommended = select_format_with_hints(SelectionContext(n_rows=0, n_cols=0, target=target,
                                                            prefer_streaming=prefer_streaming), sizes)
    inline_bytes, gzip_bytes = sizes["text_inline_bytes"], sizes["gzip_bytes"]
    structured = {
        "payload_kind": "unstructured",
        "mime_type": config.raw_mime_type or "application/octet-stream",
        "recommended_format": recommended,
        "recommendation_target": target.value,
        "formats": {
            "raw_blob": {"supported": True, "approx_bytes": int(sizes["raw_bytes"])},
            "gzip_blob": {"supported": True, "approx_bytes": int(gzip_bytes) if gzip_bytes is not None else None},
            "zstd_blob": {"supported": True, "approx_bytes": sizes["zstd_bytes"]},
            "brotli_blob": {"supported": True, "approx_bytes": sizes["brotli_bytes"]},
            "text_inline": {"supported": inline_bytes is not None,
                            "approx_bytes": int(inline_bytes) if inline_bytes is not None else None},
        },
    }
    text = (f"Unstructured hints: raw={sizes['raw_bytes']} B, gzip={gzip_bytes} B, zstd={sizes['zstd_bytes']} B, "
            f"brotli={sizes['brotli_bytes']} B; recommended_format={recommended}")
    return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=structured)


# ----- Link estimate -----------------------------------------------------------------------------------------------


@mcp.tool()
def record_format_outcome(
    downloaded_bytes: Optional[int] = None,
    latency_s: Optional[float] = None,
    rtt_s: Optional[float] = None,
) -> CallToolResult:
    """Report a download (its bytes and seconds) and a measured round-trip time to the server's link estimate.

    With FORMAT_LEARN_LINK=1 the estimates stand in for FORMAT_LATENCY_NETWORK_MBPS and FORMAT_LATENCY_RTT_MS when those
    are not set. Reporting is optional and costs a tool call, so it stays out of `large_result_auto`.
    """
    link_estimator.observe(downloaded_bytes, latency_s)
    link_estimator.observe_rtt(rtt_s)
    structured: Dict[str, Any] = {"recorded": True}
    if link_estimator.enabled():
        structured["link_mbps_estimate"] = link_estimator.estimate_mbps()
        structured["link_rtt_ms_estimate"] = link_estimator.estimate_rtt_ms()
    return CallToolResult(content=[TextContent(type="text", text="Outcome recorded.")], structured_content=structured)
