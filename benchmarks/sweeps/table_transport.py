"""Table results over one link, three ways to send each: JSON records in the reply (the baseline), the same reply with
Content-Encoding (FORMAT_TRANSPORT_CODEC on the server), and the selector. The results are the gold queries of BIRD dev
(or any file of the same form given with --dev) or, with --table, slices of a Parquet table.

    .venv/bin/python -m benchmarks.sweeps.table_transport --mode jsononce --http-encoding br --out results/tables/wan_jsononce_http_br.csv

One row per query. `reply_bytes` is the HTTP body of the tool reply as it crossed the wire, `fetched_bytes` what the client
then downloaded from the data plane, `seconds` the call until the result is decoded (parsed JSON records, or an Arrow
table for a Parquet or Arrow IPC arm), `records_s` what turning that table into records would add. Every mode runs the
query on the server, so the query's own time is in every `seconds`.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import ctypes
import gc
import io
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from benchmarks.gateway import http_compression
from client import mcp_client

FIELDS = ("label", "question_id", "db_id", "rep", "n_rows", "reply_bytes", "fetched_bytes", "seconds", "records_s", "chosen", "http")


@asynccontextmanager
async def connect(base_url: str, encoding: str):
    """(session, client for the data plane, the transport that counts the MCP response bodies)."""
    transport = http_compression.Transport(encoding or http_compression.IDENTITY)
    async with httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(30.0, read=600.0)) as mcp_http, \
            streamable_http_client(f"{base_url}/mcp/mcp", http_client=mcp_http) as (read, write, *_), \
            ClientSession(read, write) as session:
        await session.initialize()
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=600.0)) as http:
            yield session, http, transport


TPCDS_SHAPES = ((10_000, 6), (10_000, 20), (10_000, 34), (100_000, 6), (100_000, 20), (100_000, 34), (500_000, 6))  # at most 5M cells


def bird_queries(dev: str, limit, excluded: set) -> list:
    queries = json.loads(Path(dev).read_text())
    for i, q in enumerate(queries):
        q.setdefault("question_id", str(i))
    queries = [q for q in queries[:limit] if str(q["question_id"]) not in excluded]
    for q in queries:
        arguments = {"db_id": q["db_id"], "sql": q["SQL"], "max_rows": 500_000}
        q["json_call"] = ("bird_query_json", arguments)
        q["once_call"] = ("bird_query_json_once", arguments)
        q["auto_call"] = ("bird_query_run_inline", {**arguments, "optimization_target": "min_latency"})
    return queries


def table_queries(parquet: str, reps: int, limit=None, shapes=TPCDS_SHAPES) -> list:
    """The first N rows and K columns of a table (0: all columns), each shape `reps` times after one untimed run (rep 0)."""
    file, groups = pq.ParquetFile(parquet), []
    while sum(g.num_rows for g in groups) < max(n for n, _ in shapes) and len(groups) < file.num_row_groups:
        groups.append(file.read_row_group(len(groups)))
    base, queries = pa.concat_tables(groups), []
    for n_rows, n_cols in shapes[:limit]:
        n_cols = n_cols or base.num_columns
        buffer = io.BytesIO()
        pq.write_table(base.slice(0, n_rows).select(base.column_names[:n_cols]), buffer)
        queries += [{"question_id": f"{n_rows}x{n_cols}", "db_id": "tpcds", "rep": rep, "parquet": buffer.getvalue(),
                     "shape": {"n_rows": n_rows, "n_cols": n_cols}} for rep in range(reps + 1)]
    return queries


def release() -> None:
    """Hand freed memory back between calls: a 300 MB JSON reply leaves gigabytes allocated, and four in a row do not fit."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


async def register(http, base_url: str, query: dict) -> None:
    """A table slice is registered again before every call, so no call finds its result already encoded."""
    if "parquet" not in query:
        return
    arguments = {**query["shape"], "result_id": (await mcp_client.register_materialized(http, query["parquet"], base_url=base_url))["result_id"]}
    query["json_call"] = ("large_json", arguments)
    query["once_call"] = ("large_json_once", arguments)
    query["auto_call"] = ("large_result_auto", {**arguments, "optimization_target": "min_latency"})


async def as_json(session, http, query) -> tuple:
    result = await session.call_tool(query["json_call"][0], arguments=query["json_call"][1])
    if result.isError:
        raise RuntimeError(result.content[0].text[:80])
    records = result.structuredContent
    records = records["result"] if isinstance(records, dict) and "result" in records else records
    return len(records), "json inline", 0.0


async def as_json_once(session, http, query) -> tuple:
    result = await session.call_tool(query["once_call"][0], arguments=query["once_call"][1])
    if result.isError:
        raise RuntimeError(result.content[0].text[:80])
    return len(json.loads(result.content[0].text)), "json text", 0.0


async def selector_result(session, http, call: tuple) -> tuple:
    """(the result as a list of records or an Arrow table, how it was sent)."""
    result = await session.call_tool(call[0], arguments=call[1])
    if result.isError:
        raise RuntimeError(result.content[0].text[:300])
    data = mcp_client._with_inline_bytes(result, result.structuredContent)
    decode, chosen = data["decode"], f"{data['chosen_format']} {data['decode']['transport']}"
    if decode["transport"] == "inline":
        return data["payload"]["records"], chosen

    def read(body: bytes) -> pa.Table:
        return pq.read_table(io.BytesIO(body)) if decode["encoding"] == "parquet" else pa.ipc.open_file(io.BytesIO(body)).read_all()

    if decode["transport"] == "http_length_prefixed_stream":
        table = pa.concat_tables([read(chunk) async for chunk in mcp_client.fetch_stream_chunks(http, decode["url"])])
    else:
        body = await mcp_client._selected_bytes(http, data)
        if decode["encoding"] == "json_records":
            return mcp_client.decode_json_zstd(body, decode["uncompressed_bytes"]), chosen
        table = read(body)
    return table, chosen


async def through_selector(session, http, query) -> tuple:
    result, chosen = await selector_result(session, http, query["auto_call"])
    if isinstance(result, list):
        return len(result), chosen, 0.0
    started = time.perf_counter()
    result.to_pylist()
    return result.num_rows, chosen, time.perf_counter() - started


async def run(queries: list, base_url: str, label: str, mode: str, encoding: str) -> tuple:
    rows, skipped = [], 0
    call = {"json": as_json, "jsononce": as_json_once, "selector": through_selector}[mode]
    async with connect(base_url, encoding) as (session, http, transport):
        fetched = []

        async def count(response):
            await response.aread()
            fetched.append(int(response.headers.get("content-length", len(response.content))))
        http.event_hooks["response"].append(count)
        await session.list_tools()  # warms the connection
        for query in queries:
            await register(http, base_url, query)
            fetched.clear()
            transport.sizes.clear()
            transport.encodings.clear()
            started = time.perf_counter()
            try:
                n_rows, chosen, records_s = await call(session, http, query)
            except Exception as exc:
                skipped += 1
                print(f"skip {query['question_id']}: {type(exc).__name__}: {str(exc)[:80]}", flush=True)
                continue
            seconds = time.perf_counter() - started - records_s
            release()
            if query.get("rep") == 0:
                continue
            rows.append({"label": label, "question_id": query["question_id"], "db_id": query["db_id"], "rep": query.get("rep", ""), "n_rows": n_rows,
                         "reply_bytes": sum(transport.sizes), "fetched_bytes": sum(fetched),
                         "seconds": round(seconds, 6), "records_s": round(records_s, 6),
                         "chosen": chosen, "http": " ".join(e for e in transport.encodings if e)})
    return rows, skipped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="data/dev_20240627/dev.json")
    ap.add_argument("--exclude", default="518,701")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--table", default="", help="a Parquet table: send slices of it in place of the queries of --dev")
    ap.add_argument("--shapes", default="", help="with --table: rows x columns of each slice, as 10000x0,100000x16 (0: all columns); "
                                                 "default: the seven TPC-DS shapes")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--mode", default="json", choices=("json", "jsononce", "selector"))
    ap.add_argument("--http-encoding", default="", choices=("", *http_compression.CODECS, http_compression.AUTO))
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="tables")
    args = ap.parse_args()
    shapes = tuple(tuple(int(n) for n in shape.split("x")) for shape in args.shapes.split(",")) if args.shapes else TPCDS_SHAPES
    queries = table_queries(args.table, args.reps, args.limit, shapes) if args.table else bird_queries(args.dev, args.limit, set(args.exclude.split(",")))
    rows, skipped = asyncio.run(run(queries, args.url, args.label, args.mode, args.http_encoding))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    wire = sum(r["reply_bytes"] + r["fetched_bytes"] for r in rows)
    print(f"{args.label}: {len(rows)} queries, {skipped} skipped, {wire:,} bytes on the wire, {sum(r['seconds'] for r in rows):.1f} s")


if __name__ == "__main__":
    main()
