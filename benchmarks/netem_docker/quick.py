"""One table at several sizes across a kernel-shaped link: every arm forced, then the selector.

Run by compose.yml inside the client container, with localhost:8000 forwarded to the server
(benchmarks/scripts/run_delivery_netem.sh). It measures:

  link      round-trip time of an MCP ping and the throughput of one 4 MB download, to confirm the shaping took effect
  tables    an uploaded table with strings, floats and timestamps at each size in --rows, as JSON, Parquet blob, Arrow
            IPC blob and compressed JSON, then the selector under min_bytes and min_latency

Each row is the median of --reps timed runs after one warm-up; bytes are what crossed the connection and every download
is decoded and checked. Needs FORMAT_TEXT_ARMS=1 on the server.

    python -m benchmarks.netem_docker.quick --out results/netem_docker/delivery_wan_rules.csv
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import os
import statistics
import time

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

from client.mcp_client import (
    call_large_arrow_ipc_blob,
    call_large_parquet_blob,
    call_large_result_auto,
    connect,
    decode_json_zstd,
    fetch_blob,
    fetch_json_zstd,
    fetch_stream_chunks,
    register_materialized,
)

REPS = 2  # --reps overrides


def uploaded_table(n: int) -> pa.Table:
    rng = np.random.default_rng(0)
    words = np.array([f"category-{i}" for i in range(40)])
    names = ["".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz"), 12)) for _ in range(n)]
    return pa.table({
        "id": np.arange(n),
        "price": rng.random(n) * 1000,
        "quantity": rng.integers(0, 500, n),
        "category": words[rng.integers(0, 40, n)],
        "name": names,
        "created": (1_700_000_000 + rng.integers(0, 90_000_000, n)).astype("datetime64[s]"),
    })


async def raw_url(session, rid):
    """The signed raw-blob URL for a registered payload, from a descriptor rather than built by hand."""
    out = await session.call_tool("fetch_arm", arguments={"arm": "raw_blob", "result_id": rid})
    return out.structuredContent["url"]


def table_formats(session, client, n_rows, n_cols):
    """(label, fetch-and-decode coroutine) per forced arm for one uploaded table, and the selector last."""

    def decode_table(body: bytes, encoding: str) -> pa.Table:
        return pq.read_table(io.BytesIO(body)) if encoding == "parquet" else ipc.open_file(pa.BufferReader(body)).read_all()

    async def json_fmt(rid):
        result = await session.call_tool("large_json_once", arguments={"n_rows": n_rows, "n_cols": n_cols, "result_id": rid})
        if result.isError:
            raise RuntimeError(result.content[0].text[:80])
        text = result.content[0].text
        return len(text.encode()), len(json.loads(text))

    async def parquet_fmt(rid):
        data = await fetch_blob(client, (await call_large_parquet_blob(session, n_rows, n_cols, result_id=rid))["url"])
        return len(data), pq.read_table(io.BytesIO(data)).num_rows

    async def arrow_fmt(rid):
        data = await fetch_blob(client, (await call_large_arrow_ipc_blob(session, n_rows, n_cols, result_id=rid))["url"])
        return len(data), ipc.open_file(pa.BufferReader(data)).read_all().num_rows

    async def json_zstd_fmt(rid):
        out = await session.call_tool("fetch_arm", arguments={"arm": "json_zstd_blob", "result_id": rid})
        wire, records = await fetch_json_zstd(client, out.structuredContent["url"])
        return wire, len(records)

    async def selector(rid, target):
        out = await call_large_result_auto(session, n_rows, n_cols, result_id=rid, optimization_target=target)
        chosen = out["chosen_format"]
        decode = out["decode"]
        if decode.get("arm"):
            chosen += ":" + decode["arm"]
        if chosen == "json":
            records = out["payload"]["records"]
            return len(json.dumps(out["payload"], separators=(",", ":")).encode()), len(records), chosen
        if chosen == "json_zstd_blob":
            if "inline_bytes" in out:
                return len(out["inline_bytes"]), len(decode_json_zstd(out["inline_bytes"], decode["uncompressed_bytes"])), chosen + " inline"
            wire, records = await fetch_json_zstd(client, decode["url"])
            return wire, len(records), chosen
        if "inline_bytes" in out:
            table = decode_table(out["inline_bytes"], decode["encoding"])
            return len(out["inline_bytes"]), table.num_rows, chosen + " inline"
        url = decode["url"]
        if out["chosen_format"].endswith("_stream"):
            chunks = [c async for c in fetch_stream_chunks(client, url)]
            rows = sum(decode_table(c, decode["encoding"]).num_rows for c in chunks)
            return sum(len(c) + 8 for c in chunks), rows, chosen
        body = await fetch_blob(client, url)
        return len(body), decode_table(body, decode["encoding"]).num_rows, chosen

    return [("json", json_fmt), ("parquet_blob", parquet_fmt), ("arrow_ipc_blob", arrow_fmt), ("json_zstd_blob", json_zstd_fmt),
            ("selector min_bytes", lambda rid: selector(rid, "min_bytes")),
            ("selector min_latency", lambda rid: selector(rid, "min_latency"))]


async def timed(register_fn, fn, expect_rows):
    rid = await register_fn()
    t = time.perf_counter()
    result = await fn(rid)
    elapsed = time.perf_counter() - t
    nbytes, rows, *chosen = result
    if rows >= 0 and rows != expect_rows:
        raise RuntimeError(f"decoded {rows} rows, expected {expect_rows}")
    return nbytes, elapsed, (chosen[0] if chosen else "")


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/netem_docker/quick.csv")
    parser.add_argument("--reps", type=int, default=REPS)
    parser.add_argument("--rows", default="100,400,1600,6400", help="table sizes in rows")
    args = parser.parse_args()
    profile = os.environ.get("PROFILE", "unshaped")
    rows = []

    def record(workload, strategy, arm, nbytes, seconds):
        rows.append([profile, workload, strategy, arm, nbytes, round(seconds, 4)])
        print(f"{profile:10s} {workload:28s} {strategy:22s} {arm:14s} {nbytes:>11,d} B {seconds:8.3f} s", flush=True)

    async with connect("http://localhost:8000/mcp/mcp") as (session, client):
        client.timeout = httpx.Timeout(600.0)

        pings = []
        for _ in range(10):
            t = time.perf_counter()
            await session.send_ping()
            pings.append(time.perf_counter() - t)
        rid = (await client.post("http://localhost:8000/materialized-raw", content=os.urandom(4_000_000),
                                 headers={"Content-Type": "application/octet-stream"})).json()["result_id"]
        link_url = await raw_url(session, rid)
        t = time.perf_counter()
        resp = await client.get(link_url)
        download_s = time.perf_counter() - t
        record("link", "ping rtt (median)", "", 0, statistics.median(pings))
        record("link", f"4 MB download = {len(resp.content) * 8 / download_s / 1e6:.1f} Mbit/s", "", len(resp.content), download_s)

        for n in (int(n) for n in args.rows.split(",")):
            blob = _parquet(uploaded_table(n))

            async def fresh(b=blob):
                return (await register_materialized(client, b))["result_id"]

            for label, fn in table_formats(session, client, n, 6):
                await timed(fresh, fn, n)
                runs = [await timed(fresh, fn, n) for _ in range(args.reps)]
                record(f"text arm {n} rows", label, runs[-1][2], runs[-1][0], statistics.median(r[1] for r in runs))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["profile", "workload", "strategy", "arm", "wire_bytes", "seconds"])
        w.writerows(rows)


def _parquet(table: pa.Table) -> bytes:
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


if __name__ == "__main__":
    asyncio.run(main())
