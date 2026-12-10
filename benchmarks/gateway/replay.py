"""Replay a recording of tool calls through the gateway and measure each call: bytes on the wire, time, and whether the
client got back the result that was recorded.

    .venv/bin/python -m benchmarks.gateway.replay --recording calls.jsonl --out results/gateway/replay.csv --label transform

The gateway must be running in front of benchmarks/gateway/replay_upstream.py with the same recording. One row per call:
`result_bytes` is the recorded result as JSON, `reply_bytes` the tool reply the gateway sent, `fetched_bytes` what the
client then downloaded from the data plane, `seconds` the median over the repetitions of call plus fetch plus decode.
With --http-encoding (benchmarks/gateway/http_compression.py) `reply_bytes` is the HTTP response body of the call as it
crossed the wire, compressed, and `http` the Content-Encoding it came with.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from benchmarks.gateway import http_compression, learn_link
from client import mcp_client

FIELDS = ("label", "index", "server", "tool", "result_bytes", "reply_bytes", "fetched_bytes", "fetches", "seconds", "same", "arms", "http")


def _dump(result) -> dict:
    return result.model_dump(mode="json", by_alias=True, exclude_none=True)


def _same(result, recorded: dict) -> bool:
    got = _dump(result)
    def parts(result: dict) -> str:  # key order inside a content block is not part of the result
        return json.dumps(result.get("content"), sort_keys=True) + json.dumps(result.get("structuredContent"))
    return parts(got) == parts(recorded)


def _arms(reply) -> str:
    """How the gateway sent each large part: the arm, `+meta` when its bytes came in the reply, `copy` for a text block the
    client rebuilds from the structured content. Empty for a result forwarded unchanged."""
    content = getattr(reply, "structuredContent", None) or getattr(reply, "structured_content", None)
    gateway = content.get("gateway") if isinstance(content, dict) else None
    if not isinstance(gateway, dict) or not ("parts" in gateway or "content" in gateway):
        return ""
    sent = []
    for part in [*gateway.get("parts", ()), gateway.get("structured") or {}, gateway.get("content") or {}]:
        if "v" in part:  # the slim form (TRANSFORM_GATEWAY_SLIM)
            sent.append("text_inline")
        elif "z" in part:
            sent.append((part["z"].get("c") or "raw") + "_blob" + ("+meta" if "d" in part["z"] else ""))
        elif "delivered" in part:
            sent.append(part["delivered"].get("chosen_format", "?") + ("+meta" if "inline" in part else ""))
        elif "structured_as_text" in part:
            sent.append("copy")
    return " ".join(sent)


@asynccontextmanager
async def _connect(url: str, encoding: str):
    """(session, client for the data plane, the transport that counts MCP response bodies when an encoding is asked for)."""
    if not encoding:
        async with mcp_client.connect(url) as (session, http):
            yield session, http, None
        return
    transport = http_compression.Transport(encoding)
    async with httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(30.0, read=300.0)) as mcp_http, \
            streamable_http_client(url, http_client=mcp_http) as (read, write, *_), ClientSession(read, write) as session:
        await session.initialize()
        async with httpx.AsyncClient() as http:
            yield session, http, transport


async def replay(calls: list, url: str, label: str, reps: int, encoding: str = "", learn: bool = False) -> list:
    rows = []
    async with _connect(url, encoding) as (session, http, transport):
        if learn:
            print(f"{label}: link as the server learned it: {await learn_link.teach(url, http)}")
        fetched = []

        async def count(response):
            await response.aread()  # Content-Length is what crossed the wire; the body of a gzip arm is already decompressed
            fetched.append(int(response.headers.get("content-length", len(response.content))))
        http.event_hooks["response"].append(count)
        for index, call in calls:
            times = []
            for rep in range(reps + 1):  # the first one warms the connection and is not timed
                fetched.clear()
                if transport:
                    transport.sizes.clear()
                    transport.encodings.clear()
                started = time.perf_counter()
                reply = await session.call_tool(call["tool"], arguments={**(call["arguments"] or {}), "_replay_line": index})
                result = await mcp_client.open_gateway_result(http, reply)
                if rep:
                    times.append(time.perf_counter() - started)
            rows.append({"label": label, "index": index, "server": call.get("server", ""), "tool": call["tool"],
                         "result_bytes": len(json.dumps(call["result"], ensure_ascii=False).encode("utf-8", "replace")),
                         "reply_bytes": sum(transport.sizes) if transport
                         else len(json.dumps(_dump(reply), ensure_ascii=False).encode("utf-8", "replace")),
                         "fetched_bytes": sum(fetched), "fetches": len(fetched),
                         "seconds": round(statistics.median(times), 6), "same": _same(result, call["result"]),
                         "arms": _arms(reply), "http": " ".join(e for e in transport.encodings if e) if transport else ""})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", required=True)
    ap.add_argument("--url", default="http://localhost:8000/gateway/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="transform")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--min-bytes", type=int, default=0, help="only replay calls whose recorded result is at least this large")
    ap.add_argument("--http-encoding", default="", choices=("", *http_compression.CODECS, http_compression.AUTO),
                    help="ask for this Content-Encoding on the MCP responses (auto: whichever the server chooses) and count "
                         "them as they crossed the wire")
    ap.add_argument("--learn-link", action="store_true",
                    help="report round-trip times and probe downloads to the server first (benchmarks/gateway/learn_link.py)")
    args = ap.parse_args()
    with open(args.recording) as fh:
        calls = list(enumerate(json.loads(line) for line in fh))
    calls = [(i, c) for i, c in calls if len(json.dumps(c["result"])) >= args.min_bytes]
    rows = asyncio.run(replay(calls, args.url, args.label, args.reps, args.http_encoding, args.learn_link))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    wire = sum(r["reply_bytes"] + r["fetched_bytes"] for r in rows)
    print(f"{args.label}: {len(rows)} calls, {sum(r['result_bytes'] for r in rows):,} result bytes, {wire:,} on the wire, "
          f"{sum(r['seconds'] for r in rows) * 1000:.0f} ms, {sum(not r['same'] for r in rows)} not the same")


if __name__ == "__main__":
    main()
