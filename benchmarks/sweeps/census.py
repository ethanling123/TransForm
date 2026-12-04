"""Census of real MCP tool results: size, tokens and shape of each result in a sample of recorded agent runs.

Source: Toucan-1.5M (Agent-Ark/Toucan-1.5M on Hugging Face, Apache-2.0), agent trajectories with real tool executions against
about 495 MCP servers. Rows are read through the dataset viewer API at random offsets, a few consecutive rows per request, so
no dataset file is stored; only the measurements below are written. The dataset records each result as one text string, so
content types other than text are not visible, and the viewer cuts very large cells: rows it cut are skipped and counted, which
biases the sample against the largest results.

Per result: server, category and tool, bytes, tokens (tiktoken o200k_base, a proxy for any model's tokenizer), zstd bytes, a
shape (see `classify`) and, for results that are a table of scalars, the same rows as CSV, Parquet and Arrow IPC with the
server's encoders. Three more questions are measured per run: how much of an earlier result the agent passed verbatim into a
later call, to the same or to another server (`carried`); how much smaller a result compresses with the run's earlier results
as context (`zstd_ctx_bytes`) and whether it repeats one exactly; and whether it looks cut short (`json_broken`, `ends_cut`).

    .venv/bin/python -m benchmarks.sweeps.census --requests 200 --rows-per-request 10 --out results/census/toucan_sample.csv

With the dataset's files downloaded (21.8 GB, <dir>/<config>/*.parquet), `--local <dir>` measures every run instead of a
sample, and nothing is cut by the viewer:

    .venv/bin/python -m benchmarks.sweeps.census --local results/census/toucan --out results/census/toucan_full.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import multiprocessing
import os
import random
import shutil
import sys
import time
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import tiktoken

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python-server"))
import arms  # noqa: E402

DATASET = "Agent-Ark/Toucan-1.5M"
CONFIGS = ("Kimi-K2", "OSS", "Qwen3")
API = "https://datasets-server.huggingface.co/rows"
ENCODER = tiktoken.get_encoding("o200k_base")
ZSTD = pa.Codec("zstd", compression_level=3)
FIELDS = ["config", "offset", "uuid", "subset", "server", "category", "tool", "bytes", "tokens", "zstd_bytes", "shape", "rows",
          "cols", "csv_bytes", "parquet_bytes", "ipc_bytes", "is_error", "json_broken", "ends_cut", "n_servers", "call_index",
          "repeat", "zstd_ctx_bytes", "args_bytes", "prior_other_bytes", "carried_other_bytes", "carried_same_bytes"]
ERROR_STARTS = ("error", "mcp error", "failed", "an error", "exception", "traceback")
CUT_ENDINGS = ("...", "…", "truncated]", "truncated)", "truncated")
MIN_CARRIED_CHARS = 16  # shorter argument strings match earlier results by chance


def records_in(value) -> list | None:
    """The list of objects a JSON value is mostly made of: the value itself, or the largest list of objects one level down."""
    if isinstance(value, list):
        return value if value and all(isinstance(v, dict) for v in value) else None
    if isinstance(value, dict):
        lists = [v for v in value.values() if isinstance(v, list) and v and all(isinstance(x, dict) for x in v)]
        return max(lists, key=len) if lists else None
    return None


def classify(text: str) -> tuple:
    """(shape, rows, cols, records). Shapes: json_table (objects whose values are all scalars), json_records (objects with nested
    values), json_object, json_other, markdown_table, text, empty. records is the row list for json_table only."""
    stripped = text.strip()
    if not stripped:
        return "empty", 0, 0, None
    if stripped[0] in "[{":
        try:
            value = json.loads(stripped)
        except ValueError:
            value = None
        if value is not None:
            records = records_in(value)
            if records:
                cols = len({key for record in records for key in record})
                flat = all(not isinstance(v, (dict, list)) for record in records for v in record.values())
                return ("json_table" if flat else "json_records"), len(records), cols, (records if flat else None)
            return ("json_object" if isinstance(value, dict) else "json_other"), 0, 0, None
    lines = stripped.splitlines()
    table_lines = [line for line in lines if line.lstrip().startswith("|")]
    if len(table_lines) >= 3 and any(set(line.strip()) <= set("|-: ") for line in table_lines):
        return "markdown_table", len(table_lines) - 2, table_lines[0].count("|") - 1, None
    return "text", 0, 0, None


def table_sizes(records: list) -> dict:
    """The rows as CSV, Parquet and Arrow IPC; empty when Arrow cannot type the columns (mixed types in one column)."""
    try:
        table = pa.Table.from_pylist(records)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=table.column_names)
        writer.writeheader()
        writer.writerows(records)
        return {"csv_bytes": len(buf.getvalue().encode()), "parquet_bytes": len(arms.encode_parquet(table, "zstd", None, "default")),
                "ipc_bytes": len(arms.encode_arrow_ipc(table, "zstd"))}
    except (pa.ArrowException, ValueError, TypeError, OverflowError):
        return {}


def measure(text: str) -> dict:
    raw = text.encode()
    shape, rows, cols, records = classify(text)
    out = {"bytes": len(raw), "tokens": len(ENCODER.encode(text, disallowed_special=())),
           "zstd_bytes": len(ZSTD.compress(raw, asbytes=True)) if raw else 0, "shape": shape, "rows": rows, "cols": cols,
           "is_error": int(text.lstrip().lower().startswith(ERROR_STARTS)),
           "json_broken": int(shape in ("text", "markdown_table") and text.lstrip().startswith(('{"', "[{", "{\n", "[\n"))),
           "ends_cut": int(text.rstrip().lower().endswith(CUT_ENDINGS))}
    if records and len(records) >= 2:
        out.update(table_sizes(records))
    return out


def server_of(tool_call: str, servers: list) -> tuple:
    """(server name, category, tool name) for a recorded call name of the form <server-slug>-<tool>.

    The category is the dataset's `primary_label` annotation; its `categories` field holds the same placeholder for every server.
    """
    best = ("", "", tool_call)
    for server in servers:
        for tool in (server.get("remote_server_response") or {}).get("tools") or []:
            name = tool.get("name") or ""
            if name and tool_call.endswith(name) and len(name) > len(best[2]) * (best[0] != ""):
                best = (server.get("server_name") or "", (server.get("labels") or {}).get("primary_label") or "", name)
    return best


def strings_in(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings_in(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings_in(item)


def carried(arguments: str, server: str, earlier: list) -> tuple:
    """Bytes of a call's argument strings that appear verbatim in an earlier result: (from another server, from this server).

    A lower bound on data the agent moved from a result into a call: values it rewrote or summarized are not counted.
    """
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return 0, 0
    other = same = 0
    for value in strings_in(parsed):
        if len(value) < MIN_CARRIED_CHARS:
            continue
        forms = (value, json.dumps(value, ensure_ascii=False)[1:-1])
        if any(form in text for source, text in earlier if source != server for form in forms):
            other += len(value.encode())
        elif any(form in text for source, text in earlier if source == server for form in forms):
            same += len(value.encode())
    return other, same


def results_in(row: dict):
    """One measurement per tool result of a run, in order, with what its call carried over from earlier results."""
    servers = (json.loads(row["metadata"]) if row.get("metadata") else {}).get("mcp_servers") or []
    earlier, pending, rows, context = [], [], [], b""
    for message in json.loads(row["messages"]):
        call = message.get("function_call")
        if message.get("role") == "assistant" and call:
            server = server_of(call.get("name") or "", servers)[0]
            arguments = call.get("arguments") or ""
            arguments = arguments if isinstance(arguments, str) else json.dumps(arguments)
            pending.append({"name": call.get("name"), "args_bytes": len(arguments.encode()),
                            "prior_other_bytes": sum(len(text.encode()) for source, text in earlier if source != server),
                            **dict(zip(("carried_other_bytes", "carried_same_bytes"), carried(arguments, server, earlier)))})
        elif message.get("role") == "function":
            name, text = message.get("name") or "", message.get("content") or ""
            server, category, tool = server_of(name, servers)
            call_info = next((p for p in pending if p["name"] == name), {})
            if call_info:
                pending.remove(call_info)
            raw = text.encode()
            base = len(ZSTD.compress(context, asbytes=True)) if context else 0
            rows.append({"uuid": row["uuid"], "subset": row.get("subset_name", ""), "server": server, "category": category, "tool": tool,
                         "call_index": len(earlier) + 1, "repeat": int(any(text == seen for _, seen in earlier)),
                         "zstd_ctx_bytes": len(ZSTD.compress(context + raw, asbytes=True)) - base if raw else 0,
                         **{k: v for k, v in call_info.items() if k != "name"}, **measure(text)})
            earlier.append((server, text))
            context += raw
    for result in rows:
        yield {**result, "n_servers": len({r["server"] for r in rows})}


def fetch(client: httpx.Client, config: str, offset: int, length: int) -> dict | None:
    """One page of rows, or None when the viewer keeps refusing (it rate-limits anonymous readers)."""
    for attempt in range(8):
        try:
            resp = client.get(API, params={"dataset": DATASET, "config": config, "split": "train", "offset": offset, "length": length})
        except httpx.HTTPError:
            resp = None
        if resp is not None and resp.status_code == 200:
            return resp.json()
        wait = float(resp.headers.get("retry-after") or 0) if resp is not None else 0
        time.sleep(max(wait, min(30 * (attempt + 1), 180)))
    return None


def census_file(job: tuple) -> tuple:
    """Measure every run of one downloaded dataset file into its own CSV part: (part, trajectories, results, unreadable)."""
    path, part = job
    trajectories = results = unreadable = 0
    with open(part, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=100, columns=["uuid", "subset_name", "metadata", "messages"]):
            for row in batch.to_pylist():
                trajectories += 1
                try:
                    measured = list(results_in(row))
                except (ValueError, TypeError, AttributeError, KeyError):
                    unreadable += 1
                    continue
                for result in measured:
                    writer.writerow({"config": path.parent.name, "offset": trajectories - 1, **result})
                results += len(measured)
    return part, trajectories, results, unreadable


def local_census(directory: Path, out: Path, workers: int) -> None:
    """The whole dataset from downloaded files (<directory>/<config>/*.parquet), one process per file, parts joined in order."""
    files = sorted(path for config in CONFIGS for path in (directory / config).glob("*.parquet"))
    if not files:
        raise SystemExit(f"no dataset files under {directory}")
    parts = out.parent / (out.stem + "_parts")
    parts.mkdir(parents=True, exist_ok=True)
    jobs = [(path, parts / f"{path.parent.name}_{path.stem}.csv") for path in files]
    trajectories = results = unreadable = 0
    with multiprocessing.Pool(workers) as pool:
        for done, (_, t, r, u) in enumerate(pool.imap_unordered(census_file, jobs), 1):
            trajectories, results, unreadable = trajectories + t, results + r, unreadable + u
            print(f"{done}/{len(jobs)} files, {trajectories:,} trajectories ({unreadable:,} unreadable), {results:,} results", flush=True)
    with out.open("w", newline="") as fh:
        csv.writer(fh).writerow(FIELDS)
        for _, part in jobs:
            with open(part, newline="") as piece:
                shutil.copyfileobj(piece, fh)
    shutil.rmtree(parts)
    print(f"{trajectories:,} trajectories, {unreadable:,} unreadable, {results:,} tool results -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", help="directory of downloaded dataset files: measure all of them instead of sampling the viewer")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--rows-per-request", type=int, default=10)
    ap.add_argument("--pause", type=float, default=3.0, help="seconds between requests; the viewer rate-limits faster readers")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/census/toucan_sample.csv")
    args = ap.parse_args()

    rnd = random.Random(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.local:
        return local_census(Path(args.local), out, args.workers)
    trajectories = cut = results = 0
    with httpx.Client(timeout=120.0) as client, out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        firsts = {config: fetch(client, config, 0, 1) for config in CONFIGS}
        if not all(firsts.values()):
            raise SystemExit("the dataset viewer refused the first requests; try again later")
        totals = {config: first["num_rows_total"] for config, first in firsts.items()}
        for i in range(args.requests):
            time.sleep(args.pause)
            config = rnd.choices(CONFIGS, weights=[totals[c] for c in CONFIGS])[0]
            offset = rnd.randrange(totals[config] - args.rows_per_request)
            page = fetch(client, config, offset, args.rows_per_request)
            if page is None:
                print(f"stopping after {i} requests: the viewer kept refusing", flush=True)
                break
            for item in page["rows"]:
                trajectories += 1
                if item.get("truncated_cells"):
                    cut += 1
                    continue
                for result in results_in(item["row"]):
                    writer.writerow({"config": config, "offset": offset, **result})
                    results += 1
            fh.flush()
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{args.requests} requests, {trajectories} trajectories ({cut} cut by the viewer), {results} results", flush=True)
    print(f"{trajectories} trajectories, {cut} skipped because the viewer cut them, {results} tool results -> {out}")


if __name__ == "__main__":
    main()
