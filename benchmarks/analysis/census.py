"""Summarize the tool-result census (benchmarks/sweeps/census.py): how big real MCP results are and what shape they have.

Tables: the size distribution in bytes and tokens, how results and bytes split around the server's 4,096-byte inline cutoff,
the mix of shapes by count and by bytes, what a table of scalars costs as JSON, CSV, Parquet and Arrow IPC, and the largest
server categories. Errors are flagged by a prefix heuristic and kept in every table.

    .venv/bin/python -m benchmarks.analysis.census --csv results/census/toucan_sample.csv --out results/census/toucan_sample.md
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

INLINE_CUTOFF = 4096
MIN_CARRIED_CHARS = 16  # as in benchmarks/sweeps/census.py
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90, 0.99, 1.0)


def quantile(values: list, q: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def share(part: float, whole: float) -> str:
    return f"{part / whole:.1%}" if whole else "n/a"


def flows(rows: list, total: int) -> list:
    """Lines on data carried between calls, redundancy across a run's results, and results that look cut short."""
    runs = defaultdict(list)
    for r in rows:
        runs[r["uuid"]].append(r)
    multi = [group for group in runs.values() if group[0]["n_servers"] >= 2]
    after_other = [r for r in rows if r["prior_other_bytes"]]
    crossed = [r["carried_other_bytes"] for r in after_other if r["carried_other_bytes"]]
    within = [r["carried_same_bytes"] for r in rows if r["carried_same_bytes"]]
    lines = [f"Runs that used two or more servers: {share(len(multi), len(runs))} of runs. Of the {len(after_other):,} calls made after "
             f"another server had returned something, {share(len(crossed), len(after_other))} carried a string of {MIN_CARRIED_CHARS}+ characters from it verbatim"
             + (f": median {quantile(crossed, 0.5):,} bytes, p90 {quantile(crossed, 0.9):,}, max {max(crossed):,}; "
                f"{share(sum(1 for c in crossed if c >= 1024), len(after_other))} carried 1 KB or more." if crossed else "."),
             f"Carried from the same server's earlier result: {share(len(within), len(rows))} of calls"
             + (f", median {quantile(within, 0.5):,} bytes, max {max(within):,}." if within else ".")]

    later = [r for r in rows if r["call_index"] >= 2 and r["bytes"]]
    if later:
        alone = sum(r["zstd_bytes"] for r in later)
        lines += ["", f"Second and later results of a run ({len(later):,}): {share(sum(r['repeat'] for r in later), len(later))} repeat an earlier result exactly. "
                  f"Compressed with the run's earlier results as context they take {share(sum(r['zstd_ctx_bytes'] for r in later), alone)} "
                  f"of their bytes compressed alone ({alone:,} bytes)."]

    large = [r for r in rows if r["bytes"] > 10_000]
    common = Counter(r["bytes"] for r in large).most_common(3)
    lines += ["", f"Signs of cut-off results: {share(sum(r['json_broken'] for r in rows), len(rows))} start like JSON but do not parse and "
              f"{share(sum(r['ends_cut'] for r in rows), len(rows))} end with an ellipsis or 'truncated'; among the {len(large):,} results over 10 KB, "
              f"{share(sum(r['json_broken'] for r in large), len(large))} and {share(sum(r['ends_cut'] for r in large), len(large))}. "
              f"Most common sizes over 10 KB: {', '.join(f'{size:,} bytes ({count}x)' for size, count in common) or 'none'}."]
    return lines


def summarize(rows: list) -> str:
    sizes = [r["bytes"] for r in rows]
    tokens = [r["tokens"] for r in rows]
    total = sum(sizes)
    lines = [f"{len(rows):,} tool results from {len({r['uuid'] for r in rows}):,} agent runs, {len({r['server'] for r in rows}):,} servers, "
             f"{len({(r['server'], r['tool']) for r in rows}):,} tools; {total / 1e6:.2f} MB, {sum(tokens) / 1e6:.2f} M tokens; "
             f"{share(sum(r['is_error'] for r in rows), len(rows))} flagged as errors.",
             "", "| quantile | " + " | ".join(f"p{round(q * 100)}" if q < 1 else "max" for q in QUANTILES) + " |",
             "|---|" + "---|" * len(QUANTILES),
             "| bytes | " + " | ".join(f"{quantile(sizes, q):,}" for q in QUANTILES) + " |",
             "| tokens | " + " | ".join(f"{quantile(tokens, q):,}" for q in QUANTILES) + " |"]

    small = [s for s in sizes if s <= INLINE_CUTOFF]
    top = sorted(sizes, reverse=True)
    lines += ["", f"At or under the {INLINE_CUTOFF:,}-byte inline cutoff: {share(len(small), len(sizes))} of results, {share(sum(small), total)} of bytes. "
              f"The largest 1% of results hold {share(sum(top[:max(1, len(top) // 100)]), total)} of bytes; "
              f"zstd would cut all bytes to {share(sum(r['zstd_bytes'] for r in rows), total)}."]

    by_shape = defaultdict(list)
    for r in rows:
        by_shape[r["shape"]].append(r)
    lines += ["", "| shape | results | share of results | share of bytes | median bytes | over the cutoff |", "|---|---|---|---|---|---|"]
    for shape, group in sorted(by_shape.items(), key=lambda kv: -len(kv[1])):
        group_sizes = [r["bytes"] for r in group]
        lines.append(f"| {shape} | {len(group):,} | {share(len(group), len(rows))} | {share(sum(group_sizes), total)} | "
                     f"{quantile(group_sizes, 0.5):,} | {share(sum(1 for s in group_sizes if s > INLINE_CUTOFF), len(group))} |")

    tables = [r for r in rows if r["parquet_bytes"]]
    if tables:
        json_total = sum(r["bytes"] for r in tables)
        lines += ["", f"Tables of scalars with two or more rows that Arrow could type: {len(tables):,} results "
                  f"({share(len(tables), len(rows))} of results, {share(json_total, total)} of bytes), median {quantile([r['rows'] for r in tables], 0.5)} rows.",
                  "", "| encoding | bytes | against JSON |", "|---|---|---|"]
        best = sum(min(r["bytes"], r["parquet_bytes"], r["ipc_bytes"]) if r["bytes"] > INLINE_CUTOFF else r["bytes"] for r in tables)
        for name, value in (("JSON as recorded", json_total), ("JSON + zstd", sum(r["zstd_bytes"] for r in tables)),
                            ("CSV", sum(r["csv_bytes"] for r in tables)), ("Parquet zstd", sum(r["parquet_bytes"] for r in tables)),
                            ("Arrow IPC zstd", sum(r["ipc_bytes"] for r in tables)), ("selector (JSON at or under the cutoff, else smallest)", best)):
            lines.append(f"| {name} | {value:,} | {share(value, json_total)} |")

    if any(r["n_servers"] for r in rows):
        lines += ["", *flows(rows, total)]

    by_category = Counter()
    bytes_by_category = Counter()
    for r in rows:
        by_category[r["category"] or "(none)"] += 1
        bytes_by_category[r["category"] or "(none)"] += r["bytes"]
    lines += ["", "| server category | results | share of results | share of bytes |", "|---|---|---|---|"]
    for category, count in by_category.most_common(10):
        lines.append(f"| {category} | {count:,} | {share(count, len(rows))} | {share(bytes_by_category[category], total)} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/census/toucan_sample.csv")
    ap.add_argument("--out", default="results/census/toucan_sample.md")
    args = ap.parse_args()

    numeric = ("bytes", "tokens", "zstd_bytes", "rows", "cols", "csv_bytes", "parquet_bytes", "ipc_bytes", "is_error", "json_broken",
               "ends_cut", "n_servers", "call_index", "repeat", "zstd_ctx_bytes", "args_bytes", "prior_other_bytes",
               "carried_other_bytes", "carried_same_bytes")
    with open(args.csv, newline="") as fh:
        rows = [{**r, **{k: int(r[k]) if r.get(k) else 0 for k in numeric}} for r in csv.DictReader(fh)]
    if not rows:
        raise SystemExit(f"{args.csv} has no results")
    markdown = summarize(rows)
    Path(args.out).write_text(markdown + "\n")
    print(markdown)


if __name__ == "__main__":
    main()
