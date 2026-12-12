"""What does compressed JSON add as a selector arm on real tables?

Replays the min-bytes selector on every table of scalars in the tool-result census (benchmarks/sweeps/census.py), with and
without the json_zstd_blob arm: JSON inline at or under the cutoff, otherwise the smallest of the candidate arms. Reported
by the size of the table as JSON, since the question is where the columnar arms lose. The compressed size is zstd over the
result text as recorded, which stands in for the server's arm (the same records, re-serialised, zstd level 3).

    .venv/bin/python -m benchmarks.analysis.text_arm --csv results/census/toucan_full.csv --out results/census/text_arm.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

INLINE_CUTOFF = 4096
BUCKETS = ((0, INLINE_CUTOFF, "at or under 4,096 (inline)"), (INLINE_CUTOFF, 16_384, "4,097 to 16 KB"), (16_384, 65_536, "16 to 64 KB"),
           (65_536, 262_144, "64 to 256 KB"), (262_144, 10**12, "over 256 KB"))


def load(path: str) -> list:
    """(json bytes, json zstd bytes, parquet bytes, ipc bytes) for every table of scalars the census could type."""
    tables = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["parquet_bytes"] and r["ipc_bytes"]:
                tables.append((int(r["bytes"]), int(r["zstd_bytes"]), int(r["parquet_bytes"]), int(r["ipc_bytes"])))
    return tables


def without(table: tuple) -> int:
    json_b, _, parquet_b, ipc_b = table
    return json_b if json_b <= INLINE_CUTOFF else min(json_b, parquet_b, ipc_b)


def with_arm(table: tuple) -> int:
    json_b, zstd_b, parquet_b, ipc_b = table
    return json_b if json_b <= INLINE_CUTOFF else min(json_b, zstd_b, parquet_b, ipc_b)


def summarize(tables: list) -> dict:
    json_total = sum(t[0] for t in tables)
    before, after = sum(map(without, tables)), sum(map(with_arm, tables))
    over = [t for t in tables if t[0] > INLINE_CUTOFF]
    return {"tables": len(tables), "json_bytes": json_total, "without_share": before / json_total, "with_share": after / json_total,
            "saving": 1 - after / before if before else 0.0,
            "text_arm_chosen": sum(1 for t in over if t[1] < min(t[0], t[2], t[3])) / len(over) if over else 0.0}


def table_md(result: dict) -> str:
    lines = ["| table size as JSON | tables | share of JSON bytes | selector without the arm | with the arm | bytes saved | compressed JSON chosen |",
             "|---|---|---|---|---|---|---|"]
    for name, c in result["buckets"].items():
        lines.append(f"| {name} | {c['tables']:,} | {c['json_bytes'] / result['all']['json_bytes']:.1%} | {c['without_share']:.1%} | {c['with_share']:.1%} | "
                     f"{c['saving']:.1%} | {c['text_arm_chosen']:.1%} |")
    c = result["all"]
    lines.append(f"| all | {c['tables']:,} | 100.0% | {c['without_share']:.1%} | {c['with_share']:.1%} | {c['saving']:.1%} | {c['text_arm_chosen']:.1%} |")
    lines += ["", "Selector columns are bytes sent against the tables as recorded JSON. The last column is the share of tables over the "
              "inline cutoff for which compressed JSON is the smallest arm."]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/census/toucan_full.csv")
    ap.add_argument("--out", default="results/census/text_arm.json")
    args = ap.parse_args()

    tables = load(args.csv)
    result = {"all": summarize(tables),
              "buckets": {name: summarize([t for t in tables if lo < t[0] <= hi]) for lo, hi, name in BUCKETS}}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    markdown = table_md(result)
    out.with_suffix(".md").write_text(markdown + "\n")
    print(markdown)


if __name__ == "__main__":
    main()
