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


def _rows(path: Path) -> list:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def datasets_md(folder: Path) -> str:
    """BIRD and Spider through the selector with the arm off and on (benchmarks/scripts/run_text_arm.sh)."""
    lines = ["| dataset | target | wire MB, arm off | arm on | change | total latency (s), arm off | arm on | compressed JSON chosen |",
             "|---|---|---|---|---|---|---|---|"]
    for name, title in (("bird", "BIRD dev"), ("spider", "Spider dev")):
        off_path, on_path = folder / f"{name}_selector_off.csv", folder / f"{name}_selector_on.csv"
        if not (off_path.exists() and on_path.exists()):
            continue
        off = {(r["question_id"], r["target"]): r for r in _rows(off_path)}
        on = {(r["question_id"], r["target"]): r for r in _rows(on_path)}
        for target in ("min_bytes", "min_latency"):
            keys = [k for k in off if k[1] == target and k in on]
            b0, b1 = (sum(float(d[k]["bytes"]) for k in keys) for d in (off, on))
            t0, t1 = (sum(float(d[k]["latency_s"]) for k in keys) for d in (off, on))
            picked = sum(1 for k in keys if on[k]["chosen_format"] == "json_zstd_blob")
            lines.append(f"| {title} | {target} | {b0 / 1e6:.2f} | {b1 / 1e6:.2f} | {(b1 - b0) / b0:+.1%} | {t0:.1f} | {t1:.1f} | "
                         f"{picked:,} of {len(keys):,} |")
    return "\n".join(lines)


NETEM_ARMS = (("json", "JSON inline"), ("parquet_blob", "Parquet"), ("arrow_ipc_blob", "Arrow IPC"), ("json_zstd_blob", "compressed JSON"))


def netem_md(folder: Path) -> str:
    """Each arm and the selector on shaped links, tables of 100 to 6,400 rows (benchmarks/scripts/run_text_arm_netem.sh)."""
    ms = lambda r: f"{float(r['seconds']) * 1000:.0f}"
    sizes, timing = {}, [["link", "rows", *(title for _, title in NETEM_ARMS), "selector min_bytes", "selector min_latency"]]
    for link in ("lan", "wan", "cellular"):
        path = folder / f"text_arm_{link}.csv"
        if not path.exists():
            continue
        by = {(r["workload"], r["strategy"]): r for r in _rows(path) if r["workload"].startswith("text arm")}
        for workload in dict.fromkeys(w for w, _ in by):
            rows = workload.split()[2]
            sizes[rows] = [f"{int(by[(workload, arm)]['wire_bytes']):,}" for arm, _ in NETEM_ARMS]
            pick = lambda s: f"{ms(by[(workload, s)])} ({by[(workload, s)]['arm'].replace('_blob', '')})"
            timing.append([link, rows, *(ms(by[(workload, arm)]) for arm, _ in NETEM_ARMS), pick("selector min_bytes"), pick("selector min_latency")])
    table = lambda rows: "\n".join(["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0]),
                                    *("| " + " | ".join(r) + " |" for r in rows[1:])])
    size_rows = [["rows", *(f"{title} (bytes)" for _, title in NETEM_ARMS)], *([rows, *v] for rows, v in sizes.items())]
    return ("Bytes on the wire:\n\n" + table(size_rows) + "\n\nMedian time for the tool call, the fetch and the decode (ms); "
            "selector cells give the arm it chose:\n\n" + table(timing))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/census/toucan_full.csv")
    ap.add_argument("--out", default="results/census/text_arm.json")
    args = ap.parse_args()

    Path("results/text_arm").mkdir(parents=True, exist_ok=True)
    Path("results/text_arm/datasets.md").write_text(datasets_md(Path("results/text_arm")) + "\n")
    Path("results/text_arm/netem.md").write_text(netem_md(Path("results/netem_docker")) + "\n")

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
