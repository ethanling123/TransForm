"""Does a row sample predict each arm's size well enough to choose without encoding every arm?

For each table: encode every arm in full (what the server does today) and predict every arm from a sample
(python-server/size_predictor.py), then compare the sizes, the arm the selector picks from each, the bytes lost when the
picks differ, and the time each way takes. Tables: BIRD dev results with more rows than the largest sample, slices of
TPC-DS catalog_sales, and three generated tables. Codecs are the server defaults (Parquet zstd, Arrow IPC zstd) and the
benchmark setting (Parquet snappy, Arrow IPC uncompressed).

    .venv/bin/python -m benchmarks.analysis.size_predictor --out results/size_predictor/summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python-server"))
import arms  # noqa: E402
import format_selector as F  # noqa: E402
import size_predictor  # noqa: E402

from benchmarks.netem_docker.quick import uploaded_table  # noqa: E402

SAMPLES = (500, 2000, 8000)
CHUNK_ROWS = 8192  # the server's default rows per stream chunk
CODECS = {"zstd / zstd": ("zstd", "zstd"), "snappy / none": ("snappy", "none")}
LINKS = {"min_bytes": None, "min_latency 10 Mbit": 10, "min_latency 50 Mbit": 50, "min_latency 1000 Mbit": 1000}


def encoders(parquet_codec: str, ipc_codec: str) -> dict:
    return {"parquet_bytes": lambda t: arms.encode_parquet(t, parquet_codec, None, "data_driven"),
            "arrow_ipc_bytes": lambda t: arms.encode_arrow_ipc(t, ipc_codec),
            "json_zstd_bytes": lambda t: arms.encode_table_text(t, "json", "zstd", 3)[0]}


def bird_tables(root: Path, min_rows: int):
    """(name, table) for every BIRD dev gold query whose result has more than *min_rows* rows."""
    for q in json.loads((root / "dev.json").read_text()):
        db = root / "dev_databases" / q["db_id"] / f"{q['db_id']}.sqlite"
        conn = sqlite3.connect(db)
        conn.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
        deadline = time.perf_counter() + 30
        conn.set_progress_handler(lambda: 1 if time.perf_counter() > deadline else 0, 10_000)
        try:
            df = pd.read_sql_query(q["SQL"], conn)
        except Exception:
            continue
        finally:
            conn.close()
        if len(df) > min_rows:
            df.columns = [f"{c}_{i}" for i, c in enumerate(df.columns)]
            try:
                yield f"bird {q['question_id']}", pa.Table.from_pandas(df, preserve_index=False)
            except Exception:
                continue


def other_tables(tpcds: Path):
    rng = np.random.default_rng(3)
    if tpcds.exists():
        full = pq.read_table(tpcds)
        for n in (20_000, 100_000, 400_000):
            yield f"tpcds catalog_sales {n}", full.slice(0, n)
    for n in (20_000, 200_000):
        yield f"mixed {n}x6", uploaded_table(n)
    yield "numeric 50000x20", pa.table({f"c{i}": (rng.random(50_000) if i % 2 else rng.integers(0, 10**9, 50_000)) for i in range(20)})
    yield "categorical 200000x8", pa.table({f"k{i}": np.array([f"value-{j}" for j in range(30)])[rng.integers(0, 30, 200_000)] for i in range(8)})


def pick(sizes: dict, json_bytes: int, link) -> str:
    """The selector's blob choice from a set of sizes; compressed JSON competes up to 1 MB of JSON, as on the server."""
    os.environ["FORMAT_LATENCY_NETWORK_MBPS"] = str(link or 0)
    target = F.OptimizationTarget.MIN_BYTES if link is None else F.OptimizationTarget.MIN_LATENCY
    hints = {"json_bytes": json_bytes, "parquet_bytes": sizes["parquet_bytes"], "arrow_ipc_bytes": sizes["arrow_ipc_bytes"]}
    if json_bytes <= 1_000_000:
        hints["json_zstd_bytes"] = sizes["json_zstd_bytes"]
    return F.select_format_with_hints(F.SelectionContext(1, 1, target), hints)


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def measure(name: str, table: pa.Table) -> dict:
    json_bytes = len(arms.table_text(table, "json"))
    row = {"table": name, "rows": table.num_rows, "cols": table.num_columns, "json_bytes": json_bytes, "codecs": {}}
    for label, codecs in CODECS.items():
        enc = encoders(*codecs)
        if json_bytes > 1_000_000:
            enc.pop("json_zstd_bytes")
        exact, exact_s = timed(lambda: {arm: len(fn(table)) for arm, fn in enc.items()})
        exact.setdefault("json_zstd_bytes", 0)
        cell = {"exact": exact, "exact_s": exact_s, "samples": {}}
        chunk = {arm: len(enc[arm](table.slice(0, CHUNK_ROWS))) for arm in ("parquet_bytes", "arrow_ipc_bytes")} if table.num_rows > CHUNK_ROWS else {}
        for k in SAMPLES:
            if table.num_rows <= k:
                continue
            fitted, pred_s = timed(lambda: size_predictor.fit(table, enc, k))
            pred = {arm: f.bytes_at(table.num_rows) for arm, f in fitted.items()}
            pred.setdefault("json_zstd_bytes", 0)
            picks = {}
            for target, link in LINKS.items():
                want, got = pick(exact, json_bytes, link), pick(pred, json_bytes, link)
                key = {"parquet_blob": "parquet_bytes", "arrow_ipc_blob": "arrow_ipc_bytes", "json_zstd_blob": "json_zstd_bytes"}
                regret = exact[key[got]] / exact[key[want]] - 1 if want in key and got in key else 0.0
                picks[target] = {"exact": want, "predicted": got, "extra_bytes": regret}
            cell["samples"][str(k)] = {"predicted": pred, "seconds": pred_s, "picks": picks,
                                       "error": {arm: pred[arm] / exact[arm] - 1 for arm in enc},
                                       "chunk_error": {arm: fitted[arm].bytes_at(CHUNK_ROWS) / b - 1 for arm, b in chunk.items()}}
        row["codecs"][label] = cell
    return row


def summary_md(rows: list) -> str:
    lines = ["| codecs (Parquet / Arrow IPC) | sample rows | tables | median size error | worst size error | same arm chosen | "
             "most extra bytes from a different arm | time to size, full encode (median ms) | from the sample | selector time saved |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for label in CODECS:
        for k in SAMPLES:
            cells = [r["codecs"][label] for r in rows if str(k) in r["codecs"][label]["samples"]]
            if not cells:
                continue
            errors = [abs(e) for c in cells for e in c["samples"][str(k)]["error"].values()]
            picks = [p for c in cells for p in c["samples"][str(k)]["picks"].values()]
            same = sum(p["exact"] == p["predicted"] for p in picks)
            full, sampled = [c["exact_s"] for c in cells], [c["samples"][str(k)]["seconds"] for c in cells]
            lines.append(f"| {label} | {k:,} | {len(cells)} | {statistics.median(errors):.1%} | {max(errors):.1%} | {same} of {len(picks)} | "
                         f"{max(p['extra_bytes'] for p in picks):.1%} | {statistics.median(full) * 1000:.1f} | "
                         f"{statistics.median(sampled) * 1000:.1f} | {1 - sum(sampled) / sum(full):.0%} |")
    lines += ["", "Size error is the predicted size against the encoded size, over every arm of every table. A choice is one table under one "
              "target (min_bytes, and min_latency at 10, 50 and 1,000 Mbit/s). Time saved is over all tables together.", "",
              "The first stream chunk (the first 8,192 rows as Parquet and as Arrow IPC), predicted from the same sample, on tables with more rows than that:", "",
              "| codecs (Parquet / Arrow IPC) | sample rows | tables | median size error | worst size error |", "|---|---|---|---|---|"]
    for label in CODECS:
        for k in SAMPLES:
            errors = [abs(e) for r in rows for e in r["codecs"][label]["samples"].get(str(k), {}).get("chunk_error", {}).values()]
            tables = sum(1 for r in rows if r["codecs"][label]["samples"].get(str(k), {}).get("chunk_error"))
            if errors:
                lines.append(f"| {label} | {k:,} | {tables} | {statistics.median(errors):.1%} | {max(errors):.1%} |")
    return "\n".join(lines)


def _csv(path: Path) -> list:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def sweeps_md(folder: Path) -> str:
    """BIRD and Spider through the server, sized in full and from a sample (benchmarks/scripts/run_sample_sizing.sh)."""
    lines = ["| dataset | target | results | over 2,000 rows | different arm chosen | wire MB, sized in full | from a sample | "
             "total latency (s), sized in full | from a sample | latency of results over 2,000 rows (s), in full | from a sample |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, title in (("bird", "BIRD dev"), ("spider", "Spider dev")):
        paths = [folder / f"{name}_selector_{mode}.csv" for mode in ("full", "sample")]
        if not all(p.exists() for p in paths):
            continue
        full, sample = ({(r["question_id"], r["target"]): r for r in _csv(p)} for p in paths)
        for target in ("min_bytes", "min_latency", "min_time_to_first_rows"):
            keys = [k for k in full if k[1] == target and k in sample]
            big = [k for k in keys if int(full[k]["n_rows"]) > 2000]
            total = lambda d, ks, col: sum(float(d[k][col]) for k in ks)
            differ = sum(1 for k in keys if full[k]["chosen_format"] != sample[k]["chosen_format"])
            lines.append(f"| {title} | {target} | {len(keys):,} | {len(big)} | {differ} | {total(full, keys, 'bytes') / 1e6:.3f} | "
                         f"{total(sample, keys, 'bytes') / 1e6:.3f} | {total(full, keys, 'latency_s'):.1f} | {total(sample, keys, 'latency_s'):.1f} | "
                         f"{total(full, big, 'latency_s'):.2f} | {total(sample, big, 'latency_s'):.2f} |")
    return "\n".join(lines)


def netem_md(folder: Path) -> str:
    """Fresh uploads on shaped links, sized in full and from a sample (benchmarks/scripts/run_sample_sizing_netem.sh)."""
    lines = ["| link | table | upload and register (ms), sized in full | from a sample | selector call and fetch (ms), sized in full | "
             "from a sample | arm, sized in full | from a sample |", "|---|---|---|---|---|---|---|---|"]
    ms = lambda r: f"{float(r['seconds']) * 1000:.0f}"
    for link in ("lan", "wan", "cellular"):
        paths = [folder / f"sizing_{link}_{mode}.csv" for mode in ("full", "sample")]
        if not all(p.exists() for p in paths):
            continue
        full, sample = ({(r["workload"], r["strategy"]): r for r in _csv(p) if r["workload"].startswith("sizing")} for p in paths)
        for workload in dict.fromkeys(w for w, _ in full):
            reg, sel = (workload, "upload and register"), (workload, "selector call + fetch")
            lines.append(f"| {link} | {workload[7:]} | {ms(full[reg])} | {ms(sample[reg])} | {ms(full[sel])} | {ms(sample[sel])} | "
                         f"{full[sel]['arm'].replace('_blob', '')} | {sample[sel]['arm'].replace('_blob', '')} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bird", default="data/dev_20240627")
    ap.add_argument("--tpcds", default="data/tpcds_catalog_sales_sf1.parquet")
    ap.add_argument("--out", default="results/size_predictor/summary.json")
    ap.add_argument("--runs-only", action="store_true", help="only rebuild the tables of the server and shaped-link runs")
    args = ap.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).with_name("sweeps.md").write_text(sweeps_md(Path(args.out).parent) + "\n")
    Path(args.out).with_name("netem.md").write_text(netem_md(Path("results/netem_docker")) + "\n")
    if args.runs_only:
        return

    rows = [measure(name, table) for name, table in other_tables(Path(args.tpcds))]
    rows += [measure(name, table) for name, table in bird_tables(Path(args.bird), min(SAMPLES))]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    markdown = summary_md(rows)
    out.with_suffix(".md").write_text(markdown + "\n")
    print(markdown)


if __name__ == "__main__":
    main()
