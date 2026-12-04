"""What sizing from a sample saves on the server, end to end: register a table, let the selector choose, fetch the result.

In process (no network), with FORMAT_HINTS_SAMPLE_ROWS off and at 2,000, on the larger tables of
benchmarks/analysis/size_predictor.py. Needs the server's environment:

    PYTHONPATH=. python-server/.venv/bin/python -m benchmarks.analysis.size_predictor_server --out results/size_predictor/server.json
"""

from __future__ import annotations

import argparse
import io
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import pyarrow.parquet as pq

os.environ.setdefault("TRANSFORM_SCRATCH_DIR", tempfile.mkdtemp(prefix="transform-size-"))
os.environ.setdefault("RESULT_CACHE_MAX_BYTES", str(4 << 30))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python-server"))
import server_app as S  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from benchmarks.analysis.size_predictor import other_tables  # noqa: E402

REPS = 5


def once(client, body: bytes, target: str) -> dict:
    t0 = time.perf_counter()
    rid = client.post("/materialized", content=body, headers={"Content-Type": "application/octet-stream"}).json()["result_id"]
    t1 = time.perf_counter()
    out = S.large_result_auto(0, 0, result_id=rid, optimization_target=target).structured_content
    t2 = time.perf_counter()
    data = client.get(out["decode"]["url"].replace("http://localhost:8000", "")).content
    t3 = time.perf_counter()
    S._payload_cache_clear_entry(rid)  # every repetition registers a new copy; keeping them all runs the machine out of memory
    return {"register": t1 - t0, "select": t2 - t1, "fetch": t3 - t2, "total": t3 - t0, "chosen": out["chosen_format"], "bytes": len(data)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tpcds", default="data/tpcds_catalog_sales_sf1.parquet")
    ap.add_argument("--out", default="results/size_predictor/server.json")
    args = ap.parse_args()

    rows = []
    with TestClient(S.app) as client:
        for name, table in other_tables(Path(args.tpcds)):
            buf = io.BytesIO()
            pq.write_table(table, buf)
            row = {"table": name, "rows": table.num_rows, "cols": table.num_columns}
            for label, k in (("full", "0"), ("sample", "2000")):
                os.environ["FORMAT_HINTS_SAMPLE_ROWS"] = k
                once(client, buf.getvalue(), "min_bytes")
                runs = [once(client, buf.getvalue(), "min_bytes") for _ in range(REPS)]
                row[label] = {**{key: statistics.median(r[key] for r in runs) for key in ("register", "select", "fetch", "total")},
                              "chosen": runs[-1]["chosen"], "bytes": runs[-1]["bytes"]}
            rows.append(row)
            print(name, row["full"], row["sample"], flush=True)

    ms = lambda v: f"{v * 1000:.0f}"
    lines = ["| table | arm chosen, sized in full | from a sample | register, select and fetch (ms), sized in full | from a sample | change |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        f, s = r["full"], r["sample"]
        lines.append(f"| {r['table']} | {f['chosen']} ({f['bytes']:,} B) | {s['chosen']} ({s['bytes']:,} B) | "
                     f"{ms(f['register'])} + {ms(f['select'])} + {ms(f['fetch'])} = {ms(f['total'])} | "
                     f"{ms(s['register'])} + {ms(s['select'])} + {ms(s['fetch'])} = {ms(s['total'])} | {s['total'] / f['total'] - 1:+.0%} |")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
