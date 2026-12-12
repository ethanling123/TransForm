"""Prepare the three tables of "Don't Hold My Data Hostage" (Raasveldt and Mühleisen, VLDB 2017) as Parquet under
data/hostage/.

    lineitem   TPC-H at scale factor 1, generated with DuckDB's tpch extension. No download.
    acs        ACS PUMS persons, 2023 one-year file (US Census Bureau, public domain):
               https://www2.census.gov/programs-surveys/acs/data/pums/2023/1-Year/csv_pus.zip (597 MB), which holds
               psam_pusa.csv and psam_pusb.csv, read in that order.
    ontime     Airline On-Time, January to March 2022: the ClickHouse public mirror of the BTS "Reporting Carrier
               On-Time Performance" table,
               https://clickhouse-public-datasets.s3.amazonaws.com/ontime/csv_by_year/2022.csv.gz (101 MB).

The copies differ from the paper's. ACS there is 9.1M rows of 274 columns; this file is 3.4M rows of 287 columns. On-Time
there is 10M rows; the mirror exports numeric columns as non-nullable, so a missing number is 0 and there are no floats.

    python -I benchmarks/datasets/hostage.py lineitem
    python -I benchmarks/datasets/hostage.py acs data/hostage/raw_acs/psam_pusa.csv data/hostage/raw_acs/psam_pusb.csv
    python -I benchmarks/datasets/hostage.py ontime data/hostage/raw_ontime/2022.csv.gz
    python -I benchmarks/datasets/hostage.py stats
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import duckdb

OUT = Path("data/hostage")
TABLES = {"lineitem": "lineitem_sf1.parquet", "acs": "acs.parquet", "ontime": "ontime.parquet"}


def connect(threads: int):
    con = duckdb.connect()
    con.execute(f"SET threads={threads}")
    con.execute("SET memory_limit='6GB'")
    return con


def lit(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def kind(dtype: str) -> str:
    d = dtype.upper()
    if any(k in d for k in ("INT", "HUGEINT")):
        return "int"
    if any(k in d for k in ("DOUBLE", "FLOAT", "DECIMAL")):
        return "float"
    if any(k in d for k in ("DATE", "TIMESTAMP", "TIME")):
        return "date"
    if d == "BOOLEAN":
        return "bool"
    return "string"


def stats(con, name: str) -> dict:
    path = OUT / TABLES[name]
    src = f"read_parquet({lit(str(path))})"
    cols = con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()
    rows = con.execute(f"SELECT count(*) FROM {src}").fetchone()[0]
    mix: dict[str, int] = {}
    for _, dtype, *_ in cols:
        mix[kind(dtype)] = mix.get(kind(dtype), 0) + 1
    counts = con.execute(
        "SELECT " + ", ".join(f'count("{c[0]}")' for c in cols) + f" FROM {src}"
    ).fetchone()
    nulls = 1 - sum(counts) / (rows * len(cols))
    all_null = sum(1 for c in counts if c == 0)
    with tempfile.TemporaryDirectory() as tmp:
        js = os.path.join(tmp, "head.json")
        con.execute(
            f"COPY (SELECT * FROM {src} LIMIT 100000) TO {lit(js)} (FORMAT json, ARRAY true)"
        )
        json_bytes = os.path.getsize(js)
    return {
        "table": name,
        "path": str(path),
        "rows": rows,
        "columns": len(cols),
        "types": mix,
        "null_share": round(nulls, 4),
        "all_null_columns": all_null,
        "parquet_bytes": path.stat().st_size,
        "json_100k_bytes": json_bytes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("table", choices=[*TABLES, "stats"])
    parser.add_argument("csv", nargs="*")
    parser.add_argument("--sf", type=float, default=1)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    con = connect(args.threads)
    if args.table == "stats":
        for name in TABLES:
            if (OUT / TABLES[name]).exists():
                print(json.dumps(stats(con, name)))
        return

    out = lit(str(OUT / TABLES[args.table]))
    if args.table == "lineitem":
        con.execute("INSTALL tpch; LOAD tpch;")
        con.execute(f"CALL dbgen(sf={args.sf})")
        query = "SELECT * FROM lineitem"
    else:
        files = "[" + ", ".join(lit(f) for f in args.csv) + "]"
        query = f"SELECT * FROM read_csv({files}, header=true, sample_size=-1)"
    con.execute(f"COPY ({query}) TO {out} (FORMAT parquet, COMPRESSION zstd)")
    print(json.dumps(stats(con, args.table)))


if __name__ == "__main__":
    main()
