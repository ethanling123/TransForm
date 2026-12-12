"""SQL queries on the BIRD SQLite databases, run on the server, and their results cleaned for Arrow and JSON."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

import settings


def resolve_sqlite_path(db_id: str) -> Optional[Path]:
    """<db_id>.sqlite under $BIRD_SQLITE_ROOT/dev_databases, or under data/datasets/bird/dev (dev_databases or
    databases)."""
    db_id = (db_id or "").strip()
    if not db_id:
        return None
    name = f"{db_id}.sqlite"
    candidates: list[Path] = []
    root = settings.env_str("BIRD_SQLITE_ROOT")
    if root:
        candidates.append(Path(root) / "dev_databases" / db_id / name)
    base = Path("data/datasets/bird/dev")
    candidates.extend([base / "dev_databases" / db_id / name, base / "databases" / db_id / name])
    for path in candidates:
        if path.is_file():
            return path
    return None


def sql_for_sqlite(sql: str) -> str:
    """BIRD gold SQL uses MySQL-style backticks; SQLite expects double quotes."""
    return (sql or "").replace("`", '"')


def execute_query(db_path: Path, sql: str, max_rows: int) -> pd.DataFrame:
    """Run a query and clean its result: duplicate column names renamed, mixed-type columns cast to strings, invalid
    UTF-8 replaced, at most *max_rows* rows (0: all)."""
    conn = sqlite3.connect(str(db_path))
    conn.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
    try:
        timeout_s = settings.sqlite_timeout_s()
        if timeout_s > 0:
            started = time.perf_counter()
            # Called every 10,000 virtual machine instructions; a nonzero return interrupts the query.
            conn.set_progress_handler(lambda: 1 if time.perf_counter() - started > timeout_s else 0, 10_000)
        df = pd.read_sql_query(sql, conn)
    finally:
        conn.close()
    # Parquet and Arrow reject duplicate column names, and JSON records would silently drop one.
    seen: Dict[str, int] = {}
    unique_names = []
    for name in df.columns:
        count = seen.get(name, 0)
        seen[name] = count + 1
        unique_names.append(name if count == 0 else f"{name}_{count}")
    df.columns = unique_names
    # SQLite columns can mix types (ints and strings); Arrow needs one type per column.
    for col in df.columns:
        if df[col].dtype == object and len({type(v) for v in df[col].dropna()}) > 1:
            df[col] = df[col].astype(str)
    if max_rows > 0 and len(df) > max_rows:
        df = df.iloc[:max_rows].copy()
    return df


def run(db_id: str, sql: str, max_rows: int) -> pd.DataFrame:
    """The cleaned result of a BIRD query on the database it names."""
    db_path = resolve_sqlite_path(db_id)
    if db_path is None:
        raise ValueError(f"Could not resolve BIRD sqlite for db_id={db_id!r}. Set BIRD_SQLITE_ROOT.")
    return execute_query(db_path, sql_for_sqlite(sql), max_rows=max_rows)


def query_records(db_id: str, sql: str, max_rows: int) -> List[Dict[str, Any]]:
    """The result as JSON records, refused over the JSON cell cap."""
    df = run(db_id, sql, max_rows)
    cells = len(df) * len(df.columns)
    cap = settings.json_cells_cap()
    if cap is not None and cells > cap:
        raise ValueError(f"Result too large for JSON ({cells} cells > {cap})")
    return df.to_dict(orient="records")
