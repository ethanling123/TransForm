"""Registering results: a query result, an uploaded Parquet file, a table split out of a JSON result, or raw bytes.

A table is written to a Parquet file and its size hints and payload caches are filled while it is still in memory, so
that describing or fetching it later reads and encodes nothing again.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import arms
import hints
import results
import settings
from results import ResultConfig

# What filling a cache may raise on data Arrow or pandas cannot handle.
CACHE_ERRORS = (pa.ArrowException, ValueError, TypeError)


def fill_caches(
    config: ResultConfig,
    *,
    result_id: str,
    df: pd.DataFrame,
    table: Optional[pa.Table] = None,
    parquet_bytes: Optional[bytes] = None,
    rows_per_chunk: int = settings.DEFAULT_ROWS_PER_CHUNK,
    size_hints: Optional[Dict[str, Any]] = None,
) -> None:
    """Fill the size hints and the payload caches (DataFrame, Arrow table, JSON records, encoded blobs) for the default
    codecs, then record the entry in the payload cache.

    Best-effort: a step that Arrow or pandas cannot do leaves its field as None, and the request computes it instead.
    """
    comp, enc_strat, ipc_comp = settings.default_codecs()

    if table is None:
        try:
            table = pa.Table.from_pandas(df, preserve_index=False)
        except CACHE_ERRORS:
            table = None
    config.cached_dataframe = df
    config.cached_arrow_table = table

    try:
        if size_hints is None:
            size_hints = hints.table_hints(df, rows_per_chunk=rows_per_chunk, comp=comp, enc_strat=enc_strat,
                                           ipc_comp=ipc_comp, table=table)
        config.cached_hints = hints.stored_hints(size_hints, rows_per_chunk=rows_per_chunk, comp=comp,
                                                 enc_strat=enc_strat, ipc_comp=ipc_comp)
    except CACHE_ERRORS:
        config.cached_hints = None
    # Sized from a sample: the blobs are encoded when one of them is fetched.
    eager = not (size_hints or {}).get("sampled_rows")

    # JSON records are kept only for small results, where storing them is cheap (most BIRD results).
    try:
        if len(df) * len(df.columns) <= hints.SMALL_PAYLOAD_CELLS:
            config.cached_json_records = df.to_dict(orient="records")
    except CACHE_ERRORS:
        config.cached_json_records = None

    try:
        if parquet_bytes is not None:
            config.cached_parquet_blob_bytes = parquet_bytes
            config.cached_parquet_codec = (comp, enc_strat)
        elif table is not None and eager:
            config.cached_parquet_blob_bytes = arms.encode_parquet(table, comp, None, enc_strat)
            config.cached_parquet_codec = (comp, enc_strat)
    except CACHE_ERRORS:
        config.cached_parquet_blob_bytes = None
        config.cached_parquet_codec = None

    try:
        if table is not None and eager:
            config.cached_arrow_ipc_blob_bytes = arms.encode_arrow_ipc(table, ipc_comp)
            config.cached_arrow_ipc_codec = ipc_comp
    except CACHE_ERRORS:
        config.cached_arrow_ipc_blob_bytes = None
        config.cached_arrow_ipc_codec = None

    results.record_payload(result_id, results.approx_payload_bytes(config))


def register_query_result(df: pd.DataFrame, table: pa.Table, size_hints: Dict[str, Any],
                          text_body: Optional[tuple]) -> str:
    """Register a SQL result that is not going out as JSON in the reply: write its Parquet file and fill the caches.
    *text_body* is the compressed JSON the selector already encoded, if it did."""
    comp, enc_strat = settings.parquet_compression(), settings.encoding_strategy()
    parquet_bytes = arms.encode_parquet(table, comp, None, enc_strat)
    config = ResultConfig(n_rows=len(df), n_cols=len(df.columns), compression=comp, encoding_strategy=enc_strat)
    result_id = results.add(config)
    path = settings.RESULTS_DIR / f"bird_inline_{result_id}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(parquet_bytes)
    config.materialized_path = path
    fill_caches(config, result_id=result_id, df=df, table=table, parquet_bytes=parquet_bytes, size_hints=size_hints)
    config.cached_text_body = text_body
    return result_id


def register_parquet_upload(body: bytes, parquet_file: pq.ParquetFile) -> str:
    """Register an uploaded Parquet file."""
    meta = parquet_file.metadata
    config = ResultConfig(n_rows=meta.num_rows, n_cols=meta.num_columns, payload_kind="tabular")
    result_id = results.add(config)
    settings.MATERIALIZED_DIR.mkdir(parents=True, exist_ok=True)
    path = settings.MATERIALIZED_DIR / f"{result_id}.parquet"
    path.write_bytes(body)
    config.materialized_path = path
    try:
        table = parquet_file.read()
        fill_caches(config, result_id=result_id, df=table.to_pandas(), table=table)
    except CACHE_ERRORS:
        config.cached_hints = None  # the result is still registered; requests read and encode it themselves
    return result_id


def register_arrow_table(table: pa.Table) -> str:
    """Register a table split out of a JSON result."""
    config = ResultConfig(n_rows=table.num_rows, n_cols=table.num_columns, payload_kind="tabular")
    result_id = results.add(config)
    settings.MATERIALIZED_DIR.mkdir(parents=True, exist_ok=True)
    path = settings.MATERIALIZED_DIR / f"{result_id}.parquet"
    pq.write_table(table, path)
    config.materialized_path = path
    fill_caches(config, result_id=result_id, df=table.to_pandas(), table=table)
    return result_id


def register_bytes(data: bytes, mime: str, charset: Optional[str]) -> str:
    """Register text or other bytes."""
    config = ResultConfig(n_rows=0, n_cols=0, payload_kind="unstructured", raw_mime_type=mime, raw_charset=charset)
    result_id = results.add(config)
    settings.MATERIALIZED_RAW_DIR.mkdir(parents=True, exist_ok=True)
    path: Path = settings.MATERIALIZED_RAW_DIR / f"{result_id}.bin"
    path.write_bytes(data)
    config.raw_path = path
    return result_id
