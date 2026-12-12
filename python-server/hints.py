"""Size hints: how many bytes each arm would put on the wire for a result, as the selector and the cost model see it.

For a table the JSON size is measured (small tables) or estimated, and Parquet and Arrow IPC are encoded, in full or
from a row sample (FORMAT_HINTS_SAMPLE_ROWS). For text and other bytes every codec is run, or, with FORMAT_COST_AWARE,
its size is estimated from a sample.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

import pandas as pd
import pyarrow as pa

import arms
import cost_model
import results
import settings
import size_predictor
from format_selector import inline_cutoff_bytes
from results import ResultConfig

# Up to this many cells (n_rows * n_cols) the JSON size is measured with json.dumps; above it, estimated.
SMALL_PAYLOAD_CELLS = 4096

# Width of one JSON value per dtype, for the estimate. Slightly over the real width, so that the selector never
# under-counts JSON.
JSON_INT_VALUE_WIDTH = 12  # a signed 32-bit integer is at most 11 characters, plus a comma
JSON_FLOAT_VALUE_WIDTH = 22  # repr of a 64-bit float
JSON_BOOL_VALUE_WIDTH = 5  # "false"
JSON_DATETIME_VALUE_WIDTH = 30  # ISO-8601 with microseconds, in quotes
JSON_DEFAULT_VALUE_WIDTH = 32

# Text and other bytes larger than this are sampled before every codec is run on them.
SAMPLE_CHECK_ABOVE = 1024 * 1024
SAMPLE_BYTES = cost_model.SAMPLE_BYTES
INCOMPRESSIBLE_RATIO = 0.97  # a sample that compresses less than this is treated as already compressed

# Keys of the table hints the selector reads.
SELECTOR_KEYS = ("json_bytes", "parquet_bytes", "parquet_stream_first_chunk_bytes", "arrow_ipc_bytes",
                 "arrow_ipc_stream_first_chunk_bytes")


def estimate_json_bytes(df: pd.DataFrame) -> int:
    """About len(json.dumps(df.to_dict(orient="records"))), from a width per dtype; string columns are measured."""
    n_rows = len(df)
    if n_rows == 0:
        return 2  # "[]"
    per_record_overhead = 2  # "{}"
    record_value_bytes = 0
    for col in df.columns:
        per_record_overhead += len(str(col)) + 4  # "key":<value>,
        dtype = df[col].dtype
        if pd.api.types.is_bool_dtype(dtype):
            record_value_bytes += JSON_BOOL_VALUE_WIDTH
        elif pd.api.types.is_integer_dtype(dtype):
            record_value_bytes += JSON_INT_VALUE_WIDTH
        elif pd.api.types.is_float_dtype(dtype):
            record_value_bytes += JSON_FLOAT_VALUE_WIDTH
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            record_value_bytes += JSON_DATETIME_VALUE_WIDTH
        else:
            try:
                col_chars = int(df[col].astype(str).str.len().sum())
                record_value_bytes += col_chars // max(1, n_rows) + 2
            except (TypeError, ValueError):
                record_value_bytes += JSON_DEFAULT_VALUE_WIDTH
    per_record = per_record_overhead + record_value_bytes
    return 2 + n_rows * per_record + max(0, n_rows - 1)  # brackets, records, and the commas between them


def measure_json_bytes(df: pd.DataFrame) -> int:
    """Exact JSON size for small tables, the estimate for larger ones."""
    if len(df) * len(df.columns) <= SMALL_PAYLOAD_CELLS:
        return len(json.dumps(df.to_dict(orient="records"), default=str).encode("utf-8"))
    return estimate_json_bytes(df)


def table_hints(
    df: pd.DataFrame,
    *,
    rows_per_chunk: int,
    comp: str,
    enc_strat: str,
    ipc_comp: str,
    table: Optional[pa.Table] = None,
) -> Dict[str, Any]:
    """Size hints of a table. When the JSON is at or below the inline cutoff the other arms are not encoded: their sizes
    are placeholders large enough that the selector picks JSON."""
    n_rows = len(df)
    n_cols = len(df.columns)
    json_bytes = measure_json_bytes(df)

    if json_bytes <= inline_cutoff_bytes():
        placeholder = max(json_bytes * 64, 1 << 30)
        return {
            "resolved_n_rows": n_rows,
            "resolved_n_cols": n_cols,
            "json_bytes": int(json_bytes),
            "parquet_bytes": int(placeholder),
            "parquet_stream_first_chunk_bytes": int(placeholder),
            "arrow_ipc_bytes": int(placeholder),
            "arrow_ipc_stream_first_chunk_bytes": int(placeholder),
            "small_payload_skip_large_formats": True,
        }

    if table is None:
        table = pa.Table.from_pandas(df, preserve_index=False)
    first_chunk_rows = min(rows_per_chunk, n_rows)
    k = size_predictor.sample_rows()
    if 0 < k < n_rows:
        # Size every arm from a row sample; only the arm that is sent gets encoded in full.
        encoders = {"parquet": lambda t: arms.encode_parquet(t, comp, None, enc_strat),
                    "arrow_ipc": lambda t: arms.encode_arrow_ipc(t, ipc_comp)}
        if settings.text_arms_enabled() and inline_cutoff_bytes() < json_bytes <= settings.text_arms_max_json_bytes():
            encoders["json_zstd"] = lambda t: arms.encode_table_text(t, "json", "zstd", 3)[0]
        fitted = size_predictor.fit(table, encoders, k)
        sampled = {
            "resolved_n_rows": n_rows,
            "resolved_n_cols": n_cols,
            "json_bytes": int(json_bytes),
            "parquet_bytes": fitted["parquet"].bytes_at(n_rows),
            "parquet_stream_first_chunk_bytes": fitted["parquet"].bytes_at(first_chunk_rows),
            "arrow_ipc_bytes": fitted["arrow_ipc"].bytes_at(n_rows),
            "arrow_ipc_stream_first_chunk_bytes": fitted["arrow_ipc"].bytes_at(first_chunk_rows),
            "sampled_rows": k,
            # No arm has a body yet, so whichever is chosen still has to be encoded: the delivery cost model counts it.
            "encode_s": {f"{arm}_blob": fit.encode_s_at(n_rows) for arm, fit in fitted.items()},
        }
        if "json_zstd" in fitted:
            sampled["json_zstd_bytes"] = fitted["json_zstd"].bytes_at(n_rows)
        return sampled

    parquet_bytes = len(arms.encode_parquet(table, comp, None, enc_strat))
    arrow_ipc_bytes = len(arms.encode_arrow_ipc(table, ipc_comp))
    if first_chunk_rows > 0:
        chunk = table.slice(0, first_chunk_rows)
        parquet_first_chunk = len(arms.encode_parquet(chunk, comp, None, enc_strat))
        ipc_first_chunk = len(arms.encode_arrow_ipc(chunk, ipc_comp))
    else:
        parquet_first_chunk = ipc_first_chunk = 0
    return {
        "resolved_n_rows": n_rows,
        "resolved_n_cols": n_cols,
        "json_bytes": int(json_bytes),
        "parquet_bytes": int(parquet_bytes),
        "parquet_stream_first_chunk_bytes": int(parquet_first_chunk),
        "arrow_ipc_bytes": int(arrow_ipc_bytes),
        "arrow_ipc_stream_first_chunk_bytes": int(ipc_first_chunk),
    }


def stored_hints(hints: Dict[str, Any], *, rows_per_chunk: int, comp: str, enc_strat: str, ipc_comp: str) -> Dict[str, Any]:
    """Hints as kept on a ResultConfig, with the settings they were computed for."""
    return {"rows_per_chunk": int(rows_per_chunk), "parquet_compression": comp, "parquet_encoding_strategy": enc_strat,
            "arrow_ipc_compression": ipc_comp, "hints": hints}


def _stored_hints_match(stored: Optional[Dict[str, Any]], *, rows_per_chunk: int, comp: str, enc_strat: str,
                        ipc_comp: str, n_rows: int) -> bool:
    """Whether hints stored at registration answer this request. rows_per_chunk matters only through the first chunk,
    min(rows_per_chunk, n_rows)."""
    if not isinstance(stored, dict) or not isinstance(stored.get("hints"), dict):
        return False
    if (stored.get("parquet_compression") != comp or stored.get("parquet_encoding_strategy") != enc_strat
            or stored.get("arrow_ipc_compression") != ipc_comp):
        return False
    n_rows = max(1, int(n_rows))
    return min(int(stored.get("rows_per_chunk") or 0), n_rows) == min(int(rows_per_chunk), n_rows)


def registered_table_hints(result_id: Optional[str], *, rows_per_chunk: int, comp: str, enc_strat: str,
                           ipc_comp: str) -> Dict[str, Any]:
    """Size hints of a registered table: the ones stored at registration, or computed when the request asks for a codec
    or rows_per_chunk other than the default."""
    config = results.get(result_id)
    request = dict(rows_per_chunk=rows_per_chunk, comp=comp, enc_strat=enc_strat, ipc_comp=ipc_comp)
    if _stored_hints_match(config.cached_hints, n_rows=int(config.n_rows), **request):
        return config.cached_hints["hints"]
    computed = table_hints(results.resolve_dataframe(config), **request)
    if config.cached_hints is None:
        config.cached_hints = stored_hints(computed, **request)
    return computed


def bytes_hints(config: ResultConfig, result_id: str, cost_aware_mbps: float = 0.0) -> Dict[str, Any]:
    """Size of every arm for text or other bytes.

    With cost_aware_mbps > 0 (FORMAT_COST_AWARE=1, min_latency, known link speed) the sizes are estimates from a sample,
    nothing is compressed or written, and the hints carry per-arm compute times; see cost_model.py.

    Otherwise the sizes are exact. For payloads over 1 MB the first 256 KB is compressed first; if it barely shrinks
    (images, audio and other compressed media) the codec arms are left out so raw wins.
    """
    raw_bytes = config.raw_path.stat().st_size
    hints: Dict[str, Any] = {
        "raw_bytes": int(raw_bytes),
        "gzip_bytes": None,
        "zstd_bytes": None,
        "brotli_bytes": None,
        "text_inline_bytes": int(raw_bytes) if raw_bytes <= settings.MAX_INLINE_TEXT_BYTES else None,
        "already_compressed": False,
    }
    if cost_aware_mbps > 0:
        if raw_bytes <= inline_cutoff_bytes():  # the selector returns tiny text inline without looking at sizes
            return hints

        def read_sample() -> bytes:
            with open(config.raw_path, "rb") as f:
                return f.read(cost_model.SAMPLE_BYTES)

        hints.update(cost_model.estimate_hints(read_sample, raw_bytes, cost_aware_mbps))
        return hints
    if raw_bytes > SAMPLE_CHECK_ABOVE:
        with open(config.raw_path, "rb") as f:
            sample = f.read(SAMPLE_BYTES)
        if len(arms.encode_raw(sample, "zstd", 1)) > INCOMPRESSIBLE_RATIO * len(sample):
            hints["already_compressed"] = True
            return hints
    hints["gzip_bytes"] = len(results.raw_gzip_blob(config, result_id))
    for arm, (_, _, _, key) in results.RAW_BYTE_CODECS.items():
        hints[key] = len(results.raw_codec_blob(config, result_id, arm))
    return hints
