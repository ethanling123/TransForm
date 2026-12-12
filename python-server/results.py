"""Registered results: the registry, the in-memory payload cache, and the bytes behind each handle.

A result is registered once (a query result, an uploaded Parquet file, a raw payload) and gets a result id. Every
descriptor a tool returns mints a new handle that points at the same data with the arm it was minted for; the data plane
serves that handle. The decoded table and the encoded blobs of a registered result are kept in memory up to
RESULT_CACHE_MAX_BYTES, the least recently used first to go.
"""

from __future__ import annotations

import gzip
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pyarrow as pa

import arms
import settings


@dataclass
class ResultConfig:
    """A registered result, or a handle minted for one of its arms."""

    n_rows: int
    n_cols: int
    payload_kind: str = "tabular"  # "tabular" | "unstructured"
    arm: Optional[str] = None  # arm this handle was minted for (see arms.REGISTRY); None for registered results
    rows_per_chunk: int | None = None
    compression: str | None = None
    encoding_strategy: str | None = None
    ipc_compression: str | None = None
    materialized_path: Path | None = None
    raw_path: Path | None = None
    raw_mime_type: str | None = None
    raw_charset: str | None = None
    raw_gzip_path: Path | None = None
    # Compressed copies for the zstd/brotli arms, keyed by arm name (shared with derived handles).
    raw_codec_paths: Dict[str, Path] = field(default_factory=dict)
    # Size hints computed at registration for the default codecs and rows_per_chunk, stored with the
    # settings they were computed for so that a request with other settings computes its own.
    cached_hints: Optional[Dict[str, Any]] = None
    # Payload cache, filled at registration while the body is in memory. Bounded by RESULT_CACHE_MAX_BYTES.
    cached_dataframe: Optional[pd.DataFrame] = None
    cached_arrow_table: Optional[pa.Table] = None
    cached_json_records: Optional[List[Dict[str, Any]]] = None
    cached_parquet_blob_bytes: Optional[bytes] = None
    cached_arrow_ipc_blob_bytes: Optional[bytes] = None
    # Codec the cached blob bytes were encoded under, so a request for another codec encodes its own.
    cached_parquet_codec: Optional[Tuple[str, str]] = None
    cached_arrow_ipc_codec: Optional[str] = None
    cached_text_body: Optional[Tuple[bytes, int]] = None  # json_zstd_blob body and its uncompressed size


RESULT_REGISTRY: Dict[str, ResultConfig] = {}
# Handles minted from a registered result share its cached buffers, so evicting the result releases them too.
DERIVED_BY_SOURCE: Dict[str, List[str]] = {}


def add(config: ResultConfig) -> str:
    """Register *config* under a new id."""
    result_id = str(uuid.uuid4())
    RESULT_REGISTRY[result_id] = config
    return result_id


def get(result_id: Optional[str]) -> ResultConfig:
    config = RESULT_REGISTRY.get(result_id) if result_id is not None else None
    if config is None:
        raise ValueError(f"Unknown result_id: {result_id}")
    return config


def inherit_caches(dst_id: str, src_id: Optional[str]) -> None:
    """Share a registered result's payload caches with a handle minted from it, so the data plane does not read the
    Parquet file and encode it again for every handle."""
    src = RESULT_REGISTRY.get(src_id) if src_id is not None else None
    dst = RESULT_REGISTRY.get(dst_id)
    if src is None or dst is None:
        return
    dst.cached_dataframe = src.cached_dataframe
    dst.cached_arrow_table = src.cached_arrow_table
    dst.cached_parquet_blob_bytes = src.cached_parquet_blob_bytes
    dst.cached_parquet_codec = src.cached_parquet_codec
    dst.cached_arrow_ipc_blob_bytes = src.cached_arrow_ipc_blob_bytes
    dst.cached_arrow_ipc_codec = src.cached_arrow_ipc_codec
    dst.cached_text_body = src.cached_text_body
    DERIVED_BY_SOURCE.setdefault(src_id, []).append(dst_id)


# ----- Payload cache -----------------------------------------------------------------------------------------------
# Approximate size of each registered result's buffers, most recently used last. When a registration takes the total
# over RESULT_CACHE_MAX_BYTES, the oldest entries lose their buffers; their config and size hints stay.

_PAYLOAD_SIZES: "OrderedDict[str, int]" = OrderedDict()
_payload_total = 0


def release_payload(result_id: str) -> None:
    """Drop the cached buffers of a result and of every handle minted from it; the configs and size hints stay."""
    global _payload_total
    _payload_total = max(0, _payload_total - _PAYLOAD_SIZES.pop(result_id, 0))
    for target in [RESULT_REGISTRY.get(result_id)] + [RESULT_REGISTRY.get(d) for d in DERIVED_BY_SOURCE.pop(result_id, [])]:
        if target is not None:
            target.cached_dataframe = None
            target.cached_arrow_table = None
            target.cached_json_records = None
            target.cached_parquet_blob_bytes = None
            target.cached_arrow_ipc_blob_bytes = None
            target.cached_parquet_codec = None
            target.cached_arrow_ipc_codec = None
            target.cached_text_body = None


def record_payload(result_id: str, approx_bytes: int) -> None:
    """Mark a result as the most recently used and evict the oldest ones while the cache is over its bound."""
    global _payload_total
    _payload_total -= _PAYLOAD_SIZES.pop(result_id, 0)
    _PAYLOAD_SIZES[result_id] = int(approx_bytes)
    _payload_total += int(approx_bytes)
    cap = settings.result_cache_max_bytes()
    if cap <= 0:
        return
    while _payload_total > cap and _PAYLOAD_SIZES:
        oldest_id = next(iter(_PAYLOAD_SIZES))
        if oldest_id == result_id:
            break  # the entry just added stays
        release_payload(oldest_id)


def touch_payload(result_id: str) -> None:
    if result_id in _PAYLOAD_SIZES:
        _PAYLOAD_SIZES.move_to_end(result_id)


def approx_payload_bytes(config: ResultConfig) -> int:
    n = 0
    if config.cached_dataframe is not None:
        n += int(config.cached_dataframe.memory_usage(deep=True).sum())
    if config.cached_parquet_blob_bytes is not None:
        n += len(config.cached_parquet_blob_bytes)
    if config.cached_arrow_ipc_blob_bytes is not None:
        n += len(config.cached_arrow_ipc_blob_bytes)
    records = config.cached_json_records
    if records is not None:
        n += len(records) * (len(records[0]) if records else 0) * 64  # a rough 64 bytes per cell
    return n


# ----- The data behind a handle ------------------------------------------------------------------------------------


def resolve_dataframe(config: ResultConfig) -> pd.DataFrame:
    """The DataFrame of a registered table: the one cached at registration, else read from its Parquet file."""
    if config.cached_dataframe is not None:
        return config.cached_dataframe
    if config.materialized_path is None:
        raise ValueError("result has no table behind it")
    return pd.read_parquet(config.materialized_path)


def resolve_arrow_table(config: ResultConfig) -> pa.Table:
    if config.cached_arrow_table is not None:
        return config.cached_arrow_table
    return pa.Table.from_pandas(resolve_dataframe(config), preserve_index=False)


def parquet_settings(config: ResultConfig) -> Tuple[str, str]:
    """(codec, encoding strategy) of a Parquet handle; unset fields follow the process defaults."""
    return config.compression or settings.parquet_compression(), config.encoding_strategy or settings.encoding_strategy()


def ipc_codec(codec: Optional[str]) -> str:
    """An Arrow IPC codec as the server applies it: unset follows the process default, an unknown one is none."""
    codec = codec or settings.arrow_ipc_compression()
    return codec if codec in settings.ARROW_IPC_COMPRESSIONS else "none"


def parquet_blob_data(config: ResultConfig, result_id: str) -> bytes:
    comp, strategy = parquet_settings(config)
    if config.cached_parquet_blob_bytes is not None and config.cached_parquet_codec == (comp, strategy):
        touch_payload(result_id)
        return config.cached_parquet_blob_bytes
    return arms.encode_parquet(resolve_arrow_table(config), comp, None, strategy)


def ipc_blob_data(config: ResultConfig, result_id: str) -> bytes:
    codec = ipc_codec(config.ipc_compression)
    if config.cached_arrow_ipc_blob_bytes is not None and config.cached_arrow_ipc_codec == codec:
        touch_payload(result_id)
        return config.cached_arrow_ipc_blob_bytes
    return arms.encode_arrow_ipc(resolve_arrow_table(config), codec)


def arm_codec(spec: arms.ArmSpec, config: ResultConfig) -> Optional[str]:
    """Codec a handle's bytes are encoded with; arms that follow the process default read it from the config."""
    if spec.codec is not None:
        return spec.codec
    if spec.container == "parquet":
        return config.compression or settings.parquet_compression()
    if spec.container == "arrow_ipc":
        return config.ipc_compression or settings.arrow_ipc_compression()
    return None


def cached_blob(spec: arms.ArmSpec, config: ResultConfig) -> Optional[bytes]:
    """The encoded bytes of a blob handle if registration already produced them."""
    if spec.name == "parquet_blob" and config.cached_parquet_codec == parquet_settings(config):
        return config.cached_parquet_blob_bytes
    if spec.name == "arrow_ipc_blob" and config.cached_arrow_ipc_codec == arm_codec(spec, config):
        return config.cached_arrow_ipc_blob_bytes
    return None


# ----- Text and other bytes ----------------------------------------------------------------------------------------
# The zstd and brotli arms carry no Content-Encoding header, so a client without those libraries is not surprised by
# automatic decoding; the codec and the uncompressed size travel in headers and in the descriptor.
# arm -> (pyarrow codec, level, route, hint key)
RAW_BYTE_CODECS: Dict[str, Tuple[str, int, str, str]] = {
    "zstd_blob": ("zstd", 3, "raw-zstd", "zstd_bytes"),
    "brotli_blob": ("brotli", 5, "raw-brotli", "brotli_bytes"),
}
# Route of each byte arm on the data plane.
RAW_ROUTES = {"raw_blob": "raw", "gzip_blob": "raw-gzip", "zstd_blob": "raw-zstd", "brotli_blob": "raw-brotli"}


def raw_gzip_blob(config: ResultConfig, result_id: str) -> bytes:
    if config.raw_gzip_path is None or not config.raw_gzip_path.is_file():
        settings.MATERIALIZED_RAW_DIR.mkdir(parents=True, exist_ok=True)
        path = settings.MATERIALIZED_RAW_DIR / f"{result_id}.bin.gz"
        path.write_bytes(gzip.compress(config.raw_path.read_bytes()))
        config.raw_gzip_path = path
    return config.raw_gzip_path.read_bytes()


def raw_codec_blob(config: ResultConfig, result_id: str, arm: str) -> bytes:
    """Compressed payload for a byte-codec arm, cached on disk beside the raw file."""
    codec, level, _, _ = RAW_BYTE_CODECS[arm]
    path = config.raw_codec_paths.get(arm)
    if path is None or not path.is_file():
        settings.MATERIALIZED_RAW_DIR.mkdir(parents=True, exist_ok=True)
        path = settings.MATERIALIZED_RAW_DIR / f"{result_id}.{codec}"
        path.write_bytes(arms.encode_raw(config.raw_path.read_bytes(), codec, level))
        config.raw_codec_paths[arm] = path
    return path.read_bytes()
