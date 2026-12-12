"""The HTTP data plane: the bytes behind each descriptor, and the routes that register results.

`GET /data/{handle}` serves any handle by the arm it was minted for. The per-arm routes (`/blobs`, `/ipc-blobs`,
`/streams`, `/ipc-streams`, `/raw*`) serve the same bytes. `POST /materialized` registers a Parquet file and
`POST /materialized-raw` any other bytes.
"""

from __future__ import annotations

import hashlib
import json
import re
from io import BytesIO
from typing import Dict, Optional

import pyarrow as pa
import pyarrow.parquet as pq
from starlette.responses import Response, StreamingResponse
from starlette.routing import Route

import arms
import registration
import results
import settings
from arms import REGISTRY
from results import ResultConfig


def _error(message: str, status_code: int) -> Response:
    return Response(content=json.dumps({"error": message}), media_type="application/json", status_code=status_code)


def _not_found() -> Response:
    return _error("unknown result_id", 404)


def _registered(request, key: str = "result_id") -> Optional[ResultConfig]:
    return results.RESULT_REGISTRY.get(request.path_params[key])


def with_ranges(request, data: bytes, media_type: str, headers: Dict[str, str], handle: str) -> Response:
    """200 with the whole payload, 304 if `If-None-Match` names its ETag, or 206 with the slice a single
    `Range: bytes=a-b` header asks for."""
    # The bytes behind a handle never change, so the handle and the length identify them without hashing every response.
    etag = f'"{handle}-{len(data)}"'
    headers = {**headers, "Accept-Ranges": "bytes", "ETag": etag}
    candidates = [t.strip() for t in request.headers.get("if-none-match", "").split(",")]
    if etag in candidates or "*" in candidates:  # the client already holds exactly these bytes
        return Response(status_code=304, headers={"ETag": etag})
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", request.headers.get("range", "").strip())
    if not match or match.group(1) == match.group(2) == "":
        return Response(content=data, media_type=media_type, headers=headers)
    total = len(data)
    if match.group(1) == "":  # suffix range: the last N bytes
        start, end = max(0, total - int(match.group(2))), total - 1
    else:
        start = int(match.group(1))
        end = min(int(match.group(2)), total - 1) if match.group(2) else total - 1
    if start >= total or start > end:
        return Response(status_code=416, headers={**headers, "Content-Range": f"bytes */{total}"})
    return Response(content=data[start:end + 1], status_code=206, media_type=media_type,
                    headers={**headers, "Content-Range": f"bytes {start}-{end}/{total}"})


def _table_headers(config: ResultConfig) -> Dict[str, str]:
    return {"X-Table-Rows": str(config.n_rows), "X-Table-Cols": str(config.n_cols)}


# ----- Tables ------------------------------------------------------------------------------------------------------


async def parquet_blob_endpoint(request) -> Response:
    config = _registered(request)
    if config is None:
        return _not_found()
    comp, strategy = results.parquet_settings(config)
    headers = {**_table_headers(config), "X-Parquet-Compression": comp, "X-Parquet-Encoding-Strategy": strategy}
    handle = request.path_params["result_id"]
    return with_ranges(request, results.parquet_blob_data(config, handle), "application/octet-stream", headers, handle)


async def ipc_blob_endpoint(request) -> Response:
    config = _registered(request)
    if config is None:
        return _not_found()
    codec = results.ipc_codec(config.ipc_compression)
    headers = {**_table_headers(config), "X-IPC-Compression": codec}
    handle = request.path_params["result_id"]
    return with_ranges(request, results.ipc_blob_data(config, handle), "application/vnd.apache.arrow.file", headers, handle)


def parquet_chunks(config: ResultConfig):
    """Length-prefixed Parquet files of `rows_per_chunk` rows each: [8-byte big-endian length][Parquet bytes]."""
    comp, strategy = results.parquet_settings(config)
    table = results.resolve_arrow_table(config)
    # The per-column encodings are derived once from the whole table; deriving them for every chunk cost about 90 ms per
    # 8K-row chunk of a 34-column table.
    params = arms.encoding_params(table, strategy)
    for offset in range(0, table.num_rows, config.rows_per_chunk):
        chunk = arms.encode_parquet(table.slice(offset, config.rows_per_chunk), comp, None, strategy, params)
        yield len(chunk).to_bytes(8, byteorder="big") + chunk


def ipc_chunks(config: ResultConfig):
    """Length-prefixed Arrow IPC files, framed like `parquet_chunks`."""
    codec = results.ipc_codec(config.ipc_compression)
    table = results.resolve_arrow_table(config)
    for offset in range(0, table.num_rows, config.rows_per_chunk):
        chunk = arms.encode_arrow_ipc(table.slice(offset, config.rows_per_chunk), codec)
        yield len(chunk).to_bytes(8, byteorder="big") + chunk


def _stream_endpoint(chunks, codec_header):
    async def endpoint(request) -> StreamingResponse:
        config = _registered(request)
        if config is None:
            return StreamingResponse(iter([_not_found().body]), status_code=404, media_type="application/json")
        headers = {**_table_headers(config), "X-Rows-Per-Chunk": str(config.rows_per_chunk or 0), **codec_header(config)}
        return StreamingResponse(chunks(config), media_type="application/octet-stream", headers=headers)

    return endpoint


parquet_stream_endpoint = _stream_endpoint(parquet_chunks, lambda config: {})
ipc_stream_endpoint = _stream_endpoint(
    ipc_chunks, lambda config: {"X-IPC-Compression": config.ipc_compression or settings.arrow_ipc_compression()})


# ----- Text and other bytes ----------------------------------------------------------------------------------------


def _raw_config(request):
    """The registered byte payload behind a request, or the error response for it."""
    config = _registered(request)
    if config is None:
        return _not_found()
    if config.payload_kind != "unstructured" or config.raw_path is None:
        return _error("result_id is not unstructured", 400)
    return config


async def raw_blob_endpoint(request) -> Response:
    config = _raw_config(request)
    if isinstance(config, Response):
        return config
    handle = request.path_params["result_id"]
    return with_ranges(request, config.raw_path.read_bytes(), config.raw_mime_type or "application/octet-stream", {}, handle)


async def raw_gzip_blob_endpoint(request) -> Response:
    """Sent with Content-Encoding: gzip, so HTTP clients decode it themselves."""
    config = _raw_config(request)
    if isinstance(config, Response):
        return config
    body = results.raw_gzip_blob(config, request.path_params["result_id"])
    return Response(content=body, media_type=config.raw_mime_type or "application/octet-stream",
                    headers={"Content-Encoding": "gzip"})


def raw_codec_endpoint(arm: str):
    """Endpoint for the zstd and brotli arms: no Content-Encoding; the codec and the size travel in headers."""
    codec = results.RAW_BYTE_CODECS[arm][0]

    async def endpoint(request) -> Response:
        config = _raw_config(request)
        if isinstance(config, Response):
            return config
        body = results.raw_codec_blob(config, request.path_params["result_id"], arm)
        return Response(content=body, media_type="application/octet-stream", headers={
            "X-Payload-Codec": codec,
            "X-Uncompressed-Bytes": str(config.raw_path.stat().st_size),
            "X-Original-Content-Type": config.raw_mime_type or "application/octet-stream",
        })

    return endpoint


# ----- Any handle --------------------------------------------------------------------------------------------------

ARM_ENDPOINTS = {
    "parquet_blob": parquet_blob_endpoint,
    "parquet_stream": parquet_stream_endpoint,
    "arrow_ipc_blob": ipc_blob_endpoint,
    "arrow_ipc_stream": ipc_stream_endpoint,
    "raw_blob": raw_blob_endpoint,
    "gzip_blob": raw_gzip_blob_endpoint,
    "zstd_blob": raw_codec_endpoint("zstd_blob"),
    "brotli_blob": raw_codec_endpoint("brotli_blob"),
}


def _serve_table_codec_arm(config: ResultConfig, spec: arms.ArmSpec) -> Response:
    """A registered table under one of the codec arms the selector does not choose, or as compressed JSON."""
    table = results.resolve_arrow_table(config)
    headers = _table_headers(config)
    media_type = spec.mime_type
    if spec.container == "parquet":
        data = arms.encode_parquet(table, spec.codec, spec.level, config.encoding_strategy or settings.encoding_strategy())
    elif spec.container == "json":
        if spec.name == "json_zstd_blob" and config.cached_text_body is not None:
            data, raw_bytes = config.cached_text_body
        else:
            data, raw_bytes = arms.encode_table_text(table, spec.container, spec.codec, spec.level)
        headers.update({"X-Uncompressed-Bytes": str(raw_bytes), "X-Payload-Container": spec.container})
        media_type = "application/zstd"
    else:
        data = arms.encode_arrow_ipc(table, spec.codec)
    return Response(content=data, media_type=media_type, headers=headers)


async def data_endpoint(request) -> Response:
    """One route for every minted handle: the endpoint of the arm it was minted for."""
    handle: str = request.path_params["handle"]
    config = results.RESULT_REGISTRY.get(handle)
    if config is None:
        return _not_found()
    if config.arm is None or REGISTRY.get(config.arm).transport == "inline":
        return _error("handle was not minted for a fetchable arm; use a tool to get a descriptor", 400)
    spec = REGISTRY.get(config.arm)
    endpoint = ARM_ENDPOINTS.get(spec.name)
    if endpoint is not None:
        request.scope["path_params"] = {"result_id": handle}  # the per-arm endpoints read the handle from there
        response = await endpoint(request)
    else:
        response = _serve_table_codec_arm(config, spec)
    if isinstance(response, StreamingResponse):
        return response
    response.headers["X-Payload-Codec"] = response.headers.get("X-Payload-Codec") or str(results.arm_codec(spec, config))
    if response.status_code == 200:  # the digest is of the whole payload; a 206 slice or an empty 304 has none
        response.headers["X-Content-Digest"] = hashlib.sha256(response.body).hexdigest()
    return response


async def ping_endpoint(request) -> Response:
    """An empty reply, for a client to time one round trip (see client.mcp_client.measure_rtt)."""
    return Response(status_code=204)


# ----- Registration ------------------------------------------------------------------------------------------------


async def register_parquet_endpoint(request) -> Response:
    """Register an uploaded Parquet file; returns its result id."""
    content_type = request.headers.get("content-type", "")
    if "application/octet-stream" not in content_type and "multipart" not in content_type:
        return _error("Content-Type must be application/octet-stream", 400)
    body = await request.body()
    if not body:
        return _error("empty body", 400)
    try:
        parquet_file = pq.ParquetFile(BytesIO(body))
        n_rows, n_cols = parquet_file.metadata.num_rows, parquet_file.metadata.num_columns
    except pa.ArrowException as exc:
        return _error(f"invalid Parquet file: {exc}", 400)
    if n_rows > settings.MAX_MATERIALIZED_ROWS:
        return _error(f"too many rows ({n_rows}); limit is {settings.MAX_MATERIALIZED_ROWS}", 400)
    result_id = registration.register_parquet_upload(body, parquet_file)
    return Response(content=json.dumps({"result_id": result_id, "n_rows": n_rows, "n_cols": n_cols}),
                    media_type="application/json", status_code=201)


async def register_bytes_endpoint(request) -> Response:
    """Register text or any other bytes, typed by the request's Content-Type (for example text/plain; charset=utf-8)."""
    content_type = request.headers.get("content-type", "").strip()
    body = await request.body()
    if not body:
        return _error("empty body", 400)
    mime = content_type.split(";", 1)[0].strip() if content_type else "application/octet-stream"
    charset = None
    if "charset=" in content_type.lower():
        try:
            charset = content_type.split("charset=", 1)[1].strip()
        except IndexError:  # "Charset=" in another case
            charset = None
    result_id = registration.register_bytes(body, mime or "application/octet-stream", charset)
    return Response(content=json.dumps({"result_id": result_id, "payload_kind": "unstructured", "mime_type": mime,
                                        "bytes": len(body)}),
                    media_type="application/json", status_code=201)


ROUTES = [
    Route("/ping", ping_endpoint, methods=["GET"]),
    Route("/blobs/{result_id}.parquet", parquet_blob_endpoint, methods=["GET"]),
    Route("/streams/{result_id}", parquet_stream_endpoint, methods=["GET"]),
    Route("/ipc-blobs/{result_id}.arrow", ipc_blob_endpoint, methods=["GET"]),
    Route("/ipc-streams/{result_id}", ipc_stream_endpoint, methods=["GET"]),
    Route("/data/{handle}", data_endpoint, methods=["GET"]),
    Route("/materialized", register_parquet_endpoint, methods=["POST"]),
    Route("/materialized-raw", register_bytes_endpoint, methods=["POST"]),
    Route("/raw/{result_id}", raw_blob_endpoint, methods=["GET"]),
    Route("/raw-gzip/{result_id}", raw_gzip_blob_endpoint, methods=["GET"]),
    Route("/raw-zstd/{result_id}", ARM_ENDPOINTS["zstd_blob"], methods=["GET"]),
    Route("/raw-brotli/{result_id}", ARM_ENDPOINTS["brotli_blob"], methods=["GET"]),
]
