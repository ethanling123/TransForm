"""Compression at the transport as a baseline for the gateway: every result forwarded unchanged, the MCP response body
compressed with one codec and marked with Content-Encoding, as a web server or proxy in front of an MCP server would do.

Server side: `gateway` is the gateway's app, wrapped when REPLAY_HTTP_ENCODING is gzip, zstd or br and returned as it is
otherwise.

    PYTHONPATH=. REPLAY_HTTP_ENCODING=zstd uvicorn benchmarks.gateway.http_compression:gateway --factory --app-dir python-server

Client side: `Transport` asks for that encoding, counts the response bodies as they crossed the wire and decodes them
(httpx decodes gzip itself, zstd and brotli only with extra packages; here all three go through pyarrow, as the arms do).
"""

from __future__ import annotations

import os

import httpx
import pyarrow as pa

# Content-Encoding token -> (pyarrow codec, level): zstd and brotli as the selector's blob arms, gzip at the zlib default
CODECS = {"gzip": ("gzip", 6), "zstd": ("zstd", 3), "br": ("brotli", 5)}
MINIMUM_BYTES = 500
PATH = "/gateway"
AUTO = "auto"  # the server chooses per response among the three and none; the client accepts all three
IDENTITY = "identity"  # no compression asked for: the transport only counts


def encode(body: bytes, encoding: str) -> bytes:
    codec, level = CODECS[encoding]
    return pa.Codec(codec, compression_level=level).compress(body, asbytes=True)


def decode(body: bytes, encoding: str) -> bytes:
    return pa.CompressedInputStream(pa.BufferReader(body), CODECS[encoding][0]).read()


class Compress:
    """ASGI middleware: responses under PATH of at least MINIMUM_BYTES, to a client that accepts the encoding."""

    def __init__(self, app, encoding: str):
        self.app, self.encoding = app, encoding

    async def __call__(self, scope, receive, send):
        accepted = b""
        if scope["type"] == "http" and scope["path"].startswith(PATH):
            accepted = next((value for name, value in scope["headers"] if name == b"accept-encoding"), b"")
        if self.encoding.encode() not in [token.split(b";")[0].strip() for token in accepted.split(b",")]:
            await self.app(scope, receive, send)
            return
        start, chunks = None, []

        async def buffered(message):
            nonlocal start
            if message["type"] == "http.response.start":
                start = message
                return
            chunks.append(message.get("body", b""))
            if message.get("more_body"):
                return
            body, headers = b"".join(chunks), list(start["headers"])
            if len(body) >= MINIMUM_BYTES and not any(name == b"content-encoding" for name, _ in headers):
                body = encode(body, self.encoding)
                headers = [(name, value) for name, value in headers if name != b"content-length"]
                headers += [(b"content-encoding", self.encoding.encode()), (b"content-length", str(len(body)).encode()),
                            (b"vary", b"Accept-Encoding")]
            await send({**start, "headers": headers})
            await send({"type": "http.response.body", "body": body})

        await self.app(scope, receive, buffered)


def gateway():
    if os.environ.get("REPLAY_HTTP_ENCODING", "").strip() == AUTO:
        os.environ["FORMAT_TRANSPORT_CODEC"] = AUTO  # read when the server module builds its middleware
    import gateway as transform_gateway

    encoding = os.environ.get("REPLAY_HTTP_ENCODING", "").strip()
    if not encoding or encoding == AUTO:  # auto is the server's own FORMAT_TRANSPORT_CODEC (python-server/transport_codec.py)
        return transform_gateway.app
    if encoding not in CODECS:
        raise ValueError(f"REPLAY_HTTP_ENCODING must be one of {', '.join(CODECS)}")
    return Compress(transform_gateway.app, encoding)


class Transport(httpx.AsyncBaseTransport):
    """Asks for one encoding (AUTO: any of the three; IDENTITY: none); `sizes` holds the bytes of each response body as
    it crossed the wire and `encodings` the Content-Encoding of each ('' for a body sent as it is)."""

    def __init__(self, encoding: str):
        self.accept = ", ".join(CODECS) if encoding == AUTO else encoding
        self.inner, self.sizes, self.encodings = httpx.AsyncHTTPTransport(), [], []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        request.headers["accept-encoding"] = self.accept
        response = await self.inner.handle_async_request(request)
        encoding = response.headers.get("content-encoding", "")
        if encoding not in CODECS:
            self.sizes.append(int(response.headers.get("content-length", 0)))
            self.encodings.append("")
            return response
        body = b"".join([chunk async for chunk in response.aiter_raw()])
        await response.aclose()
        self.sizes.append(len(body))
        self.encodings.append(encoding)
        headers = [(name, value) for name, value in response.headers.raw if name.lower() not in (b"content-encoding", b"content-length")]
        return httpx.Response(response.status_code, headers=headers, content=decode(body, encoding), request=request)

    async def aclose(self) -> None:
        await self.inner.aclose()
