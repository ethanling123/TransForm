"""Content-Encoding chosen by cost for MCP responses (FORMAT_TRANSPORT_CODEC).

Run from python-server/:  .venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pyarrow as pa  # noqa: E402

import transport_codec  # noqa: E402

ALL = ("zstd", "br", "gzip")
_RNG = random.Random(1)
_WORDS = ["".join(_RNG.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(_RNG.randint(3, 9))) for _ in range(3000)]
# prose-like records: brotli comes out a few percent smaller than zstd, which is what a slow link pays for
TEXT = json.dumps([{"id": i, "title": " ".join(_RNG.choice(_WORDS) for _ in range(8)), "score": _RNG.random()}
                   for i in range(2000)]).encode()
NOISE = random.Random(3).randbytes(200_000)


def _decoded(body: bytes, encoding: str) -> bytes:
    codec = {"zstd": "zstd", "br": "brotli", "gzip": "gzip"}[encoding]
    return pa.CompressedInputStream(pa.BufferReader(body), codec).read()


class Choose(unittest.TestCase):
    def test_fast_link_takes_the_fast_codec_or_none(self):
        self.assertIn(transport_codec.choose(TEXT, ALL, 1000.0)[0], ("", "zstd"))

    def test_slow_link_takes_the_smallest(self):
        self.assertEqual(transport_codec.choose(TEXT, ALL, 1.0)[0], "br")

    def test_nothing_that_does_not_shrink(self):
        self.assertEqual(transport_codec.choose(NOISE, ALL, 10.0)[0], "")

    def test_only_what_the_client_accepts(self):
        self.assertEqual(transport_codec.choose(TEXT, ("gzip",), 1.0)[0], "gzip")
        self.assertEqual(transport_codec.choose(TEXT, ("identity",), 1.0), ("", None))

    def test_unknown_link_takes_zstd(self):
        self.assertEqual(transport_codec.choose(TEXT, ALL, 0.0)[0], "zstd")

    def test_small_body_is_left_alone(self):
        self.assertEqual(transport_codec.choose(b"x" * 100, ALL, 1.0), ("", None))

    def test_compressed_body_comes_back_when_the_sample_was_the_body(self):
        encoding, packed = transport_codec.choose(TEXT, ALL, 1.0)
        self.assertEqual(_decoded(packed, encoding), TEXT)


class Middleware(unittest.TestCase):
    def call(self, body: bytes, accept: str, content_type: bytes = b"application/json", **env):
        async def app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200,
                        "headers": [(b"content-type", content_type), (b"content-length", str(len(body)).encode())]})
            await send({"type": "http.response.body", "body": body})

        sent = []

        async def send(message):
            sent.append(message)

        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            scope = {"type": "http", "path": "/mcp/mcp", "headers": [(b"accept-encoding", accept.encode())]}
            asyncio.run(transport_codec.Compress(app)(scope, None, send))
        finally:
            for k, v in saved.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        headers = dict(sent[0]["headers"])
        return headers, b"".join(m.get("body", b"") for m in sent[1:])

    def test_fixed_codec(self):
        headers, body = self.call(TEXT, "zstd", FORMAT_TRANSPORT_CODEC="zstd")
        self.assertEqual(headers[b"content-encoding"], b"zstd")
        self.assertEqual(int(headers[b"content-length"]), len(body))
        self.assertEqual(_decoded(body, "zstd"), TEXT)

    def test_auto_follows_the_link(self):
        headers, body = self.call(TEXT, "zstd, br, gzip", FORMAT_TRANSPORT_CODEC="auto", FORMAT_LATENCY_NETWORK_MBPS="1")
        self.assertEqual(headers[b"content-encoding"], b"br")
        self.assertEqual(_decoded(body, "br"), TEXT)

    def test_client_that_does_not_accept(self):
        headers, body = self.call(TEXT, "identity", FORMAT_TRANSPORT_CODEC="zstd")
        self.assertNotIn(b"content-encoding", headers)
        self.assertEqual(body, TEXT)

    def test_other_content_types_pass(self):
        headers, body = self.call(TEXT, "zstd", content_type=b"application/octet-stream", FORMAT_TRANSPORT_CODEC="zstd")
        self.assertNotIn(b"content-encoding", headers)
        self.assertEqual(body, TEXT)

    def test_off(self):
        headers, body = self.call(TEXT, "zstd", FORMAT_TRANSPORT_CODEC="")
        self.assertEqual(body, TEXT)


if __name__ == "__main__":
    unittest.main()
