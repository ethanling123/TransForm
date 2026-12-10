"""Content-Encoding for MCP responses, chosen per response by cost (experimental, off unless FORMAT_TRANSPORT_CODEC is set).

A tool result that stays in the reply can still be compressed where HTTP allows it: the response body, marked with
Content-Encoding, with no descriptor and no second request. FORMAT_TRANSPORT_CODEC=zstd, br or gzip compresses every
JSON response of at least MINIMUM_BYTES with that codec. FORMAT_TRANSPORT_CODEC=auto chooses per response among the
codecs the client accepts and sending the body as it is, by the same score as the cost-aware selector (cost_model.py):
compression plus decompression time plus the bytes over the link, with sizes estimated from the first 256 KB. The link
speed is the configured one or what clients reported (FORMAT_LATENCY_NETWORK_MBPS, link_estimator); with no link known,
auto takes zstd.

This module does not import ``server_app``; the server adds `Compress` to its middleware.
"""

from __future__ import annotations

import os
from typing import Iterable, Optional, Tuple

import cost_model
from format_selector import _get_network_mbps

# Content-Encoding token -> the arm of cost_model.CODECS with the same codec and level
ARMS = {"zstd": "zstd_blob", "gzip": "gzip_blob", "br": "brotli_blob"}
MINIMUM_BYTES = 500  # a fixed codec leaves smaller bodies alone; auto prices every body
AUTO_MINIMUM_BYTES = 150


def mode() -> str:
    """'' (off), 'auto', or one of the tokens of ARMS."""
    value = os.environ.get("FORMAT_TRANSPORT_CODEC", "").strip().lower()
    return value if value == "auto" or value in ARMS else ""


def choose(body: bytes, accepted: Iterable[str], mbps: float) -> Tuple[str, Optional[bytes]]:
    """(Content-Encoding token or '' for the body as it is, the compressed body when choosing already produced it)."""
    tokens = [token for token in ARMS if token in accepted]
    if not tokens or len(body) < AUTO_MINIMUM_BYTES:
        return "", None
    if mbps <= 0:
        return ("zstd", None) if "zstd" in tokens else (tokens[0], None)
    seconds_per_byte = 8.0 / (mbps * 1e6)
    raw_s = len(body) * seconds_per_byte
    compute = {token: cost_model.compute_seconds(ARMS[token], len(body)) for token in tokens}
    if raw_s <= min(compute.values()):  # nothing left to send would still not repay the cheapest codec
        return "", None
    sample = body[:cost_model.SAMPLE_BYTES]
    best, best_s, packed, fastest_s = "", raw_s, {}, None
    for token in sorted(tokens, key=compute.get):
        if fastest_s is not None and compute[token] - fastest_s[0] >= fastest_s[1]:
            continue  # slower than the fastest codec by more than that codec's whole transfer: it cannot win
        packed[token] = cost_model.CODECS[ARMS[token]][0](sample)
        transfer_s = len(packed[token]) * len(body) / len(sample) * seconds_per_byte
        if fastest_s is None:
            fastest_s = (compute[token], transfer_s)
        if compute[token] + transfer_s < best_s:
            best, best_s = token, compute[token] + transfer_s
    return best, packed.get(best) if len(sample) == len(body) else None


def _accepted(scope) -> list:
    header = next((value for name, value in scope["headers"] if name == b"accept-encoding"), b"").decode("latin-1")
    return [token.split(";")[0].strip().lower() for token in header.split(",")]


class Compress:
    """ASGI middleware: JSON responses, to a client that accepts the encoding."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        chosen = mode()
        accepted = _accepted(scope) if scope["type"] == "http" and chosen else []
        if not any(token in ARMS for token in accepted) or (chosen != "auto" and chosen not in accepted):
            await self.app(scope, receive, send)
            return
        start, chunks, passing = None, [], False

        async def buffered(message):
            nonlocal start, passing
            if passing:
                await send(message)
                return
            if message["type"] == "http.response.start":
                headers = dict(message["headers"])
                if not headers.get(b"content-type", b"").startswith(b"application/json") or b"content-encoding" in headers:
                    passing = True  # the data plane's blobs and streams go out as they are
                    await send(message)
                    return
                start = message
                return
            chunks.append(message.get("body", b""))
            if message.get("more_body"):
                return
            body, headers = b"".join(chunks), list(start["headers"])
            if chosen == "auto":
                encoding, packed = choose(body, accepted, _get_network_mbps())
            else:
                encoding, packed = (chosen, None) if len(body) >= MINIMUM_BYTES else ("", None)
            if encoding:
                body = packed if packed is not None else cost_model.CODECS[ARMS[encoding]][0](body)
                headers = [(name, value) for name, value in headers if name != b"content-length"]
                headers += [(b"content-encoding", encoding.encode()), (b"content-length", str(len(body)).encode()),
                            (b"vary", b"Accept-Encoding")]
            await send({**start, "headers": headers})
            await send({"type": "http.response.body", "body": body})

        await self.app(scope, receive, buffered)
