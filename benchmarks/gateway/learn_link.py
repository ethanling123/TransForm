"""Teach the server its link before a replay, as a client would over its first downloads: a few round-trip times
measured on the data plane and a few timed downloads of a probe, each reported through `record_format_outcome`. With
FORMAT_LEARN_LINK=1 and no link configured, the server then plans with what it learned (python-server/link_estimator.py).
"""

from __future__ import annotations

import os
import time
from urllib.parse import urlsplit

from client import mcp_client

PROBE_BYTES = 1_000_000
SAMPLES = 3


async def teach(gateway_url: str, http) -> dict:
    """Returns the server's estimates after the last report: {link_mbps_estimate, link_rtt_ms_estimate}."""
    parts = urlsplit(gateway_url)
    origin = f"{parts.scheme}://{parts.netloc}"
    probe = await mcp_client.register_materialized_raw(http, os.urandom(PROBE_BYTES), base_url=origin)
    estimate = {}
    async with mcp_client.connect(origin + "/mcp/mcp") as (session, _):
        for _ in range(SAMPLES):
            rtt = await mcp_client.measure_rtt(http, base_url=origin)
            started = time.perf_counter()
            body = await mcp_client.fetch_blob(http, f"{origin}/raw/{probe['result_id']}")
            seconds = time.perf_counter() - started
            # the download's own round trip is not transfer time
            estimate = await mcp_client.call_record_format_outcome(
                session, 0, 0, optimization_target="min_latency", format_used="raw_blob", bytes=len(body),
                latency_s=max(seconds - rtt, 1e-6), rtt_s=rtt)
    return estimate
