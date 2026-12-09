"""The delivery cost model: inline, inline in _meta, link and stream priced as options of one choice.

Run from python-server/:  .venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

_SCRATCH = tempfile.mkdtemp(prefix="transform-test-")
os.environ.setdefault("TRANSFORM_SCRATCH_DIR", _SCRATCH)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(_SCRATCH)

import asyncio  # noqa: E402
import base64  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402

import httpx  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import delivery_cost as D  # noqa: E402
import server_app as S  # noqa: E402
import shared  # noqa: E402
from client import mcp_client  # noqa: E402
from format_selector import OptimizationTarget as T  # noqa: E402

FLAGS = ("FORMAT_DELIVERY_INLINE_MAX_BYTES", "FORMAT_DELIVERY_INLINE_JSON_NS_PER_BYTE", "FORMAT_DELIVERY_INLINE_META_NS_PER_BYTE",
         "FORMAT_DELIVERY_INLINE_TEXT_NS_PER_BYTE")
WAN = {"mbps": 50.0, "rtt_s": 0.080}
LAN = {"mbps": 1000.0, "rtt_s": 0.002}


def hints(json_bytes, parquet, ipc, json_zstd=None, first_chunks=None, chunk_rows=None):
    h = {"json_bytes": json_bytes, "parquet_bytes": parquet, "arrow_ipc_bytes": ipc}
    if json_zstd is not None:
        h["json_zstd_bytes"] = json_zstd
    if first_chunks:
        h.update(parquet_stream_first_chunk_bytes=first_chunks[0], arrow_ipc_stream_first_chunk_bytes=first_chunks[1], stream_chunk_rows=chunk_rows)
    return h


class DeliveryCost(unittest.TestCase):
    def setUp(self):
        saved = {k: os.environ.pop(k, None) for k in FLAGS}
        self.addCleanup(lambda: [os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v) for k, v in saved.items()])

    def pick(self, target, h, link, n_rows=0):
        o = D.choose(target, h, link["mbps"], link["rtt_s"], n_rows)
        return (o.arm, o.transport)

    def test_a_result_over_the_old_cutoff_stays_inline_when_the_round_trip_costs_more_than_its_bytes(self):
        # 13 KB of JSON against a 4.5 KB blob: 80 ms of round trip against about 3 ms of extra transfer and JSON work
        self.assertEqual(self.pick(T.MIN_LATENCY, hints(12_965, 4_489, 4_634, 3_999), WAN)[1][:6], "inline")

    def test_on_a_fast_link_only_a_large_result_goes_out_as_a_link(self):
        self.assertEqual(self.pick(T.MIN_LATENCY, hints(841_769, 149_614, 191_490, 247_629), LAN)[1], "inline_meta")
        self.assertEqual(self.pick(T.MIN_LATENCY, hints(3_386_052, 588_206, 777_842), LAN)[1], "link")

    def test_inline_gives_way_as_the_result_grows_on_a_slow_link(self):
        transports = [self.pick(T.MIN_LATENCY, hints(130 * n, 23 * n, 30 * n, 39 * n), WAN)[1] for n in (100, 1_000, 10_000, 100_000)]
        self.assertEqual(transports[0][:6], "inline")
        self.assertEqual(transports[-1], "link")
        self.assertEqual(transports, sorted(transports, key=lambda t: t == "link"), "once a link wins it keeps winning")

    def test_a_blob_in_meta_beats_inline_json_when_the_blob_is_much_smaller(self):
        self.assertEqual(self.pick(T.MIN_LATENCY, hints(200_000, 20_000, 25_000), WAN), ("parquet_blob", "inline_meta"))

    def test_min_bytes_charges_a_link_for_its_descriptor(self):
        self.assertEqual(self.pick(T.MIN_BYTES, hints(1_500, 1_200, 1_300, 900), WAN), ("json", "inline"))
        self.assertEqual(self.pick(T.MIN_BYTES, hints(4_000, 2_500, 2_600, 1_200), WAN), ("json_zstd_blob", "link"))

    def test_min_bytes_needs_no_link_estimate(self):
        o = D.choose(T.MIN_BYTES, hints(50_000, 9_000, 12_000, 7_000), 0.0, 0.0)
        self.assertEqual((o.arm, o.transport), ("json_zstd_blob", "link"))

    def test_a_time_target_without_a_link_estimate_declines(self):
        self.assertIsNone(D.choose(T.MIN_LATENCY, hints(50_000, 9_000, 12_000), 0.0, 0.080))
        self.assertIsNone(D.choose(T.MIN_TIME_TO_FIRST_ROWS, hints(50_000, 9_000, 12_000), 50.0, 0.0))

    def test_first_rows_prefers_a_stream_for_a_table_of_many_chunks_on_a_slow_link(self):
        h = hints(130_000_000, 23_000_000, 30_000_000, first_chunks=(190_000, 250_000), chunk_rows=8_192)
        self.assertEqual(self.pick(T.MIN_TIME_TO_FIRST_ROWS, h, WAN, n_rows=1_000_000)[1], "stream")
        self.assertEqual(self.pick(T.MIN_LATENCY, h, WAN, n_rows=1_000_000)[1], "link")

    def test_a_table_of_one_chunk_has_no_stream_option(self):
        h = hints(130_000, 23_000, 30_000, first_chunks=(23_000, 30_000), chunk_rows=1_000)
        self.assertNotIn("stream", {o.transport for o in D.options(h, 50.0, 0.08, n_rows=1_000)})

    def test_nothing_larger_than_the_cap_is_inlined(self):
        os.environ["FORMAT_DELIVERY_INLINE_MAX_BYTES"] = "10000"
        transports = {(o.arm, o.transport) for o in D.options(hints(12_965, 4_489, 9_000), 50.0, 0.08)}
        self.assertNotIn(("json", "inline"), transports)
        self.assertIn(("parquet_blob", "inline_meta"), transports)
        self.assertNotIn(("arrow_ipc_blob", "inline_meta"), transports)

    def test_encode_time_counts_against_an_arm(self):
        h = {**hints(2_000_000, 300_000, 310_000), "encode_s": {"parquet_blob": 0.5}}
        self.assertEqual(self.pick(T.MIN_LATENCY, h, LAN)[0], "arrow_ipc_blob")


def text_hints(raw, zstd=None, gzip=None, brotli=None, is_text=True, compute_s=None):
    h = {"raw_bytes": raw, "zstd_bytes": zstd, "gzip_bytes": gzip, "brotli_bytes": brotli, "text_inline_bytes": raw if is_text else None}
    if compute_s is not None:
        h["compute_s"] = compute_s
    return h


class TextDeliveryCost(unittest.TestCase):
    CODECS = ("zstd_blob", "gzip_blob", "brotli_blob")

    def setUp(self):
        saved = {k: os.environ.pop(k, None) for k in FLAGS}
        self.addCleanup(lambda: [os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v) for k, v in saved.items()])

    def pick(self, target, h, link):
        o = D.choose(target, h, link["mbps"], link["rtt_s"])
        return (o.arm, o.transport)

    def test_a_text_over_the_old_cutoff_needs_no_second_request_on_a_slow_link(self):
        self.assertNotEqual(self.pick(T.MIN_LATENCY, text_hints(8_000, 2_500, 2_600, 2_200), WAN)[1], "link")

    def test_a_large_text_that_compresses_goes_out_compressed_in_the_reply(self):
        arm, transport = self.pick(T.MIN_LATENCY, text_hints(200_000, 30_000, 32_000, 25_000), WAN)
        self.assertEqual(transport, "inline_meta")
        self.assertIn(arm, self.CODECS)

    def test_a_text_too_large_for_a_tool_result_is_a_link(self):
        arm, transport = self.pick(T.MIN_LATENCY, text_hints(20_000_000, 3_000_000, 3_100_000, 2_600_000), WAN)
        self.assertEqual(transport, "link")
        self.assertIn(arm, self.CODECS)

    def test_on_a_fast_link_a_text_stays_as_it_is_when_compressing_costs_more_than_sending(self):
        compute = {"zstd_blob": 0.002, "gzip_blob": 0.006, "brotli_blob": 0.008, "raw_blob": 0.0, "text_inline": 0.0}
        self.assertEqual(self.pick(T.MIN_LATENCY, text_hints(100_000, 15_000, compute_s=compute), LAN), ("text_inline", "inline"))

    def test_the_same_text_is_compressed_on_a_slow_link(self):
        compute = {"zstd_blob": 0.002, "gzip_blob": 0.006, "brotli_blob": 0.008, "raw_blob": 0.0, "text_inline": 0.0}
        self.assertEqual(self.pick(T.MIN_LATENCY, text_hints(100_000, 15_000, compute_s=compute), WAN), ("zstd_blob", "inline_meta"))

    def test_min_bytes_counts_the_base64_and_the_descriptor(self):
        self.assertEqual(self.pick(T.MIN_BYTES, text_hints(6_000, 1_800, 1_900, 1_500), WAN), ("brotli_blob", "link"))
        self.assertEqual(self.pick(T.MIN_BYTES, text_hints(4_500, 4_100, 4_150, 4_000), WAN), ("text_inline", "inline"))

    def test_bytes_that_are_not_text_have_no_inline_text_option(self):
        arms = {(o.arm, o.transport) for o in D.text_options(text_hints(20_000, is_text=False), 50.0, 0.08)}
        self.assertEqual(arms, {("raw_blob", "link"), ("raw_blob", "inline_meta")})

    def test_a_time_target_without_a_link_estimate_declines(self):
        self.assertIsNone(D.choose(T.MIN_LATENCY, text_hints(50_000, 9_000), 50.0, 0.0))


class DeliveryCostInTheServer(unittest.TestCase):
    ENV = ("FORMAT_DELIVERY_COST", "FORMAT_LATENCY_NETWORK_MBPS", "FORMAT_LATENCY_RTT_MS", "FORMAT_INLINE_MAX_BYTES", "FORMAT_TEXT_ARMS",
           "FORMAT_HINTS_SAMPLE_ROWS", "PARQUET_COMPRESSION", "ARROW_IPC_COMPRESSION", "FORMAT_COST_AWARE", "FORMAT_SELECT_TARGET",
           "FORMAT_GENERIC_EXTRACT")
    TEXT = "\n".join(f"- row {i}: a line of a page snapshot with repeated words, café ✓" for i in range(600))

    @classmethod
    def setUpClass(cls):
        cls.client = shared.client(S.app)

    def setUp(self):
        saved = {k: os.environ.pop(k, None) for k in self.ENV}
        self.addCleanup(lambda: [os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v) for k, v in saved.items()])

    def register(self, n: int) -> str:
        table = pa.table({"order_id": list(range(n)), "amount": [round(i * 1.5, 2) for i in range(n)],
                          "status": [("open", "shipped", "returned")[i % 3] for i in range(n)],
                          "note": [f"order {i * 31 % 9973} via ground" for i in range(n)]})
        buf = io.BytesIO()
        pq.write_table(table, buf)
        return self.client.post("/materialized", content=buf.getvalue(), headers={"Content-Type": "application/octet-stream"}).json()["result_id"]

    def auto(self, n: int, target: str = "min_latency"):
        return S.large_result_auto(0, 0, result_id=self.register(n), optimization_target=target)

    def link(self, mbps: str, rtt_ms: str):
        os.environ.update(FORMAT_DELIVERY_COST="1", FORMAT_LATENCY_NETWORK_MBPS=mbps, FORMAT_LATENCY_RTT_MS=rtt_ms)

    def test_off_by_default(self):
        os.environ.update(FORMAT_LATENCY_NETWORK_MBPS="50", FORMAT_LATENCY_RTT_MS="80")
        self.assertEqual(self.auto(200).structured_content["decode"]["transport"], "http_blob")

    def test_on_a_slow_link_a_result_over_the_cutoff_comes_back_without_a_second_request(self):
        self.link("50", "80")
        result = self.auto(200)
        decode = result.structured_content["decode"]
        self.assertIn(decode["transport"], ("inline", "inline_meta"))
        if decode["transport"] == "inline_meta":
            meta = result.meta["transform/inline"]
            served = self.client.get(decode["url"].replace("http://localhost:8000", "")).content
            self.assertEqual(base64.b64decode(meta["data"]), served)

    def test_on_a_fast_link_a_large_result_is_a_link_even_with_the_inline_rule_on(self):
        self.link("1000", "0.2")
        os.environ["FORMAT_INLINE_MAX_BYTES"] = "100000000"
        result = self.auto(20_000)
        self.assertEqual(result.structured_content["decode"]["transport"], "http_blob")
        self.assertIsNone(result.meta)

    def test_first_rows_on_a_slow_link_streams_a_table_of_many_chunks(self):
        self.link("10", "160")
        out = S.large_result_auto(0, 0, result_id=self.register(60_000), optimization_target="min_time_to_first_rows", rows_per_chunk=2_000)
        self.assertTrue(out.structured_content["chosen_format"].endswith("_stream"))

    def test_without_a_round_trip_time_the_time_targets_keep_the_old_rules(self):
        os.environ.update(FORMAT_DELIVERY_COST="1", FORMAT_LATENCY_NETWORK_MBPS="50")
        self.assertEqual(self.auto(200).structured_content["decode"]["transport"], "http_blob")

    def delivered(self, value):
        """(structured content, what the client rebuilds) for a text or JSON value sent through deliver_result."""
        result = S.deliver_result(value)
        data = mcp_client._with_inline_bytes(result, result.structured_content)

        async def fetch():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=S.app)) as http:
                return await mcp_client.fetch_generic_result(http, data)
        return data, asyncio.run(fetch())

    def test_text_is_off_by_default_too(self):
        os.environ.update(FORMAT_LATENCY_NETWORK_MBPS="50", FORMAT_LATENCY_RTT_MS="80")
        self.assertEqual(self.delivered(self.TEXT)[0]["decode"]["transport"], "http_blob")

    def test_on_a_slow_link_a_text_comes_back_compressed_in_the_reply_and_decodes_to_the_same_string(self):
        self.link("50", "80")
        data, back = self.delivered(self.TEXT)
        self.assertEqual(data["decode"]["transport"], "inline_meta")
        self.assertIn(data["chosen_format"], ("zstd_blob", "gzip_blob", "brotli_blob"))
        self.assertEqual(back, self.TEXT)

    def test_on_a_link_faster_than_the_codecs_a_text_is_returned_as_it_is(self):
        self.link("10000", "0.2")
        os.environ["FORMAT_COST_AWARE"] = "1"
        data, back = self.delivered(self.TEXT)
        self.assertEqual((data["chosen_format"], data["decode"]["transport"]), ("text_inline", "inline"))
        self.assertEqual(back, self.TEXT)

    def test_a_json_value_goes_the_same_way_and_comes_back_equal(self):
        self.link("50", "80")
        value = {"items": [{"id": i, "tags": ["a", "b"], "note": None} for i in range(500)]}
        data, back = self.delivered(value)
        self.assertNotEqual(data["decode"]["transport"], "http_blob")
        self.assertEqual(json.dumps(back), json.dumps(value))

    def test_bytes_that_are_not_text_are_never_returned_as_text(self):
        self.link("50", "80")
        body = os.urandom(20_000)
        rid = self.client.post("/materialized-raw", content=body, headers={"Content-Type": "image/png"}).json()["result_id"]
        result = S.large_result_auto(0, 0, result_id=rid)
        self.assertEqual((result.structured_content["chosen_format"], result.structured_content["decode"]["transport"]), ("raw_blob", "inline_meta"))
        self.assertEqual(base64.b64decode(result.meta["transform/inline"]["data"]), body)

    def test_sampled_sizes_carry_encode_times_for_the_model(self):
        os.environ["FORMAT_HINTS_SAMPLE_ROWS"] = "2000"
        hints = S.RESULT_REGISTRY[self.register(20_000)].cached_hints["hints"]
        self.assertEqual(set(hints["encode_s"]) & {"parquet_blob", "arrow_ipc_blob"}, {"parquet_blob", "arrow_ipc_blob"})


if __name__ == "__main__":
    unittest.main()
