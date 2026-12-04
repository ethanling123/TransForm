"""Tests for generic results (text and nested JSON through the selector). Run from python-server/:
.venv/bin/python -m unittest discover -s tests -v"""

from __future__ import annotations

import asyncio
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

_SCRATCH = tempfile.mkdtemp(prefix="transform-test-")
os.environ.setdefault("TRANSFORM_SCRATCH_DIR", _SCRATCH)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(_SCRATCH)

import httpx  # noqa: E402

import generic_result as G  # noqa: E402
import server_app as S  # noqa: E402
import shared  # noqa: E402
from client import mcp_client  # noqa: E402

# The codec variables are cleared too: golden_arm_bytes.py sets them for the whole process when another module imports it.
FLAGS = ("FORMAT_GENERIC_EXTRACT", "FORMAT_INLINE_MAX_BYTES", "FORMAT_TEXT_ARMS", "TRANSFORM_SECURE",
         "PARQUET_COMPRESSION", "ARROW_IPC_COMPRESSION", "FORMAT_LATENCY_NETWORK_MBPS")


def items(n: int) -> list:
    return [{"id": i, "name": f"item {i}", "price": i * 1.25, "in_stock": i % 3 == 0, "note": None if i % 7 == 0 else f"shelf {i % 12}"}
            for i in range(n)]


def response(n: int) -> dict:
    return {"status": "ok", "page": {"number": 1, "size": n}, "items": items(n), "tags": ["a", "b"], "next": None}


def same(a, b) -> bool:
    """Equal as JSON, types and key order included (1 == 1.0 == True in Python)."""
    return json.dumps(a) == json.dumps(b)


class Delivery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = shared.client(S.app)

    def setUp(self):
        saved = {k: os.environ.pop(k, None) for k in FLAGS}
        self.addCleanup(lambda: [os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v) for k, v in saved.items()])
        os.environ["FORMAT_GENERIC_EXTRACT"] = "always"  # the split itself is under test; the default is tested by name below

    def deliver(self, value, **kwargs):
        """(structured content, what the client rebuilds from it) for a result sent through deliver_result."""
        result = S.deliver_result(value, **kwargs)
        data = mcp_client._with_inline_bytes(result, result.structured_content)

        async def fetch():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=S.app)) as http:
                return await mcp_client.fetch_generic_result(http, data)
        return data, asyncio.run(fetch())

    def test_a_small_value_stays_inline(self):
        value = {"status": "ok", "items": items(3)}
        data, back = self.deliver(value)
        self.assertEqual((data["chosen_format"], data["decode"]["transport"], data["generic"]["kind"]), ("json", "inline", "json"))
        self.assertTrue(same(back, value))

    def test_a_small_text_stays_inline(self):
        data, back = self.deliver("three lines\nof plain\ntext")
        self.assertEqual((data["chosen_format"], data["decode"]["transport"]), ("text_inline", "inline"))
        self.assertEqual(back, "three lines\nof plain\ntext")

    def test_a_large_text_goes_out_compressed_and_decodes_to_the_same_string(self):
        text = "\n".join(f"line {i}: the café is open, résumé received ✓" for i in range(3000))
        data, back = self.deliver(text, optimization_target="min_bytes")
        self.assertIn(data["chosen_format"], ("zstd_blob", "brotli_blob", "gzip_blob"))
        self.assertEqual(data["payload"]["mime_type"], "text/plain")
        self.assertEqual(data["generic"]["shape"], "text")
        self.assertEqual(back, text)
        wire = self.client.get(data["decode"]["url"].replace("http://localhost:8000", ""))
        self.assertLess(len(wire.content), len(text.encode()) / 5)

    def test_nested_json_without_a_record_array_goes_out_compressed_as_json(self):
        value = {"config": {f"key{i}": {"enabled": i % 2 == 0, "limits": [i, i * 2, i * 3]} for i in range(600)}}
        data, back = self.deliver(value, optimization_target="min_bytes")
        self.assertEqual((data["payload_kind"], data["generic"]["kind"], data["generic"]["shape"]), ("unstructured", "json", "json_object"))
        self.assertEqual(data["payload"]["mime_type"], "application/json")
        self.assertTrue(same(back, value))

    def test_an_embedded_record_array_goes_through_a_table_arm_and_comes_back_exactly(self):
        value = response(400)
        data, back = self.deliver(value, optimization_target="min_bytes")
        generic = data["generic"]
        self.assertEqual((data["payload_kind"], generic["kind"], generic["pointer"], generic["rows"]), ("tabular", "json_records", "/items", 400))
        self.assertIn(data["chosen_format"], ("json_zstd_blob", "parquet_blob", "arrow_ipc_blob"))
        self.assertEqual(generic["envelope"]["records"], {**value, "items": []})
        self.assertTrue(same(back, value))

    def test_every_table_arm_gives_the_array_back_exactly(self):
        cases = (
            (400, "1", {"optimization_target": "min_bytes"}, "json_zstd_blob"),
            (400, "0", {"optimization_target": "min_bytes"}, "parquet_blob"),
            (3000, "1", {"optimization_target": "min_bytes"}, "arrow_ipc_blob"),
            (30000, "1", {"optimization_target": "min_time_to_first_rows", "prefer_streaming": True}, "arrow_ipc_stream"),
        )
        for n, text_arms, kwargs, arm in cases:
            os.environ["FORMAT_TEXT_ARMS"] = text_arms
            data, back = self.deliver(response(n), **kwargs)
            self.assertEqual((data["chosen_format"], data["generic"]["kind"]), (arm, "json_records"))
            self.assertTrue(same(back, response(n)), arm)

    def test_the_client_reads_a_parquet_stream_too(self):
        split = G.inspect(response(3000), 4096).extraction
        desc = S.large_parquet_stream(0, 0, rows_per_chunk=1000, result_id=S._register_arrow_table(split.table)).structured_content
        data = {"decode": {"encoding": "parquet", "transport": "http_length_prefixed_stream", "url": desc["url"]},
                "generic": {"kind": "json_records", "pointer": split.pointer, "envelope": {"kind": "json", "records": split.envelope}}}

        async def fetch():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=S.app)) as http:
                return await mcp_client.fetch_generic_result(http, data)
        self.assertTrue(same(asyncio.run(fetch()), response(3000)))

    def test_the_array_can_come_back_in_the_tool_result_itself(self):
        os.environ["FORMAT_INLINE_MAX_BYTES"] = "65536"
        data, back = self.deliver(response(400), optimization_target="min_bytes")
        self.assertEqual((data["generic"]["kind"], data["decode"]["transport"]), ("json_records", "inline_meta"))
        self.assertTrue(same(back, response(400)))

    def test_a_root_array_of_records_is_a_table(self):
        data, back = self.deliver(items(500), optimization_target="min_bytes")
        self.assertEqual((data["generic"]["kind"], data["generic"]["pointer"], data["generic"]["shape"]), ("json_records", "", "json_table"))
        self.assertTrue(same(back, items(500)))

    def test_a_text_result_holding_json_comes_back_byte_for_byte(self):
        for style in ({}, {"separators": (",", ":")}, {"indent": 2, "ensure_ascii": False}):
            text = json.dumps({**response(300), "city": "Zürich"}, **style)
            data, back = self.deliver(text, optimization_target="min_bytes")
            self.assertEqual(data["generic"]["kind"], "json_records", style)
            self.assertEqual(back, text)

    def test_a_text_result_whose_json_cannot_be_rebuilt_exactly_goes_out_whole(self):
        text = json.dumps(response(300), indent=3) + "\n"
        data, back = self.deliver(text, optimization_target="min_bytes")
        self.assertEqual((data["payload_kind"], data["generic"]["kind"], data["generic"]["shape"]), ("unstructured", "text", "json_table"))
        self.assertEqual(back, text)

    def test_records_that_a_table_would_change_fall_back_and_still_round_trip(self):
        lossy = {
            "mixed types in a column": [{"id": i, "v": i if i % 2 else f"s{i}"} for i in range(400)],
            "integers next to floats": [{"id": i, "v": i if i % 2 else i + 0.5} for i in range(400)],
            "nested values": [{"id": i, "v": {"a": i, "b": [i, i]}} for i in range(400)],
            "differing keys": [{"id": i, **({"extra": i} if i % 2 else {})} for i in range(600)],
            "keys in a different order": [{"id": i, "v": i} if i % 2 else {"v": i, "id": i} for i in range(400)],
            "integers next to nulls": [{"id": i, "v": None if i % 5 == 0 else i} for i in range(400)],
            "integers beyond 64 bits": [{"id": i, "v": 2 ** 70 + i} for i in range(400)],
        }
        for why, records in lossy.items():
            value = {"status": "ok", "items": records}
            data, back = self.deliver(value, optimization_target="min_bytes")
            self.assertEqual((data["payload_kind"], data["generic"]["kind"]), ("unstructured", "json"), why)
            self.assertNotIn("pointer", data["generic"], why)
            self.assertTrue(same(back, value), why)

    def test_a_string_with_a_lone_surrogate_is_sent_whole_and_comes_back(self):
        records = [{"id": i, "symbol": "\ud835" if i == 7 else "x"} for i in range(600)]
        for value in ({"status": "ok", "items": records}, json.dumps({"status": "ok", "items": records})):
            data, back = self.deliver(value, optimization_target="min_bytes")
            self.assertEqual(data["payload_kind"], "unstructured")
            self.assertTrue(same(back, value))

    def test_a_large_envelope_or_a_minor_array_is_not_split(self):
        big_envelope = {"log": ["entry %d" % i for i in range(2000)], "items": items(400)}
        minor_array = {"blob": "x" * 60_000, "items": items(100)}
        for value in (big_envelope, minor_array):
            data, back = self.deliver(value, optimization_target="min_bytes")
            self.assertEqual(data["generic"]["kind"], "json")
            self.assertTrue(same(back, value))

    def test_in_smaller_mode_the_array_is_split_out_only_when_that_is_fewer_bytes(self):
        os.environ["FORMAT_GENERIC_EXTRACT"] = "smaller"
        rnd = random.Random(7)
        numbers = {"sensor": "s1", "readings": [{"t": i, "a": rnd.random(), "b": rnd.random(), "c": rnd.gauss(0, 1)} for i in range(5000)]}
        data, back = self.deliver(numbers, optimization_target="min_bytes")
        self.assertEqual((data["generic"]["kind"], data["generic"]["pointer"]), ("json_records", "/readings"))
        self.assertTrue(same(back, numbers))
        whole = len(S._compress_raw(json.dumps(numbers, separators=(",", ":")).encode(), "brotli", 5))
        self.assertLess(len(self.client.get(data["decode"]["url"].replace("http://localhost:8000", "")).content), whole)

        data, back = self.deliver(response(400), optimization_target="min_bytes")
        self.assertEqual((data["payload_kind"], data["generic"]["kind"]), ("unstructured", "json"))
        self.assertTrue(same(back, response(400)))

    def test_by_default_nothing_is_split(self):
        del os.environ["FORMAT_GENERIC_EXTRACT"]
        data, back = self.deliver(response(400), optimization_target="min_bytes")
        self.assertEqual((data["payload_kind"], data["generic"]["kind"]), ("unstructured", "json"))
        self.assertTrue(same(back, response(400)))

    def test_inline_parts_marked_as_untrusted_are_restored(self):
        os.environ["TRANSFORM_SECURE"] = "1"
        value = {"status": "all good", "items": items(3)}
        data, back = self.deliver(value)
        self.assertTrue(data["payload"]["untrusted"])
        self.assertTrue(same(back, value))
        split = G.inspect({"status": "all good", "items": items(400)}, 4096).extraction
        generic = {"pointer": split.pointer, "envelope": S.security.wrap_records(split.envelope, "a tool result")}
        self.assertNotEqual(generic["envelope"]["records"]["status"], "all good")
        self.assertTrue(same(mcp_client.assemble_generic(generic, items(400)), {"status": "all good", "items": items(400)}))

    def test_the_tool_delivers_a_registered_payload_by_its_content_type(self):
        body = json.dumps(response(400), indent=4).encode()
        for content_type, kind, expected in (("application/json", "json_records", response(400)),
                                             ("text/plain; charset=utf-8", "text", body.decode())):
            rid = self.client.post("/materialized-raw", content=body, headers={"Content-Type": content_type}).json()["result_id"]
            result = S.generic_result_auto(rid, optimization_target="min_bytes")
            data = result.structured_content
            self.assertEqual(data["generic"]["kind"], kind)

            async def fetch():
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=S.app)) as http:
                    return await mcp_client.fetch_generic_result(http, data)
            self.assertTrue(same(asyncio.run(fetch()), expected))

    def test_the_tool_leaves_other_payloads_to_large_result_auto(self):
        rid = self.client.post("/materialized-raw", content=os.urandom(20_000), headers={"Content-Type": "image/png"}).json()["result_id"]
        data = S.generic_result_auto(rid, optimization_target="min_bytes").structured_content
        self.assertNotIn("generic", data)
        self.assertEqual(data["chosen_format"], "raw_blob")


class Inspection(unittest.TestCase):
    def test_shapes_are_the_census_shapes(self):
        cases = {"json_table": json.dumps(items(3)), "json_records": json.dumps([{"a": {"b": 1}}]), "json_object": '{"a": 1}',
                 "json_other": "[1, 2]", "markdown_table": "| a | b |\n|---|---|\n| 1 | 2 |", "text": "hello", "empty": "  "}
        for shape, text in cases.items():
            self.assertEqual(G.classify(text)[0], shape)

    def test_the_pointer_escapes_slashes_and_tildes_and_assemble_undoes_it(self):
        value = {"a/b~c": items(400), "n": 1}
        split = G.inspect(value, 4096).extraction
        self.assertEqual(split.pointer, "/a~1b~0c")
        self.assertTrue(same(G.assemble(split.envelope, split.pointer, split.table.to_pylist()), value))

    def test_empty_strings_nulls_and_floats_survive(self):
        records = [{"s": "" if i % 2 else None, "f": None if i % 3 == 0 else i / 7, "b": i % 2 == 0, "t": "2024-01-01T00:00:00Z"}
                   for i in range(50)]
        self.assertTrue(same(G.lossless_table(records).to_pylist(), records))

    def test_a_float_that_is_not_json_is_refused(self):
        self.assertIsNone(G.lossless_table([{"f": float("nan")}, {"f": 1.0}]))


if __name__ == "__main__":
    unittest.main()
