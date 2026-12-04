"""Tests for the compressed-text table arms. Run from python-server/:  .venv/bin/python -m unittest discover -s tests -v"""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

_SCRATCH = tempfile.mkdtemp(prefix="transform-test-")
os.environ.setdefault("TRANSFORM_SCRATCH_DIR", _SCRATCH)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.chdir(_SCRATCH)

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import format_selector as F  # noqa: E402
import server_app as S  # noqa: E402
import shared  # noqa: E402


def orders(n: int) -> pa.Table:
    return pa.table({
        "order_id": list(range(n)),
        "amount": [round(i * 1.5, 2) for i in range(n)],
        "status": [("open", "shipped", "returned")[i % 3] for i in range(n)],
        "note": [None if i % 10 == 0 else f"order {i} via ground" for i in range(n)],
    })


class TextArms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = shared.client(S.app)

    def setUp(self):
        saved = {k: os.environ.get(k) for k in ("FORMAT_TEXT_ARMS", "FORMAT_TEXT_ARMS_MAX_JSON_BYTES")}
        self.addCleanup(lambda: [os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v) for k, v in saved.items()])

    def register(self, n: int) -> str:
        buf = io.BytesIO()
        pq.write_table(orders(n), buf)
        r = self.client.post("/materialized", content=buf.getvalue(), headers={"Content-Type": "application/octet-stream"})
        self.assertEqual(r.status_code, 201, r.text)
        return r.json()["result_id"]

    def text_of(self, url: str) -> tuple:
        r = self.client.get(url.replace("http://localhost:8000", ""))
        self.assertEqual(r.status_code, 200, r.text)
        raw = pa.Codec("zstd").decompress(r.content, decompressed_size=int(r.headers["x-uncompressed-bytes"]), asbytes=True)
        return raw.decode(), len(r.content)

    def test_compressed_json_decodes_to_the_rows_the_json_arm_sends(self):
        rid = self.register(60)
        text, _ = self.text_of(S.fetch_arm("json_zstd_blob", rid).structured_content["url"])
        self.assertEqual(json.loads(text), orders(60).to_pylist())

    def test_compressed_csv_holds_every_row_and_is_marked_lossy(self):
        rid = self.register(60)
        text, _ = self.text_of(S.fetch_arm("csv_zstd_blob", rid).structured_content["url"])
        rows = list(csv.reader(io.StringIO(text)))
        self.assertEqual((rows[0], len(rows) - 1), (orders(60).column_names, 60))
        self.assertFalse(S.REGISTRY.get("csv_zstd_blob").lossless)
        self.assertTrue(S.REGISTRY.get("json_zstd_blob").lossless)

    def test_by_default_a_small_table_goes_out_as_compressed_json_when_that_is_smaller(self):
        out = S.large_result_auto(0, 0, result_id=self.register(60), optimization_target="min_bytes").structured_content
        self.assertEqual(out["chosen_format"], "json_zstd_blob")
        text, wire = self.text_of(out["decode"]["url"])
        self.assertEqual(wire, out["decode"]["bytes"])
        self.assertEqual(json.loads(text), orders(60).to_pylist())

    def test_with_the_flag_off_the_selector_is_unchanged(self):
        os.environ["FORMAT_TEXT_ARMS"] = "0"
        out = S.large_result_auto(0, 0, result_id=self.register(60), optimization_target="min_bytes").structured_content
        self.assertIn(out["chosen_format"], ("parquet_blob", "arrow_ipc_blob"))

    def test_a_table_over_the_size_limit_is_not_tried_as_text(self):
        os.environ["FORMAT_TEXT_ARMS_MAX_JSON_BYTES"] = "5000"
        out = S.large_result_auto(0, 0, result_id=self.register(2000), optimization_target="min_bytes").structured_content
        self.assertIn(out["chosen_format"], ("parquet_blob", "arrow_ipc_blob"))

    def test_a_table_under_the_inline_cutoff_still_comes_back_as_inline_json(self):
        out = S.large_result_auto(0, 0, result_id=self.register(5), optimization_target="min_bytes").structured_content
        self.assertEqual(out["chosen_format"], "json")

    def test_a_small_table_with_a_timestamp_column_is_selected_without_error(self):
        table = pa.table({"id": list(range(100)), "created": pa.array([1_700_000_000 + i for i in range(100)], pa.timestamp("s")),
                          "name": [f"customer {i % 7}" for i in range(100)]})
        buf = io.BytesIO()
        pq.write_table(table, buf)
        rid = self.client.post("/materialized", content=buf.getvalue(), headers={"Content-Type": "application/octet-stream"}).json()["result_id"]
        out = S.large_result_auto(0, 0, result_id=rid, optimization_target="min_bytes").structured_content
        self.assertEqual(out["chosen_format"], "json_zstd_blob")

    def test_streaming_targets_are_left_alone(self):
        out = S.large_result_auto(0, 0, result_id=self.register(60), optimization_target="min_time_to_first_rows").structured_content
        self.assertNotEqual(out["chosen_format"], "json_zstd_blob")


class TextArmInTheSelector(unittest.TestCase):
    def setUp(self):
        saved = {k: os.environ.pop(k, None) for k in ("FORMAT_LATENCY_NETWORK_MBPS",)}
        self.addCleanup(lambda: [os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v) for k, v in saved.items()])

    def choice(self, target: str, json_bytes: int, parquet: int, ipc: int, json_zstd=None) -> str:
        hints = {"json_bytes": json_bytes, "parquet_bytes": parquet, "arrow_ipc_bytes": ipc}
        if json_zstd is not None:
            hints["json_zstd_bytes"] = json_zstd
        return F.select_format_with_hints(F.SelectionContext(100, 4, F.OptimizationTarget(target)), hints)

    def test_it_wins_only_when_it_is_the_smallest(self):
        self.assertEqual(self.choice("min_bytes", 20_000, 3_000, 3_500, json_zstd=2_000), "json_zstd_blob")
        self.assertEqual(self.choice("min_bytes", 20_000, 3_000, 3_500, json_zstd=3_200), "parquet_blob")
        self.assertEqual(self.choice("min_latency", 20_000, 3_000, 3_500, json_zstd=2_000), "json_zstd_blob")

    def test_without_the_hint_the_choice_is_what_it_was(self):
        self.assertEqual(self.choice("min_bytes", 20_000, 3_000, 3_500), "parquet_blob")

    def test_inline_json_keeps_priority_under_the_cutoff(self):
        self.assertEqual(self.choice("min_bytes", 4_000, 3_000, 3_500, json_zstd=1_000), "json")

    def test_on_a_fast_link_the_cost_of_parsing_the_json_counts_against_it(self):
        os.environ["FORMAT_LATENCY_NETWORK_MBPS"] = "10000"
        self.assertEqual(self.choice("min_latency", 10_000_000, 1_100_000, 1_050_000, json_zstd=1_000_000), "arrow_ipc_blob")
        os.environ["FORMAT_LATENCY_NETWORK_MBPS"] = "1"
        self.assertEqual(self.choice("min_latency", 10_000_000, 1_100_000, 1_050_000, json_zstd=1_000_000), "json_zstd_blob")

    def test_time_to_first_rows_never_picks_it(self):
        self.assertNotEqual(self.choice("min_time_to_first_rows", 20_000, 3_000, 3_500, json_zstd=10), "json_zstd_blob")


if __name__ == "__main__":
    unittest.main()
