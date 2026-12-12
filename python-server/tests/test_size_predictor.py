"""Sizing the arms from a row sample (FORMAT_HINTS_SAMPLE_ROWS): the server encodes in full only the arm it sends.

Run from python-server/:  .venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_SCRATCH = tempfile.mkdtemp(prefix="transform-test-")
os.environ.setdefault("TRANSFORM_SCRATCH_DIR", _SCRATCH)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.chdir(_SCRATCH)

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import arms  # noqa: E402
import delivery  # noqa: E402
import results  # noqa: E402
import server_app as S  # noqa: E402
import shared  # noqa: E402
import size_predictor  # noqa: E402
import tools  # noqa: E402

ROWS = 20_000


def orders(n: int) -> pa.Table:
    return pa.table({
        "order_id": list(range(n)),
        "amount": [round((i * 7919 % 100_003) * 1.5, 2) for i in range(n)],
        "status": [("open", "shipped", "returned")[i % 3] for i in range(n)],
        "note": [None if i % 10 == 0 else f"order {i * 31 % 9973} via ground" for i in range(n)],
    })


class Prediction(unittest.TestCase):
    def test_predicted_sizes_are_close_to_the_encoded_sizes(self):
        table = orders(ROWS)
        encoders = {"parquet": lambda t: arms.encode_parquet(t, "zstd", None, "default"),
                    "arrow_ipc": lambda t: arms.encode_arrow_ipc(t, "zstd"),
                    "json_zstd": lambda t: arms.encode_table_text(t, "json", "zstd", 3)[0]}
        predicted = size_predictor.predict(table, encoders, 2000)
        for arm, encode in encoders.items():
            self.assertAlmostEqual(predicted[arm] / len(encode(table)), 1.0, delta=0.15, msg=arm)

    def test_the_sample_has_the_rows_asked_for_and_spans_the_table(self):
        ids = pa.concat_tables(size_predictor.blocks(orders(ROWS), 2000)).column("order_id").to_pylist()
        self.assertEqual(len(ids), 2000)
        self.assertEqual(ids, sorted(ids), "the sample keeps the table's row order")
        self.assertLess(min(ids), ROWS // 8)
        self.assertGreater(max(ids), ROWS * 7 // 8)


    def test_a_table_smaller_than_the_sample_is_fitted_on_all_its_rows(self):
        for n in (1, 3, 40, 500):
            fitted = size_predictor.fit(orders(n), {"arrow_ipc": lambda t: arms.encode_arrow_ipc(t, "none")}, 2000)["arrow_ipc"]
            self.assertEqual(fitted.sample_rows, n)
            self.assertEqual(fitted.bytes_at(n), fitted.sample_bytes)

    def test_times_scale_with_the_rows(self):
        fitted = size_predictor.ArmFit(sample_bytes=100, bytes_per_row=1.0, sample_rows=10, encode_s=0.5, decode_s=0.25)
        self.assertEqual((fitted.bytes_at(110), fitted.encode_s_at(100), fitted.decode_s_at(100)), (200, 5.0, 2.5))


class SampledHints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = shared.client(S.app)

    def setUp(self):
        saved = os.environ.get("FORMAT_HINTS_SAMPLE_ROWS")
        self.addCleanup(lambda: os.environ.pop("FORMAT_HINTS_SAMPLE_ROWS", None) if saved is None
                        else os.environ.__setitem__("FORMAT_HINTS_SAMPLE_ROWS", saved))

    def register(self, n: int) -> str:
        buf = io.BytesIO()
        pq.write_table(orders(n), buf)
        r = self.client.post("/materialized", content=buf.getvalue(), headers={"Content-Type": "application/octet-stream"})
        self.assertEqual(r.status_code, 201, r.text)
        return r.json()["result_id"]

    def full_encodes(self, spy) -> int:
        return sum(1 for call in spy.call_args_list if call.args[0].num_rows == ROWS)

    def test_only_the_chosen_arm_is_encoded_in_full_and_only_once(self):
        os.environ["FORMAT_HINTS_SAMPLE_ROWS"] = "2000"
        with mock.patch.object(arms, "encode_parquet", wraps=arms.encode_parquet) as parquet, \
                mock.patch.object(arms, "encode_arrow_ipc", wraps=arms.encode_arrow_ipc) as ipc:
            rid = self.register(ROWS)
            self.assertEqual((self.full_encodes(parquet), self.full_encodes(ipc)), (0, 0), "sizing must not encode the whole table")
            self.assertEqual(results.RESULT_REGISTRY[rid].cached_hints["hints"]["sampled_rows"], 2000)
            for _ in range(2):
                out = tools.large_result_auto(0, 0, result_id=rid, optimization_target="min_bytes").structured_content
                body = self.client.get(out["decode"]["url"].replace("http://localhost:8000", "")).content
            self.assertEqual(self.full_encodes(parquet) + self.full_encodes(ipc), 1)
            self.assertEqual(out["payload"]["size"], len(body), "the descriptor of a sampled result carries the real size")
        self.assertIn(out["chosen_format"], ("parquet_blob", "arrow_ipc_blob"))
        read = pq.read_table(io.BytesIO(body)) if out["chosen_format"] == "parquet_blob" else pa.ipc.open_file(pa.BufferReader(body)).read_all()
        self.assertEqual(read.num_rows, ROWS)

    def test_the_sampled_choice_matches_the_exact_choice(self):
        exact = tools.large_result_auto(0, 0, result_id=self.register(ROWS), optimization_target="min_bytes").structured_content
        os.environ["FORMAT_HINTS_SAMPLE_ROWS"] = "2000"
        sampled = tools.large_result_auto(0, 0, result_id=self.register(ROWS), optimization_target="min_bytes").structured_content
        self.assertEqual(sampled["chosen_format"], exact["chosen_format"])

    def test_off_by_default_and_exact_for_a_table_no_larger_than_the_sample(self):
        self.assertNotIn("sampled_rows", results.RESULT_REGISTRY[self.register(ROWS)].cached_hints["hints"])
        os.environ["FORMAT_HINTS_SAMPLE_ROWS"] = "2000"
        self.assertNotIn("sampled_rows", results.RESULT_REGISTRY[self.register(2000)].cached_hints["hints"])

    def test_compressed_json_sized_from_a_sample_is_encoded_once_when_chosen(self):
        os.environ["FORMAT_HINTS_SAMPLE_ROWS"] = "500"
        with mock.patch.object(arms, "encode_table_text", wraps=arms.encode_table_text) as text:
            rid = self.register(4000)
            self.assertIn("json_zstd_bytes", results.RESULT_REGISTRY[rid].cached_hints["hints"])
            self.assertEqual(sum(1 for c in text.call_args_list if c.args[0].num_rows == 4000), 0)
            with mock.patch.object(delivery, "select_format_with_hints", return_value="json_zstd_blob"):
                out = tools.large_result_auto(0, 0, result_id=rid, optimization_target="min_bytes").structured_content
            body = self.client.get(out["decode"]["url"].replace("http://localhost:8000", "")).content
            self.assertEqual(sum(1 for c in text.call_args_list if c.args[0].num_rows == 4000), 1)
        self.assertEqual(len(body), out["decode"]["bytes"])


if __name__ == "__main__":
    unittest.main()
