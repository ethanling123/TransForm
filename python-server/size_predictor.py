"""The server's one table sampler: what a table weighs in each arm, and what each arm costs to encode and decode, from a
row sample, so the server encodes in full only the arm it sends.

The sample is a few evenly spaced runs of consecutive rows, in table order, which keeps sorted and repeated runs. Each
arm is encoded on half the sample and on all of it; the size at n rows is the full sample's size plus the growth per row
between the two, times the rows left. Two points separate what grows with the rows from what does not (the file footer, a
dictionary that the first half already filled). Encode and decode times are those of the full sample, scaled by rows.

Used to size the arms for the selector (FORMAT_HINTS_SAMPLE_ROWS) and by cost_model.choose_table_arm to pick a codec.
This module does not import ``server_app``; the server calls into it.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import pyarrow as pa

BLOCKS = 16


def sample_rows() -> int:
    """FORMAT_HINTS_SAMPLE_ROWS: tables with more rows than this are sized from a sample of this many; 0 (default) is off."""
    try:
        return max(0, int(os.environ.get("FORMAT_HINTS_SAMPLE_ROWS", "0").strip() or 0))
    except ValueError:
        return 0


@dataclass(frozen=True)
class ArmFit:
    sample_bytes: int
    bytes_per_row: float
    sample_rows: int
    encode_s: float  # on the full sample
    decode_s: float  # on the full sample; 0 when no decoder was given

    def bytes_at(self, rows: int) -> int:
        return max(1, int(round(self.sample_bytes + self.bytes_per_row * (rows - self.sample_rows))))

    def encode_s_at(self, rows: int) -> float:
        return self.encode_s * rows / max(1, self.sample_rows)

    def decode_s_at(self, rows: int) -> float:
        return self.decode_s * rows / max(1, self.sample_rows)


def _blocks(table: pa.Table, k: int) -> List[pa.Table]:
    """About *k* rows as evenly spaced runs of consecutive rows, in table order; every row when the table has no more."""
    n = table.num_rows
    if n <= max(k, 2 * BLOCKS):
        step = max(1, -(-n // BLOCKS))
        return [table.slice(i, step) for i in range(0, n, step)]
    size = max(1, k // BLOCKS)
    stride = n / BLOCKS
    return [table.slice(int(i * stride), size) for i in range(BLOCKS)]


def sample_pair(table: pa.Table, k: int) -> Tuple[pa.Table, pa.Table]:
    """Half of a *k*-row sample of *table* and all of it."""
    # Both keep the table's row order, so an encoder that looks for sorted columns sees what it would see in the whole table.
    # One chunk each: a table of many small chunks is written as many record batches, whose headers are not row data.
    blocks = _blocks(table, k)
    return pa.concat_tables(blocks[::2]).combine_chunks(), pa.concat_tables(blocks).combine_chunks()


def fit_arm(half: pa.Table, full: pa.Table, encode: Callable[[pa.Table], bytes],
            decode: Optional[Callable[[bytes], Any]] = None) -> ArmFit:
    """The ArmFit of one arm from the two tables of sample_pair."""
    b_half = len(encode(half))
    t = time.perf_counter()
    data = encode(full)
    encode_s = time.perf_counter() - t
    decode_s = 0.0
    if decode:
        t = time.perf_counter()
        decode(data)
        decode_s = time.perf_counter() - t
    more = full.num_rows - half.num_rows
    return ArmFit(len(data), max(0.0, (len(data) - b_half) / more) if more else 0.0, full.num_rows, encode_s, decode_s)


def fit(table: pa.Table, encoders: Dict[str, Callable[[pa.Table], bytes]], k: int,
        decoders: Optional[Dict[str, Callable[[bytes], Any]]] = None) -> Dict[str, ArmFit]:
    """An ArmFit per arm from a *k*-row sample of *table*."""
    half, full = sample_pair(table, k)
    return {arm: fit_arm(half, full, encode, (decoders or {}).get(arm)) for arm, encode in encoders.items()}


def predict(table: pa.Table, encoders: Dict[str, Callable[[pa.Table], bytes]], k: int,
            rows: Optional[int] = None) -> Dict[str, int]:
    """Predicted encoded bytes per arm at *rows* (default: the whole table) from a *k*-row sample."""
    n = table.num_rows if rows is None else rows
    return {arm: f.bytes_at(n) for arm, f in fit(table, encoders, k).items()}
