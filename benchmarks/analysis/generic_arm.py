"""What sending text and nested JSON through the selector saves on the tool-result census (python-server/generic_result.py).

Two measurements, both against sending every result as the JSON or text the tool returned:

1. The whole census (the CSV written by benchmarks/sweeps/census.py). It records sizes, not payloads, so it can price the
   whole-result path (inline at or under the 4,096-byte cutoff, zstd above it) for every result, but not the extraction
   of an embedded record array: it has no envelope size, no size for the array alone and no way to tell whether the
   records survive a table. For results it measured as a table it does hold Parquet and Arrow sizes, which give a bound
   that assumes every such table is extracted and its envelope is empty.

2. A sample of the downloaded dataset (<dir>/<config>/*.parquet), where `generic_result` runs on the recorded text of every
   result over the cutoff, the array is encoded with the server's table encoders and the whole result with the server's
   three codecs. Each result is priced twice: as the text it was recorded as (it must come back byte for byte) and as the
   JSON value it holds (what a tool returning a value, not a string, would get).

Descriptor and HTTP overhead is not counted on either side.

    .venv/bin/python -m benchmarks.analysis.generic_arm --census results/census/toucan_full.csv \
        --dataset results/census/toucan --out results/generic_arm
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import multiprocessing
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python-server"))
import arms  # noqa: E402
import generic_result  # noqa: E402

INLINE_CUTOFF = 4096
TEXT_ARM_MAX_JSON_BYTES = 1_000_000  # the server's FORMAT_TEXT_ARMS_MAX_JSON_BYTES default
CONFIGS = ("Kimi-K2", "OSS", "Qwen3")
SHAPES = ("text", "json_object", "json_table", "json_records", "json_other", "markdown_table", "empty")
CONTRACTS = (("text", "as recorded text, byte for byte"), ("value", "as the JSON value"))


def share(part: float, whole: float) -> str:
    return f"{part / whole:.1%}" if whole else "n/a"


def census_rows(path: Path) -> list:
    """Per shape: results, results and bytes over the cutoff, and those bytes plain, with zstd, and with the table bound."""
    columns = ["bytes", "zstd_bytes", "shape", "parquet_bytes", "ipc_bytes"]
    table = pacsv.read_csv(path, convert_options=pacsv.ConvertOptions(include_columns=columns))
    over = pc.greater(table["bytes"], INLINE_CUTOFF)
    best_table = pc.min_element_wise(table["zstd_bytes"], table["parquet_bytes"], table["ipc_bytes"])  # nulls are skipped
    table = table.append_column("over", pc.cast(over, pa.int64()))
    table = table.append_column("over_bytes", pc.if_else(over, table["bytes"], 0))
    table = table.append_column("over_zstd", pc.if_else(over, table["zstd_bytes"], 0))
    table = table.append_column("over_bound", pc.if_else(over, best_table, 0))
    table = table.append_column("over_tables", pc.cast(pc.and_(over, pc.is_valid(table["parquet_bytes"])), pa.int64()))
    grouped = table.group_by("shape").aggregate([("bytes", "count"), ("bytes", "sum"), ("over", "sum"), ("over_bytes", "sum"),
                                                 ("over_zstd", "sum"), ("over_bound", "sum"), ("over_tables", "sum")])
    rows = [{"shape": r["shape"], "results": r["bytes_count"], "bytes": r["bytes_sum"], "over": r["over_sum"],
             "over_bytes": r["over_bytes_sum"], "over_zstd": r["over_zstd_sum"], "over_bound": r["over_bound_sum"],
             "over_tables": r["over_tables_sum"]} for r in grouped.to_pylist()]
    return sorted(rows, key=lambda r: -r["over_bytes"])


def census_lines(rows: list) -> list:
    total = {key: sum(r[key] for r in rows) for key in rows[0] if key != "shape"}
    lines = [f"Whole census: {total['results']:,} results, {total['bytes'] / 1e6:,.1f} MB as returned. Over the {INLINE_CUTOFF:,}-byte cutoff: "
             f"{share(total['over'], total['results'])} of results holding {share(total['over_bytes'], total['bytes'])} of bytes.", "",
             "| shape | results | over the cutoff | their share of all bytes | plain, MB | whole result + zstd, MB | against plain | "
             "bound with table arms, MB | against plain |", "|---|---|---|---|---|---|---|---|---|"]
    for r in [*rows, {"shape": "all", **total}]:
        lines.append(f"| {r['shape']} | {r['results']:,} | {share(r['over'], r['results'])} | {share(r['over_bytes'], total['bytes'])} | "
                     f"{r['over_bytes'] / 1e6:,.1f} | {r['over_zstd'] / 1e6:,.1f} | {share(r['over_zstd'], r['over_bytes'])} | "
                     f"{r['over_bound'] / 1e6:,.1f} | {share(r['over_bound'], r['over_bytes'])} |")
    inline = total["bytes"] - total["over_bytes"]
    lines += ["", f"All results, inline ones included: {total['bytes'] / 1e6:,.1f} MB plain, {(inline + total['over_zstd']) / 1e6:,.1f} MB "
              f"({share(inline + total['over_zstd'], total['bytes'])}) with results over the cutoff sent whole with zstd, and at best "
              f"{(inline + total['over_bound']) / 1e6:,.1f} MB ({share(inline + total['over_bound'], total['bytes'])}) if every result the "
              f"census measured as a table ({total['over_tables']:,} over the cutoff) went through the smallest of zstd, Parquet and Arrow IPC.",
              "The bound is not what the feature sends: the census sizes cover a table's rows only, not the envelope around them, "
              "and say nothing about whether the rows survive the table or the text can be rebuilt. The sample below measures that."]
    return lines


def table_arm(split: generic_result.Extraction) -> tuple:
    """(arm, bytes) of the smallest table arm the selector would compare for the extracted array under min_bytes."""
    sizes = {"parquet_blob": len(arms.encode_parquet(split.table, "zstd", None, "default")),
             "arrow_ipc_blob": len(arms.encode_arrow_ipc(split.table, "zstd"))}
    if split.array_bytes <= TEXT_ARM_MAX_JSON_BYTES:
        sizes["json_zstd_blob"] = len(arms.encode_table_text(split.table, "json", "zstd", 3)[0])
    return min(sizes.items(), key=lambda kv: kv[1])


def sample_file(job: tuple) -> Counter:
    """Counts and byte sums for a spread of runs in one dataset file, keyed (shape, metric) or (contract, kind, name)."""
    path, rows_wanted, deadline = job
    out: Counter = Counter()
    parquet = pq.ParquetFile(path)
    groups = range(parquet.num_row_groups)
    for group in groups:
        taken = 0
        for batch in parquet.iter_batches(batch_size=50, row_groups=[group], columns=["messages"]):
            for messages in batch.column(0).to_pylist():
                if time.time() > deadline:
                    out["stopped", "by the time limit"] += 1
                    return out
                taken += 1
                out["runs", "read"] += 1
                try:
                    texts = [m.get("content") or "" for m in json.loads(messages) if m.get("role") == "function"]
                except (ValueError, TypeError, AttributeError):
                    continue
                for text in texts:
                    measure(text, out)
            if taken >= rows_wanted / len(groups):
                break
    return out


def measure(text: str, out: Counter) -> None:
    raw = text.encode()
    parsed = generic_result.parse(text)
    shape = generic_result.classify(text, parsed)[0]
    out[shape, "results"] += 1
    out[shape, "bytes"] += len(raw)
    if len(raw) <= INLINE_CUTOFF:
        return
    zstd = len(arms.encode_raw(raw, "zstd", 3))
    whole = min(zstd, len(arms.encode_raw(raw, "brotli", 5)), len(gzip.compress(raw)))
    out[shape, "over"] += 1
    out[shape, "over_bytes"] += len(raw)
    out[shape, "over_zstd"] += zstd
    out[shape, "over_whole"] += whole
    if parsed is None:
        for contract, _ in CONTRACTS:
            out[shape, f"{contract}_sent"] += whole
        return
    split, why = generic_result.split(parsed, INLINE_CUTOFF, INLINE_CUTOFF)
    arm, arm_bytes = table_arm(split) if split is not None else ("", 0)
    for contract, _ in CONTRACTS:
        reason = why
        if split is not None and contract == "text" and generic_result.text_style(text, parsed) is None:
            reason = "text is not a serialisation json.dumps reproduces"
        if reason:
            out[shape, f"{contract}_sent"] += whole
            out[contract, "refused", reason] += 1
            out[contract, "refused bytes", reason] += len(raw)
            continue
        sent = split.envelope_bytes + arm_bytes
        out[shape, f"{contract}_sent"] += min(sent, whole)
        out[shape, f"{contract}_split"] += 1
        out[shape, f"{contract}_split_bytes"] += len(raw)
        out[shape, f"{contract}_split_whole"] += whole
        out[shape, f"{contract}_split_sent"] += sent
        out[shape, f"{contract}_split_envelope"] += split.envelope_bytes
        out[shape, f"{contract}_split_smaller"] += int(sent < whole)
        out[shape, f"{contract}_split_saved"] += max(0, whole - sent)
        out[contract, "arm", arm] += 1
        if sent < whole:
            out[contract, "arm when smaller", arm] += 1


def sample(directory: Path, rows_per_file: int, workers: int, seconds: float) -> Counter:
    files = sorted(path for config in CONFIGS for path in (directory / config).glob("*.parquet"))
    if not files:
        raise SystemExit(f"no dataset files under {directory}")
    deadline = time.time() + seconds
    total: Counter = Counter({("files", "read"): len(files)})
    with multiprocessing.Pool(workers) as pool:
        for done, counts in enumerate(pool.imap_unordered(sample_file, [(path, rows_per_file, deadline) for path in files]), 1):
            total.update(counts)
            if done % 20 == 0:
                print(f"{done}/{len(files)} files, {total['runs', 'read']:,} runs", flush=True)
    return total


def sample_lines(c: Counter) -> list:
    shapes = [s for s in SHAPES if c[s, "results"]]
    all_results, all_bytes = sum(c[s, "results"] for s in shapes), sum(c[s, "bytes"] for s in shapes)

    def total(metric: str) -> int:
        return sum(c[s, metric] for s in shapes)

    lines = [f"Sample of the dataset: {c['runs', 'read']:,} runs from {c['files', 'read']} files (the first rows of every row group of "
             f"each), {all_results:,} results, {all_bytes / 1e6:,.1f} MB"
             + (f"; {c['stopped', 'by the time limit']} files were cut short by the time limit." if c["stopped", "by the time limit"] else "."),
             "The whole-result column is the smallest of gzip, zstd 3 and brotli 5, which is what the server picks for min_bytes; "
             "the selection columns are FORMAT_GENERIC_EXTRACT=smaller (the server's default is off, the whole-result column): a result's record array goes "
             "through the smallest table arm (Parquet zstd, Arrow IPC zstd, JSON + zstd) with the envelope inline when "
             "`generic_result` allows the split and that is fewer bytes than the whole result, which is sent otherwise.", "",
             "| shape | results | over the cutoff | their share of bytes | plain, MB | zstd only | whole result, best codec | "
             + " | ".join(f"selection, {label}" for _, label in CONTRACTS) + " |", "|---|---|---|---|---|---|---|---|---|"]
    for s in [*shapes, "all"]:
        get = total if s == "all" else (lambda metric, s=s: c[s, metric])
        results = all_results if s == "all" else c[s, "results"]
        lines.append(f"| {s} | {results:,} | {share(get('over'), results)} | {share(get('over_bytes'), all_bytes)} | {get('over_bytes') / 1e6:,.1f} | "
                     f"{share(get('over_zstd'), get('over_bytes'))} | {share(get('over_whole'), get('over_bytes'))} | "
                     + " | ".join(share(get(f"{contract}_sent"), get("over_bytes")) for contract, _ in CONTRACTS) + " |")
    inline = all_bytes - total("over_bytes")
    lines += ["", "All sampled results, inline ones included, against plain: "
              + f"whole result {share(inline + total('over_whole'), all_bytes)}; "
              + "; ".join(f"selection {label} {share(inline + total(f'{contract}_sent'), all_bytes)}" for contract, label in CONTRACTS) + "."]

    lines += ["", "Results whose record array can be split out exactly (what FORMAT_GENERIC_EXTRACT=always would split):", "",
              "| contract | results | share of results over the cutoff | their plain bytes, MB | whole result, best codec | "
              "envelope + table arm, always | split is the smaller | bytes `smaller` saves against whole |", "|---|---|---|---|---|---|---|---|"]
    for contract, label in CONTRACTS:
        n, plain = total(f"{contract}_split"), total(f"{contract}_split_bytes")
        lines.append(f"| {label} | {n:,} | {share(n, total('over'))} | {plain / 1e6:,.1f} | {share(total(f'{contract}_split_whole'), plain)} | "
                     f"{share(total(f'{contract}_split_sent'), plain)} | {total(f'{contract}_split_smaller'):,} ({share(total(f'{contract}_split_smaller'), n)}) | "
                     f"{total(f'{contract}_split_saved'):,} ({share(total(f'{contract}_split_saved'), total(f'{contract}_split_whole'))}) |")

    def arm_counts(contract: str, kind: str) -> str:
        chosen = sorted(((key[2], n) for key, n in c.items() if key[:2] == (contract, kind)), key=lambda kv: -kv[1])
        return ", ".join(f"{arm} {n:,}" for arm, n in chosen) or "none"

    for contract, label in CONTRACTS:
        refused = sorted(((key[2], n) for key, n in c.items() if key[:2] == (contract, "refused")), key=lambda kv: -kv[1])
        lines += ["", f"Priced {label}: smallest table arm {arm_counts(contract, 'arm')}; where the split is the smaller, "
                  f"{arm_counts(contract, 'arm when smaller')}. JSON results over the cutoff that cannot be split, by the first reason that applied:", "",
                  "| reason | results | plain bytes, MB |", "|---|---|---|"]
        lines += [f"| {reason} | {n:,} | {c[contract, 'refused bytes', reason] / 1e6:,.1f} |" for reason, n in refused]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", default="results/census/toucan_full.csv")
    ap.add_argument("--dataset", default="results/census/toucan", help="downloaded dataset files; pass '' to skip the sample")
    ap.add_argument("--out", default="results/generic_arm")
    ap.add_argument("--rows-per-file", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=420.0, help="time limit for the sample; files still running stop there")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = census_rows(Path(args.census))
    with (out / "census_by_shape.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = census_lines(rows)
    if args.dataset and Path(args.dataset).is_dir():
        counts = sample(Path(args.dataset), args.rows_per_file, args.workers, args.seconds)
        with (out / "sample_counts.csv").open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["key", "value"])
            writer.writerows(sorted((" / ".join(key), value) for key, value in counts.items()))
        lines += ["", *sample_lines(counts)]
    else:
        lines += ["", "No dataset files: the extraction of embedded record arrays was not measured."]
    text = "\n".join(lines) + "\n"
    (out / "generic_arm.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
