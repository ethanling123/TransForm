"""Tables on shaped links: JSON in the reply, JSON with Content-Encoding, and the selector.

Reads results/tables/<set><link>_<setting>.csv (benchmarks/scripts/run_tables_netem.sh; <set> is empty for BIRD dev,
`spider_` or `tpcds_`) and writes the tables next to them. Only calls that every setting of a link answered are counted.

    .venv/bin/python -m benchmarks.analysis.table_transport
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

LINKS = (("lan", "LAN"), ("wan", "WAN"), ("cellular", "cellular"))
SETTINGS = (("json_http_zstd", "JSON + HTTP zstd"), ("json_http_br", "JSON + HTTP brotli"), ("json_http_auto", "JSON + encoding by cost"),
            ("selector", "selector"), ("model_cost", "delivery cost model + sampled sizes"),
            ("model_cost_http_auto", "model + encoding by cost"))
BY_SIZE = (("all", 0), ("reply over 4 KB", 4096), ("reply over 64 KB", 65536), ("reply over 1 MB", 1_000_000))
REPEATS = ("", "_r2", "_r3")


ONCE = (("json", "records twice (the MCP library)"), ("jsononce_http_zstd", "once + HTTP zstd"), ("jsononce_http_br", "once + HTTP brotli"),
        ("selector", "selector"), ("model_cost", "delivery cost model + sampled sizes"))
ONCE_KEYS = ("jsononce", *(key for key, _ in ONCE))


def _runs(folder: Path, link: str, prefix: str = "", suffix: str = "", keys: tuple = ("json", *(key for key, _ in SETTINGS))) -> dict:
    """setting -> {(question_id, rep): row}, for the calls every setting answered. The first key is the baseline."""
    runs = {}
    for key in keys:
        path = folder / f"{prefix}{link}_{key}{suffix}.csv"
        if path.exists():
            with open(path, newline="") as fh:
                runs[key] = {(row["question_id"], row.get("rep", "")): row for row in csv.DictReader(fh)}
    if keys[0] not in runs:
        return {}
    common = set.intersection(*(set(rows) for rows in runs.values()))
    return {key: {q: row for q, row in rows.items() if q in common} for key, rows in runs.items()}


def _wire(row: dict) -> int:
    return int(row["reply_bytes"]) + int(row["fetched_bytes"])


def _seconds(row: dict) -> float:
    return float(row["seconds"])


def _as_records(row: dict) -> float:
    return float(row["seconds"]) + float(row["records_s"])


def _by_size(base: dict) -> list:
    return [(f"{label} ({len(keep):,})", keep) for label, floor in BY_SIZE
            if (keep := [q for q, row in base.items() if int(row["reply_bytes"]) > floor])]


def _by_shape(base: dict) -> list:
    shapes = sorted({q[0] for q in base}, key=lambda shape: [int(n) for n in shape.split("x")])
    return [(f"{int(shape.split('x')[0]):,} rows, {shape.split('x')[1]} columns", [q for q in base if q[0] == shape]) for shape in shapes] \
        + [("all", list(base))]


def _table(folder: Path, value, cell, prefix: str = "", groups=_by_size, what: str = "queries") -> str:
    lines = [f"| link | {what} | JSON in the reply | " + " | ".join(title for _, title in SETTINGS) + " |", "|---|---|---|" + "---|" * len(SETTINGS)]
    for link, title in LINKS:
        runs = _runs(folder, link, prefix)
        if not runs:
            continue
        for label, keep in groups(runs["json"]):
            was = sum(value(runs["json"][q]) for q in keep)
            cells = [cell(sum(value(runs[key][q]) for q in keep), was) if key in runs else "not run" for key, _ in SETTINGS]
            lines.append(f"| {title} | {label} | {cell(was, None)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) if len(lines) > 2 else "not run"


def _time(total: float, was) -> str:
    return f"{total:.1f}" if was is None else f"{total:.1f} ({100 * (total / was - 1):+.0f}%)"


def _share(total: int, was) -> str:
    return f"{total:,}" if was is None else f"{100 * total / was:.1f}%"


def chosen_md(folder: Path, prefix: str = "", keys: tuple = ("json", *(key for key, _ in SETTINGS))) -> str:
    """How the delivery cost model sent the results, and which encoding the transport chose for the JSON replies."""
    lines = ["| link | setting | how the results were sent |", "|---|---|---|"]
    for link, title in LINKS:
        runs = _runs(folder, link, prefix, keys=keys)
        for key, column, name in (("selector", "chosen", "selector"), ("model_cost", "chosen", "delivery cost model + sampled sizes"),
                                  ("json_http_auto", "http", "JSON + encoding by cost")):
            if key not in runs:
                continue
            counts = Counter(row[column] or "not encoded" for row in runs[key].values())
            lines.append(f"| {title} | {name} | " + ", ".join(f"{what.replace('_blob', '').replace('_', ' ')} {n:,}" for what, n in counts.most_common()) + " |")
    return "\n".join(lines) if len(lines) > 2 else "not run"


def repeats_md(folder: Path, prefix: str = "", settings: tuple = (("json", "JSON in the reply"), *SETTINGS)) -> str:
    """Each setting run three times: the three totals over all queries, and the median against the median of the first setting."""
    base, base_title = settings[0]
    lines = [f"| link | setting | three runs (s) | median (s) | against {base_title} | lowest and highest run against it |", "|---|---|---|---|---|---|"]
    for link, title in LINKS:
        runs = [_runs(folder, link, prefix, suffix, tuple(key for key, _ in settings)) for suffix in REPEATS]
        if not all(runs):
            continue
        common = set.intersection(*(set(run[base]) for run in runs))
        totals = {key: [sum(_seconds(run[key][q]) for q in common) for run in runs] for key in runs[0] if all(key in run for run in runs)}
        was = sorted(totals[base])[1]
        for key, setting in settings:
            if key not in totals:
                continue
            low, median, high = sorted(totals[key])
            change = "" if key == base else f"{100 * (median / was - 1):+.1f}%"
            lines.append(f"| {title} | {setting} | " + ", ".join(f"{s:.1f}" for s in totals[key]) + f" | {median:.1f} | {change} | "
                         f"{100 * (low / was - 1):+.1f}% to {100 * (high / was - 1):+.1f}% |")
    return "\n".join(lines) if len(lines) > 2 else "not run"


def once_md(folder: Path, prefix: str = "") -> str:
    """Seconds and bytes against a JSON reply that carries the records once, as compact text."""
    lines = ["| link | queries | | JSON, records once | " + " | ".join(title for _, title in ONCE) + " |", "|---|---|---|---|" + "---|" * len(ONCE)]
    for link, title in LINKS:
        runs = _runs(folder, link, prefix, keys=ONCE_KEYS)
        if not runs:
            continue
        base = runs["jsononce"]
        shaped = all(q[1] for q in base)  # a slice sent several times carries its repetition
        groups = _by_shape(base) if shaped else [(f"{label} ({len(keep):,})", keep) for label, floor in BY_SIZE
                                                 if (keep := [q for q in base if int(base[q]["reply_bytes"]) > floor])]
        for label, keep in groups:
            for what, value, cell in (("seconds", _seconds, _time), ("bytes", _wire, _share)):
                was = sum(value(base[q]) for q in keep)
                cells = [cell(sum(value(runs[key][q]) for q in keep), was) if key in runs else "not run" for key, _ in ONCE]
                lines.append(f"| {title} | {label} | {what} | {cell(was, None)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) if len(lines) > 2 else "not run"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="results/tables")
    args = ap.parse_args()
    folder = Path(args.folder)
    if not folder.exists():
        return
    out = {}
    for prefix, groups, what in (("", _by_size, "queries"), ("spider_", _by_size, "queries"), ("tpcds_", _by_shape, "result, three times")):
        out[f"{prefix}time.md"] = _table(folder, _seconds, _time, prefix, groups, what)
        out[f"{prefix}records.md"] = _table(folder, _as_records, _time, prefix, groups, what)
        out[f"{prefix}bytes.md"] = _table(folder, _wire, _share, prefix, groups, what)
        out[f"{prefix}chosen.md"] = chosen_md(folder, prefix)
    out["repeats.md"] = repeats_md(folder)
    out["once_repeats.md"] = repeats_md(folder, settings=(("jsononce", "JSON, records once"), *ONCE))
    for prefix in ("tpcds_", "lineitem_", "acs_", "ontime_"):
        out[f"{prefix}once_repeats.md"] = repeats_md(folder, prefix, settings=(("jsononce", "JSON, records once"), *ONCE))
    for prefix in ("", "spider_", "tpcds_", "live_", "lineitem_", "acs_", "ontime_"):
        out[f"{prefix}once.md"] = once_md(folder, prefix)
        out[f"{prefix}once_chosen.md"] = chosen_md(folder, prefix, ONCE_KEYS)
    for file, markdown in out.items():
        (folder / file).write_text(markdown + "\n")
        print(f"{file}\n{markdown}\n")


if __name__ == "__main__":
    main()
