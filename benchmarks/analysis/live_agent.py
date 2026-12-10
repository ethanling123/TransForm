"""Tables for the live agent run (benchmarks/sweeps/live_agent.py): what the model did, and what share of a task's time
is delivery once the same calls are sent over shaped links (results/tables/live_<link>_<setting>.csv).

    .venv/bin/python -m benchmarks.analysis.live_agent
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import median

LINKS = (("lan", "LAN"), ("wan", "WAN"), ("cellular", "cellular"))
SETTINGS = (("json", "JSON, records twice"), ("jsononce", "JSON, records once"), ("jsononce_http_zstd", "once + HTTP zstd"),
            ("jsononce_http_br", "once + HTTP brotli"), ("selector", "selector"), ("model_cost", "delivery cost model + sampled sizes"))


def _read(path: Path) -> list:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def run_md(folder: Path) -> str:
    tasks, turns = _read(folder / "tasks.csv"), _read(folder / "turns.csv")
    graded = [t for t in tasks if t["correct"] != ""]
    calls = [t for t in turns if t["sql_ok"] == "1"]
    failed = sum(t["sql_ok"] == "0" for t in turns)
    rows = sorted(int(t["n_rows"]) for t in calls)
    model_s = [float(t["model_s"]) for t in tasks]
    lines = ["| | |", "|---|---|",
             f"| questions | {len(tasks):,} |",
             f"| last result equals the gold query's | {sum(int(t['correct']) for t in graded):,} of {len(graded):,} ({100 * sum(int(t['correct']) for t in graded) / len(graded):.1f}%) |",
             f"| calls to the model | {len(turns):,} ({len(turns) / len(tasks):.2f} per question) |",
             f"| tool calls that returned a result | {len(calls):,} |",
             f"| tool calls that failed | {failed:,} |",
             f"| rows per result: median, 90th, 99th percentile, largest | {rows[len(rows) // 2]:,}, {rows[len(rows) * 9 // 10]:,}, {rows[len(rows) * 99 // 100]:,}, {rows[-1]:,} |",
             f"| results of more than 1,000 rows | {sum(r > 1000 for r in rows):,} |",
             f"| seconds in the model: total, median per question | {sum(model_s):,.0f}, {median(model_s):.2f} |",
             f"| tokens: prompt, completion | {sum(int(t['prompt_tokens']) for t in tasks):,}, {sum(int(t['completion_tokens']) for t in tasks):,} |"]
    return "\n".join(lines)


def share_md(folder: Path, tables: Path) -> str:
    """Seconds of delivery for the run's calls per setting and link, and delivery as a share of model time plus delivery."""
    model_s = sum(float(t["model_s"]) for t in _read(folder / "tasks.csv"))
    lines = ["| link | | " + " | ".join(title for _, title in SETTINGS) + " |", "|---|---|" + "---|" * len(SETTINGS)]
    for link, title in LINKS:
        runs = {key: {row["question_id"]: float(row["seconds"]) for row in _read(path)}
                for key, _ in SETTINGS if (path := tables / f"live_{link}_{key}.csv").exists()}
        if not runs:
            continue
        common = set.intersection(*(set(run) for run in runs.values()))
        totals = {key: sum(run[q] for q in common) for key, run in runs.items()}
        lines.append(f"| {title} | delivery (s), {len(common):,} calls | " + " | ".join(f"{totals[key]:.1f}" if key in totals else "not run" for key, _ in SETTINGS) + " |")
        lines.append(f"| {title} | share of the run | " + " | ".join(
            f"{100 * totals[key] / (model_s + totals[key]):.1f}%" if key in totals else "not run" for key, _ in SETTINGS) + " |")
    return "\n".join(lines) if len(lines) > 2 else "not run"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="results/live")
    ap.add_argument("--tables", default="results/tables")
    args = ap.parse_args()
    folder = Path(args.folder)
    if not (folder / "tasks.csv").exists():
        return
    for file, markdown in (("run.md", run_md(folder)), ("share.md", share_md(folder, Path(args.tables)))):
        (folder / file).write_text(markdown + "\n")
        print(f"{file}\n{markdown}\n")


if __name__ == "__main__":
    main()
