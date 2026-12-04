"""The delivery cost model against the selector's rules on shaped links (benchmarks/scripts/run_delivery_netem.sh).

One row per link and table size: the fastest and the slowest arm when each is forced (JSON records inline, Parquet, Arrow
IPC and compressed JSON behind a link), then the selector under min_latency with each server setting, with the arm and the
transport it chose.

    .venv/bin/python -m benchmarks.analysis.delivery_cost --out results/delivery_cost/netem.md
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

SETTINGS = (("rules", "rules"), ("rules_inline", "rules + inline rule"), ("model", "cost model, link configured"),
            ("model_learned", "cost model, link learned"))
FORCED = ("json", "parquet_blob", "arrow_ipc_blob", "json_zstd_blob")
LINKS = (("lan", "LAN"), ("wan", "WAN"), ("cellular", "cellular"))


def _rows(path: Path) -> dict:
    with open(path, newline="") as fh:
        return {(r["workload"], r["strategy"]): r for r in csv.DictReader(fh) if r["workload"].startswith(("text arm", "learned"))}


def table_md(folder: Path) -> str:
    ms = lambda r: float(r["seconds"]) * 1000
    lines = ["| link | rows | JSON bytes | fastest forced arm | slowest forced arm | " + " | ".join(title for _, title in SETTINGS) + " |",
             "|---|---|---|---|---|" + "---|" * len(SETTINGS)]
    learned, totals = [], {key: 0.0 for key, _ in SETTINGS}
    for link, title in LINKS:
        data = {key: _rows(folder / f"delivery_{link}_{key}.csv") for key, _ in SETTINGS if (folder / f"delivery_{link}_{key}.csv").exists()}
        if "rules" not in data:
            continue
        got = [r["strategy"] for (w, _), r in data.get("model_learned", {}).items() if w == "learned link"]
        if got:
            learned.append(f"{title}: {', '.join(s.replace('server ', '').replace(' estimate =', '') for s in got)}")
        for workload in dict.fromkeys(w for w, _ in data["rules"] if w.startswith("text arm")):
            forced = {arm: ms(data["rules"][(workload, arm)]) for arm in FORCED}
            fast, slow = min(forced, key=forced.get), max(forced, key=forced.get)
            cells = []
            for key, _ in SETTINGS:
                row = data.get(key, {}).get((workload, "selector min_latency"))
                if row is None:
                    cells.append("not run")
                    continue
                totals[key] += ms(row)
                arm = row["arm"].replace("_blob", "")
                cells.append(f"{ms(row):.0f} ({arm if 'inline' in arm or arm == 'json' or arm.endswith('_stream') else arm + ' link'})")
            lines.append(f"| {title} | {workload.split()[2]} | {int(data['rules'][(workload, 'json')]['wire_bytes']):,} | "
                         f"{forced[fast]:.0f} ({fast.replace('_blob', '')}) | {forced[slow]:.0f} ({slow.replace('_blob', '')}) | " + " | ".join(cells) + " |")
    lines.append("| all cells, sum | | | | | " + " | ".join(f"{totals[key]:.0f}" for key, _ in SETTINGS) + " |")
    lines += ["", "Milliseconds for the tool call, the fetch if there is one, and the decode; medians of seven after a warm-up. "
              "`inline` after a blob arm means its bytes came back in the tool result's `_meta`; `json` is JSON records inline. "
              "Forced arms are separate tool calls, measured in the `rules` run."]
    if learned:
        lines += ["", "What the server had learned when it chose: " + "; ".join(learned) + "."]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--netem", default="results/netem_docker")
    ap.add_argument("--out", default="results/delivery_cost/netem.md")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    markdown = table_md(Path(args.netem))
    out.write_text(markdown + "\n")
    print(markdown)


if __name__ == "__main__":
    main()
