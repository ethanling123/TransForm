"""Recorded runs of three agent benchmarks replayed through the gateway: bytes on the wire per benchmark and per MCP
server, how each result was sent, and time on shaped links, against forwarding every result unchanged.

Reads results/gateway/<name>_{passthrough,transform}.csv (benchmarks/scripts/run_gateway_replay.sh) and
results/gateway/<name>_<link>_<setting>.csv (benchmarks/scripts/run_gateway_netem.sh); writes benchmarks.md, servers.md,
arms.md and netem.md next to them.

    .venv/bin/python -m benchmarks.analysis.gateway_replay
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

RECORDINGS = (("claude-sonnet-4_run-1", "MCPMark, Claude Sonnet 4"), ("deepseek-chat_run-1", "MCPMark, DeepSeek Chat"),
              ("gemini-2-5-pro_run-1", "MCPMark, Gemini 2.5 Pro"), ("grok-4_run-1", "MCPMark, Grok 4"), ("o3_run-1", "MCPMark, o3"),
              ("qwen-3-max_run-1", "MCPMark, Qwen 3 Max"), ("atlas", "MCP-Atlas"), ("dynamic", "DynamicMCPBench"))
PER_SERVER = (("claude-sonnet-4_run-1", "MCPMark, Claude Sonnet 4", 10), ("atlas", "MCP-Atlas", 8), ("dynamic", "DynamicMCPBench", 8))
LINKS = (("lan", "LAN"), ("wan", "WAN"), ("cellular", "cellular"))
SETTINGS = (("rules", "selector"), ("rules_inline", "selector + inline rule"), ("cost_inline", "sampled sizes + inline rule"),
            ("model", "delivery cost model"), ("model_cost", "delivery cost model + sampled sizes"))
CUTOFF = 4096


def _rows(path: Path) -> list:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _wire(row: dict) -> int:
    return int(row["reply_bytes"]) + int(row["fetched_bytes"])


def _pair(folder: Path, name: str):
    base, sent = folder / f"{name}_passthrough.csv", folder / f"{name}_transform.csv"
    return (_rows(base), _rows(sent)) if base.exists() and sent.exists() else None


def benchmarks_md(folder: Path) -> str:
    lines = ["| recording | MCP servers | calls | over the cutoff | their share of the bytes | bytes forwarded unchanged | bytes through the gateway | share | results identical |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, title in RECORDINGS:
        pair = _pair(folder, name)
        if pair is None:
            continue
        base, sent = pair
        raw, wire = sum(_wire(r) for r in base), sum(_wire(r) for r in sent)
        large = [r for r in base if int(r["result_bytes"]) > CUTOFF]
        same = sum(b["same"] == "True" and s["same"] == "True" for b, s in zip(base, sent))
        lines.append(f"| {title} | {len({r['server'] for r in base})} | {len(base):,} | {len(large):,} ({100 * len(large) / len(base):.1f}%) | "
                     f"{100 * sum(_wire(r) for r in large) / raw:.1f}% | {raw:,} | {wire:,} | {100 * wire / raw:.1f}% | {same:,} of {len(base):,} |")
    return "\n".join(lines)


def servers_md(folder: Path) -> str:
    lines = ["| recording | server | calls | over the cutoff | bytes forwarded unchanged | bytes through the gateway | share |", "|---|---|---|---|---|---|---|"]
    for name, title, top in PER_SERVER:
        pair = _pair(folder, name)
        if pair is None:
            continue
        per = defaultdict(lambda: [0, 0, 0, 0])
        for b, s in zip(*pair):
            a = per[b["server"]]
            a[0] += 1
            a[1] += int(b["result_bytes"]) > CUTOFF
            a[2] += _wire(b)
            a[3] += _wire(s)
        ranked = sorted(per.items(), key=lambda kv: -kv[1][2])
        rest = [sum(a[i] for _, a in ranked[top:]) for i in range(4)]
        for server, a in ranked[:top] + ([(f"the other {len(ranked) - top}", rest)] if len(ranked) > top else []):
            lines.append(f"| {title} | {server} | {a[0]:,} | {a[1]:,} | {a[2]:,} | {a[3]:,} | {100 * a[3] / max(a[2], 1):.1f}% |")
    return "\n".join(lines)


def arms_md(folder: Path) -> str:
    """How results over the cutoff were sent. A result with two large parts counts once, under both arms joined."""
    lines = ["| recording | how the result was sent | calls | bytes forwarded unchanged | bytes through the gateway | share |", "|---|---|---|---|---|---|"]
    names = {"": "forwarded unchanged (small, an error, or nothing to gain)"}
    for name, title, _ in PER_SERVER:
        pair = _pair(folder, name)
        if pair is None or "arms" not in pair[1][0]:
            continue
        per = defaultdict(lambda: [0, 0, 0])
        for b, s in zip(*pair):
            a = per[s["arms"]]
            a[0] += 1
            a[1] += _wire(b)
            a[2] += _wire(s)
        for arms, a in sorted(per.items(), key=lambda kv: -kv[1][1]):
            label = names.get(arms, " + ".join("text that repeats the structured content, not sent" if arm == "copy" else arm.replace("_blob", "")
                                               for arm in arms.split()))
            lines.append(f"| {title} | {label} | {a[0]:,} | {a[1]:,} | {a[2]:,} | {100 * a[2] / max(a[1], 1):.1f}% |")
    return "\n".join(lines)


def netem_md(folder: Path, name: str, recording: str) -> str:
    head = "| recording | link | results | forwarded unchanged | " + " | ".join(title for _, title in SETTINGS) + " |"
    lines = [head, "|---|---|---|---|" + "---|" * len(SETTINGS)]
    for link, title in LINKS:
        path = folder / f"{name}_{link}_passthrough.csv"
        if not path.exists():
            continue
        base = _rows(path)
        runs = {key: _rows(folder / f"{name}_{link}_{key}.csv") for key, _ in SETTINGS if (folder / f"{name}_{link}_{key}.csv").exists()}

        def total(rows, keep):
            return sum(float(r["seconds"]) for r, k in zip(rows, keep) if k)

        servers = Counter(r["server"] for r in base)
        groups = [(server, [r["server"] == server for r in base]) for server in sorted(servers)] if len(servers) <= 6 else []
        groups += [("all", [True] * len(base)), ("all, results over the cutoff", [int(r["result_bytes"]) > CUTOFF for r in base]),
                   ("all, results over 64 KB", [int(r["result_bytes"]) > 65536 for r in base])]
        for label, keep in groups:
            was = total(base, keep)
            cells = [f"{total(runs[key], keep):.1f} ({100 * (total(runs[key], keep) / was - 1):+.0f}%)" if key in runs and len(runs[key]) == len(base)
                     else "not run" for key, _ in SETTINGS]
            lines.append(f"| {recording} | {title} | {label} ({sum(keep):,}) | {was:.1f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def large_md(folder: Path, name: str = "mcpmark_large") -> str:
    """The largest results only, each timed five times: seconds summed over the calls, per link and setting."""
    settings = (("passthrough", "forwarded unchanged"), *SETTINGS[1:])
    lines = ["| link | results | " + " | ".join(title for _, title in settings) + " |", "|---|---|" + "---|" * len(settings)]
    for link, title in LINKS:
        runs = {key: _rows(folder / f"{name}_{link}_{key}.csv") for key, _ in settings if (folder / f"{name}_{link}_{key}.csv").exists()}
        if "passthrough" not in runs:
            continue
        was = sum(float(r["seconds"]) for r in runs["passthrough"])
        cells = []
        for key, _ in settings:
            if key not in runs:
                cells.append("not run")
                continue
            total = sum(float(r["seconds"]) for r in runs[key])
            cells.append(f"{total:.1f}" + ("" if key == "passthrough" else f" ({100 * (total / was - 1):+.0f}%)"))
        lines.append(f"| {title} | {len(runs['passthrough']):,} | " + " | ".join(cells) + " |")
    return "\n".join(lines) if len(lines) > 2 else "not run"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="results/gateway")
    args = ap.parse_args()
    folder = Path(args.folder)
    out = {"benchmarks.md": benchmarks_md(folder), "servers.md": servers_md(folder), "arms.md": arms_md(folder)}
    shaped = [netem_md(folder, name, title) for name, title, _ in PER_SERVER if any((folder / f"{name}_{link}_passthrough.csv").exists() for link, _ in LINKS)]
    # one table: the header of the first, the rows of all
    out["netem.md"] = "\n".join([*shaped[0].splitlines()[:2], *(row for table in shaped for row in table.splitlines()[2:])]) if shaped else "not run"
    out["large.md"] = large_md(folder)
    for file, markdown in out.items():
        (folder / file).write_text(markdown + "\n")
        print(markdown + "\n")


if __name__ == "__main__":
    main()
