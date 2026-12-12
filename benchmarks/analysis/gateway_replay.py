"""Recorded runs of three agent benchmarks replayed through the gateway: bytes on the wire per benchmark and per MCP
server, how each result was sent, and time on shaped links, against forwarding every result unchanged.

Reads results/gateway/<name>_<mode>.csv (benchmarks/scripts/run_gateway_replay.sh) and
results/gateway/<name>_<link>_<setting>.csv (benchmarks/scripts/run_gateway_netem.sh) and writes next to them:

    benchmarks.md   calls, results over the cutoff and bytes per recording
    servers.md      the same per MCP server
    arms.md         how results over the cutoff were sent
    compression.md  bytes against HTTP compression of the unchanged results, and with the slim descriptor
    netem.md        seconds per link from the selector's rules to the cost model with sampled sizes, one step at a time
    netem_http.md   seconds per link against HTTP compression
    repeats.md      the settings run three times: the three totals and the median
    models.md       every MCPMark model on the shaped links
    by_cost.md      bytes and seconds with the Content-Encoding chosen by cost
    encodings.md    which Content-Encoding the server chose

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
HTTP = (("http_gzip", "HTTP gzip"), ("http_zstd", "HTTP zstd"), ("http_br", "HTTP brotli"))
AGAINST_HTTP = (*HTTP, SETTINGS[2], SETTINGS[4])
SLIM = ("slim", "slim gateway")
BY_COST = (HTTP[1], HTTP[2], ("http_auto", "HTTP encoding by cost"), SETTINGS[4], SLIM)
REPEATED = (("passthrough", "forwarded unchanged"), HTTP[1], HTTP[2], SETTINGS[2], SETTINGS[4], BY_COST[2], SLIM)
REPEATS = ("", "_r2", "_r3")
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


def compression_md(folder: Path) -> str:
    """Bytes on the wire as a share of the results forwarded unchanged: compression at the transport against the gateway."""
    columns = (*HTTP, SLIM)
    lines = ["| recording | results | bytes forwarded unchanged | " + " | ".join(title for _, title in HTTP) + " | through the gateway | "
             + SLIM[1] + " |", "|---|---|---|" + "---|" * (len(columns) + 1)]
    split = {name for name, _, _ in PER_SERVER}
    for name, title in RECORDINGS:
        pair = _pair(folder, name)
        runs = {key: _rows(folder / f"{name}_{key}.csv") for key, _ in columns if (folder / f"{name}_{key}.csv").exists()}
        if pair is None or not runs:
            continue
        base, sent = pair
        large = [int(r["result_bytes"]) > CUTOFF for r in base]
        groups = [("all", [True] * len(base))]
        if name in split:
            groups += [("at or under the cutoff", [not k for k in large]), ("over the cutoff", large)]
        for label, keep in groups:
            def total(rows):
                return sum(_wire(r) for r, k in zip(rows, keep) if k)
            raw = total(base)
            cells = [f"{100 * total(runs[key]) / raw:.1f}%" if key in runs and len(runs[key]) == len(base) else "not run" for key, _ in columns]
            cells.insert(len(HTTP), f"{100 * total(sent) / raw:.1f}%")
            lines.append(f"| {title} | {label} ({sum(keep):,}) | {raw:,} | " + " | ".join(cells) + " |")
    return "\n".join(lines) if len(lines) > 2 else "not run"


def _seconds(path: Path, keep=None) -> float | None:
    if not path.exists():
        return None
    return sum(float(r["seconds"]) for r in _rows(path) if keep is None or keep(r))


def models_md(folder: Path) -> str:
    """Every MCPMark model on the shaped links: forwarding unchanged, the delivery cost model with sampled sizes, HTTP brotli."""
    settings = (SETTINGS[4], HTTP[2])
    lines = ["| recording | link | results | forwarded unchanged | " + " | ".join(title for _, title in settings) + " |", "|---|---|---|---|---|---|"]
    groups = (("all", lambda r: True), ("over 64 KB", lambda r: int(r["result_bytes"]) > 65536))
    for name, recording in RECORDINGS[:6]:
        for link, title in LINKS:
            for label, keep in groups:
                was = _seconds(folder / f"{name}_{link}_passthrough.csv", keep)
                runs = [_seconds(folder / f"{name}_{link}_{key}.csv", keep) for key, _ in settings]
                if None in (was, *runs):
                    continue
                count = sum(keep(r) for r in _rows(folder / f"{name}_{link}_passthrough.csv"))
                lines.append(f"| {recording} | {title} | {label} ({count:,}) | {was:.1f} | "
                             + " | ".join(f"{s:.1f} ({100 * (s / was - 1):+.0f}%)" for s in runs) + " |")
    return "\n".join(lines) if len(lines) > 2 else "not run"


def repeats_md(folder: Path, name: str = "claude-sonnet-4_run-1") -> str:
    """Each setting run three times: the three totals, and the median against the median of forwarding unchanged."""
    lines = ["| link | results | setting | three runs (s) | median (s) | against forwarding unchanged | lowest and highest run against it |",
             "|---|---|---|---|---|---|---|"]
    groups = (("all", None), ("over the cutoff", lambda r: int(r["result_bytes"]) > CUTOFF), ("over 64 KB", lambda r: int(r["result_bytes"]) > 65536))
    for link, title in LINKS:
        for label, keep in groups:
            runs = {key: [_seconds(folder / f"{name}_{link}_{key}{suffix}.csv", keep) for suffix in REPEATS] for key, _ in REPEATED}
            if None in runs["passthrough"]:
                continue
            was = sorted(runs["passthrough"])[1]
            for key, setting in REPEATED:
                if None in runs[key]:
                    continue
                low, median, high = sorted(runs[key])
                change = "" if key == "passthrough" else f"{100 * (median / was - 1):+.1f}%"
                lines.append(f"| {title} | {label} | {setting} | " + ", ".join(f"{s:.1f}" for s in runs[key]) + f" | {median:.1f} | {change} | "
                             f"{100 * (low / was - 1):+.1f}% to {100 * (high / was - 1):+.1f}% |")
    return "\n".join(lines) if len(lines) > 2 else "not run"


def by_cost_md(folder: Path) -> str:
    """Per recording and link: bytes on the wire and seconds for each setting, against the results forwarded unchanged."""
    lines = ["| recording | link | forwarded unchanged | " + " | ".join(title for _, title in BY_COST) + " |", "|---|---|---|" + "---|" * len(BY_COST)]
    for name, recording, _ in PER_SERVER:
        for link, title in LINKS:
            path = folder / f"{name}_{link}_passthrough.csv"
            if not path.exists() or not (folder / f"{name}_{link}_http_auto.csv").exists():
                continue
            base = _rows(path)
            raw, was = sum(_wire(r) for r in base), sum(float(r["seconds"]) for r in base)
            cells = []
            for key, _ in BY_COST:
                rows = _rows(folder / f"{name}_{link}_{key}.csv") if (folder / f"{name}_{link}_{key}.csv").exists() else []
                seconds = sum(float(r["seconds"]) for r in rows)
                cells.append(f"{100 * sum(_wire(r) for r in rows) / raw:.1f}%, {seconds:.1f} s ({100 * (seconds / was - 1):+.1f}%)"
                             if len(rows) == len(base) else "not run")
            lines.append(f"| {recording} | {title} | {raw:,} bytes, {was:.1f} s | " + " | ".join(cells) + " |")
    return "\n".join(lines) if len(lines) > 2 else "not run"


def encodings_md(folder: Path) -> str:
    """Which Content-Encoding the server chose for the replies, per recording and link."""
    lines = ["| recording | link | replies | encoding chosen |", "|---|---|---|---|"]
    for name, recording, _ in PER_SERVER:
        for link, title in LINKS:
            path = folder / f"{name}_{link}_http_auto.csv"
            if not path.exists():
                continue
            rows = _rows(path)
            counts = Counter(row["http"] or "none" for row in rows)
            lines.append(f"| {recording} | {title} | {len(rows):,} | " + ", ".join(f"{what} {n:,}" for what, n in counts.most_common()) + " |")
    return "\n".join(lines) if len(lines) > 2 else "not run"


def netem_md(folder: Path, name: str, recording: str, settings: tuple = SETTINGS) -> str:
    head = "| recording | link | results | forwarded unchanged | " + " | ".join(title for _, title in settings) + " |"
    lines = [head, "|---|---|---|---|" + "---|" * len(settings)]
    for link, title in LINKS:
        path = folder / f"{name}_{link}_passthrough.csv"
        if not path.exists():
            continue
        base = _rows(path)
        runs = {key: _rows(folder / f"{name}_{link}_{key}.csv") for key, _ in settings if (folder / f"{name}_{link}_{key}.csv").exists()}

        def total(rows, keep):
            return sum(float(r["seconds"]) for r, k in zip(rows, keep) if k)

        servers = Counter(r["server"] for r in base)
        groups = [(server, [r["server"] == server for r in base]) for server in sorted(servers)] if len(servers) <= 6 else []
        groups += [("all", [True] * len(base)), ("all, results over the cutoff", [int(r["result_bytes"]) > CUTOFF for r in base]),
                   ("all, results over 64 KB", [int(r["result_bytes"]) > 65536 for r in base])]
        for label, keep in groups:
            was = total(base, keep)
            cells = [f"{total(runs[key], keep):.1f} ({100 * (total(runs[key], keep) / was - 1):+.0f}%)" if key in runs and len(runs[key]) == len(base)
                     else "not run" for key, _ in settings]
            lines.append(f"| {recording} | {title} | {label} ({sum(keep):,}) | {was:.1f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="results/gateway")
    args = ap.parse_args()
    folder = Path(args.folder)
    out = {"benchmarks.md": benchmarks_md(folder), "servers.md": servers_md(folder), "arms.md": arms_md(folder)}
    for file, settings in (("netem.md", SETTINGS), ("netem_http.md", AGAINST_HTTP)):
        shaped = [netem_md(folder, name, title, settings) for name, title, _ in PER_SERVER
                  if any((folder / f"{name}_{link}_passthrough.csv").exists() for link, _ in LINKS)]
        # one table: the header of the first, the rows of all
        out[file] = "\n".join([*shaped[0].splitlines()[:2], *(row for table in shaped for row in table.splitlines()[2:])]) if shaped else "not run"
    out["compression.md"] = compression_md(folder)
    out["repeats.md"] = repeats_md(folder)
    out["models.md"] = models_md(folder)
    out["by_cost.md"] = by_cost_md(folder)
    out["encodings.md"] = encodings_md(folder)
    for file, markdown in out.items():
        (folder / file).write_text(markdown + "\n")
        print(markdown + "\n")


if __name__ == "__main__":
    main()
