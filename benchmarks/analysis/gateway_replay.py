"""Recorded runs of three agent benchmarks replayed through the gateway: bytes on the wire per benchmark and per MCP
server, how each result was sent, and time on shaped links, against forwarding every result unchanged.

Reads results/gateway/<name>_{passthrough,transform}.csv (benchmarks/scripts/run_gateway_replay.sh) and
results/gateway/<name>_<link>_<setting>.csv (benchmarks/scripts/run_gateway_netem.sh); writes benchmarks.md, servers.md,
arms.md, netem.md and large.md next to them, and compression.md and netem_http.md for the baseline that compresses the
HTTP response instead (results/gateway/<name>_http_{gzip,zstd,br}.csv and <name>_<link>_http_{gzip,zstd,br}.csv),
netem_stacked.md for the gateway with its responses compressed as well, learned.md for the link learned from the client's
reports (the estimates from learned_link.log, the lines the replay printed) and repeats.md for the runs made three times.

    .venv/bin/python -m benchmarks.analysis.gateway_replay
"""

from __future__ import annotations

import argparse
import ast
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
STACKED_BYTES = (("transform_http_zstd", "gateway + HTTP zstd"), ("transform_http_br", "gateway + HTTP brotli"),
                 ("slim", "slim gateway"), ("slim_http_br", "slim gateway + HTTP brotli"))
BY_COST = (HTTP[1], HTTP[2], ("http_auto", "HTTP encoding by cost"), SETTINGS[4], ("slim", "slim gateway"))
STACKED = (HTTP[1], HTTP[2], SETTINGS[4], ("model_cost_http_zstd", "model + sampled sizes + HTTP zstd"),
           ("model_cost_http_br", "model + sampled sizes + HTTP brotli"))
LEARNED = (("model", "model_learned", "delivery cost model"), ("model_cost", "model_cost_learned", "delivery cost model + sampled sizes"))
REPEATED = (("passthrough", "forwarded unchanged"), ("http_zstd", "HTTP zstd"), ("http_br", "HTTP brotli"), SETTINGS[2], SETTINGS[4],
            STACKED[4], BY_COST[2], BY_COST[4])
REPEATS = ("", "_r2", "_r3")
SHAPES = {"lan": (1000, 2), "wan": (50, 80), "cellular": (10, 160)}  # Mbit/s and round trip in ms, as run_gateway_netem.sh shapes them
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
    columns = (*HTTP, *STACKED_BYTES)
    lines = ["| recording | results | bytes forwarded unchanged | " + " | ".join(title for _, title in HTTP) + " | through the gateway | "
             + " | ".join(title for _, title in STACKED_BYTES) + " |", "|---|---|---|" + "---|" * (len(columns) + 1)]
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


def learned_md(folder: Path, name: str = "claude-sonnet-4_run-1") -> str:
    """The delivery cost model told its link against the same model learning it from the client's reports."""
    log = folder / "learned_link.log"
    learned = {}
    for line in log.read_text().splitlines() if log.exists() else ():
        label, _, estimate = line.partition(": link as the server learned it: ")
        fields = ast.literal_eval(estimate)
        learned[label] = (float(fields["link_mbps_estimate"]), float(fields["link_rtt_ms_estimate"]))
    lines = ["| link | setting | link as shaped | link as learned | forwarded unchanged (s) | configured (s) | learned (s) |", "|---|---|---|---|---|---|---|"]
    for link, title in LINKS:
        was = _seconds(folder / f"{name}_{link}_passthrough.csv")
        for configured, key, setting in LEARNED:
            told, taught = _seconds(folder / f"{name}_{link}_{configured}.csv"), _seconds(folder / f"{name}_{link}_{key}.csv")
            if None in (was, told, taught) or f"{name}_{link}_{key}" not in learned:
                continue
            mbps, rtt = learned[f"{name}_{link}_{key}"]
            lines.append(f"| {title} | {setting} | {SHAPES[link][0]:,} Mbit/s, {SHAPES[link][1]} ms | {mbps:,.1f} Mbit/s, {rtt:.1f} ms | {was:.1f} | "
                         f"{told:.1f} ({100 * (told / was - 1):+.0f}%) | {taught:.1f} ({100 * (taught / was - 1):+.0f}%) |")
    return "\n".join(lines) if len(lines) > 2 else "not run"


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


def sweep_md(folder: Path, name: str = "sweep") -> str:
    """Results that compress poorly, by size (benchmarks/gateway/size_sweep.py): seconds summed over the results of a size."""
    settings = (HTTP[1], SETTINGS[0], SETTINGS[1], SETTINGS[3], SETTINGS[4])
    lines = ["| link | result as JSON | results | forwarded unchanged | " + " | ".join(title for _, title in settings)
             + " | how the model sent it |", "|---|---|---|---|" + "---|" * (len(settings) + 1)]
    sent = {"text_inline": "text in the reply", "+meta": "in the reply", "": "behind a link"}
    for link, title in LINKS:
        path = folder / f"{name}_{link}_passthrough.csv"
        if not path.exists():
            continue
        base = _rows(path)
        runs = {key: _rows(folder / f"{name}_{link}_{key}.csv") for key, _ in settings if (folder / f"{name}_{link}_{key}.csv").exists()}
        sizes = sorted({int(r["result_bytes"]) // 1024 for r in base})
        for size in sizes:
            keep = [int(r["result_bytes"]) // 1024 == size for r in base]
            was = sum(float(r["seconds"]) for r, k in zip(base, keep) if k)
            cells = []
            for key, _ in settings:
                total = sum(float(r["seconds"]) for r, k in zip(runs.get(key, ()), keep) if k)
                cells.append(f"{total:.2f} ({100 * (total / was - 1):+.0f}%)" if key in runs else "not run")
            arms = Counter(r["arms"] for r, k in zip(runs.get("model_cost", ()), keep) if k)
            how = ", ".join(f"{arm.split('_')[0]} {sent['+meta' if arm.endswith('+meta') else '']}" if arm != "text_inline" else sent[arm]
                            for arm in arms)
            lines.append(f"| {title} | {size:,} KB | {sum(keep)} | {was:.2f} | " + " | ".join(cells) + f" | {how} |")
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


def corpus_md(folder: Path, name: str = "corpus") -> str:
    """The JSON corpus (benchmarks.gateway.recordings corpus) per source and link: bytes and seconds against forwarding unchanged."""
    lines = ["| link | source | results | forwarded unchanged | " + " | ".join(title for _, title in BY_COST) + " |", "|---|---|---|---|" + "---|" * len(BY_COST)]
    for link, title in LINKS:
        path = folder / f"{name}_{link}_passthrough.csv"
        if not path.exists():
            continue
        base = _rows(path)
        runs = {key: rows for key, _ in BY_COST
                if (folder / f"{name}_{link}_{key}.csv").exists() and len(rows := _rows(folder / f"{name}_{link}_{key}.csv")) == len(base)}
        for source in (*sorted({r["server"] for r in base}), "all"):
            keep = [source in ("all", r["server"]) for r in base]

            def total(rows, value):
                return sum(value(r) for r, k in zip(rows, keep) if k)

            raw, was = total(base, _wire), total(base, lambda r: float(r["seconds"]))
            cells = [f"{100 * total(runs[key], _wire) / raw:.1f}%, {total(runs[key], lambda r: float(r['seconds'])):.1f} s "
                     f"({100 * (total(runs[key], lambda r: float(r['seconds'])) / was - 1):+.0f}%)" if key in runs else "not run" for key, _ in BY_COST]
            lines.append(f"| {title} | {source} | {sum(keep):,} | {raw:,} bytes, {was:.1f} s | " + " | ".join(cells) + " |")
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
    for file, settings in (("netem.md", SETTINGS), ("netem_http.md", AGAINST_HTTP), ("netem_stacked.md", STACKED)):
        shaped = [netem_md(folder, name, title, settings) for name, title, _ in PER_SERVER
                  if any((folder / f"{name}_{link}_passthrough.csv").exists() for link, _ in LINKS)]
        # one table: the header of the first, the rows of all
        out[file] = "\n".join([*shaped[0].splitlines()[:2], *(row for table in shaped for row in table.splitlines()[2:])]) if shaped else "not run"
    out["large.md"] = large_md(folder)
    out["compression.md"] = compression_md(folder)
    out["learned.md"] = learned_md(folder)
    out["repeats.md"] = repeats_md(folder)
    out["models.md"] = models_md(folder)
    out["sweep.md"] = sweep_md(folder)
    out["by_cost.md"] = by_cost_md(folder)
    out["encodings.md"] = encodings_md(folder)
    out["corpus.md"] = corpus_md(folder)
    for file, markdown in out.items():
        (folder / file).write_text(markdown + "\n")
        print(markdown + "\n")


if __name__ == "__main__":
    main()
