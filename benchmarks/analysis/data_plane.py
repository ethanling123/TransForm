"""Tables for the data-plane experiments run in the two-container network (results/netem_docker/*.csv).

    .venv/bin/python -m benchmarks.analysis.data_plane
"""

from __future__ import annotations

import csv
from pathlib import Path

D = Path("results/netem_docker")


def load(name):
    path = D / f"{name}.csv"
    return list(csv.DictReader(open(path))) if path.exists() else None


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


INLINE_SMALL = ("small 2K rows", "5K rows")  # from the five-repetition runs; larger results from the nine-repetition runs


def inline():
    """One row per link and result size: descriptor plus fetch, always inline, and the inline rule with a configured or learned link.

    The learned column is shown for the larger results only: those runs measured the round trip on the data plane.
    """
    def calls(name):
        return {r["workload"].replace("breakdown ", ""): r for r in load(name) or [] if r["strategy"].startswith("selector call")}

    def cell(row, base):
        if row is None:
            return "-"
        seconds = float(row["seconds"])
        return f"{seconds:.3f} s ({seconds / base - 1:+.0%}, {'inlined' if 'inline' in row['arm'] else 'link'})"

    rows = []
    for prof, label in (("lan", "LAN"), ("wan", "WAN"), ("cellular", "cellular")):
        for prefix in ("inline", "inline_large"):
            runs = {tag: calls(f"{prefix}_{prof}_{tag}") for tag in ("off", "always", "configured", "learned")}
            for result, off in runs["off"].items():
                if (result in INLINE_SMALL) != (prefix == "inline"):
                    continue
                base = float(off["seconds"])
                rows.append([label, result, f"{int(off['wire_bytes']) / 1e3:,.0f} KB", f"{base:.3f} s", cell(runs["always"].get(result), base),
                             cell(runs["configured"].get(result), base), cell(runs["learned"].get(result), base) if prefix == "inline_large" else "-"])
    return table(["link", "result", "wire", "descriptor + fetch", "always inline", "rule, link configured", "rule, link learned"], rows)


def inline_learned():
    rows = []
    for prof, label in (("lan", "LAN (2 ms, 1000 Mbit/s)"), ("wan", "WAN (80 ms, 50 Mbit/s)"), ("cellular", "cellular (160 ms, 10 Mbit/s)")):
        found = {r["strategy"].split(" = ")[0]: r["strategy"].split(" = ")[1] for r in load(f"inline_large_{prof}_learned") or [] if r["workload"] == "learned link"}
        if found:
            rows.append([label, found.get("server rtt estimate", "-"), found.get("server estimate", "-")])
    return table(["link (true round trip, configured rate)", "learned round trip", "learned throughput"], rows)


def ranges():
    rows = []
    for prof, label in (("lan", "LAN"), ("wan", "WAN"), ("cellular", "cellular")):
        data = [r for r in load(f"ranges_{prof}") or [] if r["workload"] == "ranges 8 MB"]
        if data:
            rows.append([label, *[r["strategy"].split("=")[1].strip() for r in data]])
    return table(["link", "plain GET", "1 range", "2 ranges", "4 ranges", "8 ranges"], rows)


def learned():
    rows = []
    for prof, label in (("lan", "LAN (1000 Mbit/s)"), ("wan", "WAN (50 Mbit/s)"), ("cellular", "cellular (10 Mbit/s)")):
        parts = {}
        for tag in ("learned", "configured", "none"):
            data = load(f"learn_{prof}_{tag}")
            if data:
                parts[tag] = {(r["workload"], r["strategy"].split(" =")[0] if r["workload"] == "learned link" else r["strategy"]): r for r in data}
        if not parts:
            continue
        est = next(r["strategy"] for r in load(f"learn_{prof}_learned") if r["workload"] == "learned link").replace("server estimate = ", "")
        for workload in ("text 600 KB (compressible)", "bytes 1 MB (incompressible)"):
            cells = []
            for tag in ("learned", "configured", "none"):
                r = parts.get(tag, {}).get((workload, "selector min_latency"))
                cells.append(f"{r['arm']} {float(r['seconds']):.2f} s" if r else "-")
            rows.append([label, est if workload.startswith("text") else "", workload, *cells])
    return table(["link", "learned estimate", "payload", "link speed learned", "link speed configured", "no link speed"], rows)


def conditional():
    rows = []
    for prof, label in (("wan", "WAN"), ("cellular", "cellular")):
        data = [r for r in load(f"conditional_{prof}") or [] if r["workload"] == "conditional fetch"]
        if data:
            a, b = data
            rows.append([label, f"{float(a['seconds']):.2f} s", f"{float(b['seconds']):.2f} s", f"{1 - float(b['seconds']) / float(a['seconds']):.0%}"])
    return table(["link", "repeat, whole payload", "repeat, If-None-Match (304)", "time saved"], rows)


def main():
    text = "\n".join(["# Data-plane experiments in the two-container network", "",
                      "#### Inline bytes in the tool result against descriptor plus fetch (medians, uploaded table as Parquet or Arrow; change against descriptor plus fetch)", "", inline(), "",
                      "#### What the server learned about each link from client reports (round trip measured on the data plane)", "", inline_learned(), "",
                      "#### One 8 MB payload over one connection or several byte ranges", "", ranges(), "",
                      "#### Selector choices when the server learns the link speed from client reports", "", learned(), "",
                      "#### Fetching an unchanged 4.5 MB result again (synthetic)", "", conditional(), ""])
    (D / "data_plane.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
