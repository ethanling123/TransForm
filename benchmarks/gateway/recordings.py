"""Turn published agent runs into recordings that benchmarks/gateway/replay_upstream.py can serve: one line per tool call
with the MCP server, the tool, its arguments and the result the server gave.

    mcpmark   Jakumetsu/mcpmark-trajectory-log on Hugging Face (MIT): MCPMark's runs, one messages.json per task, five MCP
              servers (filesystem, GitHub, Notion, Playwright, Postgres). Fetch with benchmarks/scripts/fetch_mcpmark_runs.sh,
              which puts them under results/mcpmark/trajectories.
    atlas     ScaleAI/MCP-Atlas on Hugging Face (CC BY 4.0): MCP-Atlas.parquet, 500 tasks with a reference run each over
              36 servers; expected at results/mcp_atlas/MCP-Atlas.parquet. The server is the part of the tool name before
              the first underscore.
    dynamic   TokenWasteGroup/DynamicMCPBench on Hugging Face (CC BY 4.0): traces.jsonl, reference runs over about 120
              servers, each result stored as the server returned it, structured content included; expected at
              results/dynamic_mcp_bench/traces.jsonl.

    .venv/bin/python -m benchmarks.gateway.recordings mcpmark --model claude-sonnet-4
    .venv/bin/python -m benchmarks.gateway.recordings atlas
    .venv/bin/python -m benchmarks.gateway.recordings dynamic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _clean(value):
    """Without the null fields and empty annotations a dumped result carries."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items() if v is not None and not (k == "annotations" and not v)}
    return value


def _arguments(text) -> dict:
    try:
        arguments = json.loads(text or "{}") if isinstance(text, str) else text
    except ValueError:  # the model wrote arguments that are not JSON; the server's answer is still a result
        return {"malformed": text}
    return arguments if isinstance(arguments, dict) else {"malformed": text}


def mcpmark(runs: Path, model: str, run: str):
    for folder in sorted(runs.glob(f"{model}__*")):
        for path in sorted((folder / run).glob("*/messages.json")):
            pending = {}
            for item in json.loads(path.read_text()):
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "function_call":
                    pending[item["call_id"]] = item
                elif item.get("type") == "function_call_output" and item["call_id"] in pending:
                    call = pending.pop(item["call_id"])
                    output = json.loads(item["output"])
                    content = [_clean(block) for block in (output if isinstance(output, list) else [output])]
                    yield {"server": folder.name.split("__", 1)[1], "task": path.parent.name, "tool": call["name"],
                           "arguments": _arguments(call["arguments"]), "result": {"content": content, "isError": False}}


def atlas(parquet: Path):
    import pyarrow.parquet as pq

    table = pq.read_table(parquet, columns=["TASK", "TRAJECTORY"])
    for task, trajectory in zip(table.column("TASK").to_pylist(), table.column("TRAJECTORY").to_pylist()):
        pending = {}
        for message in json.loads(trajectory):
            for call in message.get("tool_calls") or []:
                pending[call["id"]] = call["function"]
            if message.get("role") == "tool" and message.get("tool_call_id") in pending and isinstance(message["content"], list):
                call = pending.pop(message["tool_call_id"])
                blocks = [dict(block) for block in message["content"]]
                failed = any(block.pop("isError", False) for block in blocks)
                yield {"server": call["name"].split("_", 1)[0], "task": task, "tool": call["name"],
                       "arguments": _arguments(call["arguments"]), "result": {"content": blocks, "isError": failed}}


def dynamic(traces: Path):
    with open(traces) as fh:
        for line in fh:
            trace = json.loads(line)
            for step in trace["steps"]:
                recorded = step.get("result")
                if recorded and not step.get("result_truncated"):
                    # nulls inside the structured content are data; only the blocks' own empty fields are dropped
                    result = {"content": [_clean(block) for block in recorded.get("content") or []], "isError": bool(recorded.get("isError"))}
                    if recorded.get("structuredContent") is not None:
                        result["structuredContent"] = recorded["structuredContent"]
                    yield {"server": step["server_id"], "task": trace["trace_id"], "tool": step["tool_name"],
                           "arguments": _arguments(step["arguments"]), "result": result}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=("mcpmark", "atlas", "dynamic"))
    ap.add_argument("--input", help="default: the path given for the source in this module's docstring")
    ap.add_argument("--model", default="claude-sonnet-4", help="mcpmark only")
    ap.add_argument("--run", default="run-1", help="mcpmark only")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.source == "mcpmark":
        calls = mcpmark(Path(args.input or "results/mcpmark/trajectories/mcpmark-v1-0905"), args.model, args.run)
        out = args.out or f"results/mcpmark/{args.model}_{args.run}.jsonl"
    elif args.source == "atlas":
        calls, out = atlas(Path(args.input or "results/mcp_atlas/MCP-Atlas.parquet")), args.out or "results/mcp_atlas/atlas.jsonl"
    else:
        calls = dynamic(Path(args.input or "results/dynamic_mcp_bench/traces.jsonl"))
        out = args.out or "results/dynamic_mcp_bench/dynamic.jsonl"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w") as fh:
        for call in calls:
            fh.write(json.dumps(call) + "\n")
            n += 1
    print(f"{n} calls -> {out}")


if __name__ == "__main__":
    main()
