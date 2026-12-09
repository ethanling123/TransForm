"""An MCP server (stdio) that answers from a recording: the upstream of the gateway when a benchmark's calls are replayed.

    python-server/.venv/bin/python benchmarks/gateway/replay_upstream.py calls.jsonl

The recording has one JSON object per line with `tool`, `arguments` and `result` (what TRANSFORM_GATEWAY_RECORD writes and
what benchmarks.gateway.recordings makes of MCPMark's published runs). A call gets the next recorded result for the same tool
and arguments, starting over after the last one. The same call can have different results in a recording (two tasks, or a
table that changed in between), so a client that needs one particular result adds the argument `_replay_line` with its
line number, counted from 0.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections import defaultdict

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

LINE = "_replay_line"


def key(tool: str, arguments) -> str:
    return tool + " " + json.dumps(arguments or {}, sort_keys=True)


def main() -> None:
    results, served, tools, lines = defaultdict(list), defaultdict(int), {}, []
    with open(sys.argv[1]) as fh:
        for line in fh:
            call = json.loads(line)
            lines.append(call["result"])
            results[key(call["tool"], call["arguments"])].append(call["result"])
            tools.setdefault(call["tool"], types.Tool(name=call["tool"], description="recorded", input_schema={"type": "object"}))

    async def list_tools(ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=list(tools.values()))

    async def call_tool(ctx, params) -> types.CallToolResult:
        line = (params.arguments or {}).get(LINE)
        if line is not None:
            return types.CallToolResult.model_validate(lines[line])
        k = key(params.name, params.arguments)
        if k not in results:
            raise ValueError(f"no recorded result for {k[:200]}")
        result = results[k][served[k] % len(results[k])]
        served[k] += 1
        return types.CallToolResult.model_validate(result)

    server = Server("replay", on_list_tools=list_tools, on_call_tool=call_tool)

    async def run() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    asyncio.run(run())


if __name__ == "__main__":
    main()
