"""The gateway: upstream tools under their own names, their results through the selector and back unchanged.

Run from python-server/:  .venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

_SCRATCH = tempfile.mkdtemp(prefix="transform-test-")
os.environ.setdefault("TRANSFORM_SCRATCH_DIR", _SCRATCH)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(_SCRATCH)

import httpx  # noqa: E402
from mcp import ClientSession, types  # noqa: E402
from mcp.client._memory import InMemoryTransport  # noqa: E402
from mcp.server.lowlevel import Server  # noqa: E402

import gateway as G  # noqa: E402
import server_app as S  # noqa: E402
from client import mcp_client  # noqa: E402

FLAGS = ("TRANSFORM_GATEWAY_PASSTHROUGH", "TRANSFORM_GATEWAY_RECORD","FORMAT_INLINE_MAX_BYTES", "TRANSFORM_GATEWAY_SLIM",
         "FORMAT_HINTS_JSON_OBVIOUS_WINNER_BYTES", "FORMAT_GENERIC_EXTRACT", "FORMAT_TEXT_ARMS", "TRANSFORM_SECURE",
         "PARQUET_COMPRESSION", "ARROW_IPC_COMPRESSION", "FORMAT_LATENCY_NETWORK_MBPS")

ROWS = [{"id": i, "title": f"track {i}", "seconds": 180 + i % 240, "price": 0.99} for i in range(600)]
PAGE = "\n".join(f"- link {i}: an accessibility snapshot line with some repeated words" for i in range(400))
IMAGE = types.ImageContent(type="image", data="aGVsbG8=", mime_type="image/png")


def text(s: str) -> types.TextContent:
    return types.TextContent(type="text", text=s)


RESULTS = {
    "small": types.CallToolResult(content=[text("3 rows")], structured_content={"rows": [1, 2, 3]}),
    "query": types.CallToolResult(content=[text(json.dumps(ROWS, indent=2))]),
    "page": types.CallToolResult(content=[text("ran click"), text(PAGE), IMAGE]),
    "both": types.CallToolResult(content=[text(json.dumps({"rows": ROWS}))], structured_content={"rows": ROWS}, _meta={"upstream": "kept"}),
    "differs": types.CallToolResult(content=[text(json.dumps({"rows": ROWS}, indent=3))], structured_content={"rows": ROWS}),
    "documents": types.CallToolResult(content=[text(json.dumps(row)) for row in ROWS] + [IMAGE]),
    "two_halves": types.CallToolResult(content=[text("a note " * 400)], structured_content={"words": ["other"] * 300}),
    "small_copy": types.CallToolResult(content=[text(json.dumps({"rows": ROWS[:40]}, indent=2))], structured_content={"rows": ROWS[:40]}),
    "failed": types.CallToolResult(content=[text("ERROR: relation does not exist\n" * 400)], is_error=True),
}


async def _list_tools(ctx, params):
    return types.ListToolsResult(tools=[types.Tool(name=name, description=f"returns the {name} result", input_schema={"type": "object"})
                                        for name in RESULTS])


async def _call_tool(ctx, params):
    return RESULTS[params.name]


UPSTREAM = Server("upstream", on_list_tools=_list_tools, on_call_tool=_call_tool)


def dumped(result) -> dict:
    return result.model_dump(mode="json", by_alias=True, exclude_none=True)


class Gateway(unittest.TestCase):
    def setUp(self):
        saved = {k: os.environ.pop(k, None) for k in FLAGS}
        self.addCleanup(lambda: [os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v) for k, v in saved.items()])

    def call(self, name: str):
        """(what the gateway replies, what the client makes of it) for one upstream tool."""
        async def run():
            async with InMemoryTransport(UPSTREAM) as (read, write), ClientSession(read, write) as session:
                await session.initialize()
                await G.add_upstream("upstream", session)
                try:
                    listed = await G._list_tools(None, None)
                    reply = await G._call_tool(None, types.CallToolRequestParams(name=name, arguments={}))
                finally:
                    G.remove_upstream("upstream")
            self.assertEqual([tool.name for tool in listed.tools], list(RESULTS))
            # what crosses the wire, as the client's MCP library would parse it
            wire = types.CallToolResult.model_validate_json(reply.model_dump_json(by_alias=True, exclude_none=True))
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=S.app)) as http:
                return reply, await mcp_client.open_gateway_result(http, wire)
        return asyncio.run(run())

    def test_a_small_result_is_forwarded_as_the_upstream_sent_it(self):
        reply, back = self.call("small")
        self.assertEqual(dumped(reply), dumped(RESULTS["small"]))
        self.assertEqual(dumped(back), dumped(RESULTS["small"]))

    def test_a_large_text_result_goes_out_compressed_and_comes_back_byte_for_byte(self):
        reply, back = self.call("query")
        part = reply.structured_content["gateway"]["parts"][0]
        self.assertNotIn("text", part["block"])
        self.assertEqual(part["delivered"]["decode"]["transport"], "http_blob")
        self.assertLess(len(reply.model_dump_json()), len(RESULTS["query"].content[0].text) / 10)
        self.assertEqual(dumped(back), dumped(RESULTS["query"]))

    def test_only_the_large_block_of_a_mixed_result_is_delivered(self):
        reply, back = self.call("page")
        parts = reply.structured_content["gateway"]["parts"]
        self.assertEqual(["delivered" in part for part in parts], [False, True, False])
        self.assertEqual(parts[2]["block"]["type"], "image")
        self.assertEqual(dumped(back), dumped(RESULTS["page"]))

    def test_structured_content_and_meta_come_back_too(self):
        reply, back = self.call("both")
        self.assertIn("delivered", reply.structured_content["gateway"]["structured"])
        self.assertEqual(dumped(back), dumped(RESULTS["both"]))

    def test_text_that_repeats_the_structured_content_is_sent_once(self):
        reply, back = self.call("both")
        part = reply.structured_content["gateway"]["parts"][0]
        self.assertNotIn("delivered", part)
        self.assertEqual(json.dumps(RESULTS["both"].structured_content, **part["structured_as_text"]), RESULTS["both"].content[0].text)

    def test_text_that_differs_from_the_structured_content_is_sent_too(self):
        reply, back = self.call("differs")
        self.assertIn("delivered", reply.structured_content["gateway"]["parts"][0])
        self.assertEqual(dumped(back), dumped(RESULTS["differs"]))

    def test_a_result_of_many_small_blocks_goes_out_as_one_value(self):
        reply, back = self.call("documents")
        self.assertIn("delivered", reply.structured_content["gateway"]["content"])
        self.assertLess(len(reply.model_dump_json()), 2000)
        self.assertEqual(dumped(back), dumped(RESULTS["documents"]))

    def test_a_result_with_no_large_part_and_no_copy_is_forwarded_unchanged(self):
        self.assertGreater(len(RESULTS["two_halves"].model_dump_json()), 4096)
        reply, back = self.call("two_halves")
        self.assertEqual(dumped(reply), dumped(RESULTS["two_halves"]))

    def test_a_small_copy_of_the_structured_content_is_not_sent_either(self):
        reply, back = self.call("small_copy")
        self.assertLess(len(reply.model_dump_json()), 0.7 * len(RESULTS["small_copy"].model_dump_json()))
        self.assertEqual(dumped(back), dumped(RESULTS["small_copy"]))

    def test_bytes_sent_in_the_reply_itself_are_checked_and_used(self):
        os.environ["FORMAT_INLINE_MAX_BYTES"] = "1000000"
        reply, back = self.call("query")
        self.assertIn("inline", reply.structured_content["gateway"]["parts"][0])
        self.assertEqual(dumped(back), dumped(RESULTS["query"]))

    def test_slim_parts_carry_only_what_the_client_needs(self):
        os.environ["TRANSFORM_GATEWAY_SLIM"] = "1"
        full = len(self.call("query")[0].model_dump_json())
        for name in ("query", "page", "both", "documents", "two_halves"):
            reply, back = self.call(name)
            self.assertNotIn("delivered", reply.model_dump_json(), name)
            self.assertEqual(dumped(back), dumped(RESULTS[name]), name)
        part = self.call("query")[0].structured_content["gateway"]["parts"][0]
        self.assertEqual(sorted(part["z"]), ["c", "k", "n", "u"])
        os.environ["FORMAT_INLINE_MAX_BYTES"] = "1000000"
        reply, back = self.call("query")
        self.assertEqual(sorted(reply.structured_content["gateway"]["parts"][0]["z"]), ["c", "d", "k", "n"])
        self.assertEqual(dumped(back), dumped(RESULTS["query"]))
        os.environ.pop("TRANSFORM_GATEWAY_SLIM")
        self.assertLess(len(reply.model_dump_json()), len(self.call("query")[0].model_dump_json()) - 600)
        self.assertGreater(full, 0)

    def test_slim_with_a_lower_cutoff_compresses_smaller_results(self):
        os.environ.update(TRANSFORM_GATEWAY_SLIM="1", FORMAT_INLINE_MAX_BYTES="1000000", FORMAT_HINTS_JSON_OBVIOUS_WINNER_BYTES="1024")
        reply, back = self.call("small_copy")
        self.assertLess(len(reply.model_dump_json()), len(RESULTS["small_copy"].model_dump_json()) / 2)
        self.assertEqual(dumped(back), dumped(RESULTS["small_copy"]))

    def test_an_error_is_forwarded_unchanged(self):
        reply, back = self.call("failed")
        self.assertEqual(dumped(reply), dumped(RESULTS["failed"]))
        self.assertTrue(back.is_error)

    def test_passthrough_forwards_everything_unchanged(self):
        os.environ["TRANSFORM_GATEWAY_PASSTHROUGH"] = "1"
        reply, back = self.call("query")
        self.assertEqual(dumped(reply), dumped(RESULTS["query"]))
        self.assertEqual(dumped(back), dumped(RESULTS["query"]))

    def test_calls_are_recorded_with_the_upstream_result(self):
        path = Path(_SCRATCH) / "calls.jsonl"
        path.unlink(missing_ok=True)
        os.environ["TRANSFORM_GATEWAY_RECORD"] = str(path)
        self.call("query")
        self.call("small")
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([(line["server"], line["tool"]) for line in lines], [("upstream", "query"), ("upstream", "small")])
        self.assertEqual(lines[0]["result"], dumped(RESULTS["query"]))

    def test_two_upstreams_with_the_same_tool_name_are_refused(self):
        async def run():
            async with InMemoryTransport(UPSTREAM) as (read, write), ClientSession(read, write) as session:
                await session.initialize()
                await G.add_upstream("one", session)
                try:
                    with self.assertRaises(ValueError):
                        await G.add_upstream("two", session)
                finally:
                    G.remove_upstream("one")
        asyncio.run(run())
        self.assertEqual(G.TOOLS, {})

    def test_the_config_accepts_the_mcp_servers_form(self):
        path = Path(_SCRATCH) / "servers.json"
        path.write_text(json.dumps({"mcpServers": {"files": {"command": "npx", "args": ["server", "/data"]}}}))
        self.assertEqual(G.load_config(str(path)), {"files": {"command": "npx", "args": ["server", "/data"]}})
        self.assertEqual(G.load_config(None), {})


if __name__ == "__main__":
    unittest.main()
