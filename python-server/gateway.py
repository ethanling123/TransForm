"""TransForm in front of MCP servers it did not write: their tools under their own names, their results through the selector.

    TRANSFORM_GATEWAY_CONFIG=servers.json uvicorn gateway:app --port 8000      (from python-server/)

The config names the upstream servers, in the `mcpServers` form MCP clients use:

    {"mcpServers": {"files": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/data"]},
                    "search": {"url": "http://localhost:9000/mcp"}}}

The gateway serves MCP at /gateway/ and the data plane of `server_app` on the same origin. A tool call is forwarded to
the server that owns the tool. A result whose text and structured content together are at most the inline cutoff
(FORMAT_HINTS_JSON_OBVIOUS_WINNER_BYTES) is returned as the upstream sent it. In a larger one, each text block over the
cutoff, and the structured content if it is over the cutoff, goes through `deliver_result`; the reply lists the parts in
order under `gateway` and `client.mcp_client.open_gateway_result` turns it back into the upstream result. A text block
that is the structured content serialised (servers often send both) is not sent: the client writes it again. A result of
many small blocks goes out as one value, and one with nothing to gain is forwarded unchanged. Errors and
blocks that are not text pass through. TRANSFORM_GATEWAY_PASSTHROUGH=1 forwards every result unchanged (the baseline).
TRANSFORM_GATEWAY_RECORD=calls.jsonl appends every call with the upstream's result and time, one JSON object per line.
TRANSFORM_GATEWAY_SLIM=1 (off by default) replaces the selector's descriptor of each delivered part with the few fields
the client needs: `v` (the value, when it stays inline) or `z` (kind, codec, uncompressed bytes, and the bytes as base64
or their URL). With it, FORMAT_HINTS_JSON_OBVIOUS_WINNER_BYTES can be lowered so smaller results are compressed too, and
FORMAT_DELIVERY_DESCRIPTOR_BYTES tells the delivery cost model how small the descriptor now is.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from typing import Any, Dict, List, Optional

import anyio
from mcp import ClientSession, types
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.lowlevel import Server
from starlette.applications import Starlette
from starlette.routing import Mount

import generic_result
import server_app as S

SESSIONS: Dict[str, ClientSession] = {}  # upstream name -> session
TOOLS: Dict[str, types.Tool] = {}
OWNER: Dict[str, str] = {}  # tool name -> upstream name
COPY_MIN_BYTES = 512  # a text block smaller than this is sent even when it repeats the structured content


def passthrough() -> bool:
    return os.environ.get("TRANSFORM_GATEWAY_PASSTHROUGH", "").strip().lower() in ("1", "true", "yes")


def load_config(path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    path = path or os.environ.get("TRANSFORM_GATEWAY_CONFIG", "").strip()
    if not path:
        return {}
    with open(path) as fh:
        config = json.load(fh)
    return config.get("mcpServers") or config.get("servers") or {}


def _transport(spec: Dict[str, Any]):
    if "url" in spec:
        return streamable_http_client(spec["url"])
    return stdio_client(StdioServerParameters(command=spec["command"], args=list(spec.get("args", [])), env=spec.get("env"),
                                              cwd=spec.get("cwd")))


async def add_upstream(name: str, session: ClientSession) -> None:
    """Take over the tools of an initialised upstream session."""
    cursor = None
    while True:
        page = await session.list_tools(params=types.PaginatedRequestParams(cursor=cursor) if cursor else None)
        for tool in page.tools:
            if tool.name in OWNER:
                raise ValueError(f"tool {tool.name!r} is offered by both {OWNER[tool.name]!r} and {name!r}")
            TOOLS[tool.name], OWNER[tool.name] = tool, name
        cursor = page.next_cursor
        if not cursor:
            break
    SESSIONS[name] = session


def remove_upstream(name: str) -> None:
    SESSIONS.pop(name, None)
    for tool in [t for t, owner in OWNER.items() if owner == name]:
        del OWNER[tool], TOOLS[tool]


@contextlib.asynccontextmanager
async def upstreams(config: Dict[str, Dict[str, Any]]):
    async with contextlib.AsyncExitStack() as stack:
        for name, spec in config.items():
            read, write, *_ = await stack.enter_async_context(_transport(spec))
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            await add_upstream(name, session)
            stack.callback(remove_upstream, name)
        yield


def slim() -> bool:
    return os.environ.get("TRANSFORM_GATEWAY_SLIM", "").strip().lower() in ("1", "true", "yes")


def _delivered(value: Any) -> Dict[str, Any]:
    result = S.deliver_result(value)
    data = result.structured_content
    inline = (result.meta or {}).get("transform/inline")
    if slim() and data["generic"]["kind"] in ("text", "json"):
        # Only what the client needs to rebuild the value: about 100 bytes where the selector's descriptor is about 800.
        decode = data["decode"]
        if decode["transport"] == "inline":
            return {"v": value}
        if decode["transport"] in ("inline_meta", "http_blob"):
            gzipped = decode.get("content_encoding") == "gzip"  # over HTTP the client library undoes this one
            packed = {"k": data["generic"]["kind"], "c": decode.get("codec") or ("gzip" if gzipped and inline else None),
                      "n": data["generic"]["bytes"]}
            return {"z": {**packed, "d": inline["data"]} if inline else {**packed, "u": decode["url"]}}
    part = {"delivered": data}
    if inline:
        part["inline"] = inline
    return part


def through_selector(result: types.CallToolResult) -> types.CallToolResult:
    """The upstream result with its large parts replaced by what `deliver_result` returns for them."""
    cutoff = S._json_obvious_winner_bytes()
    structured = result.structured_content
    structured_bytes = 0 if structured is None else len(json.dumps(structured, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "replace"))
    sizes = [len(block.text.encode("utf-8", "replace")) if isinstance(block, types.TextContent) else 0 for block in result.content]
    if result.is_error or sum(sizes) + structured_bytes <= cutoff:
        return result
    parts: List[Dict[str, Any]] = []
    changed = structured_bytes > cutoff
    for block, size in zip(result.content, sizes):
        dumped = block.model_dump(mode="json", by_alias=True, exclude_none=True)
        style = generic_result.text_style(block.text, structured) if size > COPY_MIN_BYTES and structured is not None else None
        if style is not None:  # the text is the structured content serialised: send the value once
            dumped.pop("text")
            parts.append({"block": dumped, "structured_as_text": style})
        elif size > cutoff:
            dumped.pop("text")
            parts.append({"block": dumped, **_delivered(block.text)})
        else:
            parts.append({"block": dumped})
        changed = changed or "text" not in dumped and size > 0
    if changed:
        gateway: Dict[str, Any] = {"parts": parts}
    elif sum(sizes) > cutoff:  # many small blocks (one per document or row): the list of blocks as one value
        gateway = {"content": _delivered([part["block"] for part in parts])}
    else:  # nothing to gain: every part would travel as it is, inside one more layer
        return result
    if structured is not None:
        gateway["structured"] = _delivered(structured) if structured_bytes > cutoff else {"value": structured}
    if result.meta:
        gateway["meta"] = result.meta
    summary = f"{len(result.content)} content block(s), {sum(sizes) + structured_bytes} bytes, through the TransForm gateway."
    return types.CallToolResult(content=[types.TextContent(type="text", text=summary)], structured_content={"gateway": gateway})


async def _list_tools(ctx, params) -> types.ListToolsResult:
    return types.ListToolsResult(tools=list(TOOLS.values()))


async def _call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
    owner = OWNER.get(params.name)
    if owner is None:
        raise ValueError(f"unknown tool: {params.name}")
    started = time.perf_counter()
    result = await SESSIONS[owner].call_tool(params.name, arguments=params.arguments)
    record_path = os.environ.get("TRANSFORM_GATEWAY_RECORD", "").strip()
    if record_path:
        with open(record_path, "a") as fh:
            fh.write(json.dumps({"server": owner, "tool": params.name, "arguments": params.arguments,
                                 "upstream_s": round(time.perf_counter() - started, 6),
                                 "result": result.model_dump(mode="json", by_alias=True, exclude_none=True)}) + "\n")
    if passthrough() or not isinstance(result, types.CallToolResult):
        return result
    return await anyio.to_thread.run_sync(through_selector, result)


server = Server("TransFormGateway", on_list_tools=_list_tools, on_call_tool=_call_tool)
_gateway_app = server.streamable_http_app(streamable_http_path="/", stateless_http=True, json_response=True, host="0.0.0.0")


@contextlib.asynccontextmanager
async def lifespan(app: Starlette):
    async with S.mcp.session_manager.run(), server.session_manager.run(), upstreams(load_config()):
        yield


app = Starlette(routes=[Mount("/gateway", app=_gateway_app), *S.app.routes], middleware=S._middleware, lifespan=lifespan)
