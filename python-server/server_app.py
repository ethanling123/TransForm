"""The TransForm server: MCP at /mcp/mcp and the HTTP data plane on the same origin.

    cd python-server && uvicorn server_app:app --port 8000

The tools are in tools.py, the routes of the data plane in data_plane.py, and the choice of how each result travels in
delivery.py.
"""

from __future__ import annotations

import contextlib

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.routing import Mount

import cost_model
import data_plane
import transport_codec
from tools import mcp

if cost_model.enabled():
    cost_model.calibrate()  # a fraction of a second; done here so the first request does not pay for it


@contextlib.asynccontextmanager
async def lifespan(app: Starlette):
    async with mcp.session_manager.run():
        yield


MIDDLEWARE: list[Middleware] = []
if transport_codec.mode():  # FORMAT_TRANSPORT_CODEC: Content-Encoding on JSON responses, fixed or chosen by cost
    MIDDLEWARE.append(Middleware(transport_codec.Compress))

app = Starlette(
    routes=[
        # host 0.0.0.0, so that the MCP transport accepts a Host header other than localhost (server:8000 in Docker).
        Mount("/mcp", app=mcp.streamable_http_app(stateless_http=True, json_response=True, host="0.0.0.0")),
        *data_plane.ROUTES,
    ],
    middleware=MIDDLEWARE,
    lifespan=lifespan,
)
