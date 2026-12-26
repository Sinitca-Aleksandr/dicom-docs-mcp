"""HTTP-mode extras: the ``GET /health`` endpoint and the optional static bearer-token check.

Plan §5.12; iteration It15. :func:`register_health_route` adds a ``GET /health`` custom route that
returns the §5.11 status JSON. :class:`BearerAuthMiddleware` is a Starlette middleware that checks
the ``Authorization: Bearer <token>`` header when ``server.auth_token`` is set; it is meant to be
passed to ``mcp.run(transport="http", middleware=[Middleware(BearerAuthMiddleware, token=...)])``.
The health route is **not** protected by the auth middleware (health checks are unauthenticated).
"""

from __future__ import annotations

import hmac
import logging
from typing import Final

from fastmcp import FastMCP
from pydantic import SecretStr
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from dicom_docs_mcp.server.context import ServerContext
from dicom_docs_mcp.server.status import build_status

__all__ = ["BearerAuthMiddleware", "register_health_route"]

logger: Final = logging.getLogger("dicom_docs_mcp.server.http")

_HEALTH_PATH: Final = "/health"
"""The unauthenticated health-check path exempt from the bearer-token check."""


def register_health_route(mcp: FastMCP, ctx: ServerContext) -> None:
    """Register a ``GET /health`` custom route on ``mcp`` that returns the §5.11 status JSON.

    The route is served by the same web server as the MCP endpoint and is available at the root of
    the domain (e.g. ``http://localhost:8765/health``). The handler calls :func:`build_status` and
    returns the result as JSON. The route is **not** protected by the auth middleware.
    """

    @mcp.custom_route(_HEALTH_PATH, methods=["GET"])
    async def health_check(request: Request) -> Response:
        """Return the §5.11 status as JSON."""
        try:
            status = build_status(ctx)
            return JSONResponse(status.model_dump(mode="json"))
        except Exception:
            logger.exception("the health check failed")
            return JSONResponse({"error": "internal error"}, status_code=500)


class BearerAuthMiddleware:
    """Starlette middleware that gates requests behind a static ``Authorization: Bearer`` token.

    Construct it through ``starlette.middleware.Middleware(BearerAuthMiddleware, token=...)`` and
    pass the result to ``mcp.run(transport="http", middleware=[...])``. When the token is empty the
    middleware is a pass-through. The :data:`_HEALTH_PATH` route is never challenged so load
    balancers can probe it without credentials (§5.12).
    """

    def __init__(self, app: ASGIApp, token: SecretStr) -> None:
        """Wrap ``app``; ``token`` is the expected bearer secret (empty disables the check)."""
        self.app = app
        self._expected = token.get_secret_value()
        self._unauthorized = JSONResponse({"error": "unauthorized"}, status_code=401)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Challenge every request except ``/health`` and non-HTTP scopes without a valid token."""
        if not self._expected or scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if scope.get("path", "") == _HEALTH_PATH:
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers", []))
        # RFC 7235: the auth scheme is case-insensitive; the token is compared in constant time
        # on the raw header bytes so a wrong token cannot be learned from response timing.
        scheme, separator, token = headers.get(b"authorization", b"").partition(b" ")
        if (
            separator != b" "
            or scheme.lower() != b"bearer"
            or not hmac.compare_digest(token, self._expected.encode("utf-8"))
        ):
            await self._unauthorized(scope, receive, send)
            return
        await self.app(scope, receive, send)
