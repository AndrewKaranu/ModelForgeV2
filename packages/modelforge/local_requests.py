"""Host, Origin, and framing protection for the loopback controller. These are not authentication."""

import re
from typing import Literal

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .dataset_contracts import NonBlank, _Contract


_LOOPBACK_HOST = re.compile(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::([1-9][0-9]{0,4}))?", re.IGNORECASE)
_READ_METHODS = {"GET", "HEAD", "OPTIONS"}
# Clicks in a framed app are same-origin, so the request checks allow them. apps/web/vite.config.ts sends this too.
_FRAME_POLICY = "frame-ancestors 'none'"


class RequestRefusal(_Contract):
    code: Literal["invalid_host", "cross_origin_request"]
    message: NonBlank


# Messages are fixed text because header values come from an untrusted page.
_INVALID_HOST = RequestRefusal(
    code="invalid_host", message="Open ModelForge at localhost, 127.0.0.1, or [::1]. Other hosts are refused.",
)
_CROSS_ORIGIN = RequestRefusal(
    code="cross_origin_request",
    message="Requests from other sites or local ports are refused. Use ModelForge from its own page.",
)
_STATUS = {"invalid_host": 400, "cross_origin_request": 403}


def check_request(scope: Scope) -> RequestRefusal | None:
    headers = Headers(scope=scope)
    hosts = headers.getlist("host")
    match = _LOOPBACK_HOST.fullmatch(hosts[0]) if len(hosts) == 1 else None
    if match is None or int(match[1] or 80) > 65535:
        return _INVALID_HOST

    # Compare with the browser's Host, not the listening port, so SSH tunnels can change the port.
    # Reads are included because a proxy might add CORS headers. "null" never matches.
    origins = headers.getlist("origin")
    if origins and origins != [f"http://{hosts[0].lower()}"]:
        return _CROSS_ORIGIN

    # Only block writes here. Links from other sites may open the app.
    # Clients outside a browser send neither header. "none" means the user started the request.
    writes = scope["type"] == "websocket" or scope["method"] not in _READ_METHODS
    if writes and not {"same-origin", "none"}.issuperset(headers.getlist("sec-fetch-site")):
        return _CROSS_ORIGIN
    return None


def _forbid_framing(send: Send) -> Send:
    async def send_with_policy(message: Message) -> None:
        if message["type"] == "http.response.start":
            message.setdefault("headers", [])
            # Append because browsers enforce every policy, so a route can add its own.
            MutableHeaders(scope=message).append("content-security-policy", _FRAME_POLICY)
        await send(message)

    return send_with_policy


class LocalRequestMiddleware:
    """Refuse untrusted requests before routing or reading their bodies, and forbid framing."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        send = _forbid_framing(send)
        refusal = check_request(scope) if scope["type"] in {"http", "websocket"} else None
        if refusal is None:
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            response = JSONResponse(refusal.model_dump(), status_code=_STATUS[refusal.code])
            await response(scope, receive, send)
