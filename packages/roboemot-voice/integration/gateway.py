"""The piece between a web page or app and the voice service. Copy it next to voice_client.py and adapt it. See SPEC.md.

Pages cannot call the service themselves, and must never get its key. This keeps the key, chooses the conversation, and passes
sound on in both directions without collecting it first. Needs fastapi, httpx and websockets.

    VOICE_URL=http://127.0.0.1:8100 VOICE_API_KEY=... uvicorn gateway:app

With HTTPS and a certificate the service made itself, also set VOICE_CA_FILE to a copy of its cert.pem.
"""

import asyncio
import contextlib
import json
import os
import secrets
import ssl
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse

from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus, WebSocketException

from voice_client import VoiceService

URL = os.environ.get("VOICE_URL", "http://127.0.0.1:8100")
KEY = os.environ.get("VOICE_API_KEY")
# Optional: a context id your server registered with POST /v1/context. It expires when unused for SESSION_MINUTES, so register
# the same content again before using it after a pause: that gives the same id.
CONTEXT = os.environ.get("VOICE_CONTEXT")
COOKIE = "voice_conversation"
# Trusts only that certificate, instead of the usual authorities
TRUST = ssl.create_default_context(cafile=os.environ["VOICE_CA_FILE"]) if os.environ.get("VOICE_CA_FILE") else None


@asynccontextmanager
async def lifespan(app):
    app.state.voice = VoiceService(URL, KEY, **({"verify": TRUST} if TRUST else {}))
    yield
    await app.state.voice.close()


app = FastAPI(lifespan=lifespan)


def same_site(connection) -> bool:
    """Other websites must not talk in a visitor's name."""
    origin = connection.headers.get("origin")
    return origin is None or urlsplit(origin).netloc == connection.headers.get("host")


def allowed(request: Request):
    if not same_site(request):
        raise HTTPException(403, "Requests from other websites are refused.")
    # TODO: check here that the visitor is signed in to your app.


class Relay(StreamingResponse):
    """Passes a reply on as it arrives, and lets go of the service when the visitor leaves."""

    def __init__(self, upstream: httpx.Response):
        self.upstream = upstream
        kept = {k: v for k, v in upstream.headers.items() if k in ("content-type", "x-request-id", "x-language", "retry-after")}
        super().__init__(upstream.aiter_bytes(), upstream.status_code,
                         {**kept, "Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    async def __call__(self, *args):
        try:
            await super().__call__(*args)
        finally:
            await self.upstream.aclose()


async def relay(request: Request, path: str, **headers) -> Relay:
    http = request.app.state.voice.http
    wanted = {k: request.query_params[k] for k in ("format", "language") if k in request.query_params}
    for name in ("content-type", "x-heard"):
        if name in request.headers:
            headers[name] = request.headers[name]
    try:
        return Relay(await http.send(http.build_request("POST", path, params=wanted, headers=headers, content=request.stream()),
                                     stream=True))
    except httpx.TransportError as exc:
        raise HTTPException(502, "The voice service cannot be reached.") from exc


@app.post("/voice/converse", dependencies=[Depends(allowed)])
async def converse(request: Request):
    # The server picks the id. Someone who could choose it could listen in on another conversation.
    session = request.cookies.get(COOKIE) or secrets.token_urlsafe(24)
    response = await relay(request, "/v1/converse", **{"X-Session-Id": session})
    response.set_cookie(COOKIE, session, httponly=True, samesite="strict", secure=request.url.scheme == "https")
    return response


@app.post("/voice/listen", dependencies=[Depends(allowed)])
async def listen(request: Request):
    return await relay(request, "/v1/listen")


@app.exception_handler(httpx.TransportError)
async def lost(request, exc):
    return JSONResponse({"detail": "The voice service cannot be reached."}, 502)


ROBOT_ONLY = ("situation", "say", "text", "forget")


def from_robot_only(text: str | None) -> bool:
    """Whether a visitor's message is one that only a robot may send: a situation, which the model reads, words to say or
    to answer in the robot's name, or forgetting the conversation."""
    try:
        return json.loads(text or "").get("type") in ROBOT_ONLY
    except (ValueError, AttributeError):
        return False


@app.websocket("/voice/live")
async def live(socket: WebSocket):
    """Passes a live conversation on in both directions. The messages are described in SPEC.md, section 3."""
    if not same_site(socket):
        return await socket.close(1008)
    # TODO: check here that the visitor is signed in to your app.
    await socket.accept()
    try:
        hello = {**json.loads(await socket.receive_text()), "session": secrets.token_urlsafe(24)}  # never the visitor's choice
        # Skills, tools and a character count as instructions, so they come from your server, never from a visitor. See SPEC.md,
        # sections 3 and 11.
        for name in ("context", "skills", "tools", "helper", "helper_model", "character"):
            hello.pop(name, None)
        if CONTEXT:
            hello["context"] = CONTEXT
        async with connect(URL.replace("http", "ws", 1) + "/v1/live", max_size=None,
                           **({"ssl": TRUST} if TRUST and URL.startswith("https") else {}), additional_headers={"Authorization": f"Bearer {KEY}"} if KEY else {}) as service:
            await service.send(json.dumps(hello))

            async def up():
                while (message := await socket.receive())["type"] != "websocket.disconnect":
                    if not message.get("bytes") and from_robot_only(message.get("text")):
                        continue
                    await service.send(message.get("bytes") or message.get("text") or "")

            async def down():
                async for message in service:
                    await (socket.send_text if isinstance(message, str) else socket.send_bytes)(message)

            ways = [asyncio.create_task(up()), asyncio.create_task(down())]
            await asyncio.wait(ways, return_when=asyncio.FIRST_COMPLETED)  # one side left, so the other can go too
            for way in ways:
                way.cancel()
            await asyncio.gather(*ways, return_exceptions=True)
    except InvalidStatus as exc:
        detail = "All places are taken." if exc.response.status_code == 503 else "The voice service refused the connection."
        await socket.send_json({"type": "error", "status": exc.response.status_code, "detail": detail})
    except (OSError, WebSocketException):
        await socket.send_json({"type": "error", "status": 502, "detail": "The voice service cannot be reached."})
    except (ValueError, TypeError, KeyError, WebSocketDisconnect):
        pass  # a first message that makes no sense, or nobody there any more
    with contextlib.suppress(RuntimeError):
        await socket.close()
