"""``RealtimeClient`` on a ``voice_service`` route against a local stand-in server that serves only
``/v1/live`` (CDR-0036): a full session with exact bytes, the conversation id, the privacy checks
on ``ready`` (``service_too_old``, ``pseudonyms``) with only ``hello`` sent, an ``error`` before
``ready``, a redirect that never carries the key, and the bounded service facts in the snapshot."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from http import HTTPStatus

import pytest
from realtime_helpers import KEY, UPDATE, bearer, settings, wait_until
from roboemot.config.schema import LiveConfig, LLMRoute
from roboemot.llm.prompt_log import PromptRing
from roboemot.realtime import client as client_module
from roboemot.realtime import protocol
from roboemot.realtime.client import RealtimeClient
from roboemot.realtime.session import DirectSession
from roboemot.realtime.voice_service_wire import COUNTERS, VoiceServiceWire
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request

SIX = ["character", "situation", "say", "text", "forget", "not_for_me"]
PCM_IN = bytes((i * 5 + 3) % 256 for i in range(640))
PCM_OUT = bytes((i * 7 + 1) % 256 for i in range(960))
SERVER_LOG = logging.getLogger("tests.realtime.voice_service_standin")
SERVER_LOG.setLevel(logging.CRITICAL + 1)
SERVER_LOG.propagate = False


class StandIn:
    """A plain-WebSocket stand-in of the voice service: ``/v1/live`` only (anything else is a
    404). ``received`` holds every client message in order (a dict for text, bytes for binary),
    ``requests`` every handshake. On the first binary message it answers a spoken turn."""

    def __init__(
        self,
        *,
        features: list[str] | None = None,
        llm_local: bool | None = True,
        version: str = "1.19.0",
        voice: str = "v1",
        error_before_ready: bool = False,
        redirect: str | None = None,
    ) -> None:
        self.features = SIX if features is None else features
        self.llm_local, self.version, self.voice = llm_local, version, voice
        self.error_before_ready, self.redirect = error_before_ready, redirect
        self.requests: list[dict] = []
        self.received: list[dict | bytes] = []
        self.connections = 0
        self.finished = 0
        self.port = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._up = threading.Event()
        self._thread = threading.Thread(target=lambda: asyncio.run(self._serve()), daemon=True)

    def base_url(self, path: str = "") -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def __enter__(self) -> StandIn:
        self._thread.start()
        assert self._up.wait(5)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._loop is not None and self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(5)

    async def _serve(self) -> None:
        self._loop, self._stop = asyncio.get_running_loop(), asyncio.Event()
        async with serve(
            self._handler,
            "127.0.0.1",
            0,
            process_request=self._process_request,
            compression=None,
            max_size=None,
            close_timeout=0.5,
            logger=SERVER_LOG,
        ) as server:
            self.port = server.sockets[0].getsockname()[1]
            self._up.set()
            await self._stop.wait()

    def _process_request(self, conn: ServerConnection, request: Request):
        self.requests.append({"path": request.path, "headers": dict(request.headers.raw_items())})
        if self.redirect is not None:
            response = conn.respond(HTTPStatus.FOUND, "moved\n")
            response.headers["Location"] = self.redirect
            return response
        if request.path.split("?")[0].endswith("/v1/live"):
            return None
        return conn.respond(HTTPStatus.NOT_FOUND, "not found\n")

    async def _handler(self, ws: ServerConnection) -> None:
        self.connections += 1
        try:
            await self._session(ws)
        except ConnectionClosed:
            pass
        finally:
            self.finished += 1

    async def _session(self, ws: ServerConnection) -> None:
        first = await ws.recv()
        assert isinstance(first, str)
        self.received.append(json.loads(first))
        if self.error_before_ready:
            await ws.send(json.dumps({"type": "error", "status": 500, "detail": "boom"}))
            await ws.wait_closed()
            return
        ready: dict = {"type": "ready", "play_rate": 24000, "voice": self.voice}
        ready["version"] = self.version
        if self.features is not None:
            ready["features"] = self.features
        if self.llm_local is not None:
            ready["llm_local"] = self.llm_local
        await ws.send(json.dumps(ready))
        answered = False
        while True:
            frame = await ws.recv()
            if isinstance(frame, bytes):
                self.received.append(frame)
                if not answered:
                    answered = True
                    await ws.send(json.dumps({"type": "start"}))
                    await ws.send(PCM_OUT)
                    await ws.send(json.dumps({"type": "passage", "text": "ciao", "emotion": "x"}))
                    await ws.send(json.dumps({"type": "end"}))
            else:
                self.received.append(json.loads(frame))


@pytest.fixture()
def standin():
    made: list[StandIn] = []

    def make(**kw) -> StandIn:
        srv = StandIn(**kw).__enter__()
        made.append(srv)
        return srv

    yield make
    for srv in made:
        srv.__exit__(None, None, None)


def vroute(base_url: str, *, keyed: bool = False) -> LLMRoute:
    return LLMRoute(
        name="vs",
        base_url=base_url,
        model="m",
        kind="realtime",
        protocol="voice_service",
        locality="local",
        api_key="${secret:vs_key}" if keyed else "none",
    )


def make_client(srv: StandIn, *, keyed: bool = False, path: str = "", **kw) -> RealtimeClient:
    events: list = kw.pop("events", [])
    kw.setdefault("auth_headers", bearer if keyed else dict)
    return RealtimeClient(
        vroute(srv.base_url(path), keyed=keyed),
        settings(),
        DirectSession(),
        on_event=events.append,
        **kw,
    )


def hello_of(srv: StandIn) -> dict:
    assert wait_until(lambda: len(srv.received) >= 1)
    return srv.received[0]  # type: ignore[return-value]


def test_a_full_session_moves_the_exact_bytes(standin, caplog):
    caplog.set_level(logging.DEBUG)
    srv = standin()
    events: list = []
    c = make_client(srv, keyed=True, events=events, platform_id=lambda: True)
    try:
        assert c.connect(UPDATE)
        assert isinstance(c._wire, VoiceServiceWire)
        assert c.send(protocol.audio_append(PCM_IN)).result(2)
        assert wait_until(lambda: any(isinstance(e, protocol.ResponseDone) for e in events))
        snap = c.snapshot()
    finally:
        c.close()
    request = srv.requests[0]
    assert request["path"] == "/v1/live"  # not /realtime
    headers = {k.lower(): v for k, v in request["headers"].items()}
    assert headers["authorization"] == f"Bearer {KEY}"
    assert not [k for k in headers if "platform" in k or "x-goog" in k]
    hello = srv.received[0]
    assert isinstance(hello, dict) and hello["type"] == "hello"
    assert "be kind" not in json.dumps(hello)  # no instructions, no personal text
    assert srv.received[1:] == [PCM_IN]  # one binary message, the exact bytes
    pcm = b"".join(e.pcm for e in events if isinstance(e, protocol.AudioDelta))
    assert pcm == PCM_OUT
    done = [e for e in events if isinstance(e, protocol.ResponseDone)]
    assert done and done[-1].status == "completed"
    assert snap["audio_bytes_sent"] == len(PCM_IN)
    assert snap["audio_bytes_received"] == len(PCM_OUT)
    assert snap["key_sent"] is True and snap["platform_id_sent"] is False
    assert set(COUNTERS) <= set(snap["wire"]["session"])
    assert KEY not in caplog.text and KEY not in json.dumps(snap)


def test_the_route_prefix_stays_in_the_address(standin):
    srv = standin()
    c = make_client(srv, path="/api")
    try:
        assert c.connect(UPDATE)
    finally:
        c.close()
    assert srv.requests[0]["path"] == "/api/v1/live"


def test_each_session_has_a_new_codec_and_the_clients_one_conversation_id(standin, caplog):
    caplog.set_level(logging.DEBUG)
    srv = standin()
    c = make_client(srv)
    other = make_client(srv)
    try:
        wires = []
        for _ in range(2):
            assert c.connect(UPDATE)
            wires.append(c._wire)
        assert wait_until(lambda: len(srv.received) >= 2)
        assert other.connect(UPDATE)
        assert wait_until(lambda: len(srv.received) >= 3)
        text = caplog.text + repr(c) + repr(other) + repr(wires[0]) + repr(wires[1])
        text += json.dumps(c.snapshot()) + json.dumps(other.snapshot())
    finally:
        c.close()
        other.close()
    assert isinstance(wires[0], VoiceServiceWire) and wires[0] is not wires[1]
    first, second, third = (m["session"] for m in srv.received[:3])  # type: ignore[index]
    assert isinstance(first, str) and len(first) >= 16
    assert first == second  # the same across sessions of one client
    assert third != first  # random per client
    for cid in (first, third):
        assert cid not in text  # never logged, reported or in a repr


def test_the_prompts_ring_holds_no_binary_message_audio_or_id(standin, monkeypatch):
    # the stand-in is local, which the ring skips: make it count as a cloud host
    monkeypatch.setattr(client_module, "ws_target_local", lambda _target: False)
    ring = PromptRing(LiveConfig(enabled=True, prompts=True))
    srv = standin()
    events: list = []
    c = make_client(srv, events=events, prompts=ring)
    try:
        assert c.connect(UPDATE)
        assert c.send(protocol.audio_append(PCM_IN)).result(2)
        assert wait_until(lambda: any(isinstance(e, protocol.ResponseDone) for e in events))
    finally:
        c.close()
    cid = hello_of(srv)["session"]  # type: ignore[index]
    entries = ring.snapshot()["entries"]
    for entry in entries:
        assert cid not in entry["text"] and cid not in entry["label"]
        assert entry["label"] != "audio" and "bytes" not in entry["text"]
        assert PCM_IN.hex() not in entry["text"]


@pytest.mark.parametrize("missing", SIX)
def test_a_service_without_one_feature_is_too_old(standin, missing):
    srv = standin(features=[f for f in SIX if f != missing] + ["extra"])
    events: list = []
    c = make_client(srv, events=events)
    try:
        assert c.connect(UPDATE) is False
        assert c.reason == "service_too_old"
        assert c.send(protocol.audio_append(PCM_IN)).result(2) is False
        assert wait_until(lambda: srv.finished == 1)
    finally:
        c.close()
    assert len(srv.received) == 1 and srv.received[0]["type"] == "hello"  # type: ignore[index]
    assert events == []  # the owner got no event


@pytest.mark.parametrize("features", [[], None])
def test_a_service_with_no_features_is_too_old(standin, features):
    srv = standin(features=features) if features is not None else standin()
    if features is None:
        srv.features = None  # no ``features`` key in ``ready``
    events: list = []
    c = make_client(srv, events=events)
    try:
        assert c.connect(UPDATE) is False and c.reason == "service_too_old"
        assert wait_until(lambda: srv.finished == 1)
    finally:
        c.close()
    assert [m["type"] for m in srv.received] == ["hello"]  # type: ignore[index]
    assert events == []


def test_the_six_features_plus_others_connect(standin):
    srv = standin(features=[*SIX, "future_thing"])
    c = make_client(srv)
    try:
        assert c.connect(UPDATE) and c.reason is None
    finally:
        c.close()


@pytest.mark.parametrize("llm_local", [False, None])
def test_pseudonyms_close_the_session_when_the_service_is_not_local(standin, llm_local):
    srv = standin(llm_local=llm_local)
    events: list = []
    c = make_client(srv, events=events, local_only=lambda: True)
    try:
        assert c.connect(UPDATE) is False and c.reason == "pseudonyms"
        assert c.send(protocol.audio_append(PCM_IN)).result(2) is False
        assert wait_until(lambda: srv.finished == 1)  # the socket is closed
    finally:
        c.close()
    assert [m["type"] for m in srv.received] == ["hello"]  # type: ignore[index]
    assert events == []


def test_a_local_service_may_see_real_names_and_a_cloud_one_is_not_local(standin):
    srv = standin(llm_local=True)
    c = make_client(srv, local_only=lambda: True)
    try:
        assert c.connect(UPDATE)
        assert c.snapshot()["local"] is True
    finally:
        c.close()
    srv = standin(llm_local=False)
    c = make_client(srv)  # without the pseudonym gate it connects, but counts as not local
    try:
        assert c.connect(UPDATE)
        assert c.snapshot()["local"] is False  # the host is local, the service's models are not
    finally:
        c.close()
    srv = standin(llm_local=None)
    c = make_client(srv)
    try:
        assert c.connect(UPDATE)
        assert c.snapshot()["local"] is False
    finally:
        c.close()


def test_an_error_before_ready_ends_the_connect_at_once(standin):
    srv = standin(error_before_ready=True)
    c = make_client(srv)
    started = time.monotonic()
    try:
        assert c.connect(UPDATE, fallback=UPDATE, reopen=UPDATE) is False
        elapsed = time.monotonic() - started
        snap = c.snapshot()
    finally:
        c.close()
    assert c.reason == "server_error" and elapsed < 1.5  # not the 2 s connect timeout
    assert len(srv.received) == 1 and srv.connections == 1  # no fallback, no reopen
    assert snap["update_fallback"] is None and snap["reopen"] is None


def test_a_redirect_is_not_followed_and_the_key_stays_home(standin):
    elsewhere = standin()
    srv = standin(redirect=f"ws://127.0.0.1:{elsewhere.port}/v1/live")
    c = make_client(srv, keyed=True)
    try:
        assert c.connect(UPDATE) is False and c.reason == "connect_failed"
    finally:
        c.close()
    time.sleep(0.2)
    assert elsewhere.requests == [] and elsewhere.connections == 0
    assert len(srv.requests) == 1


def test_the_snapshot_holds_the_service_facts_with_bounds(standin):
    long = "V" * 5000
    many = [f"feat_{i}" for i in range(500)]
    srv = standin(features=[*SIX, *many], version=long, voice="Z" * 5000)
    c = make_client(srv)
    try:
        assert c.connect(UPDATE)
        text = json.dumps(c.snapshot())
    finally:
        c.close()
    assert long not in text and "Z" * 5000 not in text  # bounded text lengths
    assert text.count("feat_") < 500  # bounded list size
    assert len(text) < 20_000
    srv = standin(version="1.19.0", voice="v1")
    c = make_client(srv)
    try:
        assert c.connect(UPDATE)
        text = json.dumps(c.snapshot())
    finally:
        c.close()
    assert "1.19.0" in text and '"v1"' in text and "not_for_me" in text
