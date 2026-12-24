"""CDR-0040, the route part: one conversation id for all the sessions of a ``voice_service`` route,
and a forget the route repeats until the service says ``forgotten``.

API the tests fix (the CDR names no identifier): ``RealtimeRoute.forget()`` (never blocks, any
thread), ``RealtimeInput.silence(samples)``, ``RealtimeInput.end_streams()`` and the keyword
``deadline`` of ``RealtimeInput.open_stream`` (see the input test file).

Two rigs: the real route with a fake client (the forget logic, on a fake clock, one session at a
time) and the real route with the real client against a local stand-in service (the conversation
id and the round trip of a forget, bytes on the socket).
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from typing import Any

import pytest
from realtime_helpers import UPDATE, wait_until
from roboemot.config.schema import LinkPolicy, LiveConfig, LLMRoute, RoboEmotConfig
from roboemot.health.network import NetworkMonitor
from roboemot.llm.prompt_log import PromptRing
from roboemot.realtime import client as client_module
from roboemot.realtime import protocol
from roboemot.realtime.route import RealtimeRoute
from roboemot.realtime.session import DirectSession
from roboemot.realtime.voice_service_wire import FORGOTTEN
from test_voice_service_client_cdr0036 import SIX, StandIn, make_client

INITIAL_S = 2.0
POLICY = LinkPolicy(
    failures_to_offline=1,
    successes_to_online=1,
    probe_initial_s=INITIAL_S,
    probe_backoff=2.0,
    probe_max_s=60.0,
    probe_jitter=0.0,
)
PCM = b"\x01\x00" * 160
FORGET_TYPE = "session.forget"
APPEND_TYPE = "input_audio_buffer.append"


def service_cfg(
    url: str = "http://127.0.0.1:8080",
    *,
    audio: bool = True,
    unaddressed: bool = True,
    reserve: float | None = None,
) -> RoboEmotConfig:
    """A configuration whose voice is the ``voice_service`` provider (set past the schema, as the
    step that selects it will)."""
    base = RoboEmotConfig()
    route = LLMRoute(
        name="vs",
        base_url=url,
        model="m",
        kind="realtime",
        protocol="voice_service",
        api_key="none",
        locality="local",
    )
    privacy = base.privacy.model_copy(
        update={"realtime_audio": audio, "realtime_audio_unaddressed": unaddressed}
    )
    rt = base.voice.realtime_route
    if reserve is not None:
        rt = rt.model_copy(update={"connect_wait_reserve_s": reserve})
    voice = base.voice.model_copy(update={"provider": "voice_service", "route": "vs"})
    voice = voice.model_copy(update={"realtime_route": rt})
    return base.model_copy(update={"privacy": privacy, "voice": voice, "llm_routes": [route]})


class Stack:
    def __init__(self, cfg: RoboEmotConfig) -> None:
        self.cfg = cfg

    def effective(self) -> RoboEmotConfig:
        return self.cfg


class Router:
    def __init__(self, monitor: NetworkMonitor) -> None:
        self.monitor = monitor

    def realtime_route(self, name):
        return object() if self.monitor.is_online(name) else None

    def used(self, name):
        return 0

    def auth_headers(self, route):
        return {}

    def charge(self, name, tokens):
        return None


class FakeClient:
    """A client that connects when told to and records what the route sends it."""

    def __init__(self, rig: Rig, route, settings, provider, **kw: Any) -> None:
        self.rig, self.route, self.state, self.reason = rig, route, "idle", None
        self.close_code = None
        self.on_event, self.on_close = kw["on_event"], kw["on_close"]
        self.sent: list[dict] = []

    def connect(self, update, **kw: Any) -> bool:
        self.rig.entered.set()
        if self.rig.gate is not None:
            assert self.rig.gate.wait(5)
        self.state = "connected"
        return True

    def drop(self, reason: str = "connection_lost") -> None:
        self.state, self.reason = "closed", reason
        self.on_close(reason)

    def snapshot(self) -> dict:
        return {"local": True, "endpoint": "ws://127.0.0.1:8080"}

    def send(self, event: dict) -> None:
        self.sent.append(event)

    def close(self) -> None:
        self.state = "closed"


class Rig:
    """The route on a fake clock with fake clients (``made``, in connect order)."""

    def __init__(self, cfg: RoboEmotConfig | None = None) -> None:
        self.cfg = cfg or service_cfg()
        self.stack = Stack(self.cfg)
        self.now = [100.0]
        self.made: list[FakeClient] = []
        self.spawned: list[int] = []
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        monitor = NetworkMonitor(
            self.cfg.llm_routes, POLICY, probe=lambda *a: True, clock=lambda: self.now[0]
        )
        self.route = RealtimeRoute(
            self.stack,
            lambda: Router(monitor),
            monitor,
            DirectSession(),
            extra=lambda: True,
            client_factory=self._factory,
            clock=lambda: self.now[0],
        )
        self.route._keep_connecting = lambda: self.spawned.append(1)

    def _factory(self, *a: Any, **kw: Any) -> FakeClient:
        self.made.append(FakeClient(self, *a, **kw))
        return self.made[-1]

    def set_cfg(self, cfg: RoboEmotConfig) -> None:
        self.cfg = self.stack.cfg = cfg
        self.route.apply_config(cfg)

    def forgotten(self, index: int = -1) -> None:
        """The service's ``forgotten`` as the client hands it out, on client ``index``."""
        self.made[index].on_event(protocol.Unknown(FORGOTTEN))

    def lose(self) -> None:
        """The session is lost and the background reconnect comes back after its backoff."""
        n = len(self.made)
        self.made[-1].drop()
        self.now[0] += INITIAL_S
        assert self.route._reconnect_step() == 0.0
        assert len(self.made) == n + 1 and self.route.connected

    def bounce(self, how: str = "close") -> None:
        """The session ends and a new one comes up."""
        n = len(self.made)
        if how == "close":
            self.route.close("conversation_end")
            assert self.route.ready()
        elif how == "sleep":
            self.route.close_soon("asleep")
            assert self.route.ready()
        elif how == "reset":
            assert self.route.reset_session(self.route.generation)
            assert wait_until(lambda: len(self.made) == n + 1 and self.route.connected)
        elif how == "loss":
            self.lose()
        else:
            raise AssertionError(how)
        assert len(self.made) == n + 1

    def close(self) -> None:
        self.route.close("shutdown")


@pytest.fixture()
def rig():
    made: list[Rig] = []

    def make(cfg: RoboEmotConfig | None = None) -> Rig:
        r = Rig(cfg)
        made.append(r)
        return r

    yield make
    for r in made:
        r.close()


def types(client: FakeClient) -> list[str]:
    return [e.get("type") for e in client.sent]


# ------------------------------------------------------------------ the forget on the route


def test_the_forget_function_sends_session_forget_on_an_open_session(rig):
    r = rig()
    assert r.route.ready()
    r.route.forget()
    assert types(r.made[0]) == [FORGET_TYPE]
    assert r.made[0].sent[0] == protocol.session_forget()


def test_an_open_forget_is_sent_first_in_each_next_session_until_forgotten(rig):
    r = rig()
    assert r.route.ready()
    r.route.forget()
    r.bounce("close")
    assert types(r.made[1]) == [FORGET_TYPE]  # not forgotten yet: asked again, first
    r.bounce("close")
    assert types(r.made[2]) == [FORGET_TYPE]  # and again
    r.forgotten()  # the current session's forgotten ends it
    r.bounce("close")
    assert types(r.made[3]) == []  # no open forget: a connect sends none
    r.bounce("close")
    assert types(r.made[4]) == []


def test_an_event_of_an_older_session_never_closes_a_forget(rig):
    r = rig()
    assert r.route.ready()
    r.route.forget()
    r.bounce("close")  # made[1] holds the open forget; made[0] is an older session
    r.forgotten(0)  # a late forgotten of the older session
    r.bounce("close")
    assert types(r.made[2]) == [FORGET_TYPE]  # still open
    r.forgotten(1)  # the session before the current one: still not the current
    r.bounce("close")
    assert types(r.made[3]) == [FORGET_TYPE]
    r.forgotten()  # the current one
    r.bounce("close")
    assert types(r.made[4]) == []


@pytest.mark.parametrize("how", ["loss", "reset", "sleep", "close"])
def test_a_forget_lost_between_asking_and_forgotten_goes_before_any_other_message(rig, how):
    r = rig()
    assert r.route.ready()
    r.route.forget()
    assert types(r.made[0]) == [FORGET_TYPE]
    r.bounce(how)
    assert r.route.stream_audio(PCM) is None  # the first thing the new session is given
    assert r.route.send(protocol.session_update(
        instructions="x", input_rate_hz=16000, output_rate_hz=None, voice="v",
        vad_threshold=0.5, silence_ms=500, create_response=False, interrupt_response=False,
    ))  # fmt: skip
    kinds = types(r.made[1])
    assert kinds[0] == FORGET_TYPE
    assert kinds.count(FORGET_TYPE) == 1
    assert APPEND_TYPE in kinds and kinds.index(APPEND_TYPE) > 0


def test_a_forget_with_no_session_is_sent_first_in_the_next_one(rig):
    r = rig()
    r.route.forget()  # nothing is connected yet
    assert r.made == []
    assert r.route.ready()
    assert types(r.made[0]) == [FORGET_TYPE]
    r.forgotten()
    r.bounce("close")
    assert types(r.made[1]) == []


def test_two_forgets_before_one_forgotten_do_no_harm(rig):
    r = rig()
    assert r.route.ready()
    r.route.forget()
    r.route.forget()
    assert FORGET_TYPE in types(r.made[0])
    assert set(types(r.made[0])) == {FORGET_TYPE}
    r.forgotten()  # one forgotten (the codec hands out one for the last forget in flight)
    r.bounce("close")
    assert types(r.made[1]) == []  # nothing is left open
    # two forgets while nothing is connected are one open forget
    r.route.close("conversation_end")
    r.route.forget()
    r.route.forget()
    assert r.route.ready()
    assert types(r.made[2]) == [FORGET_TYPE]


def test_the_forget_function_never_blocks_and_works_from_any_thread(rig):
    r = rig()
    r.gate = threading.Event()
    starter = threading.Thread(target=r.route.ready, daemon=True)
    starter.start()
    assert r.entered.wait(5)  # a connect is in flight, holding the connect lock
    errors: list[BaseException] = []

    def ask() -> None:
        try:
            r.route.forget()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=ask, daemon=True) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(2)
    assert not any(t.is_alive() for t in threads)  # none was held up by the connect
    assert errors == []
    r.gate.set()
    starter.join(5)
    assert r.route.connected
    # the forget asked meanwhile is not lost: this session holds it
    assert wait_until(lambda: FORGET_TYPE in types(r.made[0]))
    # from another thread with the session up
    done = threading.Thread(target=r.route.forget, daemon=True)
    done.start()
    done.join(2)
    assert not done.is_alive()


# ------------------------------------------------------------------ with the real client


class Svc(StandIn):
    """The stand-in service that keeps each connection's messages (``conns``), answers a
    ``forget`` with ``forgotten`` only while ``auto`` is on, and can say or drop on demand."""

    def __init__(self, *, auto: bool = True) -> None:
        super().__init__()
        self.auto = auto
        self.conns: list[list[dict | bytes]] = []
        self.ws: Any = None

    async def _session(self, ws) -> None:
        first = await ws.recv()
        mine: list[dict | bytes] = [json.loads(first)]
        self.conns.append(mine)
        self.received.append(mine[0])
        self.ws = ws
        ready = {"type": "ready", "play_rate": 24000, "voice": "v1", "version": "1.19.0"}
        ready |= {"features": SIX, "llm_local": True}
        await ws.send(json.dumps(ready))
        while True:
            frame = await ws.recv()
            msg = frame if isinstance(frame, bytes) else json.loads(frame)
            mine.append(msg)
            self.received.append(msg)
            if msg == {"type": "forget"} and self.auto:
                await ws.send(json.dumps({"type": "forgotten"}))

    def say(self, message: dict) -> None:
        assert self._loop is not None and self.ws is not None
        asyncio.run_coroutine_threadsafe(self.ws.send(json.dumps(message)), self._loop).result(3)


@pytest.fixture()
def svc():
    made: list[Svc] = []

    def make(**kw) -> Svc:
        srv = Svc(**kw).__enter__()
        made.append(srv)
        return srv

    yield make
    for srv in made:
        srv.__exit__(None, None, None)


class RealRig:
    """The real route and the real client against ``srv``."""

    def __init__(self, srv: Svc, prompts: PromptRing | None = None) -> None:
        self.cfg = service_cfg(srv.base_url())
        monitor = NetworkMonitor(self.cfg.llm_routes, POLICY, probe=lambda *a: True)
        self.route = RealtimeRoute(
            Stack(self.cfg),
            lambda: Router(monitor),
            monitor,
            DirectSession(),
            extra=lambda: True,
        )
        self.route.prompts = prompts
        self.forgotten = threading.Event()
        orig = self.route._on_event

        def spy(event, token=None) -> None:
            orig(event, token)
            if isinstance(event, protocol.Unknown) and event.type == FORGOTTEN:
                self.forgotten.set()

        self.route._on_event = spy  # type: ignore[method-assign]

    def close(self) -> None:
        self.route.close("shutdown")


@pytest.fixture()
def real():
    made: list[RealRig] = []

    def make(srv: Svc, prompts: PromptRing | None = None) -> RealRig:
        r = RealRig(srv, prompts)
        made.append(r)
        return r

    yield make
    for r in made:
        r.close()


def hellos(srv: Svc) -> list[dict]:
    return [m for m in srv.received if isinstance(m, dict) and m.get("type") == "hello"]


def test_every_connect_of_a_route_sends_its_one_conversation_id_and_never_leaks_it(
    svc, real, monkeypatch, caplog
):
    caplog.set_level(logging.DEBUG)
    # the stand-in is local, which the prompts ring skips: make it count as a cloud host
    monkeypatch.setattr(client_module, "ws_target_local", lambda _target: False)
    ring = PromptRing(LiveConfig(enabled=True, prompts=True))
    srv = svc()
    r = real(srv, ring)
    assert r.route.ready()
    assert r.route.stream_audio(PCM) is None
    r.route.close("conversation_end")
    assert r.route.ready()
    assert r.route.stream_audio(PCM) is None
    assert wait_until(lambda: len(hellos(srv)) >= 2)
    other_route = real(srv)  # another route: its own id
    assert other_route.route.ready()
    check = make_client(srv)  # a client built with no id (the route check): its own random one
    try:
        assert check.connect(UPDATE)
        assert wait_until(lambda: len(hellos(srv)) >= 4)
    finally:
        check.close()
    first, second, third, fourth = (h["session"] for h in hellos(srv)[:4])
    assert isinstance(first, str) and len(first) >= 16
    assert first == second  # two connects in a row: the same conversation
    assert third != first  # random per route
    assert fourth not in (first, third)  # the client with no id makes its own
    text = caplog.text + repr(r.route) + repr(r.route._client) + repr(other_route.route)
    text += json.dumps(r.route.snapshot(), default=str)
    text += json.dumps(other_route.route.snapshot(), default=str)
    text += json.dumps(ring.snapshot(), default=str)
    for cid in (first, third, fourth):
        assert cid not in text  # never logged, in a repr, a report or the prompts ring


def test_the_client_hands_out_forgotten_of_a_voice_service_session(svc):
    srv = svc()
    events: list = []
    c = make_client(srv, events=events)
    try:
        assert c.connect(UPDATE)
        assert c.send(protocol.session_forget()).result(2)
        assert wait_until(
            lambda: any(isinstance(e, protocol.Unknown) and e.type == FORGOTTEN for e in events)
        )
    finally:
        c.close()
    assert [e.type for e in events if isinstance(e, protocol.Unknown)] == [FORGOTTEN]


def test_a_forget_stays_open_until_the_service_says_forgotten(svc, real):
    srv = svc(auto=False)
    r = real(srv)
    assert r.route.ready()
    assert wait_until(lambda: len(srv.conns) == 1)
    r.route.forget()
    assert wait_until(lambda: {"type": "forget"} in srv.conns[0])
    r.route.close("conversation_end")  # lost between the forget and its forgotten
    assert r.route.ready()
    assert wait_until(lambda: len(srv.conns) == 2 and len(srv.conns[1]) >= 2)
    assert srv.conns[1][0]["type"] == "hello"  # type: ignore[index]
    assert srv.conns[1][1] == {"type": "forget"}  # asked again, before anything else
    srv.say({"type": "forgotten"})
    assert r.forgotten.wait(3)  # the route heard it from the current session
    r.route.close("conversation_end")
    assert r.route.ready()
    assert wait_until(lambda: len(srv.conns) == 3)
    assert r.route.stream_audio(PCM) is None
    assert wait_until(lambda: len(srv.conns[2]) >= 2)
    assert [m for m in srv.conns[2] if m == {"type": "forget"}] == []  # nothing left open


def test_a_forgotten_answer_ends_the_forget_by_itself(svc, real):
    srv = svc(auto=True)
    r = real(srv)
    assert r.route.ready()
    assert wait_until(lambda: len(srv.conns) == 1)
    r.route.forget()
    assert r.forgotten.wait(3)
    r.route.close("conversation_end")
    assert r.route.ready()
    assert wait_until(lambda: len(srv.conns) == 2)
    assert r.route.stream_audio(PCM) is None
    assert wait_until(lambda: len(srv.conns[1]) >= 2)
    assert {"type": "forget"} not in srv.conns[1]
