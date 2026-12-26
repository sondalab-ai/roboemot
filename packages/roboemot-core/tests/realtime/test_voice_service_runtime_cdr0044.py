"""CDR-0044, voice service step 9d, the runtime part: a configuration loaded from files with
``voice.provider: voice_service`` runs the route against the stand-in service (sound of two
sentences, one conversation id across a lost session), either opt-in off blocks it ``no_opt_in``
before any connection or sound, after ``certificate_refused`` or ``service_too_old`` the reconnect
worker waits the longest backoff interval and never stops (a changed route, also only a new
certificate or key on the same address, is tried at once), and the clip recorder stays out of a
``voice_service`` route."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import time
from types import SimpleNamespace

import pytest
from realtime_helpers import wait_until
from roboemot.config.schema import LLMRoute, RoboEmotConfig
from roboemot.config.stack import ConfigStack
from roboemot.config.voice_provider import decide
from roboemot.health.network import NetworkMonitor
from roboemot.realtime.route import RealtimeRoute
from roboemot.realtime.session import DirectSession
from roboemot.runtime.clips import VoiceClips
from roboemot.voice.clip_cache import ClipCache
from test_voice_service_route_cdr0040 import (
    INITIAL_S,
    PCM,
    POLICY,
    FakeClient,
    Rig,
    Router,
    hellos,
    service_cfg,
    svc,  # noqa: F401 (fixture)
)

PCM_TWO = b"\x07\x00" * 160


# ------------------------------------------------------------------ the backoff after a refusal


class FailClient(FakeClient):
    """A client whose connect fails with the rig's reason, the close hook reported as the real
    client does."""

    def connect(self, update, **kw) -> bool:
        self.rig.entered.set()
        self.state, self.reason = "closed", self.rig.fail_reason
        self.on_close(self.reason)
        return False


class FailRig(Rig):
    def __init__(self, reason: str, cfg: RoboEmotConfig | None = None) -> None:
        self.fail_reason = reason
        super().__init__(cfg)

    def _factory(self, *a, **kw) -> FailClient:
        self.made.append(FailClient(self, *a, **kw))
        return self.made[-1]


@pytest.mark.parametrize("code", ["certificate_refused", "service_too_old"])
def test_after_a_refusal_each_next_attempt_waits_the_longest_interval_and_never_stops(
    code, caplog
):
    longest = POLICY.probe_max_s
    assert longest > 4 * INITIAL_S  # the interval after a few failures would be shorter
    r = FailRig(code)
    try:
        with caplog.at_level(logging.WARNING):
            assert r.route.ready() is False
            assert (r.route.state, r.route.reason) == ("fallback_local", code)
            waits = []
            for _ in range(4):
                wait = r.route._reconnect_step()
                waits.append(wait)
                assert wait is not None  # never stops
                r.now[0] += wait
                assert r.route.reason == code  # the reason stays in the session status
                assert r.route.snapshot()["reason"] == code  # and in the debug report
        assert waits == [longest] * 4
        assert len(r.made) == 4  # the first connect and three attempts, one per interval
        warnings = [
            rec
            for rec in caplog.records
            if rec.levelno >= logging.WARNING and rec.name == "roboemot.realtime.route"
        ]
        assert len(warnings) <= 1, [w.getMessage() for w in warnings]

        # a changed route is tried at once, not after the interval
        before = len(r.made)
        r.set_cfg(service_cfg("http://127.0.0.1:8081"))
        r.route.ready()
        assert len(r.made) == before + 1
    finally:
        r.close()

    # any other failure keeps the usual backoff: the first interval is the initial one
    other = FailRig("connection_lost")
    try:
        assert other.route.ready() is False
        assert other.route._reconnect_step() == INITIAL_S
    finally:
        other.close()


def with_route_field(cfg: RoboEmotConfig, field: str, value: str) -> RoboEmotConfig:
    """``cfg`` whose only route has ``field`` changed (the address stays the same)."""
    route = cfg.llm_routes[0].model_copy(update={field: value})
    return cfg.model_copy(update={"llm_routes": [route]})


def refuse(r: FailRig, refusals: int) -> None:
    """``refusals`` connects in a row refused; the clock stays at the last refusal."""
    assert r.route.ready() is False
    for _ in range(refusals - 1):
        r.now[0] += POLICY.probe_max_s
        assert r.route._reconnect_step() == POLICY.probe_max_s
    assert len(r.made) == refusals


@pytest.mark.parametrize("refusals", [1, 4])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("certificate", "-----BEGIN CERTIFICATE-----\nnew\n-----END CERTIFICATE-----\n"),
        ("api_key", "a-new-key"),
    ],
    ids=["certificate", "key"],
)
@pytest.mark.parametrize("code", ["certificate_refused", "service_too_old"])
def test_a_new_certificate_or_key_on_the_same_address_is_tried_at_once(
    code, field, value, refusals
):
    r = FailRig(code)
    try:
        refuse(r, refusals)
        # control: the realtime link's own network backoff holds the next connect too
        assert r.route.network.realtime_due_in() > 0
        assert r.route._retry_wait() == POLICY.probe_max_s

        r.set_cfg(with_route_field(r.cfg, field, value))
        # neither the longest wait nor the network backoff holds the changed route
        assert r.route._retry_wait() == 0.0
        assert r.route._reconnect_step() is not None  # the worker attempts now: no clock step
        assert len(r.made) == refusals + 1
        assert r.route.reason == code
    finally:
        r.close()


@pytest.mark.parametrize("refusals", [1, 4])
def test_a_save_of_another_setting_does_not_end_the_wait(refusals):
    r = FailRig("certificate_refused")
    try:
        refuse(r, refusals)
        r.set_cfg(service_cfg(reserve=0.5))  # the same route, another setting
        assert r.route._retry_wait() == POLICY.probe_max_s
        assert r.route._reconnect_step() == POLICY.probe_max_s
        assert len(r.made) == refusals  # no attempt before the interval
    finally:
        r.close()


# ------------------------------------------------------------------ a configuration from files


def write_app(tmp_path, url: str, *, audio: bool = True, unaddressed: bool = True) -> ConfigStack:
    app = tmp_path / "app.yaml"
    app.write_text(
        f"privacy:\n  realtime_audio: {str(audio).lower()}\n"
        f"  realtime_audio_unaddressed: {str(unaddressed).lower()}\n"
        "voice:\n  provider: voice_service\n  route: vs\n"
        "connectivity:\n  network:\n    failures_to_offline: 1\n    successes_to_online: 1\n"
        "    probe_initial_s: 0.05\n    probe_max_s: 0.2\n    probe_backoff: 1.5\n"
        "    probe_jitter: 0\n"
        "llm_routes:\n  - name: vs\n    kind: realtime\n    protocol: voice_service\n"
        f"    base_url: {url}\n    model: m\n    api_key: none\n    locality: local\n"
    )
    return ConfigStack.from_files(app=app)


class FileRig:
    def __init__(self, stack: ConfigStack) -> None:
        self.stack = stack
        cfg = stack.effective()
        monitor = NetworkMonitor(cfg.llm_routes, cfg.connectivity.network, probe=lambda *a: True)
        self.route = RealtimeRoute(
            stack, lambda: Router(monitor), monitor, DirectSession(), extra=lambda: True
        )

    def close(self) -> None:
        self.route.close("shutdown")


@pytest.fixture()
def file_rig(svc, tmp_path):  # noqa: F811
    made: list[FileRig] = []

    def make(**kw):
        srv = svc()
        rig = FileRig(write_app(tmp_path, srv.base_url(), **kw))
        made.append(rig)
        return srv, rig

    yield make
    for rig in made:
        rig.close()


def test_a_service_route_from_files_connects_and_sends_the_sound_of_two_sentences(file_rig):
    srv, rig = file_rig()
    assert decide(rig.stack.effective()).provider == "voice_service"
    assert rig.route.ready()
    assert rig.route.stream_audio(PCM) is None  # the first sentence, with its wake word
    assert rig.route.stream_audio(PCM_TWO) is None  # the second, without it
    assert wait_until(lambda: PCM in srv.received and PCM_TWO in srv.received)
    assert len(hellos(srv)) == 1  # one session, one conversation


@pytest.mark.parametrize(
    ("audio", "unaddressed"),
    [(False, True), (True, False), (False, False)],
    ids=["no_audio", "no_unaddressed", "neither"],
)
def test_with_either_opt_in_off_the_route_is_blocked_with_no_connection_and_no_sound(
    file_rig, audio, unaddressed
):
    srv, rig = file_rig(audio=audio, unaddressed=unaddressed)
    cfg = rig.stack.effective()
    assert decide(cfg).provider == "voice_service"
    assert rig.route.blocked(cfg, True) == "no_opt_in"
    assert rig.route.ready() is False
    rig.route.stream_audio(PCM)  # refused: nothing is sent
    time.sleep(0.2)
    assert srv.connections == 0 and srv.received == []
    assert rig.route.state == "blocked" and rig.route.reason == "no_opt_in"


def test_a_lost_session_comes_back_with_the_same_conversation_id(file_rig):
    srv, rig = file_rig()
    assert rig.route.ready()
    assert rig.route.stream_audio(PCM) is None
    assert wait_until(lambda: len(hellos(srv)) == 1)
    assert srv._loop is not None and srv.ws is not None
    asyncio.run_coroutine_threadsafe(srv.ws.close(), srv._loop).result(3)  # the service stops
    assert wait_until(lambda: len(hellos(srv)) >= 2, 15.0)
    first, second = (h["session"] for h in hellos(srv)[:2])
    assert isinstance(first, str) and first == second
    assert wait_until(lambda: rig.route.connected, 5.0)


# ------------------------------------------------------------------ the clip recorder


def clip_rig(cfg: RoboEmotConfig, tmp_path):
    calls: list[tuple] = []
    tmp_path.mkdir(parents=True, exist_ok=True)

    class Worker:
        def record_line(self, line, language, capture):
            calls.append((line, language))
            done: concurrent.futures.Future = concurrent.futures.Future()
            done.set_result(None)
            return done

    played: list[int] = []
    output = SimpleNamespace(
        speaking_at=lambda now: False, play=lambda samples, rate, db: played.append(1) or 1
    )
    route = SimpleNamespace(up=lambda: True, settings=lambda c: c.voice.realtime_route)
    host = SimpleNamespace(
        conversation=None,
        phase=None,
        speech=None,
        voice_listener=None,
        speech_output=output,
        media=None,
        realtime_route=route,
    )
    clips = VoiceClips(
        Worker(), host, lambda: cfg, ClipCache(tmp_path), time.monotonic,
        hearing=lambda: False, volume_db=lambda: 0.0,
    )  # fmt: skip
    return clips, calls, played


def cloud_cfg() -> RoboEmotConfig:
    base = RoboEmotConfig()
    route = LLMRoute(
        name="rt",
        base_url="https://o.example",
        model="m",
        kind="realtime",
        protocol="openai_realtime",
        api_key="none",
        locality="local",
    )
    voice = base.voice.model_copy(update={"provider": "cloud", "route": "rt"})
    return base.model_copy(update={"voice": voice, "llm_routes": [route]})


def test_the_clip_recorder_records_nothing_and_no_clip_plays_through_a_service_route(tmp_path):
    # control: the same rig on a cloud route records, so the silence below is the route's
    clips, calls, _ = clip_rig(cloud_cfg(), tmp_path / "cloud")
    assert clips.key("thinking") is not None
    clips.record_next()
    assert calls
    clips, calls, played = clip_rig(service_cfg(), tmp_path / "service")
    for kind in ("retrying", "sorry", "thinking"):
        assert clips.key(kind) is None
        assert clips.play(kind) == "refused"
    assert clips.record_next() is None
    assert calls == [] and played == []
