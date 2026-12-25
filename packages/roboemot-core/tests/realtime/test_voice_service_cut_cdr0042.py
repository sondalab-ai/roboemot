"""CDR-0042, the cut part: a person talks over the robot's reply on a ``voice_service`` session; the
service holds the reply, then sends ``cut`` and the new answer (``start`` and its sound) at once.
The real conversation worker, route, client and speech output against a stand-in service that says
what the test tells it. The robot follows the service: the old reply is cut where it stood, the new
answer plays whole, and the robot sends no ``response.cancel`` (the codec would send ``stop``).

The provider is set past the schema with ``model_copy`` (nobody can select the voice service yet).
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from realtime_helpers import wait_until
from roboemot.bus import Bus
from roboemot.config import ConfigStack
from roboemot.config.schema import LinkPolicy, LLMRoute
from roboemot.conversation import ConversationWorker
from roboemot.diag import TOPIC as DIAG_TOPIC
from roboemot.diag import BusEvents
from roboemot.health.network import NetworkMonitor
from roboemot.llm.hub import RouterHub
from roboemot.realtime.input import RealtimeInput
from roboemot.realtime.route import RealtimeRoute
from roboemot.realtime.session import DirectSession
from roboemot.skills.registry import ToolOutcome
from roboemot.voice.bargein import PlaybackReference
from roboemot.voice.speech import SpeechOutput
from rt_rig import PacedSink, RtRig
from test_conversation_worker import LAN, FakeAffect, FakeResponder, Server, wait_for
from test_speech import FakeBackend
from test_voice_service_input_cdr0040 import SPEECH
from test_voice_service_route_cdr0040 import Svc
from turn_server import RATE

PLAY_RATE = 24000
QUIET = 400  # int16 amplitude of an old reply's sound
LOUD = 12000  # of a new answer's sound
ANSWER_SAMPLES = 4800  # 0.2 s
TOOL_S = 3.0  # how long the old reply's tool runs


class Voice(Svc):
    """The stand-in service that can also send reply sound."""

    def sound(self, pcm: bytes) -> None:
        assert self._loop is not None and self.ws is not None
        asyncio.run_coroutine_threadsafe(self.ws.send(pcm), self._loop).result(3)

    def stops(self) -> list[Any]:
        return [m for c in self.conns for m in c if isinstance(m, dict) and m.get("type") == "stop"]


def pcm(amplitude: int, samples: int) -> bytes:
    return np.full(samples, amplitude, np.int16).tobytes()


def build(svc: Voice) -> RtRig:
    app: dict[str, Any] = {
        "llm_routes": [
            LAN,
            {
                "name": "vs",
                "base_url": svc.base_url(),
                "model": "m",
                "kind": "realtime",
                "locality": "local",
                "api_key": "none",
                "first_token_timeout_s": 3,
                "stall_timeout_s": 3,
            },
        ],
        "conversation": {"language": "it"},
        "privacy": {"realtime_audio": True, "realtime_audio_unaddressed": True},
        "voice": {
            "sample_rate_hz": RATE,
            "provider": "cloud",
            "route": "vs",
            "realtime_route": {"prebuffer_ms": 0, "connect_timeout_s": 2, "send_timeout_s": 1},
        },
    }
    stack = ConfigStack(app=app)
    plain = stack.effective()
    service = LLMRoute(
        name="vs",
        base_url=svc.base_url(),
        model="m",
        kind="realtime",
        protocol="voice_service",
        api_key="none",
        locality="local",
        first_token_timeout_s=3,
        stall_timeout_s=3,
    )
    rt = plain.voice.realtime_route.model_copy(update={"server_gates": []})
    voice = plain.voice.model_copy(
        update={"provider": "voice_service", "route": "vs", "realtime_route": rt}
    )
    patched = plain.model_copy(
        update={
            "voice": voice,
            "llm_routes": [r for r in plain.llm_routes if r.name != "vs"] + [service],
        }
    )
    stack.effective = lambda person=None: patched  # type: ignore[method-assign]
    chat = Server()
    network = NetworkMonitor(patched.llm_routes, LinkPolicy(), probe=lambda h, p, t: True)

    def make(c: Any) -> Any:
        r = chat.router(c)
        r.monitor = network
        return r

    hub = RouterHub(make(patched), make)
    sink = PacedSink(PlaybackReference(RATE, 30.0))
    speech = SpeechOutput(patched, sink, FakeBackend())
    speech.start()
    route = RealtimeRoute(stack, lambda: hub.router, network, DirectSession(), extra=lambda: True)
    bus = Bus()
    rig = RtRig(stack, svc, chat, hub, network, route, speech, sink, None, bus)  # type: ignore[arg-type]
    rig.worker = ConversationWorker(
        stack,
        hub,
        speech,
        affect=FakeAffect(),
        responder=FakeResponder(),
        register=lambda: None,
        circadian=lambda: rig.circadian[0],
        bus=bus,
        realtime=route,
        cues=rig.cues,
        emit=lambda event, now, payload: rig.emitted.append((event, payload)),
    )
    bus.subscribe("conversation.turn", lambda m: rig.events.append(m.payload))
    bus.subscribe(DIAG_TOPIC, lambda m: rig.diag.append(m.payload))
    route.events = rig.worker.events = BusEvents(bus)
    rig.worker.start()
    return rig


class Flow:
    """One conversation with the stand-in service."""

    def __init__(self, svc: Voice) -> None:
        self.svc = svc
        self.rig = build(svc)
        assert self.rig.route.ready()
        self.inp = RealtimeInput(self.rig.route)

    def segment(self, *, playback: bool = False) -> None:
        """The person says something: a segment streams, then ends."""
        job = self.inp.open_stream(SPEECH, 16000, playback=playback)
        assert wait_until(lambda: job.sent, 10.0)
        self.inp.close_stream(job, 500.0, None)

    def start(self) -> None:
        self.svc.say({"type": "start"})

    def cut_and_answer(self, samples: int, *, end: bool = False) -> None:
        """What the service sends when the person talked over its reply: no pause between."""
        self.svc.say({"type": "cut"})
        self.svc.say({"type": "start"})
        self.svc.sound(pcm(LOUD, samples))
        self.svc.say({"type": "passage", "text": "nuova risposta"})
        if end:
            self.svc.say({"type": "end"})

    def loud_samples(self, threshold: float) -> int:
        pushed = list(self.rig.sink.pushed)
        return sum(p.size for p in pushed if p.size and float(np.max(np.abs(p))) > threshold)

    def turns(self) -> int:
        return int(self.rig.worker.snapshot().get("turns", 0))

    def close(self) -> None:
        self.inp.close()
        self.rig.close()


@pytest.fixture()
def voice():
    made: list[Voice] = []
    flows: list[Flow] = []

    def make() -> Flow:
        svc = Voice().__enter__()
        made.append(svc)
        flow = Flow(svc)
        flows.append(flow)
        return flow

    yield make
    for f in flows:
        f.close()
    for s in made:
        s.__exit__(None, None, None)


def test_a_cut_then_the_new_answer_at_once_plays_it_and_sends_no_stop(voice):
    f = voice()
    f.segment()
    f.start()
    f.svc.sound(pcm(QUIET, 24000))
    f.svc.say({"type": "passage", "text": "vecchia risposta"})
    assert wait_until(lambda: f.rig.sink.peak() > 0.0, 10.0)
    quiet_peak = f.rig.sink.peak()
    f.segment(playback=True)  # the person talks over the reply; the service holds it
    f.cut_and_answer(ANSWER_SAMPLES, end=True)
    assert wait_until(lambda: f.rig.sink.peak() > 4 * quiet_peak, 10.0), "the new answer is silent"
    assert wait_for(lambda: f.turns() >= 2, 10.0)  # the new answer is a turn of its own
    assert f.svc.stops() == []  # the robot never asked the service to stop
    snap = f.rig.route.snapshot()
    assert snap.get("cut_mid_turn", 0) == 0 and snap.get("fallbacks_mid_turn", 0) == 0
    assert snap.get("server_duplicates", 0) == 0
    assert f.rig.events[-1]["outcome"] == "ok"  # the new answer played to its end


def test_a_cut_before_any_sound_gives_no_retry_or_fallback_and_the_new_answer_plays(voice):
    f = voice()
    f.segment()
    f.start()  # the reply began: no sound yet
    f.svc.say({"type": "passage", "text": "vecchia risposta"})
    assert wait_until(lambda: f.rig.route.snapshot().get("server_responses", 0) >= 1, 10.0)
    f.segment(playback=True)
    f.cut_and_answer(ANSWER_SAMPLES, end=True)
    assert wait_until(lambda: f.loud_samples(0.05) > 0, 10.0), "the new answer is silent"
    assert wait_for(lambda: f.turns() >= 2, 10.0)
    assert f.svc.stops() == []
    snap = f.rig.route.snapshot()
    assert snap.get("cut_mid_turn", 0) == 0 and snap.get("fallbacks_mid_turn", 0) == 0
    assert f.rig.events[-1]["outcome"] == "ok"


def slow_tool(f: Flow, started: list[float], ended: list[float]) -> None:
    """Every turn offers one tool, ``slow``, that runs ``TOOL_S`` on a thread (a cut cannot stop
    it: its result comes late)."""
    worker = f.rig.worker
    tool = SimpleNamespace(name="slow")
    worker._rt_tools = lambda turn, shown=None: ([tool], {}, [], [])  # type: ignore[method-assign]

    async def call(turn: Any, call: Any, choices: Any, over_cap: bool) -> ToolOutcome:
        def run() -> None:
            started.append(time.monotonic())
            time.sleep(TOOL_S)
            ended.append(time.monotonic())

        await asyncio.get_running_loop().run_in_executor(None, run)
        return ToolOutcome('{"ok": true}', True, False, call.name)

    worker._call = call  # type: ignore[method-assign]


def test_a_cut_while_a_tool_of_the_old_reply_runs_lets_the_new_answer_start_at_once(voice):
    """The service cuts the reply while its tool still runs (the cut is seen only through the
    new spoken answer's start: the tool call ended the old response): the old turn ends at once,
    as after a barge-in, so the new answer is not held back by the tool; the tool's late result
    does no harm and nothing is cancelled at the service."""
    f = voice()
    started: list[float] = []
    ended: list[float] = []
    slow_tool(f, started, ended)
    f.segment()
    f.start()
    f.svc.sound(pcm(QUIET, ANSWER_SAMPLES))
    f.svc.say({"type": "tool_call", "call_id": "call-1", "name": "slow", "arguments": {}})
    assert wait_until(lambda: bool(started), 10.0), "the tool never ran"
    f.segment(playback=True)  # the person talks over the reply while the tool runs
    at = time.monotonic()
    f.cut_and_answer(ANSWER_SAMPLES, end=True)
    assert wait_until(lambda: f.loud_samples(0.05) > 0, 10.0), "the new answer is silent"
    late = time.monotonic() - at
    assert not ended and late < TOOL_S / 2, f"the new answer started {late:.1f} s late"
    assert wait_until(lambda: bool(ended), 2 * TOOL_S)  # the tool's late result
    assert wait_for(lambda: f.turns() >= 2, 10.0)
    assert wait_until(lambda: f.loud_samples(0.05) >= ANSWER_SAMPLES, 10.0)  # played whole
    time.sleep(0.3)  # what the late result could still do
    assert f.svc.stops() == []  # no response.cancel reached the service
    snap = f.rig.route.snapshot()
    assert snap.get("cut_mid_turn", 0) == 0 and snap.get("fallbacks_mid_turn", 0) == 0
    assert snap.get("server_duplicates", 0) == 0
    assert f.rig.events[-1]["outcome"] == "ok"


def test_a_cut_and_a_new_answer_in_a_row_many_times_always_plays_the_new_answer_whole(voice):
    f = voice()
    f.segment()
    f.start()
    f.svc.sound(pcm(LOUD, ANSWER_SAMPLES))
    assert wait_until(lambda: f.rig.sink.peak() > 0.0, 10.0)
    threshold = f.rig.sink.peak() / 2
    assert wait_until(lambda: f.loud_samples(threshold) > 0, 10.0)
    time_steady = 0
    last = -1
    while time_steady < 5:  # the first answer's sound has all been pushed
        now = f.loud_samples(threshold)
        time_steady = time_steady + 1 if now == last else 0
        last = now
        time.sleep(0.1)
    ratio = last / ANSWER_SAMPLES  # pushed samples per sound sample
    assert ratio > 0
    cycles = 8
    for k in range(1, cycles + 1):
        f.segment(playback=True)
        f.cut_and_answer(ANSWER_SAMPLES, end=k == cycles)
        want = 0.97 * ratio * ANSWER_SAMPLES * (k + 1)
        assert wait_until(lambda w=want: f.loud_samples(threshold) >= w, 10.0), (
            f"cycle {k}: only {f.loud_samples(threshold)} of {want:.0f} samples of the new "
            "answers played"
        )
    assert f.svc.stops() == []
    assert wait_for(lambda: f.turns() >= cycles + 1, 15.0)
