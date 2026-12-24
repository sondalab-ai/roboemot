"""CDR-0040, the input part: ``RealtimeInput`` on a ``voice_service`` route gets a silence function
(``silence(samples)``: zero-valued PCM of that many samples, in order with the stream pieces), a
function that ends all stream bursts at once (``end_streams()``), an optional ``deadline`` for
``open_stream`` that waits for a connect in flight, and a ``speech_started`` that starts a connect
on speech although ``wants`` and ``would_want`` stay false.

The identifiers are the tests' choice (the CDR names none): see
``test_voice_service_route_cdr0040``.
"""

from __future__ import annotations

import base64
import threading
import time

import numpy as np
import pytest
from realtime_helpers import wait_until
from roboemot.config.schema import RoboEmotConfig
from roboemot.realtime import protocol
from roboemot.realtime.input import (
    LATE_SESSION,
    SETTLE_UNANSWERED,
    RealtimeInput,
)
from roboemot.realtime.route import ANSWER
from test_voice_service_route_cdr0040 import (
    APPEND_TYPE,
    Rig,
    service_cfg,
)
from test_voice_service_settle_cdr0039 import GEN, Rig2, rig  # noqa: F401 (fixture)

RATE = 16000
SPEECH = np.full(1600, 0.5, np.float32)
SESSION_UPDATE = "session.update"


class InRig(Rig):
    """The fake-client route with a ``RealtimeInput`` over it."""

    def __init__(self, cfg: RoboEmotConfig | None = None) -> None:
        super().__init__(cfg)
        self.speaking = [False]
        self.asleep = [False]
        self.saves = 0
        self.route.save_upload = self._saved  # type: ignore[method-assign]
        self.inp = RealtimeInput(
            self.route, speaking=lambda: self.speaking[0], asleep=lambda: self.asleep[0]
        )

    def _saved(self) -> None:
        self.saves += 1

    def drain(self) -> None:
        """Wait until every operation queued so far on the stream thread has run."""
        before = self.saves
        self.inp._op("save", None, None)  # type: ignore[arg-type]
        assert wait_until(lambda: self.saves > before)

    def appends(self) -> list[bytes]:
        return [
            base64.b64decode(e["audio"])
            for c in self.made
            for e in c.sent
            if e.get("type") == APPEND_TYPE
        ]

    def kinds(self) -> list[str]:
        return [e.get("type") for c in self.made for e in c.sent]

    def upload_s(self) -> float:
        return self.route.snapshot()["upload_s_today"]

    def close(self) -> None:
        self.inp.close()
        super().close()


@pytest.fixture()
def inrig():
    made: list[InRig] = []

    def make(cfg: RoboEmotConfig | None = None) -> InRig:
        r = InRig(cfg)
        made.append(r)
        return r

    yield make
    for r in made:
        r.close()


def zeros(samples: int) -> bytes:
    return b"\x00\x00" * samples


def pcm(samples: np.ndarray) -> bytes:
    return RealtimeInput._pcm(samples)


# ------------------------------------------------------------------ the silence function


def test_silence_goes_in_order_with_the_stream_pieces(inrig):
    r = inrig()
    assert r.route.ready()
    job = r.inp.open_stream(SPEECH, RATE)
    r.inp.silence(800)
    r.inp.stream(job, SPEECH[:400])
    r.inp.silence(160)
    r.inp.stream(job, SPEECH[:200])
    r.drain()
    sent = b"".join(r.appends())
    assert sent == pcm(SPEECH) + zeros(800) + pcm(SPEECH[:400]) + zeros(160) + pcm(SPEECH[:200])
    assert r.kinds().count(SESSION_UPDATE) == 1  # the stream's opening only: silence adds none


def test_silence_alone_sends_zeros_of_the_given_length_and_nothing_else(inrig):
    r = inrig()
    assert r.route.ready()
    before = r.upload_s()
    r.inp.silence(3200)
    r.drain()
    assert b"".join(r.appends()) == zeros(3200)
    assert set(r.kinds()) == {APPEND_TYPE}  # no session.update, no commit
    assert r.upload_s() == before  # it does not use the upload budget
    assert r.inp._streams == []  # and opens no stream


@pytest.mark.parametrize("state", ["speaking", "turn"])
def test_silence_goes_while_the_robot_speaks_and_while_a_turn_is_in_flight(inrig, state):
    r = inrig()
    assert r.route.ready()
    before = r.upload_s()
    if state == "speaking":
        r.speaking[0] = True
    else:
        r.route.hold_input()
    r.inp.silence(800)
    r.drain()
    assert b"".join(r.appends()) == zeros(800)
    assert r.upload_s() == before
    assert SESSION_UPDATE not in r.kinds()


def test_silence_does_not_go_when_asleep(inrig):
    r = inrig()
    assert r.route.ready()
    r.asleep[0] = True
    r.inp.silence(800)
    r.drain()
    assert r.appends() == []
    r.asleep[0] = False  # and it was dropped, not kept for later
    r.inp.silence(160)
    r.drain()
    assert b"".join(r.appends()) == zeros(160)


@pytest.mark.parametrize("opt_in", ["realtime_audio", "realtime_audio_unaddressed"])
def test_silence_does_not_go_with_either_opt_in_off(inrig, opt_in):
    r = inrig()
    assert r.route.ready()
    r.inp.silence(160)
    r.drain()
    assert len(r.appends()) == 1  # with both on it goes
    cfg = service_cfg(
        audio=opt_in != "realtime_audio", unaddressed=opt_in != "realtime_audio_unaddressed"
    )
    r.set_cfg(cfg)  # the route is blocked: the session is closed, and the gate refuses anyway
    r.inp.silence(160)
    r.drain()
    assert len(r.appends()) == 1


def test_silence_is_dropped_without_a_session_and_not_sent_later(inrig):
    r = inrig()
    assert r.route.ready()
    r.route.close("conversation_end")
    assert not r.route.connected
    r.inp.silence(800)
    r.drain()
    assert r.appends() == []
    assert r.route.ready()  # a session comes: the dropped silence does not follow it
    r.drain()
    assert r.appends() == []
    r.inp.silence(160)
    r.drain()
    assert b"".join(r.appends()) == zeros(160)


def test_many_silences_while_the_connection_is_slow_do_not_grow_a_queue_without_limit(inrig):
    r = inrig()
    assert r.route.ready()
    gate = threading.Event()
    entered = threading.Event()
    orig = r.route.stream_audio

    def slow(*a, **kw):  # the opening piece waits: the connection is slow
        entered.set()
        assert gate.wait(10)
        return orig(*a, **kw)

    r.route.stream_audio = slow  # type: ignore[method-assign]
    job = r.inp.open_stream(SPEECH, RATE)
    assert entered.wait(5)  # the stream thread is held
    calls = 50_000
    for _ in range(calls):
        r.inp.silence(160)
    queued = r.inp._ops.qsize()
    assert queued < calls // 5, queued  # bounded: most were dropped, not queued
    gate.set()
    assert wait_until(lambda: job.sent)
    r.drain()
    sent = len(r.appends())
    assert sent < calls // 5, sent


# ------------------------------------------------------------------ the end function


def test_end_streams_cuts_the_open_stream_and_ends_the_waiting_one_unanswered(rig):  # noqa: F811
    r: Rig2 = rig()
    waiting = r.segment()  # ended, the service may still answer it
    open_ = r.open(250)  # still streaming
    cut = r.open(250)
    r.cut(cut)
    assert r.unsettled()
    r.inp.end_streams()
    assert not r.unsettled()  # at once
    assert open_.done and open_.result is None  # cut
    assert waiting.done and waiting.result is None and waiting.settled == SETTLE_UNANSWERED
    assert cut.done and cut.result is None
    assert r.route.resets == []  # the session is not reset
    r.advance(100)
    r.sweep()
    assert not r.unsettled() and r.route.resets == []


def test_a_stream_opened_after_end_streams_gets_its_own_answer(rig):  # noqa: F811
    r: Rig2 = rig()
    old = r.segment()
    r.inp.end_streams()
    assert old.done and not r.unsettled()
    # the ended turn's late events settle nothing
    r.inp.on_event(protocol.SpeechBoundary(protocol.SPEECH_STARTED, "old", None), GEN)
    r.inp.on_event(protocol.SpeechBoundary(protocol.SPEECH_STOPPED, "old", r.route.sent_ms()), GEN)
    late = r.claim()
    assert late is None or late.verdict != ANSWER
    fresh = r.segment()
    done = protocol.InputTranscript(protocol.TRANSCRIPTION_COMPLETED, "old", "vecchio", True)
    r.inp.on_event(done, GEN)  # the ended turn's words come late
    assert r.unsettled() and not fresh.done
    r.turn("new", "nuovo")
    claim = r.claim()
    assert claim is not None and claim.verdict == ANSWER and claim.job is fresh
    assert fresh.result is not None and fresh.result.text == "nuovo"
    assert fresh.result.items == ("new",)
    assert old.result is None
    assert not r.unsettled()


def test_end_streams_ends_an_opening_that_waits_for_a_connect_with_nothing_sent(inrig):
    r = inrig(service_cfg(reserve=0.5))
    assert r.route.ready()
    r.route.close("conversation_end")
    flag = [True]
    hold_connect(r, flag)
    job = r.inp.open_stream(SPEECH, RATE, clock=time.monotonic, deadline=time.monotonic() + 30)
    time.sleep(0.3)
    assert not job.done and not job.sent  # waiting for the connect
    r.inp.end_streams()
    assert job.wait(3)  # it ends, it does not wait for the connect
    assert not job.sent and job.result is None
    assert r.route.ready()  # the connect comes after the end: nothing of it follows
    flag[0] = False
    r.drain()
    assert r.appends() == [] and SESSION_UPDATE not in r.kinds()
    fresh = r.inp.open_stream(SPEECH, RATE)  # a stream opened afterwards works as normal
    assert wait_until(lambda: fresh.sent)
    r.drain()
    assert b"".join(r.appends()) == pcm(SPEECH) and not fresh.done


def test_end_streams_ends_an_opening_and_a_piece_still_queued_with_nothing_sent(inrig):
    r = inrig()
    assert r.route.ready()
    gate, entered = threading.Event(), threading.Event()
    orig = r.route.stream_silence

    def slow(*a, **kw):  # the silence holds the stream thread: what follows stays queued
        entered.set()
        assert gate.wait(10)
        return orig(*a, **kw)

    r.route.stream_silence = slow  # type: ignore[method-assign]
    r.inp.silence(160)
    assert entered.wait(5)
    job = r.inp.open_stream(SPEECH, RATE)
    r.inp.stream(job, SPEECH[:400])
    r.inp.end_streams()
    gate.set()
    assert job.wait(3)  # it ends
    r.drain()
    assert not job.sent and job.result is None
    assert b"".join(r.appends()) == zeros(160)  # only the silence, no speech of the stream
    assert SESSION_UPDATE not in r.kinds()
    fresh = r.inp.open_stream(SPEECH, RATE)  # a stream opened afterwards works as normal
    r.inp.stream(fresh, SPEECH[:200])
    r.drain()
    assert fresh.sent and not fresh.done
    assert b"".join(r.appends()) == zeros(160) + pcm(SPEECH) + pcm(SPEECH[:200])


def test_end_streams_with_nothing_open_does_nothing(rig):  # noqa: F811
    r: Rig2 = rig()
    r.inp.end_streams()
    assert not r.unsettled()
    a = r.segment()
    r.turn("i1", "uno")
    claim = r.claim()
    assert claim is not None and claim.verdict == ANSWER and claim.job is a


# ------------------------------------------------------------------ open_stream with a deadline


def hold_connect(r: InRig, flag: list[bool]) -> None:
    r.route.pending_connect = lambda: "connecting" if flag[0] else None  # type: ignore[method-assign]


def test_open_stream_with_a_deadline_waits_for_a_connect_in_flight_and_sends(inrig):
    r = inrig(service_cfg(reserve=0.5))
    assert r.route.ready()
    r.route.close("conversation_end")
    flag = [True]
    hold_connect(r, flag)
    now = time.monotonic()
    job = r.inp.open_stream(SPEECH, RATE, clock=time.monotonic, deadline=now + 10)
    time.sleep(0.4)
    assert not job.done and not job.sent  # waiting for the connect
    assert r.appends() == []
    assert r.route.ready()  # the connect comes within the deadline less the reserve
    flag[0] = False
    assert wait_until(lambda: job.sent)
    assert job.refused is None and not job.done
    r.drain()
    assert b"".join(r.appends()) == pcm(SPEECH)


def test_open_stream_whose_connect_comes_too_late_is_refused_with_nothing_sent(inrig):
    r = inrig(service_cfg(reserve=0.5))
    assert r.route.ready()
    r.route.close("conversation_end")
    sent_before = len(r.made[0].sent)
    hold_connect(r, [True])  # a connect stays in flight
    job = r.inp.open_stream(
        SPEECH, RATE, clock=time.monotonic, deadline=time.monotonic() + 0.5 + 0.4
    )
    assert job.wait(3)  # it stops waiting at the deadline less connect_wait_reserve_s
    assert job.refused in (LATE_SESSION, "no_session")
    assert r.route.ready()  # the connect comes, too late
    r.drain()
    assert job.refused in (LATE_SESSION, "no_session") and not job.sent
    assert r.appends() == [] and SESSION_UPDATE not in r.kinds()
    assert len(r.made[0].sent) == sent_before
    assert r.inp._streams == []


def test_open_stream_with_a_deadline_and_no_connect_is_refused_and_without_one_as_today(inrig):
    r = inrig(service_cfg(reserve=0.5))
    assert r.route.ready()
    r.route.close("conversation_end")
    hold_connect(r, [False])  # no connect in flight
    job = r.inp.open_stream(SPEECH, RATE, clock=time.monotonic, deadline=time.monotonic() + 30)
    assert job.wait(3)  # refused at once, it does not wait to the deadline
    assert job.refused is not None and not job.sent
    assert r.appends() == [] and SESSION_UPDATE not in r.kinds()
    # without a deadline nothing is waited for, even with a connect in flight
    hold_connect(r, [True])
    started = time.monotonic()
    plain = r.inp.open_stream(SPEECH, RATE)
    assert plain.wait(3)
    assert time.monotonic() - started < 1.0
    assert plain.refused == "no_session" and not plain.sent
    assert r.appends() == []


# ------------------------------------------------------------------ speech_started


def test_speech_started_starts_a_connect_on_a_voice_service_route_but_wants_stay_false(inrig):
    r = inrig()
    assert r.route.ready()
    r.route.close_soon("conversation_end")  # the conversation ended: closed, reopened on demand
    assert wait_until(lambda: not r.route.connected and r.route.state == "closed")
    r.asleep[0] = True  # asleep: no connect
    assert r.inp.speech_started(r.cfg) is False
    assert len(r.made) == 1
    r.asleep[0] = False
    r.gate = threading.Event()  # the next connect is slow
    r.entered.clear()
    assert r.inp.speech_started(r.cfg) is True
    assert r.entered.wait(5)
    assert r.route.pending_connect() == "connecting"
    assert not r.inp.wants(r.cfg) and not r.inp.would_want(r.cfg)  # false for this provider
    r.gate.set()
    assert wait_until(lambda: r.route.connected)
    assert len(r.made) == 2
    assert r.route.snapshot()["connects_on_speech"] == 1
    assert not r.inp.wants(r.cfg) and not r.inp.would_want(r.cfg)
    assert r.inp.speech_started(r.cfg) is False  # a session is open: nothing to start
    r.route.close_soon("conversation_end")
    assert wait_until(lambda: not r.route.connected and r.route.state == "closed")
    r.set_cfg(service_cfg(audio=False))  # an opt-in off: the route is blocked
    assert r.inp.speech_started(r.cfg) is False
    assert len(r.made) == 2
