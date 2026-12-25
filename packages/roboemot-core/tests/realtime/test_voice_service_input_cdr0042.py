"""CDR-0042, the input part: on a ``voice_service`` route a segment that streams over the robot's
reply (``open_stream(..., playback=True)``) may open while a realtime turn holds the input and while
the robot speaks. Both opt-ins, asleep, the gate, the session and the upload budget are still
checked; without ``playback`` nothing changes.
"""

from __future__ import annotations

import pytest
from realtime_helpers import wait_until
from test_voice_service_input_cdr0040 import RATE, SPEECH, InRig, inrig, pcm  # noqa: F401
from test_voice_service_settle_cdr0039 import StubRoute, make_cfg
from roboemot.realtime.input import RealtimeInput


class HeldRoute(StubRoute):
    """The stub route with a realtime turn that holds the input (a tool round in flight)."""

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self.held = False
        self.left = 3600.0

    def input_held(self) -> bool:
        return self.held

    def upload_left_s(self, cfg) -> float:
        return self.left


def test_a_playback_stream_is_not_refused_for_a_turn_that_holds_the_input():
    cfg = make_cfg()
    route = HeldRoute(cfg)
    inp = RealtimeInput(route)
    try:
        assert inp.stream_refusal(cfg) is None  # nothing holds the input
        assert inp.stream_refusal(cfg, playback=True) is None
        route.held = True
        assert inp.stream_refusal(cfg, playback=True) is None  # the turn does not refuse it
        assert inp.stream_refusal(cfg) == "turn"  # without playback: as before
        # everything else still refuses it, held or not
        route.connected = False
        assert inp.stream_refusal(cfg, playback=True) == "no_session"
        route.connected = True
        off = cfg.model_copy(
            update={"privacy": cfg.privacy.model_copy(update={"realtime_audio": False})}
        )
        assert inp.stream_refusal(off, playback=True) == "no_opt_in"
        route.left = 0.0
        assert inp.stream_refusal(cfg, playback=True) == "upload_budget"
    finally:
        inp.close()


def test_a_playback_stream_over_a_turn_that_holds_the_input_is_still_refused_asleep():
    cfg = make_cfg()
    route = HeldRoute(cfg)
    route.held = True
    inp = RealtimeInput(route, asleep=lambda: True)
    try:
        assert inp.stream_refusal(cfg, playback=True) == "asleep"
    finally:
        inp.close()


def test_a_playback_stream_opens_and_goes_on_while_a_turn_holds_the_input(inrig):  # noqa: F811
    r = inrig()
    assert r.route.ready()
    r.route.hold_input()  # a realtime turn is in flight
    job = r.inp.open_stream(SPEECH, RATE, playback=True)
    assert wait_until(lambda: job.sent)
    assert job.refused is None and not job.done
    r.inp.stream(job, SPEECH[:400])
    r.drain()
    assert b"".join(r.appends()) == pcm(SPEECH) + pcm(SPEECH[:400])


def test_a_playback_stream_opens_while_the_robot_speaks_and_a_turn_holds_the_input(inrig):  # noqa: F811
    r = inrig()
    assert r.route.ready()
    r.speaking[0] = True
    r.route.hold_input()
    job = r.inp.open_stream(SPEECH, RATE, playback=True)
    assert wait_until(lambda: job.sent)
    assert job.refused is None
    r.drain()
    assert b"".join(r.appends()) == pcm(SPEECH)


def test_a_stream_without_playback_is_still_refused_while_a_turn_holds_the_input(inrig):  # noqa: F811
    r = inrig()
    assert r.route.ready()
    r.route.hold_input()
    plain = r.inp.open_stream(SPEECH, RATE)
    assert plain.wait(3)
    assert plain.refused == "turn" and not plain.sent
    # and the playback stream next to it is the one that opens (the base refuses both)
    over = r.inp.open_stream(SPEECH, RATE, playback=True)
    assert wait_until(lambda: over.sent)
    assert over.refused is None
