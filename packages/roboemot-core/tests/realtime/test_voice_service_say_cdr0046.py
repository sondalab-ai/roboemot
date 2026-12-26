"""CDR-0046: on a ``voice_service`` route a fixed line goes as ``say`` with exactly its text, and a
robot text or line that waits for its own ``response.created`` never costs a person their answer.

The real worker, route, client and speech output against the stand-in service of the CDR-0042
cut tests (the service says what the test tells it). Not covered here: the confirmation question
of ``_speak_lines`` and the ``stop``/``forget`` drop of a waiting turn (they need worker internals
no public call reaches); the realtime lock and ``_active_turn`` checks are covered through the
two-turns-never-at-once assertions below.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from realtime_helpers import wait_until
from test_voice_service_cut_cdr0042 import Flow, Voice, pcm

LOUD = 12000  # the person's answer
MID = 6000  # the waiting text
SAMPLES = 4800
LINE = 'Ricordati: "tè" e caffè\nsubito, per favore'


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


def sent(f: Flow, kind: str) -> list[dict]:
    return [
        m for c in f.svc.conns for m in c if isinstance(m, dict) and m.get("type") == kind
    ]


def level(f: Flow, low: float, high: float) -> list[int]:
    """The indexes of the pushed pieces whose mean level lies in (low, high)."""
    out = []
    for i, p in enumerate(list(f.rig.sink.pushed)):
        if p.size and low < float(np.mean(np.abs(p))) < high:
            out.append(i)
    return out


def answer(f: Flow, amplitude: int, kind: str | None = None, end: bool = True) -> None:
    start: dict = {"type": "start"}
    if kind is not None:
        start["kind"] = kind
    f.svc.say(start)
    f.svc.sound(pcm(amplitude, SAMPLES))
    f.svc.say({"type": "passage", "text": "ok"})
    if end:
        f.svc.say({"type": "end"})


# ------------------------------------------------------------------ the say


def test_a_fixed_line_goes_as_say_with_exactly_its_text(voice):
    f = voice()
    assert f.rig.worker.say_line(LINE, "it")
    assert wait_until(lambda: bool(sent(f, "say")), 10.0), "no say reached the service"
    assert sent(f, "say") == [{"type": "say", "text": LINE}]  # no emotion, no instructions
    assert sent(f, "text") == []
    answer(f, MID, "say")
    assert wait_until(lambda: f.rig.sink.peak() > 0.05, 10.0), "the line is silent"
    assert sent(f, "stop") == []
    assert len(sent(f, "say")) == 1  # said once


def test_a_say_line_is_cut_by_a_stop_of_the_robot(voice):
    f = voice()
    assert f.rig.worker.say_line(LINE, "it")
    assert wait_until(lambda: bool(sent(f, "say")), 10.0)
    f.svc.say({"type": "start", "kind": "say"})
    f.svc.sound(pcm(MID, 24000))
    assert wait_until(lambda: f.rig.sink.peak() > 0.05, 10.0)
    f.rig.worker.interrupt()
    time.sleep(0.3)
    assert len(sent(f, "say")) == 1  # never repeated after the cut


# ------------------------------------------------------------------ the waiting text


def test_a_person_who_speaks_while_a_text_waits_is_answered_at_once(voice):
    f = voice()
    future = f.rig.worker.event_turn("Ricorda il tè", "it")
    assert wait_until(lambda: bool(sent(f, "text")), 10.0), "the text never went"
    f.segment()
    answer(f, LOUD)  # the person's answer, before the start of the text
    assert wait_until(lambda: bool(level(f, 0.2, 1.0)), 10.0), "the person's answer is silent"
    assert not future.done()  # the text still waits
    assert sent(f, "stop") == []  # the robot sends no stop
    answer(f, MID, "text")
    assert future.result(timeout=10.0) is True
    assert wait_until(lambda: bool(level(f, 0.05, 0.2)), 10.0)
    assert len(sent(f, "text")) == 1  # sent once, no second request
    assert sent(f, "stop") == []
    assert level(f, 0.2, 1.0)[0] < level(f, 0.05, 0.2)[0]  # the answer played first


def test_an_outside_line_waiting_does_not_delay_the_persons_answer(voice):
    f = voice()
    assert f.rig.worker.say_line(LINE, "it")
    assert wait_until(lambda: bool(sent(f, "say")), 10.0)
    f.segment()
    at = time.monotonic()
    answer(f, LOUD)
    assert wait_until(lambda: bool(level(f, 0.2, 1.0)), 10.0), "the person's answer is silent"
    assert time.monotonic() - at < 2.0
    assert sent(f, "stop") == []
    answer(f, MID, "say")
    assert wait_until(lambda: bool(level(f, 0.05, 0.2)), 10.0), "the line never played"
    assert len(sent(f, "say")) == 1
    assert sent(f, "stop") == []


def test_a_second_and_third_spoken_turn_before_the_text_starts(voice):
    f = voice()
    future = f.rig.worker.event_turn("Ricorda il tè", "it")
    assert wait_until(lambda: bool(sent(f, "text")), 10.0)
    for _ in range(3):
        f.segment()
        answer(f, LOUD)
    assert wait_until(lambda: len(level(f, 0.2, 1.0)) >= 3, 10.0)
    assert f.turns() >= 3 and not future.done()
    answer(f, MID, "text")
    assert future.result(timeout=10.0) is True
    assert sent(f, "stop") == [] and len(sent(f, "text")) == 1


def test_a_text_start_while_the_answer_plays_keeps_its_audio_after_it(voice):
    f = voice()
    future = f.rig.worker.event_turn("Ricorda il tè", "it")
    assert wait_until(lambda: bool(sent(f, "text")), 10.0)
    f.segment()
    f.svc.say({"type": "start"})
    f.svc.sound(pcm(LOUD, 24000))  # a second of the person's answer
    assert wait_until(lambda: bool(level(f, 0.2, 1.0)), 10.0)
    f.svc.say({"type": "passage", "text": "ok"})
    f.svc.say({"type": "end"})
    answer(f, MID, "text")  # its start arrives while the answer still plays
    assert future.result(timeout=15.0) is True
    assert wait_until(lambda: bool(level(f, 0.05, 0.2)), 15.0), "the text's audio was lost"
    assert level(f, 0.2, 1.0)[-1] < level(f, 0.05, 0.2)[0]  # never both at once
    assert sent(f, "stop") == []


def test_no_wait_runs_out_while_the_service_is_busy_with_the_person(voice):
    f = voice()  # first_token_timeout_s is 3
    future = f.rig.worker.event_turn("Ricorda il tè", "it")
    assert wait_until(lambda: bool(sent(f, "text")), 10.0)
    f.segment()
    f.svc.say({"type": "start"})
    for _ in range(8):  # the person's answer goes on for longer than the timeout
        f.svc.sound(pcm(LOUD, 2400))
        f.svc.say({"type": "passage", "text": "ok"})
        time.sleep(0.5)
    f.svc.say({"type": "end"})
    assert not future.done(), "the waiting text ran out while the service was busy"
    answer(f, MID, "text")
    assert future.result(timeout=10.0) is True
    assert sent(f, "stop") == []
