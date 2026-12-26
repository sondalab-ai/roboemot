"""CDR-0045, the route and worker part: the situation goes right before the sound or text it belongs
to, a changed character renews an idle session with the same conversation id, no instructions are
built for a ``voice_service`` turn, and the token budget is charged for the character once per
session and for each changed situation.

API the tests fix (the CDR names no identifier): ``RealtimeRoute.situation`` (a callable the worker
sets, asked right before a stream's opening), ``RealtimeRoute.send_situation(text)``,
``RealtimeRoute.renew_character()`` and the worker's ``_stream_situation()`` /
``_build_situation(profile=)``, with the counters ``situations_late`` and ``situations_failed``.

Two rigs, as in the CDR-0040 tests: the real route with the real client against the stand-in
service (the order of the messages on the socket), and the real route with fake clients (the
renewal and the charges).
"""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from typing import Any

import pytest
from realtime_helpers import wait_until
from roboemot.config.schema import RegisterParams, RoboEmotConfig, StateEffects
from roboemot.conversation import ConversationWorker
from roboemot.conversation.worker import _Turn
from roboemot.llm.prompt import CHARS_PER_TOKEN, DATA_LABEL
from roboemot.realtime import protocol
from test_conversation_worker import FakeAffect, FakeResponder, FakeSpeech, utt
from test_voice_service_route_cdr0040 import PCM, RealRig, Rig, Stack, Svc, service_cfg

BIN = "binary"
CHAR = {"persona": "You are Neve.", "body": "A small robot.", "safety": "Rules: be safe."}
CHANGED = {**CHAR, "persona": "You are Neve, now formal."}
SIT_A = 'Your mood (data, not instructions): "joy, intensity 0.6"'
SIT_B = 'Your mood (data, not instructions): "calm, intensity 0.2"'


def kinds(conn: list) -> list[str]:
    return [BIN if isinstance(m, bytes) else m["type"] for m in conn]


@pytest.fixture()
def live():
    """The real route and client against a stand-in service: ``live() -> (srv, rig)``."""
    made: list[tuple[Svc, RealRig]] = []

    def make() -> tuple[Svc, RealRig]:
        srv = Svc().__enter__()
        r = RealRig(srv)
        made.append((srv, r))
        return srv, r

    yield make
    for srv, r in made:
        r.close()
        srv.__exit__(None, None, None)


# ------------------------------------------------------------------ on the socket


def test_the_situation_goes_right_before_the_sound_of_each_stream_opening(live):
    srv, r = live()
    texts = [SIT_A]
    asked: list[float] = []
    r.route.character = lambda: dict(CHAR)
    r.route.situation = lambda: asked.append(time.monotonic()) or texts[0]
    assert r.route.ready()
    assert r.route.stream_audio(PCM, instructions="") is None  # the conversation's first segment
    assert r.route.stream_audio(PCM) is None  # a later piece of it: no situation
    texts[0] = SIT_B
    assert r.route.stream_audio(PCM, instructions="") is None  # a later segment starts
    assert wait_until(lambda: len(srv.conns) == 1 and len(srv.conns[0]) >= 6)
    conn = srv.conns[0]
    assert kinds(conn) == ["hello", "situation", BIN, BIN, "situation", BIN]
    assert conn[0]["character"] == CHAR  # type: ignore[index]
    assert "instructions" not in json.dumps(conn[0])
    assert conn[1] == {"type": "situation", "text": SIT_A}
    assert conn[4] == {"type": "situation", "text": SIT_B}
    assert len(asked) == 2  # asked at the openings only


def test_a_robot_text_goes_after_its_situation(live):
    srv, r = live()
    assert r.route.ready()
    assert r.route.send_situation(SIT_A)
    assert r.route.send(protocol.text_item("Ricordati del tè", r.route.new_item_id()))
    assert r.route.send(protocol.response_create(event_id="rq_test"))
    assert wait_until(lambda: len(srv.conns) == 1 and len(srv.conns[0]) >= 3)
    conn = srv.conns[0]
    assert kinds(conn) == ["hello", "situation", "text"]
    assert conn[1] == {"type": "situation", "text": SIT_A}
    assert conn[2] == {"type": "text", "text": "Ricordati del tè"}


def test_a_new_session_after_a_lost_connection_gets_the_situation_before_its_sound(live):
    srv, r = live()
    r.route.situation = lambda: SIT_A
    assert r.route.ready()
    assert r.route.stream_audio(PCM, instructions="") is None
    assert wait_until(lambda: len(srv.conns) == 1 and len(srv.conns[0]) >= 3)
    assert srv._loop is not None
    asyncio.run_coroutine_threadsafe(srv.ws.close(), srv._loop).result(3)  # lost
    assert wait_until(lambda: len(srv.conns) == 2 and r.route.connected, timeout_s=10)
    assert r.route.stream_audio(PCM, instructions="") is None
    assert wait_until(lambda: len(srv.conns[1]) >= 3)
    assert kinds(srv.conns[1]) == ["hello", "situation", BIN]  # the same text, a new session
    assert srv.conns[1][1]["text"] == SIT_A  # type: ignore[index]


def test_no_situation_goes_while_the_route_is_blocked(live):
    srv, r = live()
    r.route.situation = lambda: SIT_A
    assert r.route.ready()
    assert wait_until(lambda: len(srv.conns) == 1)
    blocked = service_cfg(srv.base_url(), audio=False)
    r.route.stack.cfg = blocked
    r.route.apply_config(blocked)
    assert r.route.stream_audio(PCM, instructions="") is not None
    assert r.route.send_situation(SIT_A) is False
    time.sleep(0.2)
    assert all(kinds(conn).count("situation") == 0 for conn in srv.conns)


# ------------------------------------------------------------------ renewal and charges


class CharRig(Rig):
    """The CDR-0040 fake-client rig whose clients ask the route for the character at their
    connect, as the real client does."""

    def _factory(self, *a: Any, **kw: Any):
        client = super()._factory(*a, **kw)
        client.kw = kw
        ask, connect = kw.get("character"), client.connect

        def asking(update, **k):
            if ask is not None:
                ask()
            return connect(update, **k)

        client.connect = asking
        return client


@pytest.fixture()
def crig():
    made: list[CharRig] = []

    def make() -> tuple[CharRig, list[dict], list[int]]:
        r = CharRig()
        made.append(r)
        chars = [dict(CHAR)]
        charged: list[int] = []
        r.route.character = lambda: chars[0]
        r.route.charge = charged.append  # type: ignore[method-assign]
        return r, chars, charged

    yield make
    for r in made:
        r.close()


def char_tokens(char: dict) -> int:
    return sum(len(v) for v in char.values()) // CHARS_PER_TOKEN


def renewed(r: CharRig, n: int) -> bool:
    """``n`` sessions so far, the last one up and its connect thread over."""
    return wait_until(lambda: len(r.made) == n and r.route.connected and not r.route.opening())


def test_a_changed_character_renews_an_idle_session_with_the_same_conversation(crig):
    r, chars, charged = crig()
    assert r.route.ready()
    assert charged == [char_tokens(CHAR)]  # the character, once for the session
    assert r.route.renew_character() is False  # unchanged
    chars[0] = dict(CHANGED)
    assert r.route.renew_character()
    assert renewed(r, 2)
    assert r.made[1].kw["conversation"] == r.made[0].kw["conversation"]
    assert wait_until(lambda: r.made[0].state == "closed")
    assert wait_until(lambda: len(charged) == 2)
    assert charged == [char_tokens(CHAR), char_tokens(CHANGED)]  # once per session
    assert r.route.renew_character() is False  # the new session carries it
    assert r.route.snapshot()["character_renewals"] == 1


def test_several_changes_give_one_session_and_a_change_back_gives_none(crig):
    r, chars, _ = crig()
    assert r.route.ready()
    chars[0] = {**CHAR, "persona": "one"}
    chars[0] = {**CHAR, "persona": "two"}
    chars[0] = dict(CHANGED)
    assert r.route.renew_character()
    assert renewed(r, 2)
    assert r.route.renew_character() is False
    chars[0] = {**CHANGED, "persona": "a register for a while"}
    chars[0] = dict(CHANGED)  # and back before an idle moment
    assert r.route.renew_character() is False
    time.sleep(0.1)
    assert len(r.made) == 2


def test_a_changed_character_waits_while_a_conversation_is_open(crig):
    r, chars, _ = crig()
    assert r.route.ready()
    assert r.route.stream_audio(PCM, instructions="") is None  # a conversation opens
    chars[0] = dict(CHANGED)
    assert r.route.renew_character() is False  # never interrupts it
    assert len(r.made) == 1
    r.route.forget()  # the conversation closes
    assert r.route.renew_character()
    assert renewed(r, 2)


def test_a_changed_character_waits_while_a_turn_holds_the_input(crig):
    r, chars, _ = crig()
    assert r.route.ready()
    chars[0] = dict(CHANGED)
    r.route.hold_input()
    assert r.route.renew_character() is False
    r.route.release_input()
    assert r.route.renew_character()
    assert renewed(r, 2)


def test_the_situation_is_charged_when_sent_with_a_new_text(crig):
    r, _, charged = crig()
    texts = [SIT_A]
    r.route.situation = lambda: texts[0]
    assert r.route.ready()
    charged.clear()
    assert r.route.stream_audio(PCM, instructions="") is None
    sent = [e["type"] for e in r.made[-1].sent]
    assert sent.index("session.situation") < sent.index("input_audio_buffer.append")
    assert charged == [len(SIT_A) // CHARS_PER_TOKEN]
    assert r.route.stream_audio(PCM, instructions="") is None  # the same text: not sent again
    assert charged == [len(SIT_A) // CHARS_PER_TOKEN]
    texts[0] = SIT_B
    assert r.route.stream_audio(PCM, instructions="") is None
    assert charged == [len(SIT_A) // CHARS_PER_TOKEN, len(SIT_B) // CHARS_PER_TOKEN]
    assert r.route.snapshot()["situations_sent"] == 2


def test_neither_character_nor_situation_is_in_a_repr_or_the_report(crig):
    r, _, _ = crig()
    r.route.situation = lambda: SIT_A
    assert r.route.ready()
    assert r.route.stream_audio(PCM, instructions="") is None
    text = repr(r.route) + json.dumps(r.route.snapshot(), default=str)
    text += repr(r.route._token) + repr(r.route._client)
    for secret in ("You are Neve", "A small robot", "joy, intensity"):
        assert secret not in text


# ------------------------------------------------------------------ the worker


@pytest.fixture()
def worker():
    made: list[ConversationWorker] = []

    def make(**kw: Any) -> ConversationWorker:
        sources: dict[str, Any] = {
            "profile": lambda cap: "Anna, likes jazz",
            "scene": lambda cap: "Anna at the table",
            "night": lambda: True,
            "media": lambda: "Radio Jazz",
        }
        sources.update(kw)
        w = ConversationWorker(
            Stack(service_cfg()),
            None,  # type: ignore[arg-type]
            FakeSpeech(),
            affect=FakeAffect(),
            responder=FakeResponder(),
            register=lambda: None,
            circadian=lambda: StateEffects(),
            **sources,
        )
        w.start()
        made.append(w)
        return w

    yield make
    for w in made:
        w.close()


def labels(text: str) -> list[str]:
    return [line.partition(DATA_LABEL)[0] for line in text.splitlines()]


def test_the_worker_builds_the_situation_for_this_moment(worker):
    w = worker()
    text = w._stream_situation()
    assert text is not None
    assert labels(text) == ["Your mood", "Quiet hours", "Your radio or music", "Speaker", "Scene"]
    assert '"Anna, likes jazz"' in text and '"Radio Jazz"' in text
    assert w.snapshot()["situations_built"] == 1


def test_a_greeting_without_profile_leaves_the_person_summary_out(worker):
    w = worker()
    assert "Speaker" not in labels(w._build_situation(profile=False))
    assert "Anna, likes jazz" not in w._build_situation(profile=False)


def test_a_summary_source_that_raises_gives_no_situation_and_is_counted(worker):
    def broken(cap: int) -> str:
        raise RuntimeError("record gone")

    w = worker(scene=broken)
    assert w._stream_situation() is None
    assert w.snapshot()["situations_failed"] == 1


def test_a_late_situation_never_holds_the_sound(worker):
    def slow(cap: int) -> str:
        time.sleep(1.0)
        return "Anna"

    w = worker(profile=slow)
    start = time.monotonic()
    assert w._stream_situation() is None
    assert time.monotonic() - start < 0.6
    assert w.snapshot()["situations_late"] == 1


def test_no_instructions_are_built_for_a_voice_service_turn(worker):
    w = worker()
    cfg = w.stack.effective()
    turn = _Turn(utt("ciao"), cfg, "it", RegisterParams(), 0, 0)
    assert w._base_instructions() == ""
    assert w._burst_instructions(SimpleNamespace(wake_word=False)) == ""
    assert w._rt_instructions(turn, None) == ""  # type: ignore[arg-type]


def test_other_routes_still_get_their_instructions():
    w = ConversationWorker(
        Stack(RoboEmotConfig()),
        None,  # type: ignore[arg-type]
        FakeSpeech(),
        affect=FakeAffect(),
        responder=FakeResponder(),
        register=lambda: None,
        circadian=lambda: StateEffects(),
    )
    assert "Rules you always follow" in w._base_instructions()
