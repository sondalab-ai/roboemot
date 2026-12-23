"""Voice service wire codec step 7c (CDR-0035): ``say`` for a given line, and ``forget``.
Pure unit tests, no sockets; one test runs a whole say through the real ``ResponseRun``.

Assumed API: ``protocol.response_create(..., say=None, emotion=None)``,
``protocol.SESSION_FORGET`` (``"session.forget"``) and ``protocol.session_forget()``.
"""

from __future__ import annotations

import asyncio

from roboemot.realtime import protocol as p
from roboemot.realtime.turn import ResponseRun  # noqa: F401  (the real run, used below)
from roboemot.realtime.voice_service_wire import VoiceServiceWire
from test_voice_service_wire_cdr0033 import (
    CUT,
    END,
    PCM_100MS,
    SOUND,
    audio,
    frame,
    heard,
    new,
    of,
    passage,
    ready_frame,
    ready_wire,
    send,
    spoken,
    start,
    update,
)
from test_voice_service_wire_cdr0034 import (
    FakeRoute,
    Speech,
    called,
    make_run,
    result,
    tool_call,
    until,
)

FORGOTTEN = frame({"type": "forgotten"})
FORGET = {"type": "forget"}


def say(w, text="Ciao a tutti", event_id="s1", emotion=None):
    return send(w, p.response_create(say=text, emotion=emotion, event_id=event_id))


def text(w, body="t", event_id="t1"):
    send(w, p.text_item(body, f"i_{event_id}"))
    return send(w, p.response_create(event_id=event_id))


def total(w):
    return sum(w.counts.values())


def forget(w):
    return send(w, p.session_forget())


def statuses(events):
    return [e.status for e in of(events, p.ResponseDone)]


# ---------------------------------------------------------------- protocol builders


def test_response_create_say_field_and_emotion():
    ev = p.response_create(say="Ciao", emotion="joy")
    assert ev["type"] == "response.create"
    assert ev["say"] == {"text": "Ciao", "emotion": "joy"}
    assert p.response_create(say="Ciao")["say"] == {"text": "Ciao"}
    assert "say" not in p.response_create()
    assert p.response_create() == {"type": "response.create"}
    assert p.response_create("x", "none", event_id="e") == {
        "type": "response.create",
        "event_id": "e",
        "response": {"instructions": "x", "tool_choice": "none"},
    }


def test_session_forget_builder():
    assert p.SESSION_FORGET == "session.forget"
    assert p.session_forget() == {"type": "session.forget"}


# ---------------------------------------------------------------- say out


def test_say_is_sent_with_text_and_emotion_only_when_given_and_never_language():
    w = ready_wire()
    messages, local = say(w, "Ciao a tutti")
    assert messages == [{"type": "say", "text": "Ciao a tutti"}] and local == []
    messages, _ = say(w, "Evviva", "s2", emotion="joy")
    assert messages == [{"type": "say", "text": "Evviva", "emotion": "joy"}]


def test_say_local_errors_name_the_event():
    w = ready_wire()
    for blank in ("", "   ", "\n\t"):
        messages, local = say(w, blank, "b1")
        assert messages == []
        (err,) = of(local, p.ServerError)
        assert err.code == "no_text" and err.event_id == "b1"
    messages, local = say(w, "x" * 6001, "l1")
    assert messages == []
    (err,) = of(local, p.ServerError)
    assert err.code == "text_too_long" and err.event_id == "l1"
    messages, local = say(w, "x" * 6000, "ok1")
    assert messages == [{"type": "say", "text": "x" * 6000}] and local == []
    nolang = ready_wire(language=None)
    messages, local = say(nolang, "Ciao", "n1")
    assert messages == []
    (err,) = of(local, p.ServerError)
    assert err.code == "no_language" and err.event_id == "n1"


def test_a_say_leaves_kept_texts_alone():
    w = ready_wire()
    send(w, p.text_item("KEPT", "i1"))
    messages, _ = say(w)
    assert messages == [{"type": "say", "text": "Ciao a tutti"}]
    messages, _ = send(w, p.response_create(event_id="rc"))
    assert messages == [{"type": "text", "text": "KEPT"}]


def test_a_say_leaves_a_continuation_unchanged():
    w = ready_wire()
    created, _ = called(w)
    messages, _ = say(w)
    assert messages == [{"type": "say", "text": "Ciao a tutti"}]
    _, local = send(w, p.response_create(event_id="rc"))
    assert of(local, p.ResponseCreated)
    assert not of(local, p.ServerError)


def test_a_say_leaves_a_pending_cancelled_answer_unchanged():
    w = ready_wire()
    called(w)
    send(w, p.response_cancel())
    say(w)
    _, local = send(w, p.response_create(event_id="rc"))
    assert len(of(local, p.ResponseCreated)) == 1 and statuses(local) == ["cancelled"]


# ---------------------------------------------------------------- the waiting list


def test_texts_and_says_before_ready_are_kept_and_sent_in_order_after_ready():
    w = new()
    w.encode(update())
    assert text(w, "T1", "a") == ([], [])
    assert say(w, "S1", "b") == ([], [])
    assert text(w, "T2", "c") == ([], [])
    w.decode(ready_frame())
    messages, _ = audio(w)
    assert messages == [
        {"type": "text", "text": "T1"},
        {"type": "say", "text": "S1"},
        {"type": "text", "text": "T2"},
        PCM_100MS,
    ]


def test_start_of_kind_say_matches_the_oldest_say_and_ends_older_texts_cancelled():
    w = ready_wire()
    text(w, "T1", "rc1")
    say(w, "S1", "rs1")
    text(w, "T2", "rc2")
    events = w.decode(start("say"))
    assert [type(e) for e in events] == [
        p.ResponseCreated,
        p.ResponseDone,
        p.ResponseCreated,
    ]
    assert events[1].status == "cancelled"
    assert events[0].response_id != events[2].response_id
    # the newer text still waits: an error with a non-refusal status names the oldest
    (err,) = of(w.decode(frame({"type": "error", "status": 500})), p.ServerError)
    assert err.event_id == "rc2"


def test_start_of_kind_text_matches_the_oldest_text_and_ends_older_says_cancelled():
    w = ready_wire()
    say(w, "S1", "rs1")
    text(w, "T1", "rc1")
    events = w.decode(start("text"))
    assert [type(e) for e in events] == [
        p.ResponseCreated,
        p.ResponseDone,
        p.ResponseCreated,
    ]
    assert events[1].status == "cancelled"
    assert w.decode(SOUND) and w.decode(END)


def test_start_of_kind_say_with_no_say_waiting_is_dropped_until_end():
    w = ready_wire()
    text(w, "T1", "rc1")
    before = total(w)
    assert w.decode(start("say")) == []
    assert w.decode(SOUND) == [] and w.decode(passage("x")) == []
    assert total(w) > before
    assert w.decode(END) == []
    events = w.decode(start("text"))  # the waiting text is still there
    assert [type(e) for e in events] == [p.ResponseCreated]


def test_start_of_kind_say_with_no_say_waiting_is_dropped_until_cut():
    w = ready_wire()
    text(w, "T1", "rc1")
    assert w.decode(start("say")) == [] and w.decode(SOUND) == []
    assert w.decode(CUT) == []
    assert [type(e) for e in w.decode(start("text"))] == [p.ResponseCreated]


def test_cancel_treats_a_waiting_say_like_a_waiting_text():
    w = ready_wire()
    say(w, "S1", "rs1")
    messages, local = send(w, p.response_cancel())
    assert messages == [{"type": "stop"}]
    assert [type(e) for e in local] == [p.ResponseCreated, p.ResponseDone]
    assert local[1].status == "cancelled"
    assert w.decode(start("say")) == []  # nothing waits any more


def test_error_names_a_waiting_say_like_a_waiting_text():
    w = ready_wire()
    say(w, "S1", "rs1")
    (err,) = of(w.decode(frame({"type": "error", "status": 422})), p.ServerError)
    assert err.event_id == "rs1" and err.code == "422"
    assert w.decode(start("say")) == []  # that say no longer waits


def test_start_dropping_an_unasked_continuation_gives_one_cancelled_answer():
    for kind in ("say",):
        w = ready_wire()
        called(w)
        say(w)
        w.decode(start(kind))
        w.decode(END)
        _, local = send(w, p.response_create(event_id="e1"))
        assert [type(e) for e in local] == [p.ResponseCreated, p.ResponseDone], kind
        assert local[1].status == "cancelled"
        _, local = send(w, p.response_create(event_id="e2"))
        assert [e.code for e in of(local, p.ServerError)] == ["no_text"], kind


def test_a_spoken_start_dropping_a_continuation_behaves_as_before():
    w = ready_wire()
    called(w)
    w.decode(heard())
    w.decode(start())
    w.decode(END)
    _, local = send(w, p.response_create(event_id="e1"))
    assert [e.code for e in of(local, p.ServerError)] == ["no_text"]


# ---------------------------------------------------------------- forget out


def test_forget_sends_exactly_forget():
    w = ready_wire()
    assert forget(w) == ([FORGET], [])


def test_forget_cancels_the_open_response_and_every_waiting_entry():
    w = ready_wire()
    spoken(w)
    w.decode(SOUND)
    text(w, "T1", "rc1")
    say(w, "S1", "rs1")
    messages, local = forget(w)
    assert messages == [FORGET]
    assert statuses(local) == ["cancelled"] * 3
    assert len(of(local, p.ResponseCreated)) == 2
    assert not of(local, p.ServerError)


def test_forget_drops_kept_texts():
    w = ready_wire()
    send(w, p.text_item("OLD", "i1"))
    forget(w)
    send(w, p.text_item("NEW", "i2"))
    messages, _ = send(w, p.response_create(event_id="rc"))
    assert messages == [{"type": "text", "text": "NEW"}]


def test_forget_drops_heard_and_a_late_tool_result_is_counted():
    w = ready_wire()
    w.decode(heard("OLD WORDS"))
    forget(w)
    w.decode(FORGOTTEN)
    events = spoken_without_heard(w)
    (transcript,) = of(events, p.InputTranscript)
    assert transcript.text == "fallback" and transcript.emotions == ()

    w = ready_wire()
    created, events = called(w)
    (call,) = of(events, p.FunctionCall)
    forget(w)
    before = total(w)
    assert result(w, call.call_id, "late") == ([], [])
    assert total(w) == before + 1


def spoken_without_heard(w):
    audio(w)
    return w.decode(start(text="fallback"))


def test_forget_drops_a_continuation_and_the_next_empty_create_ends_cancelled_once():
    w = ready_wire()
    called(w)
    forget(w)
    w.decode(FORGOTTEN)
    _, local = send(w, p.response_create(event_id="e1"))
    assert [type(e) for e in local] == [p.ResponseCreated, p.ResponseDone]
    assert local[1].status == "cancelled"
    _, local = send(w, p.response_create(event_id="e2"))
    assert [e.code for e in of(local, p.ServerError)] == ["no_text"]


def test_the_same_situation_is_sent_again_after_forget():
    w = ready_wire()
    assert send(w, p.session_situation("Anna is here"))[0] == [
        {"type": "situation", "text": "Anna is here"}
    ]
    assert send(w, p.session_situation("Anna is here"))[0] == []
    forget(w)
    w.decode(FORGOTTEN)
    assert send(w, p.session_situation("Anna is here"))[0] == [
        {"type": "situation", "text": "Anna is here"}
    ]


# ---------------------------------------------------------------- the window until forgotten


def test_every_service_message_is_dropped_and_counted_until_forgotten():
    w = ready_wire()
    spoken(w)
    forget(w)
    messages = [
        SOUND,
        start("text"),
        start("say"),
        start(),
        heard(),
        frame({"type": "not_for_me"}),
        tool_call(),
        CUT,
        END,
        frame({"type": "error", "status": 500}),
        frame({"type": "error", "status": None}),
        passage("x"),
        frame({"type": "state", "state": "hearing"}),
        frame({"type": "looking_up"}),
        frame({"type": "mystery"}),
        frame({"type": "tool_cancel", "call_id": "c1"}),
    ]
    for m in messages:
        before = total(w)
        assert w.decode(m) == [], m
        assert total(w) > before, m
    assert w.decode("not json")[0].type == "malformed"
    (ev,) = w.decode(FORGOTTEN)
    assert ev.type == "voice_service.forgotten"
    # now messages flow again: a waiting text gets its start
    text(w, "T", "rc")
    assert [type(e) for e in w.decode(start("text"))] == [p.ResponseCreated]


def test_ready_is_never_dropped_while_forgetting():
    w = ready_wire()
    forget(w)
    (ev,) = w.decode(ready_frame())
    assert isinstance(ev, p.SessionEvent)


def test_two_forgets_drop_until_the_second_forgotten():
    w = ready_wire()
    assert forget(w)[0] == [FORGET]
    assert forget(w)[0] == [FORGET]
    assert w.decode(FORGOTTEN) == []
    before = total(w)
    assert w.decode(SOUND) == [] and total(w) > before
    (ev,) = w.decode(FORGOTTEN)
    assert ev.type == "voice_service.forgotten"
    text(w, "T", "rc")
    assert [type(e) for e in w.decode(start("text"))] == [p.ResponseCreated]


def test_things_asked_after_forget_go_at_once_and_work_after_forgotten():
    w = ready_wire()
    spoken(w)
    forget(w)
    assert text(w, "T", "rc1")[0] == [{"type": "text", "text": "T"}]
    assert say(w, "S", "rs1")[0] == [{"type": "say", "text": "S"}]
    assert send(w, p.session_situation("Sit"))[0] == [{"type": "situation", "text": "Sit"}]
    assert audio(w)[0] == [PCM_100MS]
    w.decode(END)  # the old reply's end is dropped
    (ev,) = w.decode(FORGOTTEN)
    assert ev.type == "voice_service.forgotten"
    events = w.decode(start("text"))
    assert [type(e) for e in events] == [p.ResponseCreated]
    assert of(w.decode(SOUND), p.AudioDelta)
    assert statuses(w.decode(END)) == ["completed"]
    events = w.decode(start("say"))
    assert [type(e) for e in events] == [p.ResponseCreated]


def test_forget_keeps_the_speech_stopped_milliseconds():
    w = ready_wire()
    audio(w)
    forget(w)
    w.decode(FORGOTTEN)
    audio(w)
    w.decode(heard())
    events = w.decode(start())
    (stopped,) = [e for e in of(events, p.SpeechBoundary) if e.type == p.SPEECH_STOPPED]
    assert stopped.audio_ms == 200


# ---------------------------------------------------------------- forget before ready


def test_forget_before_ready_is_kept_and_goes_first_and_merged():
    w = new()
    w.encode(update())
    assert forget(w) == ([], [])
    assert forget(w) == ([], [])
    send(w, p.session_situation("Sit"))
    text(w, "T", "rc")
    say(w, "S", "rs")
    w.decode(ready_frame())
    messages, _ = audio(w)
    assert messages == [
        FORGET,
        {"type": "situation", "text": "Sit"},
        {"type": "text", "text": "T"},
        {"type": "say", "text": "S"},
        PCM_100MS,
    ]
    (ev,) = w.decode(FORGOTTEN)
    assert ev.type == "voice_service.forgotten"


def test_forget_before_ready_goes_with_the_next_message_after_ready():
    w = new()
    w.encode(update())
    forget(w)
    w.decode(ready_frame())
    messages, _ = say(w, "S", "rs")
    assert messages == [FORGET, {"type": "say", "text": "S"}]


# ---------------------------------------------------------------- forgotten


def test_the_last_forgotten_is_one_wordless_unknown_event():
    w = ready_wire()
    forget(w)
    events = w.decode(FORGOTTEN)
    assert len(events) == 1 and isinstance(events[0], p.Unknown)
    assert events[0].type == "voice_service.forgotten"
    assert w.decode(SOUND) == []  # not dropped as forgetting any more, just no response


def test_an_unrequested_forgotten_is_counted_with_no_event():
    w = ready_wire()
    before = total(w)
    assert w.decode(FORGOTTEN) == []
    assert total(w) == before + 1


# ---------------------------------------------------------------- whole say, privacy


async def test_a_whole_say_runs_through_the_real_response_run():
    w = ready_wire()
    route, speech = FakeRoute(), Speech()
    run = make_run(route, speech)
    task = asyncio.ensure_future(run.run("x"))
    await until(lambda: route.requests)
    messages, local = say(w, "Ciao a tutti", "rs1", emotion="joy")
    assert messages == [{"type": "say", "text": "Ciao a tutti", "emotion": "joy"}]
    events = w.decode(start("say")) + w.decode(SOUND) + w.decode(passage("Ciao a tutti"))
    events += w.decode(END)
    for ev in events:
        run.deliver(ev)
    reply = await asyncio.wait_for(task, 2)
    assert reply.status == "completed" and not reply.calls
    assert "Ciao a tutti" in reply.text()
    assert len(speech.streams) == 1


def test_no_line_or_conversation_id_in_repr_or_counts():
    w = ready_wire(session="SESSION-SECRET")
    say(w, "LINE-SECRET", "rs1", emotion="joy")
    forget(w)
    say(w, "LINE-SECRET-2", "rs2")
    for shown in (repr(w), repr(dict(w.counts))):
        assert "LINE-SECRET" not in shown and "SESSION-SECRET" not in shown
    assert all("SECRET" not in k for k in w.counts)
    assert VoiceServiceWire is type(w)
