"""Voice service wire codec (CDR-0033; docs/specs/2026-12-18-voice-service-design.md, The
codec): pure unit tests, no sockets. Server messages are the ``/v1/live`` ones of
``packages/roboemot-voice/integration/SPEC.md`` section 3.

Assumed API (the CDR names the module and class, not the constructor): ``VoiceServiceWire(
max_bytes, session=None, character=None)``; ``protocol.SESSION_SITUATION`` and the builder
``protocol.session_situation(text)``.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from roboemot.realtime import protocol as p
from roboemot.realtime.input import InputJob, RealtimeInput, _Burst
from roboemot.realtime.route import ANSWER
from roboemot.realtime.voice_service_wire import VoiceServiceWire
from roboemot.realtime.wire import OpenAIWire

MAX = 1 << 20
SESSION = "sess-SECRET-1"
CHARACTER = {"persona": "PERSONA-SECRET", "body": "BODY-SECRET", "safety": "SAFETY-SECRET"}
FEATURES = ["character", "situation", "say", "text", "forget", "not_for_me"]
PCM_100MS = b"\x01\x00" * 1600  # 100 ms at 16 kHz
PCM_50MS = b"\x01\x00" * 800
SOUND = b"\x02\x00" * 240


def update(rate=None, play=None, language="it", voice=None):
    return p.session_update(
        instructions="NEVER SENT instructions",
        input_rate_hz=rate,
        output_rate_hz=play,
        voice=voice,
        vad_threshold=0.5,
        silence_ms=500,
        create_response=True,
        interrupt_response=False,
        transcription_language=language,
    )


def frame(obj):
    return json.dumps(obj)


def ready_frame(**kw):
    msg = {
        "type": "ready",
        "session": SESSION,
        "rate": 16000,
        "play_rate": 24000,
        "version": "1.19.0",
        "features": FEATURES,
        "llm_local": True,
        "voice": "Higgs (human)",
    }
    msg.update(kw)
    return frame(msg)


def new(**kw):
    kw.setdefault("session", SESSION)
    kw.setdefault("character", CHARACTER)
    return VoiceServiceWire(MAX, **kw)


def ready_wire(language="it", **kw):
    w = new(**kw)
    w.encode(update(language=language))
    w.decode(ready_frame())
    return w


def send(w, event):
    return w.encode({"event_id": "ev_9", **event})


def audio(w, pcm=PCM_100MS):
    return send(w, p.audio_append(pcm))


def heard(text="ciao bello", emotions=("joy",)):
    return frame({"type": "heard", "text": text, "language": "it", "emotions": list(emotions)})


def start(kind=None, text="ciao bello"):
    msg = {"type": "start", "request_id": "r1", "language": "it", "input": {"text": text}}
    if kind:
        msg["kind"] = kind
    return frame(msg)


def passage(text, emotion="joy"):
    return frame({"type": "passage", "text": text, "emotion": emotion, "sound": "x", "seconds": 1})


END = frame({"type": "end", "seconds": {}})
CUT = frame({"type": "cut", "heard": 1})


def kinds(events):
    return [type(e) for e in events]


def of(events, cls):
    return [e for e in events if isinstance(e, cls)]


def spoken(w, text="ciao bello"):
    """One spoken turn's start, with 100 ms of sound sent before it."""
    audio(w)
    w.decode(heard(text))
    return w.decode(start(text=text))


# ---------------------------------------------------------------- the codec itself


def test_decode_never_raises_and_bad_frames_are_malformed():
    w = ready_wire()
    for bad in ("not json", "[]", "3", b"\xff\xfe\x00", b"\x01"):
        out = w.decode(bad)
        assert isinstance(out, list) and out
    assert isinstance(w.decode("not json")[0], p.Malformed)
    assert isinstance(w.decode("[]")[0], p.Malformed)
    for odd in ('{"type": 5}', "{}", '{"type": "passage"}', '{"type": "error", "status": "x"}'):
        assert isinstance(w.decode(odd), list)


def test_ignored_and_dropped_frames_are_counted_with_a_fixed_set_of_names():
    w = ready_wire()
    names = set(w.counts)
    assert names
    before = sum(w.counts.values())
    assert w.decode(SOUND) == []  # sound with no open response
    assert sum(w.counts.values()) == before + 1
    assert set(w.counts) == names
    assert w.decode(frame({"type": "tool_call", "call_id": "c1", "name": "x"})) == []
    assert set(w.counts) == names


def test_repr_never_shows_text_audio_character_or_conversation_id():
    w = ready_wire()
    spoken(w, "TEXT-SECRET words")
    w.decode(SOUND)
    w.decode(passage("REPLY-SECRET"))
    shown = repr(w)
    for secret in (
        "TEXT-SECRET",
        "REPLY-SECRET",
        "PERSONA-SECRET",
        "BODY-SECRET",
        "SAFETY-SECRET",
        "sess-SECRET",
        repr(SOUND),
    ):
        assert secret not in shown


# ---------------------------------------------------------------- hello and session


def test_first_update_is_one_hello_and_later_updates_send_nothing():
    w = new()
    messages, local = w.encode(update(rate=48000, play=32000))
    assert local == []
    assert len(messages) == 1
    hello = messages[0]
    assert hello["type"] == "hello"
    assert hello["rate"] == 48000 and hello["play_rate"] == 32000
    assert hello["language"] == "Italian"
    assert hello["session"] == SESSION
    assert hello["character"] == CHARACTER
    assert hello["not_for_me"] is True
    assert "instructions" not in json.dumps(hello)
    assert "NEVER SENT" not in json.dumps(hello)
    assert w.encode(update(language="en")) == ([], [])


def test_hello_defaults_language_names_and_character_only_when_given():
    hello = new().encode(update())[0][0]
    assert hello["rate"] == 16000 and hello["play_rate"] == 24000
    assert new().encode(update(language="en"))[0][0]["language"] == "English"
    assert "language" not in new().encode(update(language="xx"))[0][0]
    assert "language" not in new().encode(update(language=None))[0][0]
    assert "character" not in new(character=None).encode(update())[0][0]


def test_ready_gives_session_updated_with_the_service_facts():
    w = new()
    w.encode(update())
    (ev,) = w.decode(ready_frame(play_rate=24000))
    assert isinstance(ev, p.SessionEvent) and ev.type == p.SESSION_UPDATED
    assert ev.output_rate_hz == 24000
    assert ev.interrupt_response is None
    assert ev.voice == "Higgs (human)"
    assert ev.version == "1.19.0"
    assert list(ev.features) == FEATURES
    assert ev.llm_local is True


def test_ready_without_llm_local_is_not_local_and_other_codecs_leave_defaults():
    w = new()
    w.encode(update())
    msg = json.loads(ready_frame())
    del msg["llm_local"]
    (ev,) = w.decode(json.dumps(msg))
    assert ev.llm_local is False
    created = OpenAIWire(MAX).decode(json.dumps({"type": "session.created"}))[0]
    assert created.voice is None and created.version is None
    assert not created.features and not created.llm_local


def test_protocol_new_fields_and_situation_builder():
    assert p.InputTranscript(p.TRANSCRIPTION_COMPLETED, "i", "t", True, ["joy"]).emotions
    assert p.ReplyTranscript(p.REPLY_TRANSCRIPT_DELTA, "r", "i", "t", False, "joy").emotion == "joy"
    assert p.InputTranscript(p.TRANSCRIPTION_DELTA).emotions in (None, (), [], {})
    assert p.ReplyTranscript(p.REPLY_TRANSCRIPT_DELTA).emotion is None
    event = p.session_situation("A child waves")
    assert event["type"] == p.SESSION_SITUATION == "session.situation"
    assert "A child waves" in json.dumps(event)


# ---------------------------------------------------------------- situation and before ready


def test_situation_is_sent_only_when_changed_and_cut_to_4000():
    w = ready_wire()
    messages, local = send(w, p.session_situation("A child waves"))
    assert messages == [{"type": "situation", "text": "A child waves"}] and local == []
    assert send(w, p.session_situation("A child waves")) == ([], [])
    assert send(w, p.session_situation("Nobody")) [0] == [{"type": "situation", "text": "Nobody"}]
    (big,) = send(w, p.session_situation("x" * 5000))[0]
    assert big == {"type": "situation", "text": "x" * 4000}


def test_before_ready_only_hello_goes_and_the_situation_waits():
    w = new()
    assert len(w.encode(update())[0]) == 1
    assert send(w, p.audio_append(PCM_50MS)) == ([], [])  # microphone audio dropped
    assert send(w, p.session_situation("Kept situation")) == ([], [])
    assert w.decode(ready_frame()) != []
    messages, _ = send(w, p.audio_append(PCM_100MS))
    assert messages == [{"type": "situation", "text": "Kept situation"}, PCM_100MS]
    # the audio dropped before ready was never counted as sent
    w.decode(heard())
    events = w.decode(start())
    stop = [e for e in events if getattr(e, "type", "") == p.SPEECH_STOPPED][0]
    assert stop.audio_ms == 100


def test_before_ready_a_text_is_kept_and_sent_after_ready():
    w = new()
    w.encode(update())
    send(w, p.text_item("Reminder", "t1"))
    w.decode(ready_frame())
    messages, _ = send(w, p.response_create(event_id="rc1"))
    assert messages == [{"type": "text", "text": "Reminder"}]


# ---------------------------------------------------------------- audio in


def test_append_is_one_binary_message_and_commit_state_heard_give_nothing():
    w = ready_wire()
    messages, local = audio(w, PCM_50MS)
    assert messages == [PCM_50MS] and isinstance(messages[0], bytes) and local == []
    assert send(w, p.audio_commit()) == ([], [])
    for msg in ("listening", "hearing", "thinking", "speaking"):
        assert w.decode(frame({"type": "state", "state": msg})) == []
    assert w.decode(heard()) == []


# ---------------------------------------------------------------- a spoken turn


def test_spoken_start_gives_the_input_events_and_one_response():
    w = ready_wire()
    audio(w)
    assert w.decode(heard("ciao bello", ("joy",))) == []
    events = w.decode(start())
    assert kinds(events) == [
        p.SpeechBoundary,
        p.SpeechBoundary,
        p.InputTranscript,
        p.ResponseCreated,
    ]
    started, stopped, transcript, created = events
    assert started.type == p.SPEECH_STARTED and started.audio_ms is None
    assert stopped.type == p.SPEECH_STOPPED and stopped.audio_ms == 100
    assert transcript.final and transcript.text == "ciao bello"
    assert "joy" in transcript.emotions
    assert started.item_id and started.item_id == stopped.item_id == transcript.item_id
    assert created.response_id
    # a second turn is a new input item
    audio(w)
    w.decode(CUT)
    w.decode(heard("altro"))
    again = w.decode(start())
    assert of(again, p.SpeechBoundary)[0].item_id != started.item_id


def test_only_the_latest_heard_is_kept():
    w = ready_wire()
    audio(w)
    w.decode(heard("first"))
    w.decode(heard("second"))
    transcript = of(w.decode(start()), p.InputTranscript)[0]
    assert transcript.text == "second"


def test_a_whole_stream_is_answered_through_the_real_input_also_after_two_heard():
    for twice in (False, True):
        w = ready_wire()
        audio(w)
        if twice:
            w.decode(heard("first"))
        w.decode(heard("second"))
        assert _claim(w.decode(start())).verdict == ANSWER


def _input_with_stream():
    route = MagicMock()
    route.generation = 0
    inp = RealtimeInput(route)
    _add_stream(inp)
    return inp


def _add_stream(inp):
    """One open live stream on session 0, as a stream's send sets it up: the owed and dead
    entries are bounded by transcript_max_items (8 here, set by ``_send`` from the config)."""
    job = InputJob(np.zeros(0), 16000)
    job.stream = True
    burst = _Burst(job, 0, utt_ms=100.0, silence_ms=500.0, max_items=8, max_chars=4000)
    with inp._lock:
        inp._dead_limit = 8
        inp._streams.append(burst)


def _claim(events, inp=None):
    inp = inp or _input_with_stream()
    for ev in events:
        if isinstance(ev, p.SpeechBoundary | p.InputTranscript):
            inp.on_event(ev, 0)
    claim = inp.claim(0, 5.0)
    inp.close()
    assert claim is not None
    return claim


# ---------------------------------------------------------------- not for me


def test_not_for_me_gives_one_wordless_event_and_drops_the_kept_heard():
    w = ready_wire()
    audio(w)
    w.decode(heard("private talk"))
    events = w.decode(frame({"type": "not_for_me"}))
    assert len(events) == 1
    assert getattr(events[0], "text", "") == ""
    assert not isinstance(events[0], p.ResponseDone | p.ResponseCreated)
    audio(w)
    after = w.decode(start(text="other"))
    assert all("private talk" not in getattr(e, "text", "") for e in after)


def test_not_for_me_keeps_an_open_reply_open():
    w = ready_wire()
    spoken(w)
    events = w.decode(frame({"type": "not_for_me"}))
    assert not of(events, p.ResponseDone)
    assert of(w.decode(SOUND), p.AudioDelta)  # the reply goes on
    assert of(w.decode(END), p.ResponseDone)[0].status == "completed"


def test_after_not_for_me_the_next_spoken_start_is_answered_through_the_real_input():
    w = ready_wire()
    audio(w)
    w.decode(heard("private talk"))
    skipped = w.decode(frame({"type": "not_for_me"}))
    inp = RealtimeInput(MagicMock(generation=0))
    for ev in skipped:
        if isinstance(ev, p.SpeechBoundary | p.InputTranscript):
            inp.on_event(ev, 0)
    _add_stream(inp)
    audio(w)
    w.decode(heard("for you"))
    assert _claim(w.decode(start(text="for you")), inp).verdict == ANSWER


# ---------------------------------------------------------------- the reply


def test_start_opens_one_response_with_one_output_item_and_sound_is_audio():
    w = ready_wire()
    created = of(spoken(w), p.ResponseCreated)
    assert len(created) == 1
    first = w.decode(SOUND)
    second = w.decode(b"\x03\x00" * 10)
    (a,), (b,) = first, second
    assert isinstance(a, p.AudioDelta) and a.pcm == SOUND
    assert a.response_id == b.response_id == created[0].response_id
    assert a.item_id and a.item_id == b.item_id
    assert w.decode(frame({"type": "filler"})) == []
    filler_sound = of(w.decode(SOUND), p.AudioDelta)
    assert len(filler_sound) == 1  # filler sound plays too


def test_odd_byte_count_is_malformed():
    w = ready_wire()
    spoken(w)
    (ev,) = w.decode(b"\x01\x00\x02")
    assert isinstance(ev, p.Malformed)


def test_passages_end_and_cut():
    w = ready_wire()
    created = of(spoken(w), p.ResponseCreated)[0]
    w.decode(SOUND)
    deltas = w.decode(passage("Ciao", "joy")) + w.decode(passage("mondo", "calm"))
    replies = of(deltas, p.ReplyTranscript)
    assert len(replies) == 2 and not any(r.final for r in replies)
    assert [r.emotion for r in replies] == ["joy", "calm"]
    assert replies[0].text.strip() == "Ciao" and replies[1].text.strip() == "mondo"
    assert replies[0].item_id == replies[1].item_id
    events = w.decode(END)
    final, done, response = events
    assert isinstance(final, p.ReplyTranscript) and final.final and final.text == "Ciao mondo"
    assert isinstance(done, p.AudioDone)
    assert isinstance(response, p.ResponseDone) and response.status == "completed"
    assert response.response_id == created.response_id


def test_cut_cancels_and_error_without_status_fails_the_open_response():
    w = ready_wire()
    spoken(w)
    w.decode(SOUND)
    assert of(w.decode(CUT), p.ResponseDone)[0].status == "cancelled"
    w2 = ready_wire()
    spoken(w2)
    events = w2.decode(frame({"type": "error", "status": None, "detail": "boom"}))
    assert [e.status for e in of(events, p.ResponseDone)] == ["failed"]


def test_a_new_start_while_open_first_cancels_the_open_one():
    w = ready_wire()
    first = of(spoken(w), p.ResponseCreated)[0]
    audio(w)
    w.decode(heard("again"))
    events = w.decode(start(text="again"))
    done = [i for i, e in enumerate(events) if isinstance(e, p.ResponseDone)]
    created = [i for i, e in enumerate(events) if isinstance(e, p.ResponseCreated)]
    assert done and created and done[0] < created[0]
    assert events[done[0]].status == "cancelled"
    assert events[done[0]].response_id == first.response_id
    assert events[created[0]].response_id != first.response_id


# ---------------------------------------------------------------- texts


def test_texts_are_kept_and_sent_as_one_text_at_response_create():
    w = ready_wire()
    assert send(w, p.text_item("uno", "t1")) == ([], [])
    assert send(w, p.text_item("due", "t2")) == ([], [])
    messages, local = send(w, p.response_create(event_id="rc1"))
    assert messages == [{"type": "text", "text": "uno\ndue"}]
    assert "language" not in messages[0]
    assert local == []


def _refused(w, event_id="rc1"):
    messages, local = send(w, p.response_create(event_id=event_id))
    assert messages == []
    (err,) = local
    assert isinstance(err, p.ServerError) and err.event_id == event_id
    return err


def test_texts_over_the_limit_without_language_or_without_text_are_refused_locally():
    w = ready_wire()
    send(w, p.text_item("x" * 2001, "t1"))
    _refused(w)
    assert send(ready_wire(), p.response_create(event_id="rc1"))[1][0].event_id == "rc1"
    _refused(ready_wire())
    nolang = ready_wire(language=None)
    send(nolang, p.text_item("hello", "t1"))
    _refused(nolang, "rc7")
    exact = ready_wire()
    send(exact, p.text_item("y" * 2000, "t1"))
    assert send(exact, p.response_create(event_id="rc2"))[0][0]["text"] == "y" * 2000


def test_start_kind_text_gives_only_response_created_for_the_oldest_waiting_text():
    w = ready_wire()
    send(w, p.text_item("uno", "t1"))
    send(w, p.response_create(event_id="rc1"))
    events = w.decode(start("text", "uno"))
    assert kinds(events) == [p.ResponseCreated]
    assert of(w.decode(SOUND), p.AudioDelta)
    assert of(w.decode(passage("Ciao")), p.ReplyTranscript)
    assert of(w.decode(END), p.ResponseDone)[0].status == "completed"


def test_start_kind_text_with_none_waiting_is_dropped_with_its_sound():
    w = ready_wire()
    before = sum(w.counts.values())
    assert w.decode(start("text", "x")) == []
    assert w.decode(SOUND) == []
    assert w.decode(passage("zzz")) == []
    assert w.decode(END) == []
    assert sum(w.counts.values()) > before
    audio(w)
    w.decode(heard())
    assert of(w.decode(start()), p.ResponseCreated)  # the next turn works


# ---------------------------------------------------------------- cancel, delete, truncate


def test_cancel_of_an_open_response_sends_stop_and_ends_it_at_once():
    w = ready_wire()
    created = of(spoken(w), p.ResponseCreated)[0]
    messages, local = send(w, p.response_cancel())
    assert messages == [{"type": "stop"}]
    (done,) = of(local, p.ResponseDone)
    assert done.status == "cancelled" and done.response_id == created.response_id
    assert w.decode(SOUND) == []  # dropped until cut or end
    w.decode(CUT)
    audio(w)
    w.decode(heard("next"))
    assert of(w.decode(start(text="next")), p.ResponseCreated)
    assert of(w.decode(SOUND), p.AudioDelta)


def test_cancel_naming_the_open_response_sends_stop_and_another_sends_nothing():
    w = ready_wire()
    created = of(spoken(w), p.ResponseCreated)[0]
    assert send(w, p.response_cancel("someone-else")) == ([], [])
    messages, _ = send(w, p.response_cancel(created.response_id))
    assert messages == [{"type": "stop"}]
    assert send(ready_wire(), p.response_cancel()) == ([], [])  # nothing open or waiting


def test_cancel_of_a_waiting_text_ends_locally_and_sends_stop():
    w = ready_wire()
    send(w, p.text_item("uno", "t1"))
    send(w, p.response_create(event_id="rc1"))
    messages, local = send(w, p.response_cancel())
    assert messages == [{"type": "stop"}]
    assert kinds(local) == [p.ResponseCreated, p.ResponseDone]
    assert local[1].status == "cancelled"
    assert local[0].response_id == local[1].response_id


def test_item_delete_and_truncate_are_local_acks_and_delete_drops_a_kept_text():
    w = ready_wire()
    assert send(w, p.item_delete("gone")) == (
        [],
        [p.ItemDeleted(p.ITEM_DELETED, "gone", emulated=True)],
    )
    assert send(w, p.item_truncate("it", 500)) == (
        [],
        [p.ItemTruncated(p.ITEM_TRUNCATED, "it", emulated=True)],
    )
    send(w, p.text_item("kept", "t1"))
    send(w, p.item_delete("t1"))
    _refused(w)


# ---------------------------------------------------------------- errors and ignored


def _waiting_two():
    w = ready_wire()
    for n in (1, 2):
        send(w, p.text_item(f"t{n}", f"i{n}"))
        send(w, p.response_create(event_id=f"rc{n}"))
    return w


def _error(w, status):
    events = w.decode(frame({"type": "error", "status": status, "detail": "DETAIL-SECRET"}))
    (err,) = of(events, p.ServerError)
    assert "DETAIL-SECRET" not in repr(err) and "DETAIL-SECRET" not in repr(events)
    return err


def test_error_status_is_the_code_and_names_the_waiting_text_event():
    assert _error(_waiting_two(), 503).code == "503"
    assert _error(_waiting_two(), 503).event_id == "rc2"  # the newest
    assert _error(_waiting_two(), 422).event_id == "rc2"
    assert _error(_waiting_two(), 500).event_id == "rc1"  # the oldest
    assert _error(_waiting_two(), 500).code == "500"
    none = _error(ready_wire(), 422)
    assert none.code == "422" and none.event_id is None


def test_tool_messages_looking_up_and_forgotten_are_counted_and_ignored():
    w = ready_wire()
    for msg in (
        {"type": "tool_call", "call_id": "c", "name": "n", "arguments": {}},
        {"type": "tool_cancel", "call_id": "c"},
        {"type": "looking_up"},
        {"type": "forgotten"},
    ):
        before = sum(w.counts.values())
        assert w.decode(frame(msg)) == []
        assert sum(w.counts.values()) == before + 1


# ---------------------------------------------------------------- design doc


def test_design_doc_codec_table_states_the_new_rows():
    root = Path(__file__).resolve().parents[4]
    doc = (root / "docs/specs/2026-12-18-voice-service-design.md").read_text(encoding="utf-8")
    table = doc.split("### The codec", 1)[1].split("### Privacy", 1)[0]
    assert "session.situation" in table
    assert "ignore_utterance" not in table
