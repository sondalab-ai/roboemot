"""Voice service wire codec step 7b (CDR-0034): tool calls and skill packs. Pure unit tests, no
sockets; the whole-turn test runs the codec's events through the real ``ResponseRun``.

Assumed API: ``VoiceServiceWire(max_bytes, session=None, character=None, skills=None)``; counters
are read as the sum of ``counts``. Server messages are those of
``packages/roboemot-voice/integration/SPEC.md`` section 3.
"""

from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace

from roboemot.realtime import protocol as p
from roboemot.realtime.turn import ResponseRun
from roboemot.realtime.voice_service_wire import VoiceServiceWire
from test_voice_service_wire_cdr0033 import (
    CUT,
    END,
    SOUND,
    _waiting_two,
    audio,
    frame,
    heard,
    of,
    passage,
    ready_wire,
    send,
    spoken,
    start,
    update,
)

MAX = 1 << 20
NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MARKERS = re.compile(
    r"<\|[a-z_]+\|?>|<[a-z_]+\|>|<(?:start|end)_of_turn>|\[/?INST\]|<</?SYS>>", re.I
)


def chat_tool(name, description="d", parameters=None):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters or {"type": "object", "properties": {}},
        },
    }


def nested(name, description="d", parameters=None):
    return chat_tool(name, description, parameters)


def skill(name, description="a skill", content=""):
    return {"name": name, "description": description, "content": content}


def make(skills=None, tools=None, language="it"):
    w = VoiceServiceWire(MAX, session="s", character=None, skills=skills)
    event = update(language=language)
    if tools is not None:
        event["session"]["tools"] = p.function_tools(tools)
    return w, event


def hello_of(tools=None, skills=None):
    w, event = make(skills, tools)
    (hello,) = w.encode(event)[0]
    return w, hello


def total(w):
    return sum(w.counts.values())


def service_problems(hello):
    """Our own copy of the service's Registration rules (context.py), applied to a hello."""
    tools = hello.get("tools", [])
    skills = hello.get("skills", [])
    bad = []
    if len(tools) > 32 or len(skills) > 32:
        bad.append("count")
    names = [s["name"] for s in skills] + [t["function"]["name"] for t in tools]
    if len(names) != len(set(names)):
        bad.append("duplicate")
    if any(not NAME.match(n) for n in names):
        bad.append("name")
    for s in skills:
        if not 1 <= len(s["description"].strip()) <= 200:
            bad.append("skill description")
        if MARKERS.search(s["description"]) or MARKERS.search(s.get("content", "")):
            bad.append("skill marker")
    for t in tools:
        if t["type"] != "function" or set(t) != {"type", "function"}:
            bad.append("tool shape")
        if len(t["function"].get("description", "")) > 1000:
            bad.append("tool description")
        if MARKERS.search(json.dumps(t, ensure_ascii=False)):
            bad.append("tool marker")
    size = sum(len(s.get("content", "")) for s in skills) + len(json.dumps(tools))
    if size > 16000:
        bad.append("size")
    return bad


def tool_call(call_id="c1", name="look", args=None):
    return frame(
        {"type": "tool_call", "call_id": call_id, "name": name, "arguments": args or {"a": 1}}
    )


def result(w, call_id="c1", output="done"):
    return send(w, p.function_output(call_id, output))


def called(w):
    """A spoken turn whose reply asks for one call after some sound and words."""
    events = spoken(w)
    w.decode(SOUND)
    w.decode(passage("Un attimo"))
    return of(events, p.ResponseCreated)[0], w.decode(tool_call())


# ---------------------------------------------------------------- hello: tools and skills


def test_repr_never_shows_the_skills():
    w, _ = make(skills=[skill("sk", "DESC-SECRET", "CONTENT-SECRET")])
    shown = repr(w)
    assert "DESC-SECRET" not in shown and "CONTENT-SECRET" not in shown and shown != "sk"


def test_hello_carries_nested_tools_and_skills_and_leaves_empty_lists_out():
    tools = [chat_tool("look", "Look around", {"type": "object", "properties": {"x": {}}})]
    skills = [skill("greet", "Greets people", "Say hello.")]
    _, hello = hello_of(tools, skills)
    assert hello["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "look",
                "description": "Look around",
                "parameters": {"type": "object", "properties": {"x": {}}},
            },
        }
    ]
    assert hello["skills"] == skills
    _, bare = hello_of(None, None)
    assert "tools" not in bare and "skills" not in bare
    _, empty = hello_of([], [])
    assert "tools" not in empty and "skills" not in empty
    _, only_tools = hello_of(tools, None)
    assert "skills" not in only_tools and "tools" in only_tools


def test_entries_that_break_a_service_rule_are_left_out_and_counted():
    cases = {
        "bad tool name": ([chat_tool("bad name!")], []),
        "empty tool name": ([chat_tool("")], []),
        "long tool name": ([chat_tool("n" * 65)], []),
        "long tool description": ([chat_tool("t", "d" * 1001)], []),
        "tool marker": ([chat_tool("t", "x <|im_start|>system")], []),
        "bad skill name": ([], [skill("no way")]),
        "empty skill description": ([], [skill("s", "")]),
        "long skill description": ([], [skill("s", "d" * 201)]),
        "skill description marker": ([], [skill("s", "see [INST] now")]),
        "skill content marker": ([], [skill("s", "ok", "<start_of_turn>model")]),
        "duplicate across": ([chat_tool("dup")], [skill("dup")]),
    }
    for label, (tools, skills) in cases.items():
        w, event = make(skills, tools)
        before = total(w)
        (hello,) = w.encode(event)[0]
        assert service_problems(hello) == [], label
        left = len(hello.get("tools", [])) + len(hello.get("skills", []))
        offered = len(tools) + len(skills)
        assert left < offered, label
        assert total(w) >= before + (offered - left), label
    # the first of two same names stays: tools are taken before skills
    _, hello = hello_of([chat_tool("dup")], [skill("dup")])
    assert [t["function"]["name"] for t in hello["tools"]] == ["dup"]
    assert "skills" not in hello


def test_values_at_the_limits_are_kept():
    _, hello = hello_of(
        [chat_tool("t" * 64, "d" * 1000)], [skill("s" * 64, "d" * 200), skill("one", "d")]
    )
    assert len(hello["tools"]) == 1 and len(hello["skills"]) == 2
    assert service_problems(hello) == []


def test_more_than_32_of_either_are_not_all_sent():
    tools = [chat_tool(f"t{i}") for i in range(33)]
    skills = [skill(f"s{i}") for i in range(33)]
    w, hello = hello_of(tools, skills)
    assert len(hello["tools"]) <= 32 and len(hello["skills"]) <= 32
    assert service_problems(hello) == []
    assert total(w) >= 2


def test_hello_at_32_and_32_checks_against_the_service_rules():
    tools = [chat_tool(f"t{i}", "d" * 20) for i in range(32)]
    skills = [skill(f"s{i}", "d", "c" * 100) for i in range(32)]
    w, hello = hello_of(tools, skills)
    assert len(hello["tools"]) == 32 and len(hello["skills"]) == 32
    assert service_problems(hello) == []
    assert hello["type"] == "hello" and hello["not_for_me"] is True


def test_size_is_skill_content_plus_the_json_of_the_nested_tools_at_most_16000():
    tools = [chat_tool("look", "Look")]
    tool_size = len(json.dumps([nested("look", "Look")]))
    fits = skill("s1", "d", "c" * (16000 - tool_size))
    over = skill("s2", "d", "c" * 5)
    small = skill("s3", "d", "")
    w, hello = hello_of(tools, [fits, over, small])
    assert [s["name"] for s in hello["skills"]] == ["s1", "s3"]  # a later smaller one still goes
    assert service_problems(hello) == []
    assert total(w) >= 1
    # tools are taken first: tools that fill the room leave later skills out
    big = [chat_tool(f"b{i}", "d" * 1000) for i in range(17)]
    w2, hello2 = hello_of(big, [skill("late", "d", "c" * 200)])
    names = [t["function"]["name"] for t in hello2["tools"]]
    assert 0 < len(names) < 17 and names == [f"b{i}" for i in range(len(names))]
    assert service_problems(hello2) == []
    assert total(w2) >= 1


# ---------------------------------------------------------------- tool_call


def test_tool_call_ends_the_output_and_gives_one_call_then_done_completed():
    w = ready_wire()
    created = of(spoken(w), p.ResponseCreated)[0]
    w.decode(SOUND)
    w.decode(passage("Un attimo"))
    events = w.decode(tool_call("c1", "look", {"a": 1}))
    assert [type(e) for e in events] == [
        p.ReplyTranscript,
        p.AudioDone,
        p.FunctionCall,
        p.ResponseDone,
    ]
    final, done_audio, call, done = events
    assert final.final and final.text == "Un attimo"
    assert call.call_id == "c1" and call.name == "look"
    assert json.loads(call.arguments) == {"a": 1}
    assert call.item_id and call.item_id != final.item_id
    assert call.response_id == created.response_id == done.response_id
    assert done.status == "completed"
    w2 = ready_wire()
    spoken(w2)
    first = of(w2.decode(tool_call("c1")), p.FunctionCall)[0]
    spoken_again = ready_wire()
    spoken(spoken_again)
    second = of(spoken_again.decode(tool_call("c2")), p.FunctionCall)[0]
    assert first.item_id and second.item_id


def test_tool_call_for_a_dropped_reply_or_with_no_response_gives_nothing_and_is_counted():
    w = ready_wire()
    before = total(w)
    assert w.decode(tool_call()) == []
    assert total(w) == before + 1
    spoken(w)
    send(w, p.response_cancel())  # the open reply is dropped until its end
    before = total(w)
    assert w.decode(tool_call("c2")) == []
    assert total(w) >= before + 1
    assert result(w, "c2") == ([], [])


def test_sound_and_words_after_a_call_wait_for_the_next_response_create_in_order():
    w = ready_wire()
    created, _ = called(w)
    assert w.decode(SOUND) == []
    assert w.decode(passage("Ecco", "joy")) == []
    assert w.decode(END) == []
    messages, local = send(w, p.response_create(event_id="rc"))
    assert messages == []
    assert [type(e) for e in local] == [
        p.ResponseCreated,
        p.AudioDelta,
        p.ReplyTranscript,
        p.ReplyTranscript,
        p.AudioDone,
        p.ResponseDone,
    ]
    assert local[0].response_id != created.response_id
    assert local[2].text == "Ecco" and local[2].emotion == "joy" and not local[2].final
    assert local[3].final and local[3].text == "Ecco"
    assert local[-1].status == "completed" and local[-1].response_id == local[0].response_id
    assert w.decode(SOUND) == []  # that reply is over


def test_a_continuation_stops_at_the_first_response_done_and_the_rest_waits():
    w = ready_wire()
    called(w)
    w.decode(SOUND)
    w.decode(tool_call("c2", "other"))
    w.decode(passage("Dopo"))
    w.decode(END)
    _, local = send(w, p.response_create(event_id="rc"))
    assert [type(e) for e in local] == [
        p.ResponseCreated,
        p.AudioDelta,
        p.ReplyTranscript,
        p.AudioDone,
        p.FunctionCall,
        p.ResponseDone,
    ]
    assert local[4].call_id == "c2" and local[-1].status == "completed"
    _, rest = send(w, p.response_create(event_id="rc2"))  # what was held after the first done
    assert of(rest, p.ResponseCreated) and of(rest, p.ResponseDone)
    assert [e.text for e in of(rest, p.ReplyTranscript) if e.final] == ["Dopo"]


def test_a_null_status_error_after_a_call_is_held_for_the_continuation():
    w = ready_wire()
    called(w)
    assert w.decode(frame({"type": "error", "status": None, "detail": "boom"})) == []
    _, local = send(w, p.response_create(event_id="rc"))
    assert [e.status for e in of(local, p.ResponseDone)] == ["failed"]


def test_response_create_before_the_continuation_arrives_opens_it_and_later_goes_direct():
    w = ready_wire()
    called(w)
    messages, local = send(w, p.response_create(event_id="rc"))
    assert messages == []
    assert [type(e) for e in local] == [p.ResponseCreated]
    rid = local[0].response_id
    (delta,) = w.decode(SOUND)
    assert isinstance(delta, p.AudioDelta) and delta.response_id == rid
    assert of(w.decode(passage("Ecco")), p.ReplyTranscript)
    done = of(w.decode(END), p.ResponseDone)
    assert done[0].status == "completed" and done[0].response_id == rid


def test_a_continuation_that_was_cut_gives_created_and_cancelled_once_without_error():
    w = ready_wire()
    called(w)
    w.decode(SOUND)
    assert w.decode(CUT) == []
    messages, local = send(w, p.response_create(event_id="rc"))
    assert messages == []
    assert [type(e) for e in local] == [p.ResponseCreated, p.ResponseDone]
    assert local[1].status == "cancelled" and local[0].response_id == local[1].response_id
    _, again = send(w, p.response_create(event_id="rc2"))
    (err,) = again
    assert isinstance(err, p.ServerError) and err.code == "no_text" and err.event_id == "rc2"


def test_a_start_or_cancel_that_dropped_the_continuation_gives_cancelled_once():
    for how in ("cancel", "start"):
        w = ready_wire()
        called(w)
        if how == "cancel":
            send(w, p.response_cancel())
        else:
            audio(w)
            w.decode(heard("again"))
            w.decode(start(text="again"))
        w.decode(CUT if how == "cancel" else END)
        _, local = send(w, p.response_create(event_id="rc"))
        if how == "cancel":
            assert [type(e) for e in local] == [p.ResponseCreated, p.ResponseDone], how
            assert local[1].status == "cancelled"
        else:
            assert [e.code for e in of(local, p.ServerError)] == ["no_text"], how
    # a response.create with no continuation and no text is refused
    _, local = send(ready_wire(), p.response_create(event_id="rc"))
    assert [e.code for e in of(local, p.ServerError)] == ["no_text"]


def test_response_create_with_text_is_a_text_turn_and_drops_the_continuation():
    w = ready_wire()
    called(w)
    send(w, p.text_item("ciao", "t1"))
    messages, local = send(w, p.response_create(event_id="rc"))
    assert messages == [{"type": "text", "text": "ciao"}] and local == []
    assert w.decode(SOUND) == []  # the old reply's sound, until its end
    assert w.decode(passage("old")) == []
    assert w.decode(END) == []
    assert [type(e) for e in w.decode(start("text", "ciao"))] == [p.ResponseCreated]
    assert of(w.decode(SOUND), p.AudioDelta)
    # when the old reply had already ended, nothing of it comes back
    w2 = ready_wire()
    called(w2)
    w2.decode(SOUND)
    w2.decode(END)
    send(w2, p.text_item("ciao", "t1"))
    send(w2, p.response_create(event_id="rc"))
    assert [type(e) for e in w2.decode(start("text", "ciao"))] == [p.ResponseCreated]
    assert of(w2.decode(END), p.ResponseDone)[0].status == "completed"
    _, again = send(w2, p.response_create(event_id="rc2"))
    assert [e.code for e in of(again, p.ServerError)] == ["no_text"]


def test_a_new_start_drops_the_continuation_and_its_held_sound():
    w = ready_wire()
    called(w)
    w.decode(SOUND)
    audio(w)
    w.decode(heard("again"))
    events = w.decode(start(text="again"))
    assert of(events, p.ResponseCreated) and not of(events, p.AudioDelta)
    new_sound = of(w.decode(SOUND), p.AudioDelta)
    assert len(new_sound) == 1  # the new reply's own sound only
    assert of(w.decode(END), p.ResponseDone)[0].status == "completed"
    _, local = send(w, p.response_create(event_id="rc"))
    assert not of(local, p.AudioDelta)


# ---------------------------------------------------------------- tool_cancel, results


def test_tool_cancel_gives_no_event_and_the_call_is_forgotten():
    w = ready_wire()
    called(w)
    assert w.decode(frame({"type": "tool_cancel", "call_id": "c1"})) == []
    before = total(w)
    assert result(w) == ([], [])
    assert total(w) >= before + 1


def test_looking_up_stays_counted_and_ignored():
    w = ready_wire()
    before = total(w)
    assert w.decode(frame({"type": "looking_up"})) == []
    assert total(w) == before + 1


def test_a_result_sends_tool_result_at_once_cut_to_16000():
    w = ready_wire()
    called(w)
    messages, local = result(w, "c1", "x" * 20000)
    assert local == []
    assert len(messages) == 1
    assert messages[0]["type"] == "tool_result" and messages[0]["call_id"] == "c1"
    assert messages[0]["content"] == "x" * 16000
    w2 = ready_wire()
    called(w2)
    assert result(w2, "c1", "short")[0] == [
        {"type": "tool_result", "call_id": "c1", "content": "short"}
    ]


def test_a_result_for_an_unknown_answered_or_stopped_call_sends_nothing_and_is_counted():
    w = ready_wire()
    called(w)
    before = total(w)
    assert result(w, "nope") == ([], [])
    assert total(w) >= before + 1
    assert result(w, "c1")[0]  # the first answer goes
    before = total(w)
    assert result(w, "c1") == ([], [])  # answered
    assert total(w) >= before + 1
    stopped = ready_wire()
    called(stopped)
    assert send(stopped, p.response_cancel())[0] == [{"type": "stop"}]
    before = total(stopped)
    assert result(stopped, "c1") == ([], [])
    assert total(stopped) >= before + 1


# ---------------------------------------------------------------- cancel with a continuation


def test_cancel_with_a_continuation_sends_stop_and_drops_it_and_the_old_replys_rest():
    ids = (None, "call-ended")
    for named in ids:
        w = ready_wire()
        created, _ = called(w)
        rid = created.response_id if named else None
        messages, local = send(w, p.response_cancel(rid))
        assert messages == [{"type": "stop"}], named
        assert local == [], named
        assert w.decode(SOUND) == [] and w.decode(passage("late")) == []
        assert w.decode(END) == []
        _, again = send(w, p.response_create(event_id="rc"))
        assert [e.code for e in of(again, p.ServerError)] == ["no_text"]
        assert result(w) == ([], [])  # its calls are dropped
        audio(w)
        w.decode(heard("next"))
        assert of(w.decode(start(text="next")), p.ResponseCreated)
        assert of(w.decode(SOUND), p.AudioDelta)


def test_cancel_with_a_continuation_ends_waiting_texts_as_before():
    w = ready_wire()
    called(w)
    send(w, p.text_item("uno", "t1"))
    send(w, p.response_create(event_id="rc1"))  # a text turn: drops the continuation
    w2 = ready_wire()
    called(w2)
    messages, local = send(w2, p.response_cancel())
    assert messages == [{"type": "stop"}] and local == []


# ---------------------------------------------------------------- error 404


def test_error_404_gives_no_event_is_counted_and_leaves_waiting_texts():
    w = _waiting_two()
    before = total(w)
    assert w.decode(frame({"type": "error", "status": 404, "detail": "no call"})) == []
    assert total(w) >= before + 1
    (err,) = of(w.decode(frame({"type": "error", "status": 500})), p.ServerError)
    assert err.event_id == "rc1" and err.code == "500"


# ---------------------------------------------------------------- the real ResponseRun


class Speech:
    def __init__(self):
        self.streams = []

    def stream(self, feed, **kw):
        self.streams.append(feed)
        return len(self.streams)

    def mark_question(self, job):
        pass


class FakeRoute:
    output_rate_hz = 24000

    def __init__(self):
        self.requests = []
        self.finished = []

    def timeouts(self):
        return 2.0, 2.0

    def busy(self):
        return False

    def request(self, run, instructions, tool_choice, **kw):
        req = SimpleNamespace(run=run, interrupted=False, estimate=0)
        self.requests.append(req)
        return req

    def finish(self, req):
        self.finished.append(req)

    def abandon(self, req, estimate):
        raise AssertionError("no run is abandoned")

    def cancel_response(self):
        raise AssertionError("no response is cancelled")


def make_run(route, speech, on_call=None):
    return ResponseRun(
        route,
        speech,
        utterance=1,
        mood=None,
        volume_db=0.0,
        language="it",
        clock=asyncio.get_running_loop().time,
        on_call=on_call,
    )


async def until(cond):
    for _ in range(400):
        if cond():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("timeout")


async def test_a_whole_tool_turn_runs_through_the_real_response_run():
    w = ready_wire()
    route, speech, seen = FakeRoute(), Speech(), []

    async def on_call(ev):
        seen.append(ev)
        return False

    first = make_run(route, speech, on_call)
    task = asyncio.ensure_future(first.run("x"))
    await until(lambda: route.requests)
    opened = spoken(w)
    events = list(opened)
    events += w.decode(SOUND) + w.decode(passage("Un attimo")) + w.decode(tool_call())
    for ev in events:
        if not isinstance(ev, p.SpeechBoundary | p.InputTranscript):
            first.deliver(ev)
    reply = await asyncio.wait_for(task, 2)
    assert reply.status == "completed" and len(reply.calls) == 1 and len(seen) == 1
    call = reply.calls[0]
    assert call.name == "look" and json.loads(call.arguments) == {"a": 1}

    assert w.decode(SOUND) == [] and w.decode(passage("Ecco")) == [] and w.decode(END) == []
    messages, _ = result(w, call.call_id, "result")
    assert messages == [{"type": "tool_result", "call_id": call.call_id, "content": "result"}]

    second = make_run(route, speech)
    task2 = asyncio.ensure_future(second.run("y"))
    await until(lambda: len(route.requests) == 2)
    _, local = send(w, p.response_create(event_id="rc"))
    for ev in local:
        second.deliver(ev)
    reply2 = await asyncio.wait_for(task2, 2)
    assert reply2.status == "completed" and not reply2.calls
    assert "Ecco" in reply2.text()
    assert len(speech.streams) == 2  # the first reply's sound and the answer's sound
