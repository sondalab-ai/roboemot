"""CDR-0042, the hold part: while the voice service holds the robot's reply (the person talks over
it), the reply's stall watchdog and first-event wait, and the wait of a request in order
(``wait_in_order``), do not expire it as long as a segment of the session streams or an ended one
is not settled. They count again from the moment no segment waits. A held reply that goes on
plays to its end as one turn, and the session is never reset.

The real route over a fake client, the real input, and a real ``ResponseRun`` on a short stall
timeout; the service's messages are the route's own events.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest
from realtime_helpers import wait_until
from roboemot.realtime import protocol
from roboemot.realtime.turn import ResponseRun, wait_in_order
from roboemot.realtime.voice_service_wire import NOT_FOR_ME
from test_voice_service_input_cdr0040 import RATE, SPEECH, inrig  # noqa: F401 (fixture)
from test_voice_service_route_cdr0040 import service_cfg, types

STALL = 0.6
RID = "resp-1"


def fast_cfg():
    base = service_cfg()
    route = base.llm_routes[0].model_copy(
        update={"first_token_timeout_s": STALL, "stall_timeout_s": STALL}
    )
    return base.model_copy(update={"llm_routes": [route]})


def make_run(r) -> ResponseRun:
    return ResponseRun(
        r.route,
        SimpleNamespace(),
        utterance=0,
        mood=None,
        volume_db=0.0,
        language="it",
        clock=time.monotonic,
    )


async def until(cond, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        await asyncio.sleep(0.02)
    return bool(cond())


def talk_over(r, phase: str):
    """A segment of the person's speech streams over the reply; ``ended``: it is closed too."""
    job = r.inp.open_stream(SPEECH, RATE, playback=True)
    assert wait_until(lambda: job.sent)
    if phase == "ended":
        r.inp.close_stream(job, 500.0, None)
    return job


def settle(r, phase: str) -> None:
    """No segment waits any more: the streaming one is cut, the ended one is not for the robot."""
    if phase == "streaming":
        r.inp.end_streams()
    else:
        r.inp.on_event(protocol.Unknown(NOT_FOR_ME), r.route.generation)


def created():
    return protocol.ResponseCreated(protocol.RESPONSE_CREATED, RID)


def done():
    return protocol.ResponseDone(protocol.RESPONSE_DONE, RID, "completed")


@pytest.mark.parametrize("phase", ["streaming", "ended"])
@pytest.mark.parametrize("first_event", [False, True])
def test_a_held_reply_is_not_given_up_while_a_segment_waits_and_plays_to_its_end(
    inrig,  # noqa: F811
    phase,
    first_event,
):
    r = inrig(fast_cfg())
    assert r.route.ready()
    first, stall = r.route.timeouts()
    assert stall == pytest.approx(STALL) and first == pytest.approx(STALL)
    run = make_run(r)

    async def scenario() -> None:
        task = asyncio.ensure_future(run.run("be brief", None))
        assert await until(lambda: protocol.RESPONSE_CREATE in types(r.made[0]))
        if not first_event:
            r.made[0].on_event(created())  # the reply began; then the service holds it
        talk_over(r, phase)
        await asyncio.sleep(3 * STALL)  # a hold longer than the stall timeout
        assert not task.done(), "the reply was given up during the hold"
        assert protocol.RESPONSE_CANCEL not in types(r.made[0])
        assert len(r.made) == 1 and r.route.connected  # the session is intact
        settle(r, phase)
        if first_event:
            r.made[0].on_event(created())
        r.made[0].on_event(done())
        reply = await asyncio.wait_for(task, 3)
        assert reply.status == "completed" and reply.closed is None and not reply.abandoned
        assert protocol.RESPONSE_CANCEL not in types(r.made[0])
        assert len(r.made) == 1 and r.route.connected

    asyncio.run(scenario())

    # with no segment waiting, a reply that stalls ends as it does today
    again = make_run(r)

    async def stalls() -> None:
        reply = await asyncio.wait_for(again.run("be brief", None), 6)
        assert reply.closed == "stall"

    asyncio.run(stalls())


@pytest.mark.parametrize("first_event", [False, True])
def test_the_stall_wait_counts_from_the_moment_the_segment_was_settled(inrig, first_event):  # noqa: F811
    """A segment that streams and is settled within the wait: the reply does not end as stalled
    one stall wait after its last event, but one stall wait after the segment was settled."""
    r = inrig(fast_cfg())
    assert r.route.ready()
    run = make_run(r)

    async def scenario() -> None:
        task = asyncio.ensure_future(run.run("be brief", None))
        assert await until(lambda: protocol.RESPONSE_CREATE in types(r.made[0]))
        if not first_event:
            r.made[0].on_event(created())  # the reply's last event
        last = time.monotonic()
        talk_over(r, "streaming")
        await asyncio.sleep(max(0.0, STALL / 2 - (time.monotonic() - last)))
        settle(r, "streaming")  # settled within the wait that began at the last event
        settled = time.monotonic()
        await asyncio.sleep(0.75 * STALL)  # past the wait from the last event
        assert not task.done(), "the stall wait counted from before the segment"
        reply = await asyncio.wait_for(task, 3 * STALL)
        assert reply.closed == "stall"  # with no segment waiting, it still ends as today
        assert time.monotonic() - settled >= 0.8 * STALL

    asyncio.run(scenario())


@pytest.mark.parametrize("phase", ["streaming", "ended"])
def test_wait_in_order_does_not_expire_while_a_segment_waits(inrig, phase):  # noqa: F811
    r = inrig(fast_cfg())
    assert r.route.ready()
    expired: list[int] = []
    r.route.expire = lambda: expired.append(1)  # type: ignore[method-assign]
    talk_over(r, phase)
    assert r.route.busy()  # the segment makes a request wait
    _, stall = r.route.timeouts()
    now = [0.0]

    async def scenario() -> None:
        task = asyncio.ensure_future(wait_in_order(r.route, lambda: now[0]))
        await asyncio.sleep(0.2)
        now[0] += 10 * stall + 10  # far past the stall timeout
        await asyncio.sleep(0.4)
        assert not task.done(), "the wait ended at the stall timeout"
        assert expired == []
        settle(r, phase)
        await asyncio.wait_for(task, 3)  # no segment waits: it ends
        assert expired == []

    asyncio.run(scenario())


@pytest.mark.parametrize("phase", ["streaming", "ended"])
def test_a_request_for_the_rest_of_a_reply_waits_for_a_segment_and_never_resets(inrig, phase):  # noqa: F811
    r = inrig(fast_cfg())
    assert r.route.ready()
    talk_over(r, phase)
    run = make_run(r)

    async def scenario() -> None:
        task = asyncio.ensure_future(run.run("go on", None))
        await asyncio.sleep(3 * STALL)  # longer than the stall timeout
        assert not task.done(), "the request was given up while a segment waited"
        assert len(r.made) == 1 and r.route.connected  # the session was never reset
        settle(r, phase)
        assert await until(lambda: protocol.RESPONSE_CREATE in types(r.made[0]))
        r.made[0].on_event(created())
        r.made[0].on_event(done())
        reply = await asyncio.wait_for(task, 3)
        assert reply.status == "completed" and reply.closed is None
        assert len(r.made) == 1 and r.route.connected

    asyncio.run(scenario())
    assert r.route.snapshot().get("unsettled_resets", 0) == 0


def test_a_tool_result_goes_at_once_while_a_segment_is_open(inrig):  # noqa: F811
    r = inrig(fast_cfg())
    assert r.route.ready()
    talk_over(r, "streaming")
    sent = len(r.made[0].sent)
    item = protocol.function_output("call-1", "done", "out-1")
    assert r.route.send(item)
    assert r.made[0].sent[sent:] == [item]  # not held behind the segment
    run = make_run(r)

    async def scenario() -> None:
        task = asyncio.ensure_future(run.run("go on", None))
        await asyncio.sleep(2 * STALL)
        assert not task.done()  # the rest of the reply waits, it is not lost
        r.inp.end_streams()
        assert await until(lambda: protocol.RESPONSE_CREATE in types(r.made[0]))
        r.made[0].on_event(created())
        r.made[0].on_event(done())
        reply = await asyncio.wait_for(task, 3)
        assert reply.status == "completed" and reply.closed is None

    asyncio.run(scenario())
    assert len(r.made) == 1
