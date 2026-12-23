"""CDR-0032: `heard` and `not_for_me` on /v1/live, the marker with words after it, and version 1.19.0.

The model and the voice are the fakes of tests/fakes.py. Every wait for an event has a time limit."""

import copy
import json
import logging
import queue
import time
import unittest
from pathlib import Path

from voice_service.brain import build_prompt
from voice_service.config import VOICES
from voice_service.profile import Profile

from fakes import FakeModel
from test_live_queue_cdr0030 import WAIT, Wire, connected, echo, hearing, session_of
from test_not_for_me_cdr0031 import FOR_ME, NOT_FOR_ME, marker, run

ROOT = Path(__file__).resolve().parent.parent
SKIPPED = ("lock", "used", "gone")
TV = "TELEVISION chatter about the weather"


def judge(body) -> str:
    """The fake model: a question with `may_ignore` and TELEVISION in it is not for the robot. Else it echoes."""
    asked = json.loads(body["messages"][-1]["content"])
    if "TELEVISION" in asked["transcript"] and asked.get("may_ignore"):
        return "NOT_FOR_ME because they talk to each other"
    return echo(body)


def collect(wire: Wire, stop=None, wait: float = WAIT, quiet: float = 0.0) -> list:
    """Everything that comes, in order: ("event", dict) and ("sound", n). Up to the event `stop`, then `quiet` seconds more."""
    found, end, over = [], time.monotonic() + wait, None
    while True:
        left = (over if over is not None else end) - time.monotonic()
        if left <= 0:
            if over is None and stop:
                raise AssertionError(f"no {stop} event within {wait} s: {found}")
            return found
        try:
            message = wire.inbox.get(timeout=left)
        except queue.Empty:
            if over is None and stop:
                raise AssertionError(f"no {stop} event within {wait} s: {found}") from None
            return found
        if isinstance(message, BaseException):
            raise message
        if message.get("bytes"):
            found.append(("sound", len(message["bytes"])))
        elif message.get("text") is not None:
            event = json.loads(message["text"])
            found.append(("event", event))
            if stop and event["type"] == stop and over is None:
                over = time.monotonic() + quiet
        if not stop and over is None:
            over = end


def kinds(found) -> list[str]:
    return [item[1]["type"] if item[0] == "event" else "sound" for item in found]


def real(found) -> list[str]:
    """The event types, without state and filler."""
    return [k for k in kinds(found) if k not in ("state", "sound")]


def questions(model) -> list[dict]:
    return [json.loads(b["messages"][-1]["content"]) for b in model.asked()]


def session_state(session) -> dict:
    return {k: copy.deepcopy(v) for k, v in vars(session).items() if k not in SKIPPED}


class MarkerWordsTest(unittest.TestCase):
    def test_the_marker_with_words_after_it_is_not_for_me_and_nothing_after_is_read(self):
        mark = marker()
        for text in (f"{mark} because they talk to each other", f"{mark} because they talk.\n[joyful] Hello there, friend!",
                     f"{mark}, they talk to each other", f"{mark.lower()} because they talk to each other"):
            for size in (1, 7, 1000):
                for eager in (False, True):
                    items, server, _, error = run(text, size, eager)
                    self.assertIsNone(error, text)
                    self.assertEqual(items, [NOT_FOR_ME], (text, size, eager))
                    self.assertEqual(len(server.bodies), 1)

    def test_a_longer_word_is_not_the_marker(self):
        for size in (1, 1000):
            items, _, _, _ = run(f"{marker()}N because it is a word. More words follow here.", size)
            self.assertEqual(items[0], FOR_ME)
            self.assertNotIn(NOT_FOR_ME, items)

    def test_a_think_block_a_note_and_a_tone_may_come_before(self):
        mark = marker()
        for text in (f"<think>It is a television.</think>\n{mark} because it is a television", f"(bored; needs nothing)\n{mark} they talk",
                     f"[calm] {mark} they talk to each other", f"[joyful] {mark} Hello there, friend!",
                     f"<think>x</think>\n(bored; needs nothing)\n[mundane] {mark} because"):
            for size in (1, 5, 1000):
                items, _, _, error = run(text, size)
                self.assertIsNone(error, text)
                self.assertEqual(items, [NOT_FOR_ME], (text, size))

    def test_the_rule_says_how_to_judge(self):
        rule = build_prompt(Profile(voices=VOICES, persona="You are Neve."), not_for_me=True).lower()
        for word in ("words", "conversation so far", "situation", "danger", "part"):
            self.assertIn(word, rule)


class QuestionAndPromptTest(unittest.TestCase):
    def test_spoken_turns_may_ignore_and_every_call_has_the_rule(self):
        model = FakeModel(judge)
        with connected(model, not_for_me=True) as sc:
            sc.wire.talk()
            collect(sc.wire, "end")
            sc.wire.send(type="text", text="Typed words")
            collect(sc.wire, "end")
            sc.wire.send(type="say", text="Said words.")
            collect(sc.wire, "end")
            time.sleep(0.5)
        rule = marker()
        # The service warms the model once at start-up, before any connection and with an empty conversation: not a call of this
        # connection. Every other one is: the answers and the warming after each of them.
        mine = [b for b in model.bodies if b.get("max_tokens") != 1 or len(b["messages"]) > 2]
        self.assertTrue([b for b in mine if b.get("max_tokens") == 1], "the connection's warming is checked too")
        for body in mine:
            self.assertIn(rule, body["messages"][0]["content"])
        asked = questions(model)
        self.assertEqual(len(asked), 2)
        self.assertIs(asked[0].get("may_ignore"), True)
        self.assertNotIn("may_ignore", asked[1])

    def test_without_the_field_nothing_differs(self):
        for more in ({}, {"not_for_me": False}):
            model = FakeModel(judge)
            with connected(model, **more) as sc:
                sc.wire.talk()
                found = collect(sc.wire, "end")
                time.sleep(0.3)
                plain = build_prompt(sc.client.app.state.profiles.current)
                self.assertIn("not_for_me", sc.wire.ready["features"])  # the feature exists, and this client does not use it
            self.assertNotIn("heard", kinds(found))
            self.assertTrue(model.bodies)
            for body in model.bodies:
                self.assertEqual(body["messages"][0]["content"], plain)
                self.assertNotIn(marker(), body["messages"][0]["content"])
            self.assertNotIn("may_ignore", json.dumps(model.asked()))


class HeardTest(unittest.TestCase):
    def test_a_spoken_turn_gives_heard_before_start_and_the_sound_follows_start(self):
        with connected(FakeModel(judge), not_for_me=True) as sc:
            sc.wire.talk()
            found = collect(sc.wire, "end")
        types = kinds(found)
        heard, start = types.index("heard"), types.index("start")
        self.assertEqual(types.count("heard"), 1)
        self.assertLess(heard, start)
        said, begun = found[heard][1], found[start][1]
        for key in ("text", "language", "emotions"):
            self.assertEqual(said[key], begun["input"][key])
        self.assertEqual(said["text"], "Hello")
        self.assertNotIn("sound", types[:start])
        self.assertNotIn("filler", types[:start])
        self.assertNotIn("passage", types[:start])
        self.assertIn("sound", types[start:])

    def test_text_and_say_give_no_heard(self):
        with connected(FakeModel(judge), not_for_me=True) as sc:
            sc.wire.send(type="text", text="Typed words")
            first = collect(sc.wire, "end")
            sc.wire.send(type="say", text="Said words.")
            second = collect(sc.wire, "end")
        self.assertNotIn("heard", kinds(first) + kinds(second))

    def test_a_turn_that_is_not_for_the_robot_gives_heard_then_not_for_me_only(self):
        with hearing(TV), connected(FakeModel(judge), not_for_me=True) as sc:
            sc.wire.talk()
            found = collect(sc.wire, "not_for_me", quiet=1.0)
        types = real(found)
        self.assertEqual(types, ["heard", "not_for_me"])
        self.assertNotIn("sound", kinds(found))
        self.assertEqual(found[kinds(found).index("not_for_me")][1], {"type": "not_for_me"})

    def test_a_model_failure_before_the_decision_gives_one_error(self):
        with connected(FakeModel(lambda body: ""), not_for_me=True) as sc:
            sc.wire.talk()
            found = collect(sc.wire, "error", quiet=1.0)
        types = real(found)
        self.assertEqual(types.count("error"), 1, types)
        for kind in ("start", "filler", "passage", "end", "cut", "not_for_me"):
            self.assertNotIn(kind, types)
        self.assertNotIn("sound", kinds(found))


class SessionRestoredTest(unittest.TestCase):
    def test_the_session_is_what_it_was_after_a_turn_that_is_not_for_the_robot(self):
        model = FakeModel(judge)
        with connected(model, not_for_me=True) as sc:
            sc.wire.talk()
            collect(sc.wire, "end", quiet=0.5)
            before = session_state(session_of(sc))
            with hearing(TV):
                sc.wire.talk()
                collect(sc.wire, "not_for_me", quiet=0.8)
            self.assertEqual(session_state(session_of(sc)), before)

    def test_a_fresh_session_stays_fresh(self):
        with hearing(TV), connected(FakeModel(judge), not_for_me=True) as sc:
            sc.wire.talk()
            collect(sc.wire, "not_for_me", quiet=0.8)
            session = session_of(sc)
            self.assertEqual((session.asked, session.parts, session.hummed, session.last_hum, len(session.turns)),
                             ("", [], False, "", 0))

    def test_the_next_real_question_does_not_hold_the_words_of_the_other_turn(self):
        model = FakeModel(judge)
        with connected(model, not_for_me=True) as sc:
            sc.wire.talk()
            collect(sc.wire, "end", quiet=0.3)
            with hearing(TV):
                sc.wire.talk()
                collect(sc.wire, "not_for_me", quiet=0.5)
            with hearing("Where are my keys"):
                sc.wire.talk()
                found = collect(sc.wire, "end")
        last = questions(model)[-1]
        self.assertEqual(last["transcript"], "Where are my keys")
        self.assertNotIn("TELEVISION", json.dumps(last))
        self.assertNotIn("cut_off", last)
        self.assertEqual(found[kinds(found).index("start")][1]["input"]["text"], "Where are my keys")


class ReplyKeepsGoingTest(unittest.TestCase):
    def test_a_turn_not_for_the_robot_does_not_cut_a_reply(self):
        model = FakeModel(judge)
        with connected(model, not_for_me=True) as sc:
            with hearing("PARTLY long"):
                sc.wire.talk()
                collect(sc.wire, "passage")
            self.assertTrue(sc.gate.entered.wait(WAIT))
            with hearing(TV):
                sc.wire.talk()
                found = collect(sc.wire, "not_for_me")
            self.assertNotIn("cut", real(found))
            # The voice was talked over while it made "HOLD second.", so that stays unmade, and the reply ends with what was made.
            sc.gate.open.set()
            rest = collect(sc.wire, "end", quiet=0.8)
            self.assertNotIn("cut", real(rest))
            self.assertEqual(real(rest).count("end"), 1)
            self.assertEqual([e for _, e in rest if isinstance(e, dict) and e["type"] == "passage"], [])
        self.assertEqual(len(model.asked()), 2)  # the same sound made one request only

    def test_waiting_texts_and_says_are_spoken_and_the_microphone_works(self):
        model = FakeModel(judge)
        with connected(model, not_for_me=True) as sc:
            with hearing(TV):
                sc.wire.talk()
                collect(sc.wire, "not_for_me", quiet=0.3)
            sc.wire.send(type="text", text="Typed words")
            found = collect(sc.wire, "end")
            self.assertEqual(real(found)[0], "start")
            sc.wire.send(type="say", text="Said words.")
            self.assertIn("end", real(collect(sc.wire, "end")))
            with hearing("A real question"):
                sc.wire.talk()
                again = collect(sc.wire, "end")
            self.assertIn("passage", real(again))
        self.assertEqual(len(model.asked()), 3)  # one for the spoken turn, one text, one real turn


class ActivityTest(unittest.TestCase):
    def test_the_turn_is_done_not_failed_and_holds_no_words(self):
        model = FakeModel(judge)
        with connected(model, not_for_me=True) as sc:
            with self.assertLogs(level=logging.DEBUG) as logs:
                logging.getLogger("voice_service").debug("start")
                with hearing(TV):
                    sc.wire.talk()
                    collect(sc.wire, "not_for_me", quiet=0.8)
            recent = list(sc.client.app.state.activity.recent)
            jobs = list(sc.client.app.state.health.recent)
        self.assertTrue(jobs)
        self.assertTrue(all(job.status < 400 for job in jobs), [job.status for job in jobs])
        everything = json.dumps(recent, default=str) + "\n".join(logs.output) + json.dumps([j.summary() for j in jobs], default=str)
        self.assertNotIn("TELEVISION", everything)
        self.assertNotIn("weather", everything)
        self.assertTrue([e for e in recent if e.get("node") == "request" and e.get("status") == 200])


class DocsTest(unittest.TestCase):
    def test_the_spec_describes_the_field_and_the_events(self):
        text = (ROOT / "integration" / "SPEC.md").read_text("utf-8")
        for word in ("not_for_me", "heard"):
            self.assertIn(word, text)
        self.assertIn('"type": "not_for_me"', text.replace('"type":"not_for_me"', '"type": "not_for_me"'))
        self.assertIn("1.19.0", (ROOT / "pyproject.toml").read_text("utf-8"))


if __name__ == "__main__":
    unittest.main()
