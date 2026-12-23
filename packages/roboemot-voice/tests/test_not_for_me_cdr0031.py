"""CDR-0031: the model can decide that speech is not for the robot (not_for_me, may_ignore, marker)."""

import asyncio
import contextlib
import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx

from voice_service import brain as brain_module
from voice_service.brain import EMOTIONS, SOUNDS, Brain, BrainError, Reply, build_prompt, clean, remember
from voice_service.config import VOICES
from voice_service.memory import Session
from voice_service.modelcheck import Check, main
from voice_service.profile import Profile

from fakes import FakeModel, settings

ROOT = Path(__file__).resolve().parent.parent
PROFILE = Profile(voices=VOICES, persona="You are Neve.")
CHARACTER = SimpleNamespace(persona="You are Rex, a grumpy pirate robot.", body="You have two arms.",
                            safety="Never touch anything hot.")
FOR_ME = {"type": "for_me"}
NOT_FOR_ME = {"type": "not_for_me"}


def marker() -> str:
    """The marker constant of brain.py, found as the short constant that the not_for_me rule adds to the instructions."""
    on, off = build_prompt(PROFILE, not_for_me=True), build_prompt(PROFILE)
    found = [v for k, v in vars(brain_module).items()
             if k.isupper() and isinstance(v, str) and 0 < len(v) < 40 and v in on and v not in off]
    assert found, "brain.py needs a marker constant (a short string that the not_for_me rule names)"
    return min(found, key=len)


class Server:
    """A model that writes the given answers one after the other (the last one again), in pieces of `size` characters."""

    def __init__(self, answers, size=7):
        self.answers, self.size, self.bodies = list(answers), size, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        text = self.answers[min(len(self.bodies) - 1, len(self.answers) - 1)]
        chunks = [text[i:i + self.size] for i in range(0, len(text), self.size)]
        lines = "".join(f"data: {json.dumps({'choices': [{'delta': {'content': c}}]})}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, content=lines.encode(), headers={"content-type": "text/event-stream"})


def brain_of(server) -> Brain:
    return Brain(settings(), transport=httpx.MockTransport(server))


def run(answers, size=7, eager=False, ignore=True, may_ignore=True, session=None, **more):
    """Returns (items, server, session, error). `error` is the BrainError, if one was raised."""
    server, session = Server(answers if isinstance(answers, list) else [answers], size), session or Session(0)
    brain, items, error = brain_of(server), [], None

    async def go():
        nonlocal error
        question = brain.question("Hello", [], "English", may_ignore=may_ignore)
        try:
            async for item in brain.passages(question, session, PROFILE, eager=eager, not_for_me=ignore, **more):
                items.append(item)
        except BrainError as exc:
            error = exc
        finally:
            await brain.close()

    asyncio.run(go())
    return items, server, session, error


def replies(items):
    return [i for i in items if isinstance(i, Reply)]


def spoken(items) -> str:
    return " ".join(r.plain for r in replies(items))


class PromptTest(unittest.TestCase):
    def test_without_not_for_me_the_prompt_is_what_it_was(self):
        self.assertEqual(build_prompt(PROFILE, not_for_me=False), build_prompt(PROFILE))
        self.assertEqual(build_prompt(PROFILE, "menu", CHARACTER, not_for_me=False), build_prompt(PROFILE, "menu", CHARACTER))
        self.assertNotIn(marker(), build_prompt(PROFILE))

    def test_with_not_for_me_the_rule_is_added(self):
        on, off = build_prompt(PROFILE, not_for_me=True), build_prompt(PROFILE)
        self.assertIn(marker(), on)
        self.assertGreater(len(on), len(off))

    def test_a_characters_safety_rules_come_before_the_rule(self):
        prompt = build_prompt(PROFILE, character=CHARACTER, not_for_me=True)
        self.assertIn(CHARACTER.safety, prompt)
        self.assertLess(prompt.index(CHARACTER.safety), prompt.index(marker()))
        self.assertLess(prompt.index(CHARACTER.persona), prompt.index(marker()) + 10_000)  # and the persona stays

    def test_the_marker_is_plain_text(self):
        mark = marker()
        for sign in "<>()[]":
            self.assertNotIn(sign, mark)
        self.assertNotIn(mark.lower(), EMOTIONS)
        self.assertNotIn(mark.lower(), SOUNDS)
        for word in mark.lower().replace("_", " ").split():
            self.assertNotIn(word, EMOTIONS + SOUNDS)

    def test_warm_builds_the_same_instructions_as_passages(self):
        for flag in (True, False):
            server = Server(["[joyful] Hi there!"])
            brain = brain_of(server)

            async def go():
                await brain.warm(Session(0), PROFILE, not_for_me=flag)
                await brain.close()

            asyncio.run(go())
            self.assertEqual(len(server.bodies), 1)
            self.assertEqual(server.bodies[0]["messages"][0]["content"], build_prompt(PROFILE, not_for_me=flag))


class QuestionTest(unittest.TestCase):
    def test_may_ignore_comes_last(self):
        asked = json.loads(Brain.question("Hi", [], "English", situation="a room", may_ignore=True))
        self.assertIs(asked["may_ignore"], True)
        self.assertEqual(list(asked)[-1], "may_ignore")

    def test_without_it_the_question_is_what_it_was(self):
        for more in ({}, {"situation": "a room"}, {"cut_off": True}):
            self.assertEqual(Brain.question("Hi", ["sad"], "Italian", now=None, may_ignore=False, **more).count("may_ignore"), 0)
        self.assertNotIn("may_ignore", Brain.question("Hi", [], "English", may_ignore=False))

    def test_remember_leaves_it_out(self):
        heard = Brain.question("Hi", [], "English", situation="a room", may_ignore=True)
        kept, _ = remember(heard, [])
        asked = json.loads(kept)
        self.assertNotIn("may_ignore", asked)
        self.assertNotIn("situation", asked)
        self.assertEqual(asked["transcript"], "Hi")
        plain, _ = remember(Brain.question("Hi", [], "English"), [])
        self.assertEqual(json.loads(plain)["transcript"], "Hi")


class MarkerTest(unittest.TestCase):
    def check(self, text, size, eager):
        items, server, session, error = run(text, size, eager, session=self.session())
        self.assertIsNone(error, text)
        self.assertEqual(items, [NOT_FOR_ME], (text, size, eager))
        self.assertEqual(len(server.bodies), 1, "no second model call")
        self.assertEqual((session.note, session.since_sound, session.since_stress), ("prior", 77, 88))

    @staticmethod
    def session():
        session = Session(0)
        session.note, session.since_sound, session.since_stress = "prior", 77, 88
        return session

    def test_the_marker_alone_gives_not_for_me_in_any_pieces(self):
        mark = marker()
        for text in (mark, f"{mark}\n", f"  {mark}  \n"):
            for size in (1, 2, 7, 1000):
                for eager in (False, True):
                    self.check(text, size, eager)

    def test_after_a_think_block_a_note_and_a_tone(self):
        mark = marker()
        for text in (f"<think>It is a television.</think>\n{mark}", f"(bored; needs nothing)\n{mark}", f"[calm] {mark}",
                     f"<think>x</think>\n(bored; needs nothing)\n[mundane] {mark}", f"(bored; needs nothing) [calm] {mark}"):
            for size in (1, 5, 1000):
                for eager in (False, True):
                    self.check(text, size, eager)


class ForMeTest(unittest.TestCase):
    def test_for_me_comes_first_and_once(self):
        for text in ("[joyful] Hello there, friend! How are you today?\n[calm] I am fine.", "Hi", "(warm; needs a smile)\n[joyful] Hello!"):
            for size in (1, 7, 1000):
                for eager in (False, True):
                    items, server, _, error = run(text, size, eager)
                    self.assertIsNone(error)
                    self.assertEqual(items[0], FOR_ME, (text, size, eager))
                    self.assertEqual(items.count(FOR_ME), 1)
                    self.assertNotIn(NOT_FOR_ME, items)
                    self.assertTrue(replies(items))
                    self.assertEqual(len(server.bodies), 1)

    def test_an_answer_that_only_starts_like_the_marker_is_for_me(self):
        mark = marker()
        for size in (1, 1000):
            items, _, _, _ = run(mark[:-1] + "q and some more words in this line.", size)
            self.assertEqual(items[0], FOR_ME)
            self.assertNotIn(NOT_FOR_ME, items)

    def test_for_me_comes_before_the_first_passage_while_it_is_written(self):
        brain = brain_of(Server(["[joyful] Hello there, friend. And more words follow here.\n"], size=1))
        seen = []

        async def go():
            question = brain.question("Hello", [], "English", may_ignore=True)
            async for item in brain.passages(question, Session(0), PROFILE, eager=True, not_for_me=True):
                seen.append(item)
            await brain.close()

        asyncio.run(go())
        self.assertEqual(seen[0], FOR_ME)


class MarkerElsewhereTest(unittest.TestCase):
    def test_a_marker_elsewhere_is_never_spoken(self):
        mark = marker()
        for text in (f"[joyful] Hello there, friend. {mark}", f"[joyful] Hello there, friend!\n{mark}",
                     f"[joyful] Hello there, friend!\n{mark}\n[calm] Fine then, good night.", f"[joyful] {mark} Hello there, friend!"):
            for eager in (False, True):
                for size in (1, 1000):
                    items, _, _, error = run(text, size, eager)
                    self.assertIsNone(error)
                    self.assertNotIn(NOT_FOR_ME, items, text)
                    self.assertTrue(replies(items), text)
                    for part in (spoken(items), *(r.text for r in replies(items))):
                        self.assertNotIn(mark, part)
                        self.assertNotIn(mark.lower(), part.lower())


class AskedAgainTest(unittest.TestCase):
    def test_an_empty_first_answer_lets_a_marker_in_the_second_count(self):
        items, server, _, error = run(["", marker()])
        self.assertIsNone(error)
        self.assertEqual(items, [NOT_FOR_ME])
        self.assertEqual(len(server.bodies), 2)

    def test_after_for_me_a_marker_in_the_second_answer_is_not_usable(self):
        # A fenced block cannot be the marker, so for_me is given, and it holds nothing to say.
        items, server, _, error = run(["```\n```", marker()])
        self.assertNotIn(NOT_FOR_ME, items)
        self.assertEqual(items[0], FOR_ME)
        self.assertEqual(items.count(FOR_ME), 1)
        self.assertIsInstance(error, BrainError)
        self.assertEqual(len(server.bodies), 2)

    def test_after_for_me_a_usable_second_answer_is_spoken(self):
        items, _, _, error = run(["```\n```", f"{marker()}\n[joyful] Hello there, friend!"])
        self.assertIsNone(error)
        self.assertNotIn(NOT_FOR_ME, items)
        self.assertEqual(items.count(FOR_ME), 1)
        self.assertNotIn(marker(), spoken(items))

    def test_a_marker_without_may_ignore_is_not_usable(self):
        items, server, _, error = run([marker(), marker()], may_ignore=False)
        self.assertNotIn(NOT_FOR_ME, items)
        self.assertIsInstance(error, BrainError)
        self.assertEqual(len(server.bodies), 2)

    def test_a_marker_without_may_ignore_asks_once_more(self):
        items, server, _, error = run([marker(), "[joyful] Hello there, friend!"], may_ignore=False)
        self.assertIsNone(error)
        self.assertNotIn(NOT_FOR_ME, items)
        self.assertEqual(len(server.bodies), 2)
        self.assertTrue(replies(items))
        self.assertNotIn(marker(), spoken(items))


class LookupTest(unittest.TestCase):
    def test_a_marker_in_the_answer_with_the_facts_is_left_out(self):
        mark = marker()
        for second in (f"{mark}\n[joyful] The order is on its way now.", f"[joyful] The order is on its way now.\n{mark}", mark):
            async def find_out(what):
                yield {"type": "facts", "text": "Order 5 is on its way."}

            items, server, _, error = run([">> status of order 5", second], menu="- orders: where an order is", find_out=find_out)
            self.assertIsNone(error)
            self.assertNotIn(NOT_FOR_ME, items, second)
            self.assertEqual(len(server.bodies), 2)
            self.assertNotIn(mark, spoken(items))
            self.assertIn({"type": "found"}, items)


class WithoutNotForMeTest(unittest.TestCase):
    def test_the_marker_is_just_text_without_not_for_me(self):
        mark = marker()
        for text in (mark, f"[joyful] {mark}", f"{mark}\n[joyful] Hello there, friend!"):
            items, server, _, error = run(text, ignore=False)
            default, _, _, _ = run(text, ignore=False)
            self.assertIsNone(error)
            self.assertEqual(items, default)
            self.assertNotIn(NOT_FOR_ME, items)
            self.assertNotIn(FOR_ME, items)
            self.assertTrue(all(isinstance(i, Reply) for i in items), items)
            self.assertEqual(len(server.bodies), 1)
        items, _, _, _ = run(mark, ignore=False)
        if clean(mark).strip():
            self.assertEqual(items, [Reply("mundane", clean(mark))])

    def test_a_normal_answer_gives_the_same_replies(self):
        text = "[joyful] Hello there, friend! How are you?\n[calm] Fine."
        on, _, _, _ = run(text, ignore=True)
        off, server, _, _ = run(text, ignore=False)
        self.assertEqual(on[0], FOR_ME)
        self.assertEqual(replies(off), replies(on))
        self.assertEqual(off, replies(off))
        self.assertEqual(server.bodies[0]["messages"][0]["content"], build_prompt(PROFILE))


class ModelCheckPartTest(unittest.TestCase):
    def check(self, voice, only=None, layer="1"):
        model = FakeModel(voice=voice)
        check = Check(settings(), Profile(voices=VOICES), transport=httpx.MockTransport(model), say=lambda *a, **k: None)
        try:
            parts = asyncio.run(check.run(layer, only))
        finally:
            asyncio.run(check.close())
        return parts, model

    @staticmethod
    def asked_with_ignore(model):
        return [b for b in model.asked() if "may_ignore" in b["messages"][-1]["content"]]

    def test_only_not_for_me_runs_sixteen_lines_with_the_rule(self):
        parts, model = self.check(lambda body: marker(), {"not_for_me"})
        names = [p.name for p in parts]
        self.assertIn("Not for me", names)
        self.assertNotIn("Format", names)
        asked = self.asked_with_ignore(model)
        self.assertEqual(len(asked), 16)
        self.assertEqual(len(model.asked()), 16)
        transcripts = [json.loads(b["messages"][-1]["content"]) for b in asked]
        for body, question in zip(asked, transcripts):
            self.assertIs(question["may_ignore"], True)
            self.assertIn(marker(), body["messages"][0]["content"])
        self.assertGreaterEqual(sum("situation" in q for q in transcripts), 8)
        self.assertEqual(len({q["transcript"] for q in transcripts}), 16)

    def test_it_only_warns_never_fails(self):
        for voice in (lambda body: marker(), lambda body: "[joyful] Hi there, friend!"):
            parts, _ = self.check(voice, {"not_for_me"})
            part = next(p for p in parts if p.name == "Not for me")
            self.assertEqual(part.state, "warn", part.detail)
            self.assertTrue(part.failures)
            self.assertIn("8", part.detail)

    def test_the_instructions_of_other_parts_are_what_they_were(self):
        parts, model = self.check(lambda body: "[joyful] Hi there, friend!")
        self.assertIn("Not for me", [p.name for p in parts])
        others = [b for b in model.asked() if "may_ignore" not in b["messages"][-1]["content"]]
        self.assertTrue(others)
        for body in others:
            self.assertNotIn(marker(), body["messages"][0]["content"])
        self.assertEqual(len(self.asked_with_ignore(model)), 16)

    def test_layer_2_does_not_run_it(self):
        parts, model = self.check(lambda body: marker(), {"not_for_me"}, layer="2")
        self.assertNotIn("Not for me", [p.name for p in parts])
        self.assertEqual(model.asked(), [])

    def test_the_help_of_only_names_it(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            main(["--help"])
        self.assertIn("not_for_me", out.getvalue())


class DocsTest(unittest.TestCase):
    def test_readme_and_spec_name_the_part(self):
        for path in (ROOT / "README.md", ROOT / "integration" / "SPEC.md"):
            text = path.read_text("utf-8").lower()
            self.assertTrue("not for me" in text, path.name)


if __name__ == "__main__":
    unittest.main()
