"""The model check scores answers and ends with a clear verdict."""

import asyncio
import json
import unittest

import httpx

from voice_service.brain import Reply
from voice_service.config import VOICES
from voice_service.modelcheck import FORMAT, TASKS, Answer, Check, Part, language_of, verdict
from voice_service.profile import Profile

from fakes import FakeModel, settings


def right_tools(body):
    """Calls the expected tool for each task, then answers with the result."""
    last = body["messages"][-1]
    if last["role"] == "tool":
        return {"role": "assistant", "content": f"Found: {last['content']}"}
    what = json.loads(last["content"])["find_out"]
    _, tool, expected, _, _ = next(task for task in TASKS if task[0] == what)
    arguments = {"line": expected.get("line", ""), "stop": "x"} if tool == "next_bus" else \
        {"amount": expected.get("amount", 50), "from": expected.get("from", "USD"), "to": "X"} if tool == "convert" else expected
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": tool, "arguments": json.dumps(arguments)}}]}


class ModelCheckTest(unittest.TestCase):
    def test_verdict(self):
        self.assertEqual(verdict([Part("A", "ok", "")]), "fits")
        self.assertEqual(verdict([Part("A", "ok", ""), Part("Speed", "warn", "")]), "fits with warnings: speed")
        self.assertEqual(verdict([Part("Mood", "fail", ""), Part("B", "warn", "")]), "does not fit: mood")

    def test_language(self):
        self.assertEqual(language_of("Che cosa fai di bello oggi? Non lo so."), "Italian")
        self.assertEqual(language_of("Ich habe das nicht gesagt, und du?"), "German")
        self.assertIsNone(language_of("Ok!"))

    def test_format(self):
        check = Check(settings(), Profile(voices=VOICES))
        good = Answer("[joyful] Pasta, of course!", [Reply("joyful", "Pasta, of course!")], 1.0)
        bad = Answer("**Pasta** is great", [Reply("mundane", "Pasta is great")], 1.0)
        part = check.check_format([good, bad], [FORMAT[0], FORMAT[1]])
        self.assertEqual(len(part.failures), 1)
        self.assertIn("a line without [tone]", part.failures[0])

    def test_tools_with_a_stand_in(self):
        check = Check(settings(), Profile(voices=VOICES), transport=httpx.MockTransport(FakeModel(helper=right_tools)),
                      say=lambda *a, **k: None)
        part = asyncio.run(check.check_tools())
        self.assertEqual(part.state, "ok", part.failures)


if __name__ == "__main__":
    unittest.main()
