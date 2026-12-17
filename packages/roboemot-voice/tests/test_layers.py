"""Stage 2: the voice asks the helper for facts with a >> line, and speaks them."""

import asyncio
import json
import unittest

from fastapi.testclient import TestClient

from voice_service.brain import Passages

from fakes import SKILLS, FakeModel, events, make_app

ACK = "(curious; needs a quick answer)\n[calm] Let me check that.\n>> status of order 4711\n"
ANSWER = "[joyful] Good news, it arrives *tomorrow*!"


def voice(body):
    """Asks for facts the first time, and answers once it has them."""
    last = json.loads(body["messages"][-1]["content"])
    if "facts" in last:
        return ANSWER
    return ACK if "order" in last["transcript"] else "[amused] Hi! Nice to hear you."


class PassagesTest(unittest.TestCase):
    def test_reads_the_lookup_and_never_speaks_it(self):
        for text in (ACK, "[calm] Let me check that. >> status of order 4711", "[calm] Let me check that.\n>> status of order 4711"):
            for eager in (False, True):
                reader = Passages(lookups=True, eager=eager)
                found = [r for piece in [text[i:i + 3] for i in range(0, len(text), 3)] for r in reader.feed(piece)]
                found += reader.finish()
                self.assertEqual([r.plain for r in found], ["Let me check that."], (text, eager))
                self.assertEqual(reader.lookup, "status of order 4711")

    def test_nothing_to_find_out(self):
        for line in (">> -", ">>-", ">> —", ">> none", ">> nothing."):
            reader = Passages(lookups=True, eager=True)
            found = reader.feed(f"(calm; chatting)\n{line}\n[calm] Sure, tea is a lovely idea.\n") + reader.finish()
            self.assertEqual(([r.plain for r in found], reader.lookup, reader.passed), (["Sure, tea is a lovely idea."], None, True), line)

    def test_lookup_first_then_one_short_line(self):
        text = "(worried; needs help)\n>> status of order 5120\n[tender] Oh no, with your mum in hospital too.\n[joyful] It comes today!\n"
        for eager in (False, True):
            reader = Passages(lookups=True, eager=eager)
            found = [r for i in range(0, len(text), 4) for r in reader.feed(text[i:i + 4])] + reader.finish()
            self.assertEqual([r.plain for r in found], ["Oh no, with your mum in hospital too."])
            self.assertEqual((reader.lookup, reader.note), ("status of order 5120", "(worried; needs help)"))
        # A stock phrase is left out: a thinking sound fills the wait instead.
        for stock in ("Let me double check that for you.", "Just a moment while I look that up.", "Hang on, let me grab that for you.",
                      "Oh, let me see if I can find that for you right away.", "One second while I check the details.",
                      "Oh, you absolutely can!", "For express shipping, it is always twelve euros.", "Yes, it ships today.",
                      "I'm afraid I don't know the exact time for that."):
            reader = Passages(lookups=True)
            self.assertEqual(reader.feed(f">> order 1\n[calm] {stock}\n") + reader.finish(), [], stock)
        for kept in ("Oh no, with your mum in hospital too.", "Sicily, how lovely!"):
            reader = Passages(lookups=True)
            self.assertEqual([r.plain for r in reader.feed(f">> order 1\n[calm] {kept}\n") + reader.finish()], [kept])
        # A long line after the lookup would be guessing the facts, so it is left out.
        reader = Passages(lookups=True)
        found = reader.feed(">> the price\n[joyful] It costs ten euros, and delivery is free on every order above fifty euros, which is really great news for you!\n")
        self.assertEqual(found + reader.finish(), [])
        self.assertEqual(reader.after, "")

    def test_ignores_what_comes_after(self):
        reader = Passages(lookups=True)
        found = reader.feed("[calm] One moment.\n>> the price\n[joyful] It costs ten euros!\n") + reader.finish()
        self.assertEqual([r.plain for r in found], ["One moment."])

    def test_without_lookups_nothing_changes(self):
        reader = Passages()
        found = reader.feed("[calm] Fine.\n") + reader.finish()
        self.assertEqual(reader.lookup, None)
        self.assertEqual([r.plain for r in found], ["Fine."])


class TwoLayersTest(unittest.TestCase):
    def run_turn(self, model, text, fmt="stream", **changes):
        with TestClient(make_app(model, **changes)) as client:
            context = client.post("/v1/context", json=SKILLS).json()["context"]
            headers = {"X-Context-Id": context, "X-Session-Id": "s1"}
            with client.stream("POST", f"/v1/reply?format={fmt}", json={"text": text, "language": "Italian"}, headers=headers) as r:
                self.assertEqual(r.status_code, 200)
                found = events(r) if fmt == "stream" else [r.read()]
            memory = client.app.state.memory.open("s1").turns
            return found, list(memory)

    def test_small_talk_needs_no_helper(self):
        model = FakeModel(voice)
        found, _ = self.run_turn(model, "Hi there")
        self.assertEqual([e["type"] for e in found], ["start", "passage", "end"])
        self.assertEqual(model.helper_bodies[1:], [])  # only the warm-up after registering

    def test_deciding_on_no_helper(self):
        model = FakeModel(lambda body: "(cheerful; chatting)\n>> -\n[joyful] Hi! How lovely to hear from you.\n")
        found, memory = self.run_turn(model, "Hi there")
        self.assertEqual([e["type"] for e in found], ["start", "passage", "end"])
        self.assertEqual(found[1]["text"], "Hi! How lovely to hear from you.")
        self.assertEqual(model.helper_bodies[1:], [])
        self.assertEqual(memory[-1][1].splitlines(), ["(cheerful; chatting)", ">> -", "[joyful] Hi! How lovely to hear from you."])

    def test_lookup(self):
        model = FakeModel(voice, lambda body: {"role": "assistant", "content": "Order 4711: shipped, arrives 18 December."})
        found, memory = self.run_turn(model, "Where is my order 4711?", built_in_tools="clock")
        kinds = [e["type"] for e in found]
        self.assertEqual(kinds, ["start", "passage", "looking_up", "passage", "end"], found)
        self.assertEqual(found[1]["text"], "Let me check that.")
        self.assertEqual(found[2]["what"], "status of order 4711")
        self.assertEqual(found[3]["emotion"], "joyful")
        self.assertIn("lookup", found[-1]["seconds"])
        self.assertIn("facts", found[-1]["seconds"])

        first, second = model.asked()
        # The second request is the first plus what came since, so the server reads only that.
        self.assertEqual(second["messages"][:len(first["messages"])], first["messages"])
        own, facts = second["messages"][len(first["messages"]):]
        self.assertEqual(own, {"role": "assistant", "content": ACK.strip()})
        self.assertEqual(json.loads(facts["content"]), {"facts": "Order 4711: shipped, arrives 18 December.", "answer_in": "Italian"})

        asked = model.helper_bodies[-1]
        self.assertIn("Orders ship within two days", asked["messages"][0]["content"])
        self.assertEqual([t["function"]["name"] for t in asked["tools"]], ["find_order", "clock", "date_math"])
        question = json.loads(asked["messages"][1]["content"])
        self.assertEqual(question["find_out"], "status of order 4711")
        self.assertEqual(question["said"], "Where is my order 4711?")

        heard, said = memory[-1]
        self.assertEqual(said.splitlines(), ["(curious; needs a quick answer)", "[calm] Let me check that.",
                                             ">> status of order 4711", "[joyful] Good news, it arrives *tomorrow*!"])

    def test_lookup_first_keeps_its_order(self):
        def first(body):
            last = json.loads(body["messages"][-1]["content"])
            return ANSWER if "facts" in last else "(worried; needs help)\n>> status of order 4711\n[tender] Oh no, not again.\n"

        async def slow_helper(body):
            await asyncio.sleep(0.1)  # so the time to the facts differs from the time to the first words
            return {"role": "assistant", "content": "Shipped."}

        model = FakeModel(first, slow_helper)
        found, memory = self.run_turn(model, "Where is my order 4711?")
        self.assertEqual([e["type"] for e in found], ["start", "looking_up", "passage", "passage", "end"])
        seconds = found[-1]["seconds"]
        self.assertGreater(seconds["facts"], seconds["first"])  # the short line is not the facts
        self.assertEqual(memory[-1][1].splitlines(), ["(worried; needs help)", ">> status of order 4711", "[tender] Oh no, not again.",
                                                      "[joyful] Good news, it arrives *tomorrow*!"])
        own = model.asked()[1]["messages"][-2]["content"]
        self.assertEqual(own, "(worried; needs help)\n>> status of order 4711\n[tender] Oh no, not again.")

    def test_a_second_lookup_is_dropped(self):
        def again(body):
            last = json.loads(body["messages"][-1]["content"])
            return ">> more\n[joyful] It comes today.\n[calm] Anything else?" if "facts" in last else ACK
        model = FakeModel(again, lambda body: {"role": "assistant", "content": "Shipped."})
        found, _ = self.run_turn(model, "Where is my order 4711?")
        self.assertEqual([e["type"] for e in found].count("looking_up"), 1)
        self.assertEqual([e["text"] for e in found if e["type"] == "passage"][-2:], ["It comes today.", "Anything else?"])

    def test_helper_prompt_is_stable(self):
        model = FakeModel(voice, lambda body: {"role": "assistant", "content": "Shipped."})
        with TestClient(make_app(model)) as client:
            context = client.post("/v1/context", json=SKILLS).json()["context"]
            for text in ("Where is my order 4711?", "And my order 99?"):
                client.post("/v1/reply?format=stream", json={"text": text, "language": "English"},
                            headers={"X-Context-Id": context, "X-Session-Id": "s1"}).read()
        warm, one, two = model.helper_bodies
        self.assertEqual(one["messages"][0], two["messages"][0])
        self.assertEqual(warm["messages"][0], one["messages"][0])  # the warm-up read the same
        self.assertEqual(one["tools"], two["tools"])
        self.assertIn("Person: Where is my order 4711?", json.loads(two["messages"][1]["content"])["earlier"])

    def test_built_in_clock(self):
        def helper(body):
            if body["messages"][-1]["role"] == "tool":
                return {"role": "assistant", "content": "It is " + body["messages"][-1]["content"]}
            return {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "clock", "arguments": "{}"}}]}

        model = FakeModel(voice, helper)
        found, _ = self.run_turn(model, "Is my order 4711 late today?", built_in_tools="clock")
        self.assertNotIn("tool_call", [e["type"] for e in found])  # it never leaves the service
        facts = json.loads(model.asked()[1]["messages"][-1]["content"])["facts"]
        self.assertRegex(facts, r"\"now\": \"\w+day \d+ \w+ 20\d\d, \d\d:\d\d\", \"date\": \"20\d\d-\d\d-\d\d\"")

    def test_helper_finds_nothing(self):
        model = FakeModel(voice, lambda body: {"role": "assistant", "content": ""})
        found, _ = self.run_turn(model, "Where is my order 4711?")
        self.assertEqual(json.loads(model.asked()[1]["messages"][-1]["content"])["facts"], "")
        self.assertEqual(found[-1]["type"], "end")

    def test_text_tools_for_servers_without_tool_calls(self):
        def helper(body):
            if "tool_result" in body["messages"][-1]["content"]:
                return {"role": "assistant", "content": "It is " + json.loads(body["messages"][-1]["content"])["tool_result"]}
            return {"role": "assistant", "content": '{"call": "clock", "arguments": {}}'}

        model = FakeModel(voice, helper)
        self.run_turn(model, "Is my order 4711 late?", info_tools="text", built_in_tools="clock")
        asked = model.helper_bodies[-1]
        self.assertNotIn("tools", asked)
        self.assertIn('"name": "clock"', asked["messages"][0]["content"])
        self.assertIn("It is ", json.loads(model.asked()[1]["messages"][-1]["content"])["facts"])

    def test_wav_also_looks_up(self):
        model = FakeModel(voice, lambda body: {"role": "assistant", "content": "Shipped."})
        found, memory = self.run_turn(model, "Where is my order 4711?", fmt="wav", built_in_tools="clock")
        self.assertTrue(found[0].startswith(b"RIFF"))
        self.assertIn(">> status of order 4711", memory[-1][1])
        self.assertEqual([t["function"]["name"] for t in model.helper_bodies[-1]["tools"]], ["clock", "date_math"])


if __name__ == "__main__":
    unittest.main()
