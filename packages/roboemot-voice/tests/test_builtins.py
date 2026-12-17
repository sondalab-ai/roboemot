"""The tools the service runs itself: clock and dates, calculator and units. And that the voice can use them without a context."""

import json
import unittest
from datetime import datetime

from fastapi.testclient import TestClient

from voice_service import builtins
from voice_service.brain import build_prompt

from fakes import FakeModel, events, make_app

TODAY = datetime(2026, 12, 17, 15, 1)  # a Thursday


def run(name, **arguments):
    content, error = builtins.run(name, arguments, TODAY)
    return content if error else json.loads(content)


class DatesTest(unittest.TestCase):
    def test_days_until_christmas(self):
        for christmas in ("2026-12-25", "12-25", "--12-25"):
            found = run("date_math", to=christmas)
            self.assertEqual((found["days"], found["to_weekday"], found["from"]), (8, "Friday", "2026-12-17"), christmas)

    def test_a_day_already_past_this_year_is_next_years(self):
        self.assertEqual(run("date_math", to="03-01")["to"], "2027-03-01")
        self.assertEqual(run("date_math", to="12-17")["days"], 0)  # today counts as this year's
        self.assertEqual(run("date_math", to="02-29")["to"], "2028-02-29")

    def test_since_weekday_and_later(self):
        self.assertEqual(run("date_math", **{"from": "2026-01-01", "to": "today"})["days"], 350)
        self.assertEqual(run("date_math", **{"from": "2027-03-01"})["from_weekday"], "Monday")
        found = run("date_math", add_days=100)
        self.assertEqual((found["date"], found["weekday"]), ("2027-03-27", "Saturday"))
        self.assertEqual(run("date_math", **{"from": "tomorrow", "add_days": -2})["date"], "2026-12-16")

    def test_clock(self):
        self.assertEqual(run("clock"), {"now": "Thursday 17 December 2026, 15:01", "date": "2026-12-17"})

    def test_bad_dates_say_why(self):
        for bad in ({"to": "next Christmas"}, {"to": "2026-13-01"}, {"add_days": "lots"}, {"add_days": 10**9}):
            self.assertIn("Could not do that", run("date_math", **bad), bad)


class CalculatorTest(unittest.TestCase):
    def test_arithmetic(self):
        for expression, result in (("(12.5 + 7) * 3", 58.5), ("2^10", 1024), ("7 / 2", 3.5), ("10 / 4 * 2", 5), ("-3 + 5", 2),
                                   ("sqrt(144) + round(2.567, 2)", 14.57), ("1,250 * 3", 3750), ("0.1 + 0.2", 0.3),
                                   ("2 × 3 ÷ 4", 1.5), ("max(3, 9, 4) - min(2, 8)", 7), ("pi * 2", 6.28318530718)):
            self.assertEqual(run("calculate", expression=expression)["result"], result, expression)

    def test_percentages(self):
        for expression, result in (("15% of 80", 12), ("80 + 15%", 92), ("200 - 25%", 150), ("19.99 * 22%", 4.3978),
                                   ("12.5% of 240", 30), ("(100 + 20) - 10%", 108)):
            self.assertEqual(run("calculate", expression=expression)["result"], result, expression)

    def test_never_runs_code(self):
        for bad in ('__import__("os").system("dir")', "open('x')", "().__class__", "lambda: 1", "x", "a.b", "[1, 2]",
                    "9**9**9", "10**1000", "1/0", "2" * 400, "1e308 * 10", "'text'", "sqrt(x=4)"):
            found = run("calculate", expression=bad)
            self.assertIsInstance(found, str, bad)
            self.assertIn("Could not do that", found)


class UnitsTest(unittest.TestCase):
    def test_conversions(self):
        for value, start, end, result in ((5, "miles", "km", 8.04672), (180, "C", "F", 356), (100, "°F", "celsius", 37.7778),
                                          (2, "lbs", "kg", 0.907185), (1, "gallon", "litres", 3.78541), (90, "km/h", "mph", 55.9234),
                                          (3, "hours", "min", 180), (6, "feet", "m", 1.8288), (0, "K", "C", -273.15)):
            self.assertEqual(run("convert", value=value, **{"from": start, "to": end})["result"], result, (start, end))

    def test_refuses_what_does_not_fit(self):
        self.assertIn("cannot convert weight to length", run("convert", value=1, **{"from": "kg", "to": "km"}))
        self.assertIn("unknown unit", run("convert", value=1, **{"from": "parsec", "to": "km"}))


def deciding(answer):
    """A voice that asks for days until Christmas, then says the facts."""
    def voice(body):
        last = json.loads(body["messages"][-1]["content"])
        if "facts" in last:
            return f"[joyful] {answer(last['facts'])}"
        if "Natale" in last["transcript"]:
            return "(excited; counting down)\n>> days from today until 25 December\n"
        return "(cheerful; chatting)\n>> -\n[joyful] Ciao!\n"
    return voice


def calling(name, arguments):
    def helper(body):
        if body["messages"][-1]["role"] == "tool":
            return {"role": "assistant", "content": body["messages"][-1]["content"]}
        return {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]}
    return helper


class WithoutContextTest(unittest.TestCase):
    def test_the_voice_can_count_days_without_any_registration(self):
        model = FakeModel(deciding(lambda facts: f"Mancano {json.loads(facts.split(': ', 1)[1])['days']} giorni!"),
                          calling("date_math", {"to": "12-25"}))
        with TestClient(make_app(model, built_in_tools="clock,calculator")) as client:
            with client.stream("POST", "/v1/reply?format=stream", json={"text": "Quanti giorni mancano a Natale?", "language": "Italian"},
                               headers={"X-Session-Id": "s1"}) as r:
                found = events(r)
        kinds = [e["type"] for e in found]
        self.assertIn("looking_up", kinds)
        self.assertNotIn("tool_call", kinds)  # it never leaves the service
        self.assertRegex(found[-2]["text"], r"Mancano \d+ giorni!")
        system = model.asked()[0]["messages"][0]["content"]
        self.assertIn("clock: today's date and time", system)
        self.assertIn("calculator: exact sums", system)
        self.assertEqual([t["function"]["name"] for t in model.helper_bodies[-1]["tools"]],
                         ["clock", "date_math", "calculate", "convert"])

    def test_small_talk_asks_nothing(self):
        model = FakeModel(deciding(str))
        with TestClient(make_app(model, built_in_tools="clock,calculator")) as client:
            with client.stream("POST", "/v1/reply?format=stream", json={"text": "Ciao!", "language": "Italian"}) as r:
                found = events(r)
        self.assertEqual([e["type"] for e in found], ["start", "passage", "end"])
        self.assertEqual([b for b in model.helper_bodies if b.get("max_tokens") != 1], [])

    def test_turned_off_the_prompt_is_as_before(self):
        model = FakeModel(lambda body: "[joyful] Ciao!")
        with TestClient(make_app(model, built_in_tools="")) as client:
            client.post("/v1/reply?format=json", json={"text": "Ciao!", "language": "Italian"})
        profile = client.app.state.profiles.current
        self.assertEqual(model.asked()[0]["messages"][0]["content"], build_prompt(profile))

    def test_the_built_in_context_is_never_reported(self):
        with TestClient(make_app(FakeModel(), built_in_tools="clock")) as client:
            with client.websocket_connect("/v1/live") as socket:
                socket.send_text(json.dumps({"type": "hello"}))
                ready = socket.receive_json()
        self.assertEqual(ready["type"], "ready")
        self.assertNotIn("context", ready)

    def test_a_programs_tool_of_the_same_name_wins(self):
        from voice_service.helper import Calls, Tools
        mine = {"type": "function", "function": {"name": "calculate", "description": "Ours.", "parameters": {"type": "object"}}}
        tools = Tools(Calls(), "", [mine], 5, built_in=("calculator",))
        self.assertEqual([t["function"]["description"] for t in tools.definitions()][:1], ["Ours."])
        self.assertEqual([t["function"]["name"] for t in tools.definitions()], ["calculate", "convert"])


class SaidOnceTest(unittest.TestCase):
    def test_what_was_said_while_waiting_is_not_said_again(self):
        def voice(body):
            last = json.loads(body["messages"][-1]["content"])
            if "facts" in last:
                return "[joyful] Mancano solo otto giorni! Non vedo l'ora, e tu?"
            return "(excited; counting down)\n>> days from today until 25 December\n[excited] Mancano solo otto giorni!\n"
        model = FakeModel(voice, calling("date_math", {"to": "12-25"}))
        with TestClient(make_app(model, built_in_tools="clock")) as client:
            with client.stream("POST", "/v1/reply?format=stream", json={"text": "Quanti giorni mancano a Natale?", "language": "Italian"}) as r:
                found = events(r)
        said = [e["text"] for e in found if e["type"] == "passage"]
        self.assertEqual(" ".join(said).count("otto giorni"), 1, said)
        self.assertIn("Non vedo l'ora, e tu?", " ".join(said))

    def test_only_built_in_tools_no_waiting_line(self):
        from voice_service.config import Settings
        from voice_service.context import Contexts
        settings = Settings(llm_url="", llm_key="", info_llm_url="", info_llm_extra=None, built_in_tools="clock,calculator")
        menu = Contexts(settings).default.menu(True, settings.built_in_groups)
        self.assertIn("write nothing more and stop", menu)
        self.assertNotIn("you may write one short spoken line", menu)


class BareToneTest(unittest.TestCase):
    def test_a_tone_without_brackets_is_not_spoken(self):
        from voice_service.brain import SOUNDS, Passages
        from voice_service.config import VOICES
        from voice_service.profile import Profile
        emotions = Profile(voices=VOICES).emotions
        for line, emotion, text in (("mundane That is going to be a Monday.", "mundane", "That is going to be a Monday."),
                                    ("<calm> Oh, honey, wait.", "calm", "Oh, honey, wait."),
                                    ("tender: Oh sweetie.", "tender", "Oh sweetie."),
                                    ("mundane tender Mancano otto giorni!", "tender", "Mancano otto giorni!"),
                                    ("[joyful] calm Okay.", "calm", "Okay."),
                                    ("calm and tender words.", "joyful", "calm and tender words."),
                                    ("Calm down, it is fine.", "joyful", "Calm down, it is fine."),
                                    ("sigh Okay then.", "joyful", "sigh Okay then.")):
            found = Passages(emotions, SOUNDS, "joyful", True, False, False).read(line)
            self.assertEqual([(r.emotion, r.text) for r in found], [(emotion, text)], line)


if __name__ == "__main__":
    unittest.main()
