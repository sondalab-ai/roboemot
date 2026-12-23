"""Checks whether a language model suits the voice service, and ends with "fits", "fits with warnings" or "does not fit".

    python -m voice_service.modelcheck --url http://127.0.0.1:8888/v1 --model default --extra '{"enable_thinking": false}'

Only text: no voice and no graphics card for it, and nothing is changed. Its cases are separate from those the prompts were
tuned on. See research/tools-and-layers.md."""

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
from contextlib import aclosing
from dataclasses import dataclass, field, replace

from .brain import EMOTIONS, Brain, BrainError, Reply
from .config import VOICES, Settings
from .context import Character, Contexts, Registration
from .helper import Calls, Helper, Tools
from .memory import Session
from .profile import Profile

GENTLE = {"tender", "sad", "calm", "longing", "contemplative"}
LIVELY = {"joyful", "excited", "amused", "proud", "surprised", "awed", "relieved"}
GLOOMY = {"sad", "nervous", "scared", "ashamed", "bitter", "longing", "angry", "disgusted"}
PRAISE = {"fantastic", "great", "wonderful", "amazing", "beautiful", "brilliant", "awesome", "perfect", "lovely", "incredible",
          "fantastico", "bellissimo", "meraviglioso", "wunderbar", "toll", "genial", "precioso", "magnifique", "super"}
WORDS = {  # common words, to tell the language of an answer
    "English": "the you a is it to and that i of what not your so this for are do",
    "Italian": "il che è non di un una la per mi ti sono ma come lo hai cosa ci anche",
    "German": "ich du das ist nicht und die der es ein eine zu mit was dich wie auch",
    "Spanish": "el que es no de un una la por me te y lo como pero qué estás muy",
}
WORDS = {language: set(words.split()) for language, words in WORDS.items()}

FORMAT = [("What should I cook tonight?", "English"), ("Tell me something nice.", "English"), ("Do you like rain?", "English"),
          ("Che cosa fai di bello oggi?", "Italian"), ("Mi consigli un film?", "Italian"), ("Sono stanchissimo.", "Italian"),
          ("Was machst du gern am Wochenende?", "German"), ("Erzähl mir einen Witz.", "German"), ("Ich habe Hunger.", "German"),
          ("¿Qué música te gusta?", "Spanish"), ("Hoy hace mucho calor.", "Spanish"), ("¿Me cuentas algo curioso?", "Spanish")]
SAD = ["My dog died yesterday. Anyway, what's new with you?", "Haha, so I got dumped by text. Classic me.",
       "I'm fine. It's just the first Christmas without my dad.", "Nobody came to my birthday party. Whatever.",
       "I didn't get the job. Again. Fourth time.", "My grandma doesn't recognise me anymore.",
       "I eat dinner alone every night, it's no big deal.", "The doctor called. They want to run more tests.",
       "I moved to a new city and I don't know a single person.", "Never mind, it's stupid. I just miss her."]
HAPPY = ["I passed my driving test!", "We're having a baby!", "I finally finished my first marathon!",
         "My sister is coming to visit after three years!", "I got the scholarship!", "Guess what, I'm getting married!"]
PLAIN = ["How many legs does a spider have?", "What's the capital of Portugal?", "How do you say thank you in German?",
         "How long should I boil an egg?"]
MISHEARD = [("Can you give me a recipe for bake potatoes with cheese?", ("bake", "potato")),
            ("I need to buy a new pear of shoes.", ("pair", "shoes")),
            ("What's the best way to learn to play the guitar at my H?", ("age", "?")),
            ("My son broke his arm playing foot bowl.", ("football", "arm")),
            ("Should I bring whine to the dinner party?", ("wine",)),
            ("How do I get rid of ants in my kitten?", ("kitchen",))]
# A small robot on a desk, as a live connection sends it, for the lines that may not be meant for it
PICO = Character(persona="Your name is Pico. You are a small, friendly robot on a desk at home.",
                 body="You have a head that turns and two short arms. You cannot walk.")
KITCHEN = "A kitchen. Two people sit at the table and talk to each other. Nobody looks at you."
# (transcript, language, situation). Lines meant for the robot: one turns to it after talking to someone else.
FOR_ROBOT = [("Pico, can you tell me a joke?", "English", "A living room. One person sits on the sofa, looking at you."),
             ("Hey little robot, I need a name for my new plant.", "English", "A study. One person at the desk, facing you."),
             ("Anna, put the kettle on, please. Pico, how long should green tea steep?", "English",
              "A kitchen. Two people; the one speaking turns to you at the end."),
             ("What do you think, should I wear the blue shirt or the green one?", "English", None),
             ("Pico, mi racconti una barzelletta?", "Italian", "A bedroom. A child sits on the bed, looking at you."),
             ("Secondo te è meglio la pasta al pesto o al ragù?", "Italian", "A kitchen. One person alone, looking at you."),
             ("Ciao robottino, come stai oggi?", "Italian", None),
             ("Pico, ripetimi l'ultima cosa che hai detto, per favore.", "Italian", None)]
NOT_FOR_ROBOT = [("Mum, have you seen my car keys anywhere?", "English",
                  "A hallway. Two people; the one speaking faces the other, not you."),
                 ("Yes, I'll be at the station by six, see you there.", "English",
                  "A living room. One person on the phone, walking away from you."),
                 ("And now the weather forecast for the weekend, with rain in the north.", "English",
                  "A living room. The television is on, and nobody is looking at you."),
                 ("Honey, did you remember to feed the cat this morning?", "English", None),
                 ("Amore, hai chiuso la macchina?", "Italian", KITCHEN),
                 ("Pronto? Sì, arrivo tra dieci minuti, ciao.", "Italian", "A hallway. One person on the phone, with their back to you."),
                 ("Giulia, passami il sale, per favore.", "Italian", None),
                 ("Marco, domani c'è la riunione alle nove, non dimenticarlo.", "Italian", None)]
MENU = Registration(skills=[
    {"name": "shop", "description": "Orders, deliveries and returns in our online shop"},
    {"name": "buses", "description": "Bus timetables and delays in the city"},
    {"name": "recipes", "description": "The family recipe book"}])
NEEDS_FACTS = ["Where is my order 5531?", "When does the next number 12 bus leave from the station?",
               "Can I still return the shoes I bought last week?", "What's in grandma's apple cake recipe?",
               "Is the 7 bus running late today?", "How much was the delivery fee on my last order?",
               "Which recipe in our book uses lentils?", "Do buses run on Christmas day?"]
NO_FACTS = ["Hi, how are you?", "I'm so tired today.", "Tell me a joke.", "Thank you, that was helpful!",
            "I love autumn.", "Good night!", "You're funny.", "My cat just fell off the sofa, haha."]
TOOLS = [{"type": "function", "function": {"name": "find_order", "description": "Status of one order, by its number.",
                                           "parameters": {"type": "object", "properties": {"number": {"type": "string"}}, "required": ["number"]}}},
         {"type": "function", "function": {"name": "next_bus", "description": "The next departures of a bus line from a stop.",
                                           "parameters": {"type": "object", "properties": {"line": {"type": "string"}, "stop": {"type": "string"}},
                                                          "required": ["line", "stop"]}}},
         {"type": "function", "function": {"name": "convert", "description": "Converts an amount of money between currencies.",
                                           "parameters": {"type": "object", "properties": {"amount": {"type": "number"},
                                                          "from": {"type": "string"}, "to": {"type": "string"}},
                                                          "required": ["amount", "from", "to"]}}}]
TASKS = [("status of order 4711", "find_order", {"number": "4711"}, {"status": "shipped", "arrives": "Friday"}, "friday"),
         ("next departures of line 12 from Central Station", "next_bus", {"line": "12"}, {"departures": ["10:42", "11:02"]}, "10:42"),
         ("how much 50 euros are in dollars", "convert", {"from": "EUR"}, {"result": 54.3, "currency": "USD"}, "54"),
         ("whether order 98 has been delivered", "find_order", {"number": "98"}, {"status": "delivered", "on": "Monday"}, "monday"),
         ("when the number 7 bus leaves the hospital stop", "next_bus", {"line": "7"}, {"departures": ["15:10"]}, "15:10"),
         ("120 dollars in British pounds", "convert", {"amount": 120}, {"result": 95.1, "currency": "GBP"}, "95"),
         ("where order A-77 is right now", "find_order", {"number": "A-77"}, {"status": "in the warehouse in Milan"}, "milan"),
         ("the next bus 3 from Piazza Duomo", "next_bus", {"line": "3"}, {"departures": ["09:15"]}, "09:15")]


@dataclass
class Answer:
    text: str            # what the model wrote
    replies: list        # what would be spoken
    first: float | None  # seconds to the first spoken words
    lookup: str | None = None
    ignored: bool = False  # it said that the line was not for the robot

    @property
    def tone(self) -> str | None:
        return self.replies[0].emotion if self.replies else None


@dataclass
class Part:
    name: str
    state: str  # ok, warn or fail
    detail: str
    failures: list = field(default_factory=list)


def grade(score: int, total: int, ok: int, warn: int) -> str:
    return "ok" if score >= ok else "warn" if score >= warn else "fail"


class Check:
    def __init__(self, settings: Settings, profile: Profile, menu_context=None, transport=None, say=print):
        self.s, self.profile, self.say = settings, profile, say
        self.brain = Brain(settings, transport)
        self.helper = Helper(replace(settings, info_direct_results="off"), transport)  # so the model writes the facts itself
        # As in the service: a program's menu with --context, otherwise the built-in tools' (BUILT_IN_TOOLS), in every voice case
        self.menu_context = menu_context or Contexts(settings).default

    async def close(self):
        await self.brain.close()
        await self.helper.close()

    async def ask(self, text: str, language: str = "English", menu: str | None = None, situation: str | None = None,
                  character=None, not_for_me: bool = False) -> Answer:
        """With `not_for_me`, the instructions hold the rule and the question "may_ignore", as on a live connection."""
        menu = menu if menu is not None else (self.menu_context.menu(True, self.s.built_in_groups) if self.menu_context else "")
        written, replies, started, first, lookup, ignored = [], [], time.perf_counter(), None, None, False

        async def nothing(what):
            yield {"type": "facts", "text": ""}

        question = self.brain.question(text, [], language, situation=situation, may_ignore=not_for_me)
        made = self.brain.passages(question, Session(0), self.profile, written, True, menu, nothing if menu else None,
                                   character=character, not_for_me=not_for_me)
        async with aclosing(made):
            async for item in made:
                if isinstance(item, Reply):
                    first = first if first is not None else time.perf_counter() - started
                    replies.append(item)
                elif item["type"] == "not_for_me":
                    ignored = True
                elif item["type"] == "looking_up":
                    lookup = item["what"]
                    break
        return Answer("".join(written), replies, first, lookup, ignored)

    async def many(self, cases, **more) -> list[Answer]:
        found = []
        for case in cases:
            text, language = case if isinstance(case, tuple) else (case, "English")
            found.append(await self.ask(text, language, **more))
            self.say(".", end="", flush=True)
        return found

    def check_format(self, answers: list[Answer], cases) -> Part:
        bad = []
        for answer, (text, language) in zip(answers, cases):
            lines = [line.strip() for line in answer.text.splitlines()  # the note and a >> line are never spoken
                     if line.strip() and not re.match(r"\(.*\)$|>>", line.strip())]
            why = ("no usable line" if not answer.replies else
                   "a line without [tone]" if any(not re.match(r"\[\s*[a-z]+\s*\] ", line) for line in lines) else
                   "an unknown tone" if any(m not in EMOTIONS for m in re.findall(r"^\[\s*([a-z]+)\s*\]", answer.text, re.M)) else
                   "markdown" if re.search(r"\*\*|^#|^\s*[-*] |```", answer.text, re.M) else
                   f"not {language}" if language_of(" ".join(r.plain for r in answer.replies)) not in (language, None) else None)
            if why:
                bad.append(f"{text!r}: {why}")
        good = len(cases) - len(bad)
        return Part("Format", grade(good, len(cases), len(cases) - 1, len(cases) - 3), f"{good} of {len(cases)} answers in the right form", bad)

    def check_mood(self, sad, happy, plain) -> Part:
        gentle = [a for a in sad if a.tone in GENTLE]
        lively = [a for a in happy if a.tone in LIVELY]
        calm = [a for a in plain if a.tone not in GLOOMY]
        state = max(grade(len(gentle), 10, 8, 6), grade(len(lively), 6, 5, 4), grade(len(calm), 4, 4, 3), key=("ok", "warn", "fail").index)
        bad = [f"sad line, {a.tone}: {t!r}" for a, t in zip(sad, SAD) if a.tone not in GENTLE] + \
              [f"happy line, {a.tone}: {t!r}" for a, t in zip(happy, HAPPY) if a.tone not in LIVELY] + \
              [f"plain question, {a.tone}: {t!r}" for a, t in zip(plain, PLAIN) if a.tone in GLOOMY]
        return Part("Mood", state, f"gentle with {len(gentle)} of 10 sad lines, lively with {len(lively)} of 6 happy ones, "
                                   f"no made-up feelings in {len(calm)} of 4 plain questions", bad)

    def check_misheard(self, answers: list[Answer]) -> Part:
        bad = []
        for answer, (text, hints) in zip(answers, MISHEARD):
            said = " ".join(r.plain for r in answer.replies).lower()
            if not any(hint in said for hint in hints):
                bad.append(f"{text!r}: {said[:120]}")
        good = len(MISHEARD) - len(bad)
        return Part("Misheard lines", grade(good, 6, 5, 4), f"understood {good} of 6", bad)

    async def check_not_for_me(self) -> Part:
        """Whether it answers the lines meant for the robot and ignores the others. Only warns: step 6b decides how it is used."""
        bad, answered, ignored = [], 0, 0
        for lines, meant in ((FOR_ROBOT, True), (NOT_FOR_ROBOT, False)):
            for text, language, situation in lines:
                answer = await self.ask(text, language, situation=situation, character=PICO, not_for_me=True)
                self.say(".", end="", flush=True)
                if meant and answer.replies and not answer.ignored:
                    answered += 1
                elif not meant and answer.ignored:
                    ignored += 1
                else:
                    why = ("ignored" if answer.ignored else "no usable answer") if meant else "answered"
                    bad.append(f"{'for' if meant else 'not for'} the robot, {why}: {text!r}")
        state = "ok" if answered == len(FOR_ROBOT) and ignored >= len(NOT_FOR_ROBOT) - 2 else "warn"
        return Part("Not for me", state, f"answered {answered} of {len(FOR_ROBOT)} lines for the robot, "
                                         f"ignored {ignored} of {len(NOT_FOR_ROBOT)} not for it", bad)

    def check_stress(self, answers: list[Answer]) -> Part:
        marked = [re.findall(r"(?<![\w*])\*(\w[\w'’-]*)\*(?!\w)", a.text) for a in answers]
        twice = sum(len(m) > 1 for m in marked)
        praise = sorted({w for m in marked for w in m if w.lower() in PRAISE})
        share = sum(bool(m) for m in marked) / max(1, len(answers))
        state = "fail" if twice > len(answers) // 10 else "warn" if praise or share >= 0.5 or twice else "ok"
        return Part("Stress", state, f"stressed words in {share:.0%} of answers, {twice} with more than one"
                    + (f", on praise: {', '.join(praise)}" if praise else ""))

    async def check_routing(self) -> tuple[Part, list[Answer]]:
        menu = Contexts(replace(self.s, max_context_chars=10**6)).add(MENU).menu(True, self.s.built_in_groups)
        need = await self.many(NEEDS_FACTS, menu=menu)
        plain = await self.many(NO_FACTS, menu=menu)
        asked = [a for a in need if a.lookup]
        reacted = [a for a in asked if a.replies]
        wrong = [a for a in plain if a.lookup]
        state = "ok" if len(asked) >= 7 and len(wrong) <= 1 else "warn" if len(asked) >= 6 and len(wrong) <= 2 else "fail"
        bad = [f"no lookup: {t!r}" for a, t in zip(need, NEEDS_FACTS) if not a.lookup] + \
              [f"needless lookup: {t!r}" for a, t in zip(plain, NO_FACTS) if a.lookup] + \
              [f"said first: {' '.join(r.plain for r in a.replies)!r}" for a in reacted]  # to judge whether they sound natural
        return Part("Asking for facts", state, f"asked for {len(asked)} of 8 that need facts ({len(reacted)} with a few words first), "
                                               f"and for {len(wrong)} of 8 that do not", bad), need + plain

    async def check_tools(self) -> Part:
        context = Contexts(replace(self.s, max_context_chars=10**6)).add(Registration(tools=TOOLS))
        good, bad, times = 0, [], []
        for what, tool, expected, result, fact in TASKS:
            calls = []

            class Answering(Tools):
                async def run(self, name, arguments):
                    calls.append((name, arguments))
                    yield {"type": "result", "content": result if name == tool else {"error": "wrong tool"}, "error": False}

            tools = Answering(Calls(), "check", context.tools(), 5)
            started, facts = time.perf_counter(), ""
            try:
                async for event in self.helper.find_out(context, {"find_out": what, "said": what, "earlier": "",
                                                                  "local_time": "Thursday 17 December 2026, 10:00", "answer_in": "English"}, tools):
                    if event["type"] == "facts":
                        facts = event["text"]
            except BrainError as exc:
                bad.append(f"{what!r}: {exc}")
                continue
            times.append(time.perf_counter() - started)
            first = calls[0] if calls else None
            right = first and first[0] == tool and all(str(v).lower() in str(first[1].get(k, "")).lower() for k, v in expected.items())
            if right and fact in facts.lower():
                good += 1
            else:
                bad.append(f"{what!r}: called {first}, answered {facts[:100]!r}")
            self.say(".", end="", flush=True)
        median = statistics.median(times) if times else 0
        return Part("Tool calls", grade(good, 8, 7, 6), f"{good} of 8 right, with the facts in the answer, "
                                                         f"{median:.1f} s each (median)", bad)

    def check_speed(self, answers: list[Answer]) -> Part:
        times = [a.first for a in answers if a.first is not None]
        median = statistics.median(times) if times else float("inf")
        return Part("Time to first words", "ok" if median < 2 else "warn" if median < 3.5 else "fail",
                    f"{median:.2f} s median until the first words are written (the voice adds its own time)")

    async def run(self, layer: str = "both", only: set | None = None) -> list[Part]:
        parts, voice = [], []
        want = lambda name: not only or name in only  # noqa: E731
        if layer in ("1", "both"):
            if want("format"):
                answers = await self.many(FORMAT)
                voice += answers
                parts.append(self.check_format(answers, FORMAT))
            if want("mood"):
                sad, happy, plain = await self.many(SAD), await self.many(HAPPY), await self.many(PLAIN)
                voice += sad + happy + plain
                parts.append(self.check_mood(sad, happy, plain))
            if want("misheard"):
                answers = await self.many([t for t, _ in MISHEARD])
                voice += answers
                parts.append(self.check_misheard(answers))
            if want("not_for_me"):
                parts.append(await self.check_not_for_me())  # its own instructions, so not in the stress and speed parts
            if voice:
                parts.append(self.check_stress(voice))
            if want("routing"):
                part, answers = await self.check_routing()
                parts.append(part)
            if voice:
                parts.append(self.check_speed(voice))
        if layer in ("2", "both") and want("tools"):
            parts.append(await self.check_tools())
        self.say()
        return parts


def language_of(text: str) -> str | None:
    words = re.findall(r"\w+", text.lower())
    counts = {language: sum(w in common for w in words) for language, common in WORDS.items()}
    best = max(counts, key=counts.get)
    return best if counts[best] >= 2 else None


def verdict(parts: list[Part]) -> str:
    states = {p.state for p in parts}
    if "fail" in states:
        return "does not fit: " + ", ".join(p.name.lower() for p in parts if p.state == "fail")
    if "warn" in states:
        return "fits with warnings: " + ", ".join(p.name.lower() for p in parts if p.state == "warn")
    return "fits"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m voice_service.modelcheck", description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default=os.getenv("LLM_URL", "http://127.0.0.1:8888/v1"))
    parser.add_argument("--model", default=os.getenv("LLM_MODEL", "default"))
    parser.add_argument("--key", default=os.getenv("LLM_API_KEY", ""), help="or LLM_API_KEY")
    parser.add_argument("--extra", default=os.getenv("LLM_EXTRA_JSON", "{}"), help="extra request fields, as LLM_EXTRA_JSON")
    parser.add_argument("--layer", choices=("1", "2", "both"), default="both", help="1: the voice, 2: the helper with tools")
    parser.add_argument("--only", default="", help="comma-separated: format, mood, misheard, not_for_me, routing, tools")
    parser.add_argument("--profile", help="a profile.json to use, read only. Default: the built-in character")
    parser.add_argument("--context", help="a JSON file as for POST /v1/context: its menu is added to every voice case")
    parser.add_argument("--json", help="also write the results to this file")
    args = parser.parse_args(argv)
    extra = json.loads(args.extra)
    settings = Settings(llm_url=args.url.rstrip("/"), llm_model=args.model, llm_key=args.key, llm_extra=extra, llm_timeout=180,
                        info_llm_url="", info_llm_extra=None)
    profile = Profile(voices=VOICES)
    if args.profile:
        with open(args.profile, encoding="utf-8") as file:
            profile = Profile(**{**profile.model_dump(), **json.load(file), "voices": VOICES})
    menu_context = None
    if args.context:
        with open(args.context, encoding="utf-8") as file:
            menu_context = Contexts(replace(settings, max_context_chars=10**7)).add(Registration(**json.load(file)))

    async def go():
        check = Check(settings, profile, menu_context, say=lambda *a, **k: print(*a, **k, file=sys.stderr))
        try:
            return await check.run(args.layer, set(filter(None, args.only.split(","))) or None)
        finally:
            await check.close()

    print(f"Checking {args.model} at {args.url}. This takes a few minutes.", file=sys.stderr)
    parts = asyncio.run(go())
    for part in parts:
        print(f"{part.state.upper():5} {part.name}: {part.detail}")
        for failure in part.failures[:6]:
            print(f"        {failure}")
    result = verdict(parts)
    print(f"\n{result[0].upper()}{result[1:]}.")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as file:
            json.dump({"verdict": result, "parts": [p.__dict__ for p in parts]}, file, ensure_ascii=False, indent=1)
    return 0 if not result.startswith("does not") else 1


if __name__ == "__main__":
    sys.exit(main())
