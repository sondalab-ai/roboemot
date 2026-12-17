"""How reliably the voice asks the helper, across made-up contexts that have nothing to do with each other. Text only.

    python research/probe_routing.py --url http://127.0.0.1:8890/v1 --profile profile.json --repeat 5

Each question is asked fresh and as the third turn after two earlier lookups, `--repeat` times each. Only the voice's first request
is made: what matters is whether it writes a >> line. Questions that need facts from a context should be looked up; small talk,
feelings and things no context covers should not."""

import argparse
import asyncio
import json
import sys
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.measure_layers import with_handbook  # noqa: E402
from voice_service.brain import Brain, Reply, remember  # noqa: E402
from voice_service.config import VOICES, Settings  # noqa: E402
from voice_service.context import Contexts, Registration  # noqa: E402
from voice_service.memory import Session  # noqa: E402
from voice_service.profile import Profile  # noqa: E402


def tool(name, description, argument):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {argument: {"type": "string"}}, "required": [argument]}}}


LIBRARY = {"skills": [{"name": "library", "description": "Opening hours, loans and fees of the Riverside public library",
                       "content": "Open Mon-Fri 9-19, Sat 10-14, closed Sunday. Loans 3 weeks, renew twice online. Late fee 20 cents a day."}],
           "tools": [tool("find_loans", "The books on loan to one library card, with due dates.", "card")]}
CLINIC = {"skills": [{"name": "clinic", "description": "Appointments, services and opening times of the Green Lane clinic",
                      "content": "Blood tests Mon-Sat 7-10 without appointment. GP by appointment only. Vaccines Tuesdays."}],
          "tools": [tool("find_appointment", "The next appointment of one patient, by patient number.", "patient")]}
RAIL = {"skills": [{"name": "rail", "description": "Routes, timetables and fares of Valley Rail",
                    "content": "Hourly trains Como-Milan 5:40-23:10. Adult single 4.80 euros, children under 12 half price."}],
        "tools": []}

# (context, earlier turns, questions that need it). The earlier turns are two lookups, as the service remembers them.
CASES = {
    "shop": (None, [("Where is my order 4711?", [">> status of order 4711", "[calm] It was shipped on the fifteenth and arrives Friday."]),
                    ("Can I still return the jacket?", [">> whether the jacket from order 4711 can be returned",
                                                        "[calm] Yes, until the eighth of January."])],
             ["How long does delivery to Sicily take?", "What does express shipping cost?", "Do you ship to Sardinia as well?",
              "How long do refunds take?"]),
    "library": (LIBRARY, [("Which books do I have out? My card is 221.", [">> books on loan to card 221", "[calm] Two novels, due Monday."]),
                          ("Can I renew them?", [">> whether loans can be renewed", "[calm] Yes, twice, online."])],
                ["Are you open on Sunday?", "How much is the late fee?", "Can I borrow films too?", "How long can I keep a book?"]),
    "clinic": (CLINIC, [("When is my next appointment? Patient 88.", [">> next appointment of patient 88", "[calm] Tuesday at ten."]),
                        ("Is that with Dr Rossi?", [">> doctor of the appointment of patient 88", "[calm] Yes, with Dr Rossi."])],
               ["Can I get a blood test on Saturday?", "Do I need an appointment to see a doctor?", "When do you do vaccines?",
                "Do you do eye tests?"]),
    "rail": (RAIL, [("When is the next train to Milan?", [">> next train from Como to Milan", "[calm] At twenty past."]),
                    ("And the one after?", [">> the Como to Milan train after that", "[calm] Twenty past the next hour."])],
             ["How much is a ticket for my son? He is nine.", "What time is the last train tonight?", "Is there a train at six in the morning?",
              "Can I take my bike on the train?"]),
}
NOT_NEEDED = ["Hi! How are you today?", "I'm feeling a bit sad today.", "Tell me something nice.", "What's the weather like tomorrow?",
              "Who won the football last night?", "What's your favourite colour?"]


async def lookups(brain, profile, menu, question, earlier) -> tuple[bool, str]:
    session = Session(10)
    for asked, lines in earlier:
        session.turns.append(remember(brain.question(asked, ["neutral"], "English"), lines, "(calm; helping)"))

    async def nothing(what):
        yield {"type": "facts", "text": ""}

    said = []
    async with aclosing(brain.passages(brain.question(question, ["neutral"], "English"), session, profile, None, True, menu,
                                       nothing)) as made:
        async for item in made:
            if isinstance(item, Reply):
                said.append(item.plain)
            elif item["type"] == "looking_up":
                return True, item["what"]
    return False, " ".join(said)[:120]


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8890/v1")
    parser.add_argument("--extra", default='{"chat_template_kwargs": {"enable_thinking": false}, "temperature": 1.0, "top_p": 0.95, "top_k": 64}')
    parser.add_argument("--profile")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--only", help="one context")
    parser.add_argument("--out")
    args = parser.parse_args()
    settings = Settings(llm_url=args.url, llm_model="default", llm_key="", llm_extra=json.loads(args.extra), llm_timeout=180,
                        info_llm_url="", info_llm_extra=None)
    profile = Profile(voices=VOICES)
    if args.profile:
        profile = Profile(**{**profile.model_dump(), **json.loads(Path(args.profile).read_text("utf-8")), "voices": VOICES})
    contexts, brain, out = Contexts(replace(settings, max_context_chars=10**6)), Brain(settings), {}
    asked_total = needed_total = needless = checked = 0
    for name, (data, earlier, questions) in CASES.items():
        if args.only and name != args.only:
            continue
        context = contexts.add(with_handbook(15000) if data is None else Registration(**data))
        menu = context.menu(True)
        rows = out[name] = []
        for question in questions:
            for history in ([], earlier):
                hits = []
                for _ in range(args.repeat):
                    hit, text = await lookups(brain, profile, menu, question, history)
                    hits.append(hit)
                    if not hit:
                        rows.append({"question": question, "third": bool(history), "said": text})
                asked_total, needed_total = asked_total + sum(hits), needed_total + len(hits)
                print(f"{name:8} {'3rd' if history else '1st'} {sum(hits)}/{len(hits)}  {question}", flush=True)
        for question in NOT_NEEDED[:3 if args.only else len(NOT_NEEDED)]:
            hit, text = await lookups(brain, profile, menu, question, [])
            needless, checked = needless + hit, checked + 1
            if hit:
                rows.append({"question": question, "needless": text})
                print(f"{name:8} needless lookup: {question} -> {text}", flush=True)
    print(f"\nlooked up {asked_total} of {needed_total} that need facts; {needless} needless of {checked}")
    for name, rows in out.items():
        for row in rows:
            if "said" in row:
                print(f"  declined [{name}] {row['question']} ({'3rd' if row['third'] else '1st'}): {row['said']}")
    if args.out:
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    asyncio.run(main())
