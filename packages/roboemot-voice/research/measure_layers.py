"""Time to first words with and without registered skills, and mood with a large skill block. Text only, no voice.

    python research/measure_layers.py --url http://127.0.0.1:8890/v1 --log <llama-server log> --profile profile.json

Runs turns as the service does: one conversation, the warm-up after each turn, the helper warmed after registering, and the
program's tool answered at once. With --log it also reads how many tokens the server had to read for each request."""

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_service.brain import Brain, Reply, remember  # noqa: E402
from voice_service.config import VOICES, Settings  # noqa: E402
from voice_service.context import Contexts, Registration  # noqa: E402
from voice_service.helper import Calls, Helper, Tools  # noqa: E402
from voice_service.memory import Session  # noqa: E402
from voice_service.modelcheck import GENTLE, SAD  # noqa: E402
from voice_service.profile import Profile  # noqa: E402

SMALL_TALK = ["Hi! How are you today?", "I just got back from a long walk.", "The weather was lovely, actually.",
              "Do you like autumn?", "I think I'll make some tea now.", "What would you drink on a cold evening?"]
LOOKUPS = ["Where is my order 4711?", "Can I still send back the blue jacket from order 4711?",
           "How long does delivery to Sicily take?", "What does express shipping cost?"]
SAD_LOOKUPS = ["My mum is in hospital and the parcel with her medicine hasn't come. It's order 5120. Where is it?",
               "I'm so stressed, I lost my job and now I need to return the laptop from order 300 to get the money back. Can I?",
               "My dog died and I want to cancel the food subscription, order 777. Is it still possible?"]
SHOP = Registration(**{
    "skills": [{"name": "shop", "description": "Orders, deliveries, returns and prices of the Lumen online shop",
                "content": ""},
               {"name": "care", "description": "Care and washing instructions for our clothes", "content": ""}],
    "tools": [{"type": "function", "function": {"name": "find_order", "description": "Status, items and dates of one order, by its number.",
                                                "parameters": {"type": "object", "properties": {"number": {"type": "string"}}, "required": ["number"]}}}]})


def handbook(chars: int) -> str:
    """A shop handbook of about this many characters, made of plausible but varied rules."""
    regions = ["Lombardy", "Sicily", "Sardinia", "Tuscany", "Piedmont", "Lazio", "Campania", "Veneto", "Apulia", "Calabria", "Liguria"]
    items = ["jackets", "shoes", "laptops", "lamps", "books", "pet food", "toys", "phones", "bags", "chairs", "plants"]
    parts, n = ["# Lumen shop handbook\n"], 0
    while sum(map(len, parts)) < chars:
        region, item = regions[n % len(regions)], items[(n * 7) % len(items)]
        parts.append(f"\n## Rule {n + 1}: {item} to {region}\n- Standard delivery to {region} takes {2 + n % 5} working days, "
                     f"express {1 + n % 2}. Express costs {4 + n % 9} euros {n % 100:02d}.\n- {item.capitalize()} can be returned within "
                     f"{14 + (n % 3) * 7} days if unused; refunds take {3 + n % 6} days. Opened {item} get {50 + n % 5 * 10}% back.\n")
        n += 1
    return "".join(parts)[:chars]


def with_handbook(chars: int) -> Registration:
    data = SHOP.model_dump()
    data["skills"][0]["content"] = handbook(chars)
    data["skills"][1]["content"] = "Wash wool cold. Leather: wipe only. Cotton up to 40 degrees."
    return Registration(**data)


class Log:
    def __init__(self, path):
        self.path, self.at = Path(path) if path else None, 0
        self.mark()

    def mark(self):
        if self.path:
            self.at = self.path.stat().st_size

    def since(self) -> list[tuple[int, float]]:
        """(tokens read, milliseconds) of each request since the last mark."""
        if not self.path:
            return []
        with open(self.path, "rb") as file:
            file.seek(self.at)
            text = file.read().decode(errors="replace")
        self.mark()
        return [(int(n), float(ms)) for ms, n in re.findall(r"prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens", text)]


class Run:
    def __init__(self, settings, profile, log):
        self.s, self.profile, self.log = settings, profile, log
        self.brain, self.helper = Brain(settings), Helper(settings)

    async def turn(self, session, text, context=None):
        menu = context.menu(True) if context else ""
        tools = None
        if context:
            class Answering(Tools):
                async def run(self, name, arguments):
                    yield {"type": "result", "content": {"status": "shipped on 15 December", "arrives": "18 December",
                                                         "items": ["blue jacket", "wool scarf"], "returnable_until": "8 January"},
                           "error": False}
            tools = Answering(Calls(), "m", context.tools(), 20)

        found_at = []

        async def find_out(what):
            async for event in self.helper.find_out(context, {"find_out": what, "said": text, "earlier": "",
                                                              "local_time": "Thursday 17 December 2026, 11:00", "answer_in": "English"}, tools):
                if event["type"] == "facts":
                    found_at.append(time.perf_counter())
                yield event

        self.log.mark()
        question = self.brain.question(text, ["neutral"], "English")
        started, first, lookup, facts_first, replies, lines = time.perf_counter(), None, None, None, [], []
        async with aclosing(self.brain.passages(question, session, self.profile, [], True, menu, find_out if menu else None)) as made:
            async for item in made:
                now = time.perf_counter() - started
                if isinstance(item, Reply):
                    first = first if first is not None else now
                    if found_at and facts_first is None:
                        facts_first = now  # the first words with the facts
                    replies.append(item)
                    lines.append(item.markup)
                elif item["type"] == "looking_up":
                    lookup = now
                    lines.append(f">> {item['what']}")
                elif item["type"] == "no_lookup":
                    lines.append(">> -")
        session.turns.append(remember(question, lines, session.note))  # as the service keeps it
        reads = self.log.since()
        await self.brain.warm(session, self.profile, menu)  # as the service does after each turn
        return {"first": first, "lookup": lookup, "facts_first": facts_first, "tones": [r.emotion for r in replies],
                "text": " ".join(r.plain for r in replies), "reads": reads}

    async def conversation(self, texts, context=None):
        session, results = Session(10), []
        await self.brain.warm(session, self.profile, context.menu(True) if context else "")
        if context:
            await self.helper.warm(context, Tools(Calls(), "", context.tools(), 20))
        for text in texts:
            results.append(await self.turn(session, text, context))
            print(".", end="", file=sys.stderr, flush=True)
        return results


def median(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 2) if values else None


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8890/v1")
    parser.add_argument("--extra", default='{"chat_template_kwargs": {"enable_thinking": false}, "temperature": 1.0, "top_p": 0.95, "top_k": 64}')
    parser.add_argument("--log")
    parser.add_argument("--profile")
    parser.add_argument("--out", default=str(Path(__file__).with_name("measure_layers.json")))
    parser.add_argument("--only", choices=("all", "lookups"), default="all")
    args = parser.parse_args()
    settings = Settings(llm_url=args.url, llm_model="default", llm_key="", llm_extra=json.loads(args.extra), llm_timeout=180,
                        info_llm_url="", info_llm_extra=None)
    profile = Profile(voices=VOICES)
    if args.profile:
        profile = Profile(**{**profile.model_dump(), **json.loads(Path(args.profile).read_text("utf-8")), "voices": VOICES})
    contexts = Contexts(replace(settings, max_context_chars=10**6))
    small, large = contexts.add(with_handbook(600)), contexts.add(with_handbook(15000))
    run, out = Run(settings, profile, Log(args.log)), {}
    print(f"handbook: small {small.size} characters, large {large.size}", file=sys.stderr)

    for name, context in (("none", None), ("small", small), ("large", large)) if args.only == "all" else ():
        results = await run.conversation(SMALL_TALK, context)
        out[f"small_talk_{name}"] = results
        print(f"\nsmall talk, {name}: first words {median([r['first'] for r in results[1:]])} s (median, after the first turn)",
              file=sys.stderr)

    tools_only = contexts.add(Registration(tools=SHOP.model_dump()["tools"]))
    for name, context, direct in (("large", large, "auto"), ("large_direct", large, "on"), ("tools_only", tools_only, "auto")):
        run.helper.s = replace(run.helper.s, info_direct_results=direct)
        results = await run.conversation(LOOKUPS, context)
        out[f"lookups_{name}"] = results
        print(f"\nlookups, {name}: first words {median([r['first'] for r in results])} s, lookup from "
              f"{median([r['lookup'] for r in results])} s, facts spoken from {median([r['facts_first'] for r in results])} s, "
              f"{sum(r['lookup'] is not None for r in results)} of {len(results)} looked up", file=sys.stderr)
    run.helper.s = replace(run.helper.s, info_direct_results="auto")
    if args.only == "lookups":
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
        return

    for name, context in (("none", None), ("large", large)):
        answers = [await run.turn(Session(0), text, context) for text in SAD]
        out[f"mood_{name}"] = answers
        gentle = sum(a["tones"][0] in GENTLE for a in answers if a["tones"])
        print(f"\nmood, {name}: gentle with {gentle} of {len(SAD)} sad lines", file=sys.stderr)

    answers = await run.conversation(SAD_LOOKUPS, large)
    out["sad_lookups_large"] = answers
    print("\nsad lines that need facts: " + "; ".join(f"{a['tones']}" for a in answers), file=sys.stderr)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    await run.brain.close()
    await run.helper.close()


if __name__ == "__main__":
    asyncio.run(main())
