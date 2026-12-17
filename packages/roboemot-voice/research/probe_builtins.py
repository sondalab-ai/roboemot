"""Whether the voice uses the built-in clock and calculator, against the real app with a stand-in voice. Text only.

    python research/probe_builtins.py --url http://127.0.0.1:8890/v1 --profile profile.json --repeat 3

No context is registered: the built-in tools (BUILT_IN_TOOLS) are all the voice has. Prints what was looked up and said, and
whether the expected answer is in it."""

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from fastapi.testclient import TestClient  # noqa: E402

TODAY = date.today()
CHRISTMAS = date(TODAY.year if TODAY <= date(TODAY.year, 12, 25) else TODAY.year + 1, 12, 25)
DAYS = (CHRISTMAS - TODAY).days
ITALIAN = "zero uno due tre quattro cinque sei sette otto nove dieci undici dodici tredici quattordici quindici".split()
ENGLISH = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen".split()


def said(number, words):
    return rf"\b{number}\b" + (rf"|\b{words[number]}\b" if number < len(words) else "")


# (question, language, pattern the answer should contain, or None for small talk that needs no lookup)
CASES = [
    ("Quanti giorni mancano a Natale?", "Italian", said(DAYS, ITALIAN)),
    ("How many days until Christmas?", "English", said(DAYS, ENGLISH)),
    ("Quanto fa il 15% di 80?", "Italian", r"\b12\b|dodici"),
    ("What's 18 percent of 245?", "English", r"44[.,]1|forty.four point one"),
    ("A jacket costs 120 euros with 25% off. What do I pay?", "English", r"\b90\b|ninety"),
    ("What day of the week is the first of March 2027?", "English", r"Monday"),
    ("How many kilometres are 10 miles?", "English", r"16[.,]09|sixteen"),
    ("Ciao! Come stai?", "Italian", None),
    ("I'm feeling a bit tired today.", "English", None),
    ("Tell me something nice.", "English", None),
    ("What's your favourite season?", "English", None),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8890/v1")
    parser.add_argument("--extra", default='{"chat_template_kwargs": {"enable_thinking": false}, "temperature": 1.0, "top_p": 0.95, "top_k": 64}')
    parser.add_argument("--profile")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    folder = tempfile.mkdtemp(prefix="probe-builtins-")
    if args.profile:
        shutil.copyfile(args.profile, os.path.join(folder, "profile.json"))  # a copy: the real one is never written
    from fakes import FakeSpeech, events
    from voice_service.app import create_app
    from voice_service.config import Settings
    settings = Settings(llm_url=args.url, llm_model="default", llm_key="", llm_extra=json.loads(args.extra), llm_timeout=180,
                        info_llm_url="", info_llm_extra=None, api_key="", profile_file=os.path.join(folder, "profile.json"),
                        built_in_tools="clock,calculator")
    right = wrong = needless = 0
    with TestClient(create_app(settings, speech_factory=FakeSpeech)) as client:
        for text, language, expected in CASES:
            for n in range(args.repeat):
                with client.stream("POST", "/v1/reply?format=stream", json={"text": text, "language": language},
                                   headers={"X-Session-Id": f"probe-{abs(hash(text))}-{n}"}) as r:
                    found = events(r)
                looked = next((e["what"] for e in found if e["type"] == "looking_up"), None)
                answer = " ".join(e["text"] for e in found if e["type"] == "passage")
                if expected is None:
                    needless += looked is not None
                    mark = "needless" if looked else "ok"
                else:
                    good = looked is not None and re.search(expected, answer, re.I)
                    right, wrong = right + bool(good), wrong + (not good)
                    mark = "ok" if good else "WRONG"
                print(f"{mark:8} {text} | >> {looked} | {answer[:150]}", flush=True)
    print(f"\nright {right} of {right + wrong} that need a tool; {needless} needless lookups in small talk")


if __name__ == "__main__":
    main()
