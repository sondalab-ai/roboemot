"""End to end against a running voice service: time to the first spoken words, with and without a context.

    python research/measure_service.py --url http://127.0.0.1:8101

Registers the shop of measure_layers.py, answers its tool calls as a program would, and prints the times the service reports."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.measure_layers import LOOKUPS, SMALL_TALK, with_handbook  # noqa: E402

ORDER = {"status": "shipped on 15 December", "arrives": "18 December", "items": ["blue jacket", "wool scarf"],
         "returnable_until": "8 January"}


def turn(client, url, text, session, context=None):
    headers = {"X-Session-Id": session, **({"X-Context-Id": context} if context else {})}
    started, found = time.perf_counter(), {"kinds": []}
    with client.stream("POST", f"{url}/v1/reply?format=stream", json={"text": text, "language": "English"}, headers=headers) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            event = json.loads(line)
            found["kinds"].append(event["type"])
            if event["type"] == "passage":
                found.setdefault("passages", []).append(f"[{event['emotion']}] {event['text']}")
            if event["type"] == "tool_call":
                client.post(f"{url}/v1/tool-result", json={"request_id": event["request_id"], "call_id": event["call_id"],
                                                          "content": ORDER}).raise_for_status()
            if event["type"] in ("end", "error"):
                found["seconds"] = event.get("seconds")
                found["detail"] = event.get("detail")
    found["total"] = round(time.perf_counter() - started, 2)
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8101")
    parser.add_argument("--out", default=str(Path(__file__).with_name("measure_service.json")))
    args = parser.parse_args()
    out = {}
    with httpx.Client(timeout=300) as client:
        large = client.post(f"{args.url}/v1/context", json=with_handbook(15000).model_dump()).json()["context"]
        time.sleep(15)  # the helper's warm-up
        for name, context, texts in (("small_talk_none", None, SMALL_TALK), ("small_talk_large", large, SMALL_TALK),
                                     ("lookups_large", large, LOOKUPS)):
            session = f"measure-{name}-{time.time():.0f}"
            out[name] = [turn(client, args.url, text, session, context) for text in texts]
            firsts = [r["seconds"]["first"] for r in out[name][1:] if r.get("seconds") and "first" in r["seconds"]]
            facts = [r["seconds"]["facts"] for r in out[name] if r.get("seconds") and "facts" in r["seconds"]]
            print(f"{name}: first words {statistics.median(firsts):.2f} s (median after the first turn)"
                  + (f", facts spoken from {statistics.median(facts):.2f} s" if facts else ""), flush=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    main()
