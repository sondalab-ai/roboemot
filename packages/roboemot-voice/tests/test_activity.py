"""The dashboard's diagram: where each request is, without anything that was said."""

import asyncio
import json
import unittest

from fastapi.testclient import TestClient

from voice_service.activity import LISTENERS, Activity
from voice_service.health import Job

from fakes import SKILLS, FakeModel, make_app
from test_tools import order_helper
from test_layers import voice


def steps(client) -> list[tuple]:
    return [(e["node"], e.get("on")) for e in client.app.state.activity.recent]


class ActivityTest(unittest.TestCase):
    def test_a_lookup_with_a_program_tool(self):
        with TestClient(make_app(FakeModel(voice, order_helper))) as client:
            context = client.post("/v1/context", json=SKILLS).json()["context"]
            with client.stream("POST", "/v1/reply?format=stream", json={"text": "Where is my order 4711?", "language": "English"},
                               headers={"X-Context-Id": context}) as response:
                for line in response.iter_lines():
                    event = json.loads(line) if line else {}
                    if event.get("type") == "tool_call":
                        client.post("/v1/tool-result", json={"request_id": event["request_id"], "call_id": event["call_id"],
                                                             "content": {"status": "shipped"}})
            found = steps(client)
            recent = list(client.app.state.activity.recent)
        self.assertEqual(found[0], ("request", True))
        self.assertEqual(found[-1], ("request", False))
        self.assertEqual(recent[-1]["status"], 200)
        order = [f for f in found if f[0] != "request" and f[1]]
        # The model writes ahead of the voice, so speaking can overlap the rest.
        self.assertEqual([node for node, _ in order if node != "speak"], ["think", "lookup", "tool", "think"])
        self.assertEqual(found.count(("speak", True)), 2)
        tool = next(e for e in recent if e["node"] == "tool" and e["on"] is False)
        self.assertEqual((tool["name"], tool["by"]), ("find_order", "program"))
        self.assertNotIn("error", tool)
        for node in ("think", "lookup", "speak", "tool"):  # everything that started also ended
            self.assertEqual(found.count((node, True)), found.count((node, False)), node)
        everything = json.dumps(recent)
        for private in ("4711", "order 4711", "shipped", "tomorrow", "Where is"):
            self.assertNotIn(private, everything)

    def test_built_in_tool(self):
        def helper(body):
            last = body["messages"][-1]
            if last["role"] == "tool":
                return {"role": "assistant", "content": "It is noon."}
            return {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "clock", "arguments": "{}"}}]}

        with TestClient(make_app(FakeModel(voice, helper), built_in_tools="clock")) as client:
            client.post("/v1/reply?format=stream", json={"text": "What is the status of my order?", "language": "English"})
            tools = [e for e in client.app.state.activity.recent if e["node"] == "tool"]
        self.assertEqual([(e["name"], e["by"], e["on"]) for e in tools], [("clock", "built-in", True), ("clock", "built-in", False)])

    def test_failed_request_ends_too(self):
        with TestClient(make_app(FakeModel())) as client:
            client.post("/v1/reply", json={"text": "Hi", "language": "Klingon"})  # refused before any work
            client.post("/v1/say", json={"text": "Hello there.", "language": "English"})
            found = steps(client)
        self.assertEqual(found, [("request", True), ("speak", True), ("speak", False), ("request", False)])

    def test_stream_starts_with_the_map_and_the_past(self):
        app = make_app(FakeModel(), built_in_tools="clock,calculator")
        with TestClient(app) as client:
            client.post("/v1/say", json={"text": "Hello there.", "language": "English"})
            client.post("/v1/context", json=SKILLS)
            sent = []

            async def read():  # the stream never ends, so read it straight from the app
                queue = asyncio.Queue()
                await queue.put({"type": "http.request", "body": b"", "more_body": False})
                scope = {"type": "http", "method": "GET", "path": "/v1/activity", "raw_path": b"/v1/activity", "query_string": b"",
                         "headers": [(b"host", b"127.0.0.1")], "scheme": "http", "server": ("127.0.0.1", 80),
                         "client": ("127.0.0.1", 1), "root_path": "", "http_version": "1.1", "app": app}
                body = b""

                async def send(message):
                    nonlocal body
                    sent.append(message)
                    body += message.get("body", b"")
                    if body.count(b"\n") >= 5:
                        raise ConnectionError  # as when the dashboard leaves

                try:
                    await app(scope, queue.get, send)
                except ConnectionError:
                    pass
                return [json.loads(line) for line in body.splitlines()]

            lines = client.portal.call(read)
            self.assertEqual(app.state.activity.listeners, set())  # it let go when the dashboard left
        first = lines[0]
        self.assertEqual(first["type"], "map")
        self.assertEqual(first["built_in"], ["calculate", "clock", "convert", "date_math"])
        self.assertEqual((first["programs"], first["program_tools"]), (1, ["find_order"]))
        self.assertTrue(all(line["past"] for line in lines[1:]))
        self.assertEqual([(e["node"], e.get("on")) for e in lines[1:5]],
                         [("request", True), ("speak", True), ("speak", False), ("request", False)])


class LimitTest(unittest.IsolatedAsyncioTestCase):
    async def test_few_dashboards_at_once(self):
        activity = Activity()
        queues = [activity.listen() for _ in range(LISTENERS)]
        self.assertIsNone(activity.listen())
        activity.emit(Job("say"), "speak", True, emotion="calm")
        self.assertTrue(all(q.qsize() == 1 for q in queues))
        activity.leave(queues[0])
        self.assertIsNotNone(activity.listen())


if __name__ == "__main__":
    unittest.main()
