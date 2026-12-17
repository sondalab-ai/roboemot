"""Stage 3: tools that the program runs itself, over the reply stream and the live connection."""

import json
import time
import unittest

from fastapi.testclient import TestClient

from fakes import SKILLS, FakeModel, FakeSpeech, make_app, silence, voiced
from test_layers import ANSWER, voice


def order_helper(body):
    """Calls find_order once, then answers with what it got."""
    last = body["messages"][-1]
    if last["role"] == "tool":
        return {"role": "assistant", "content": f"Result: {last['content']}"}
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "find_order", "arguments": '{"number": "4711"}'}}]}


def facts_of(model) -> str:
    return json.loads(model.asked()[1]["messages"][-1]["content"])["facts"]


class StreamTest(unittest.TestCase):
    def turn(self, model, answer=None, registration=SKILLS, **changes):
        """One turn over the stream. `answer(event)` gives the tool result to post, or None to post nothing."""
        found = []
        with TestClient(make_app(model, **changes)) as client:
            context = client.post("/v1/context", json=registration).json()["context"]
            with client.stream("POST", "/v1/reply?format=stream", json={"text": "Where is my order 4711?", "language": "English"},
                               headers={"X-Context-Id": context}) as response:
                for line in response.iter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    found.append(event)
                    if event["type"] == "tool_call" and answer and (content := answer(event)) is not None:
                        posted = client.post("/v1/tool-result", json={"request_id": event["request_id"],
                                                                      "call_id": event["call_id"], "content": content})
                        self.assertEqual(posted.status_code, 204)
            self.assertEqual(client.app.state.calls.waiting, {})
        return found

    def test_program_runs_its_tool(self):
        model = FakeModel(voice, order_helper)
        found = self.turn(model, lambda event: {"status": "shipped", "number": event["arguments"]["number"]})
        kinds = [e["type"] for e in found]
        self.assertEqual(kinds, ["start", "passage", "looking_up", "tool_call", "passage", "end"])
        call = found[3]
        self.assertEqual((call["name"], call["arguments"]), ("find_order", {"number": "4711"}))
        self.assertEqual(call["request_id"], found[0]["request_id"])
        self.assertEqual(facts_of(model), 'Result: {"status": "shipped", "number": "4711"}')
        tool_message = model.helper_bodies[-1]["messages"][-1]
        self.assertEqual((tool_message["role"], tool_message["tool_call_id"]), ("tool", "c1"))

    def test_short_results_go_straight_to_the_voice(self):
        model = FakeModel(voice, order_helper)
        tools_only = {"tools": SKILLS["tools"]}
        found = self.turn(model, lambda event: {"status": "shipped"}, tools_only)
        self.assertEqual([e["type"] for e in found], ["start", "passage", "looking_up", "tool_call", "passage", "end"])
        self.assertEqual(facts_of(model), 'find_order: {"status": "shipped"}')
        self.assertEqual(len(model.helper_bodies), 2)  # the warm-up and the tool call, but no write-up
        model = FakeModel(voice, order_helper)
        self.turn(model, lambda event: {"status": "shipped"}, tools_only, info_direct_results="off")
        self.assertEqual(len(model.helper_bodies), 3)

    def test_no_answer_in_time(self):
        model = FakeModel(voice, order_helper)
        found = self.turn(model, None, tool_timeout=0.2)
        self.assertEqual([e["type"] for e in found], ["start", "passage", "looking_up", "tool_call", "tool_cancel", "passage", "end"])
        self.assertIn("did not answer in time", facts_of(model))

    def test_wrong_ids_are_refused(self):
        with TestClient(make_app(FakeModel())) as client:
            answer = client.post("/v1/tool-result", json={"request_id": "x", "call_id": "t_nothing", "content": "?"})
            self.assertEqual(answer.status_code, 404)

    def test_programs_own_agent_as_helper(self):
        model = FakeModel(voice)
        found = self.turn(model, lambda event: "It left the warehouse this morning.", {"helper": "client"})
        call = next(e for e in found if e["type"] == "tool_call")
        self.assertEqual(call["name"], "ask")
        self.assertEqual(call["arguments"]["find_out"], "status of order 4711")
        self.assertEqual(facts_of(model), "It left the warehouse this morning.")
        self.assertEqual(model.helper_bodies, [])  # no model was asked

    def test_thinking_sounds_while_waiting(self):
        def slow(event):
            time.sleep(1.6)  # past HUM_AFTER, but not HUM_AGAIN_AFTER
            return "shipped"

        def only_lookup(body):
            last = json.loads(body["messages"][-1]["content"])
            return ANSWER if "facts" in last else ">> status of order 4711"

        found = self.turn(FakeModel(only_lookup, order_helper), slow)
        self.assertEqual([e["type"] for e in found], ["start", "looking_up", "tool_call", "filler", "passage", "end"])
        # After a spoken reaction, a quick "mmh" would sound acted.
        found = self.turn(FakeModel(voice, order_helper), slow)
        self.assertEqual([e["type"] for e in found], ["start", "passage", "looking_up", "tool_call", "passage", "end"])


class LiveTest(unittest.TestCase):
    def setUp(self):
        FakeSpeech.heard = "Where is my order 4711?"

    def tearDown(self):
        FakeSpeech.heard = "Hello"

    def talk(self, socket):
        socket.send_bytes(voiced(1.2) + silence(1.5))

    def event(self, socket) -> dict:
        """The next event, past sound and state changes."""
        while True:
            message = socket.receive()
            if message.get("text") is not None and (event := json.loads(message["text"]))["type"] != "state":
                return event

    def test_tool_call_over_the_connection(self):
        model = FakeModel(voice, order_helper)
        with TestClient(make_app(model)) as client:
            with client.websocket_connect("/v1/live") as socket:
                socket.send_text(json.dumps({"type": "hello", **SKILLS}))
                ready = socket.receive_json()
                self.assertEqual(ready["type"], "ready")
                self.assertRegex(ready["context"], r"^c_")
                self.talk(socket)
                seen = []
                while "end" not in seen:
                    event = self.event(socket)
                    seen.append(event["type"])
                    if event["type"] == "tool_call":
                        socket.send_text(json.dumps({"type": "tool_result", "call_id": "t_wrong", "content": "?"}))
                        self.assertEqual(self.event(socket)["status"], 404)
                        socket.send_text(json.dumps({"type": "tool_result", "call_id": event["call_id"], "content": "shipped"}))
        # A passage event comes when its sound starts to play, the others at once.
        self.assertEqual(sorted(seen), sorted(["start", "passage", "looking_up", "tool_call", "passage", "end"]))
        self.assertLess(seen.index("looking_up"), seen.index("tool_call"))
        self.assertEqual(seen[-1], "end")
        self.assertEqual(facts_of(model), "Result: shipped")

    def test_registered_context_in_hello(self):
        with TestClient(make_app(FakeModel())) as client:
            context = client.post("/v1/context", json=SKILLS).json()["context"]
            with client.websocket_connect("/v1/live") as socket:
                socket.send_text(json.dumps({"type": "hello", "context": context}))
                self.assertEqual(socket.receive_json()["context"], context)
            with client.websocket_connect("/v1/live") as socket:
                socket.send_text(json.dumps({"type": "hello", "context": "c_" + "1" * 24}))
                self.assertEqual(socket.receive_json()["status"], 404)
            with client.websocket_connect("/v1/live") as socket:
                socket.send_text(json.dumps({"type": "hello", "skills": [{"name": "bad name", "description": "x"}]}))
                error = socket.receive_json()
                self.assertEqual(error["status"], 422)
                self.assertIn("skills", error["detail"])

    def test_interrupting_cancels_the_tool_call(self):
        model = FakeModel(voice, order_helper)
        with TestClient(make_app(model)) as client:
            with client.websocket_connect("/v1/live") as socket:
                socket.send_text(json.dumps({"type": "hello", **SKILLS}))
                socket.receive_json()
                self.talk(socket)
                seen = []
                while "tool_cancel" not in seen:
                    event = self.event(socket)
                    seen.append(event["type"])
                    if event["type"] == "tool_call":
                        call_id = event["call_id"]
                        socket.send_text(json.dumps({"type": "stop"}))
                    if event["type"] == "tool_cancel":
                        self.assertEqual(event["call_id"], call_id)
            self.assertEqual(client.app.state.calls.waiting, {})


if __name__ == "__main__":
    unittest.main()
