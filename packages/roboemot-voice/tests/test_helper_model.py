"""A helper model that the program chooses itself (helper_model), such as one it runs on its own side."""

import json
import logging
import unittest

import httpx
from fastapi.testclient import TestClient
from pydantic import ValidationError

from voice_service.context import Contexts, Registration

from fakes import SKILLS, FakeModel, events, make_app, settings
from test_layers import voice

THEIRS = {"url": "https://llm.example.com/v1/", "model": "their-model", "api_key": "their-secret-key", "extra": {"temperature": 0.1}}


class Recording(FakeModel):
    """Also notes where each helper request went and with which key."""

    def __init__(self, *args):
        super().__init__(*args)
        self.sent = []

    def __call__(self, request: httpx.Request):
        if not json.loads(request.content or b"{}").get("stream") and not request.url.path.endswith("/models"):
            self.sent.append((str(request.url), request.headers.get("authorization")))
        return super().__call__(request)


def with_model(**changes):
    return {**SKILLS, "helper_model": {**THEIRS, **changes}}


class HelperModelTest(unittest.TestCase):
    def turn(self, model, registration, **changes):
        with TestClient(make_app(model, llm_key="service-secret", info_direct_results="off", **changes)) as client:
            answer = client.post("/v1/context", json=registration)
            self.assertEqual(answer.status_code, 200, answer.text)
            self.assertNotIn("their-secret-key", answer.text)
            headers = {"X-Context-Id": answer.json()["context"], "X-Session-Id": "s1"}
            with client.stream("POST", "/v1/reply?format=stream", json={"text": "Where is my order 4711?", "language": "English"},
                               headers=headers) as r:
                return events(r)

    def test_lookups_go_to_the_programs_model_with_its_key(self):
        model = Recording(voice, lambda body: {"role": "assistant", "content": "Order 4711: shipped."})
        with self.assertLogs("voice_service", level="DEBUG") as logs:
            logging.getLogger("voice_service").debug("start")  # assertLogs needs at least one record
            found = self.turn(model, with_model())
        self.assertIn("looking_up", [e["type"] for e in found])
        self.assertEqual(model.sent, [("https://llm.example.com/v1/chat/completions", "Bearer their-secret-key")])
        body = model.helper_bodies[-1]
        self.assertEqual((body["model"], body["temperature"]), ("their-model", 0.1))
        self.assertNotIn("their-secret-key", "\n".join(logs.output))

    def test_the_services_key_never_goes_there(self):
        model = Recording(voice, lambda body: {"role": "assistant", "content": "Order 4711: shipped."})
        self.turn(model, with_model(api_key=None))
        self.assertEqual(model.sent, [("https://llm.example.com/v1/chat/completions", None)])

    def test_no_warm_up_for_a_remote_model(self):
        model = Recording(voice)
        with TestClient(make_app(model)) as client:
            self.assertEqual(client.post("/v1/context", json=with_model()).status_code, 200)
        self.assertEqual(model.sent, [])

    def test_only_allowed_addresses(self):
        with TestClient(make_app(FakeModel(), helper_model_urls="https://llm.example.com/*")) as client:
            self.assertEqual(client.post("/v1/context", json=with_model()).status_code, 200)
            refused = client.post("/v1/context", json=with_model(url="http://10.0.0.5:8000/v1"))
            self.assertEqual(refused.status_code, 403)
            self.assertIn("HELPER_MODEL_URLS", refused.text)
        with TestClient(make_app(FakeModel(), helper_model_urls="")) as client:
            self.assertEqual(client.post("/v1/context", json=with_model()).status_code, 403)
        with TestClient(make_app(FakeModel())) as client:  # by default: any https address, no plain http
            self.assertEqual(client.post("/v1/context", json=with_model(url="http://llm.example.com/v1")).status_code, 403)

    def test_another_key_is_another_context(self):
        contexts = Contexts(settings())
        first, second = contexts.add(Registration(**with_model())), contexts.add(Registration(**with_model(api_key="other")))
        self.assertNotEqual(first.id, second.id)
        self.assertEqual(first.id, contexts.add(Registration(**with_model())).id)
        self.assertNotIn("their-secret-key", repr(first.r))

    def test_refuses_what_it_cannot_use(self):
        for bad in (with_model(url="ftp://x/v1"), with_model(url="https://user:pw@x/v1"), with_model(extra={"messages": []}),
                    with_model(extra={"stream": True}), {**with_model(), "helper": "client"}):
            with self.assertRaises(ValidationError):
                Registration(**bad)

    def test_live_hello_can_name_it(self):
        model = Recording(voice)
        with TestClient(make_app(model)) as client:
            with client.websocket_connect("/v1/live") as socket:
                socket.send_text(json.dumps({"type": "hello", **with_model()}))
                ready = socket.receive_json()
                self.assertEqual(ready["type"], "ready")
                self.assertTrue(ready["context"].startswith("c_"))


if __name__ == "__main__":
    unittest.main()
