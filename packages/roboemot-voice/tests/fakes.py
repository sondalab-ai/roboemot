"""Stand-ins for the voice and the language model, so tests need neither a graphics card nor a model."""

import inspect
import json
import os
import tempfile
from dataclasses import replace

import httpx
import numpy as np

from voice_service.app import create_app
from voice_service.brain import Brain
from voice_service.config import VOICES, Settings
from voice_service.helper import Helper
from voice_service.speech import Heard

RATE = 24000


class FakeVoice:
    def alive(self):
        return True


class FakeSpeech:
    """Speaks every passage as 0.1 s of a quiet tone. Hears what `heard` says."""
    heard = "Hello"
    language = "English"

    def __init__(self, settings):
        self.rate, self.voices, self.voice, self.waiting = RATE, sorted(set(VOICES.values())), FakeVoice(), 0
        self.spoken = []

    def close(self):
        pass

    def gpu(self):
        return None

    def place(self):
        return "nowhere"

    def hear(self, samples, rate, language):
        return Heard(type(self).heard, language or type(self).language, ["neutral"], [], [])

    listen = hear

    def speak(self, reply, language, profile, hurry=False, check=True):
        self.spoken.append(reply)
        return np.full(RATE // 10, 0.01, np.float32), 1, None

    def thinking(self, language, profile, words, avoid=""):
        return "hum1", np.full(RATE // 20, 0.02, np.float32)

    def sent(self, reply, profile):
        return reply.markup


class FakeModel:
    """An OpenAI-compatible server. `voice(body)` writes layer 1's text, `helper(body)` returns layer 2's message."""

    def __init__(self, voice=None, helper=None):
        self.voice = voice or (lambda body: "[joyful] Hi there!")
        self.helper = helper or (lambda body: {"role": "assistant", "content": "Nothing known."})
        self.bodies, self.helper_bodies = [], []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "default"}]})
        body = json.loads(request.content)
        if not body.get("stream"):
            self.helper_bodies.append(body)
            message = self.helper(body)
            if inspect.isawaitable(message):  # a slow helper, which httpx awaits
                async def later():
                    return httpx.Response(200, json={"choices": [{"message": await message}]})
                return later()
            return httpx.Response(200, json={"choices": [{"message": message}]})
        self.bodies.append(body)
        text = "" if body.get("max_tokens") == 1 else self.voice(body)
        chunks = [text[i:i + 7] for i in range(0, len(text), 7)]
        lines = "".join(f"data: {json.dumps({'choices': [{'delta': {'content': c}}]})}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, content=lines.encode(), headers={"content-type": "text/event-stream"})

    def asked(self) -> list[dict]:
        """Layer 1's requests that wanted an answer, not just warming the cache."""
        return [b for b in self.bodies if b.get("max_tokens") != 1]


def settings(**changes) -> Settings:
    folder = tempfile.mkdtemp(prefix="roboemot-test-")
    base = Settings(profile_file=os.path.join(folder, "profile.json"), llm_url="http://127.0.0.1:9/v1", llm_key="", api_key="",
                    llm_extra={}, info_llm_url="", info_llm_extra=None, persona="You are Neve.", voices=dict(VOICES),
                    built_in_tools="")  # tests that want the built-in tools turn them on
    return replace(base, **changes)


def make_app(model: FakeModel, **changes):
    transport = httpx.MockTransport(model)
    return create_app(settings(**changes), speech_factory=FakeSpeech,
                      brain_factory=lambda s: Brain(s, transport=transport),
                      helper_factory=lambda s: Helper(s, transport=transport))


def events(response) -> list[dict]:
    return [json.loads(line) for line in response.iter_lines() if line]


def voiced(seconds: float, rate: int = 16000) -> bytes:
    """Something a turn finder takes for a voice: a buzzing 150 Hz wave."""
    t = np.arange(int(seconds * rate)) / rate
    wave = 0.3 * np.sign(np.sin(2 * np.pi * 150 * t)) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    return (wave * 32767).astype("<i2").tobytes()


def silence(seconds: float, rate: int = 16000) -> bytes:
    return np.zeros(int(seconds * rate), "<i2").tobytes()


SKILLS = {"skills": [{"name": "orders", "description": "Order status and delivery dates for our shop",
                      "content": "# Orders\nOrders ship within two days."}],
          "tools": [{"type": "function", "function": {"name": "find_order", "description": "Look up one order by its number.",
                                                      "parameters": {"type": "object", "properties": {"number": {"type": "string"}},
                                                                     "required": ["number"]}}}]}
