"""A complete client for the voice service. Copy it into your project. Needs only httpx. See SPEC.md."""

import asyncio
import base64
import json
import os
import struct
from collections.abc import AsyncIterator

import httpx

# Connecting is quick. Between two lines of a reply the service may think and wait for its turn.
TIMEOUT = httpx.Timeout(150, connect=5)


class VoiceError(Exception):
    """`status` is the HTTP status, or None when a reply broke off after it had started."""

    def __init__(self, status: int | None, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


class VoiceService:
    def __init__(self, url: str = "http://127.0.0.1:8100", key: str | None = None, **options):
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.http = httpx.AsyncClient(base_url=url, headers=headers, timeout=TIMEOUT, **options)

    async def close(self):
        await self.http.aclose()

    def converse(self, audio: bytes | AsyncIterator[bytes], session: str | None = None, heard: int | None = None,
                 language: str | None = None) -> AsyncIterator[dict]:
        """Speech in, events out. `audio` is a whole file, or pieces of one that is still being recorded."""
        headers = {"X-Session-Id": session} if session else {}
        if heard is not None:
            headers["X-Heard"] = str(heard)
        params = {"format": "stream", **({"language": language} if language else {})}
        return self._events("/v1/converse", params=params, headers=headers, content=audio)

    def say(self, text: str, language: str, emotion: str = "mundane") -> AsyncIterator[dict]:
        return self._events("/v1/say", params={"format": "stream"},
                            json={"text": text, "language": language, "emotion": emotion})

    async def listen(self, audio: bytes, language: str | None = None) -> dict | None:
        """What was said, or None when there was no speech."""
        r = await self.http.post("/v1/listen", params={"language": language} if language else {}, content=audio)
        if r.status_code == 422:
            return None
        check(r)
        return r.json()

    async def _events(self, path: str, **request) -> AsyncIterator[dict]:
        """Events with their sound as WAV bytes under "audio". Stop early with `aclose()`: that also stops the service."""
        async with self.http.stream("POST", path, **request) as r:
            if r.status_code != 200:
                await r.aread()
                check(r)
            async for line in r.aiter_lines():
                event = json.loads(line)
                if event["type"] == "error":
                    raise VoiceError(None, event["detail"])
                if sound := event.pop("audio_wav_base64", None):
                    event["audio"] = base64.b64decode(sound)
                yield event
                if event["type"] == "end":
                    return
        raise VoiceError(None, "The connection was lost during the reply.")


def check(r: httpx.Response):
    if r.status_code == 200:
        return
    try:
        detail = r.json()["detail"]  # text, or a list when a value has the wrong form
    except (ValueError, KeyError, TypeError):
        detail = r.text or r.reason_phrase
    raise VoiceError(r.status_code, detail if isinstance(detail, str) else json.dumps(detail))


def wav_header(rate: int, size: int = 0xFFFFFFFF) -> bytes:
    """The start of a mono 16-bit WAV. Leave `size` (bytes of sound) out when it is not known yet."""
    return (b"RIFF" + struct.pack("<I", min(size + 36, 0xFFFFFFFF)) + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", size))


async def live_wav(pieces: AsyncIterator[bytes], rate: int) -> AsyncIterator[bytes]:
    """Turn raw mono 16-bit little-endian sound that is still being recorded into an upload."""
    yield wav_header(rate)
    async for piece in pieces:
        yield piece


def pcm(wav: bytes) -> tuple[bytes, int]:
    """(raw mono 16-bit sound, sample rate) of a passage."""
    rate, at = struct.unpack_from("<I", wav, 24)[0], 12
    while wav[at:at + 4] != b"data":
        at += 8 + struct.unpack_from("<I", wav, at + 4)[0]
    return wav[at + 8:at + 8 + struct.unpack_from("<I", wav, at + 4)[0]], rate


def passages_heard(lengths: list[float], played: float) -> int:
    """The value for X-Heard: how many passages were played at least half. All in seconds, without the filler."""
    count = start = 0
    for length in lengths:
        if played < start + length / 2:
            break
        start, count = start + length, count + 1
    return count


async def main(question: str, answer: str):
    """Ask with a recording and save the reply."""
    service = VoiceService(os.environ.get("VOICE_URL", "http://127.0.0.1:8100"), os.environ.get("VOICE_API_KEY"))
    sound, rate = b"", 24000
    with open(question, "rb") as f:
        audio = f.read()
    try:
        async for event in service.converse(audio):
            if event["type"] == "start":
                print(f"{event['language']}: {event['input']['text']}")
            elif event["type"] == "passage":
                print(f"  [{event['emotion']}] {event['text']}")
                part, rate = pcm(event["audio"])
                sound += part
    finally:
        await service.close()
    with open(answer, "wb") as f:
        f.write(wav_header(rate, len(sound)) + sound)


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        sys.exit("Usage: python voice_client.py question.wav answer.wav")
    try:
        asyncio.run(main(*sys.argv[1:]))
    except (VoiceError, httpx.TransportError) as exc:
        sys.exit(f"It did not work: {exc}")
