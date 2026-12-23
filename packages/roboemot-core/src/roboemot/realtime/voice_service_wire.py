"""The voice service's ``/v1/live`` as the realtime subset the route speaks (SPEC 8, Realtime
speech route; docs/specs/2026-12-18-voice-service-design.md, The codec). Message shapes are
those of ``packages/roboemot-voice/integration/SPEC.md`` section 3.

:class:`VoiceServiceWire` is a pure, stateful codec (``wire.Wire``): no socket, no thread, no
clock, no logging. One instance serves one session; a reconnect starts a new one.

Out (``encode``):

- the first ``session.update`` is ``hello``: the input and play rates (16000 and 24000 when
  the update asks for the native rate), the input transcription's language as the service's
  language name (``it`` is ``Italian``; one the service does not speak is left out), the
  conversation id (``session``), the ``character`` when given, and ``not_for_me`` true. The
  instructions never go (the character takes their place). A later update sends nothing;
- ``session.situation`` is ``situation`` (cut to 4000 characters), only when its text changed;
- before the service's ``ready`` only ``hello`` goes: microphone audio is dropped (never
  counted as sent), and the latest situation and the texts asked for are kept and go right
  before the next message after ``ready``;
- an append is its PCM as one binary message; a commit sends nothing (the service ends the
  turns itself);
- ``conversation.item.create`` text is kept; the next ``response.create`` sends the kept texts
  as one ``text`` (joined by a newline, without ``language``: the ``hello`` fixed it). A
  ``response.create`` with no kept text, with texts over 2000 characters, or on a session
  whose ``hello`` named no language is refused here with a server ``error`` naming its
  ``event_id``. The text then waits for its ``start`` (kind ``text``);
- ``response.cancel`` sends ``stop`` when it names the open response (or none), or names none
  while a text waits: the open response ends here at once (``cancelled``) and what the
  service still says of it is dropped until its ``cut`` or ``end``; every text that waits
  (``stop`` drops them on the service too) ends here as a ``response.created`` and a
  cancelled ``response.done``. A cancel naming another response sends nothing;
- item deletes (which drop a kept text) and truncates are local acks marked ``emulated``.

In (``decode``):

- ``ready`` is ``session.updated`` with the play rate and the service's voice, version,
  features and ``llm_local``;
- ``state`` gives nothing (``hearing`` too: a cough would cut the robot's reply), and
  ``heard`` is kept (the latest only) for the turn's ``start``;
- a spoken ``start`` (no ``kind``) is one new input item: ``speech_started`` (no position),
  ``speech_stopped`` at the milliseconds of sound sent so far, the completed transcript (the
  kept ``heard``'s, with its emotions), and ``response.created``. ``RealtimeInput.claim``
  needs the stop before it judges the answer, so the boundaries come only now;
- ``not_for_me`` is one wordless ``Unknown`` event (``NOT_FOR_ME``): the kept ``heard`` is
  dropped and an open reply goes on;
- ``start`` kind ``text`` is the ``response.created`` of the oldest waiting text; with none
  waiting (or kind ``say``, not asked for by this codec) it and its sound are dropped until
  its ``end`` or ``cut``. A new start while a response is open first ends that one
  cancelled;
- binary messages are the open response's audio deltas (a filler's sound too); ``passage``
  is a reply transcript delta with its ``emotion`` (passages joined by one space);
  ``filler`` gives no event; ``end`` and ``cut`` end the response, completed or cancelled;
- ``error`` with a numeric status is a server error with the status as its code, never its
  ``detail``; it names the newest waiting text's ``response.create`` for 422 and 503 (the
  service refused the text just sent) and the oldest for other statuses, and that text no
  longer waits. One with a null status fails the open response;
- ``tool_call``, ``tool_cancel``, ``looking_up``, ``forgotten``, unknown messages and other
  ignored or dropped frames are counted in ``counts`` (a fixed set of names).

Events keep text and audio out of ``repr`` (``protocol``); so does the codec, also the
character and the conversation id (SPEC 12).
"""

from __future__ import annotations

import base64
import binascii
import json
from collections import Counter
from dataclasses import dataclass, field
from itertools import count
from typing import Any

from roboemot.realtime import protocol

INPUT_RATE_HZ = 16000  # the service's default ``rate`` (SPEC 3)
PLAY_RATE_HZ = 24000  # the service's default ``play_rate`` (SPEC 3)
SITUATION_MAX_CHARS = 4000  # SPEC 3, ``situation``
TEXT_MAX_CHARS = 2000  # SPEC 3, ``text``
# the language names the service takes (SPEC 4, ``language``), by ISO 639-1 code
LANGUAGE_NAMES = {
    "nl": "Dutch",
    "en": "English",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "es": "Spanish",
}
# statuses of a refused ``text`` that was just sent (an invalid one, too many waiting: SPEC 3)
REFUSED_TEXT_STATUSES = (422, 503)
NOT_FOR_ME = "voice_service.not_for_me"  # the ``Unknown`` event of a turn not for the robot
# codes of the errors the codec answers itself to a ``response.create``
NO_TEXT = "no_text"
TEXT_TOO_LONG = "text_too_long"
NO_LANGUAGE = "no_language"
RESPONSE_PREFIX = "vresp_"
OUTPUT_ITEM_PREFIX = "vout_"
INPUT_ITEM_PREFIX = "vitem_"
MALFORMED = "malformed"
COUNTERS = (
    "audio_before_ready",
    "audio_unreadable",
    "updates_ignored",
    "situations_unreadable",
    "items_unsupported",
    "response_options_dropped",
    "texts_refused",
    "cancels_idle",
    "events_unsupported",
    "states",
    "heard_replaced",
    "starts_unrequested",
    "sound_without_response",
    "dropped_after_cancel",
    "passages_without_response",
    "ends_without_response",
    "fillers",
    "tool_calls",
    "tool_cancels",
    "looking_up",
    "forgotten",
    "unknown_messages",
)
# messages counted and ignored, by type: the counter each one moves
IGNORED = {
    "tool_call": "tool_calls",
    "tool_cancel": "tool_cancels",
    "looking_up": "looking_up",
    "forgotten": "forgotten",
}
_WIRES = count(1)  # each codec's number goes into its ids: no id repeats in the next session


class _FrameError(Exception):
    """A field of the wrong type (internal: the frame becomes ``Malformed``)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class _Response:
    """One codec response: its id, its one output item and its passages so far."""

    id: str = field(repr=False)
    item: str = field(repr=False)
    passages: list[str] = field(default_factory=list, repr=False)


class VoiceServiceWire:
    """See the module docstring. ``max_bytes`` caps a frame as the client caps the socket;
    ``session`` is the conversation id ``hello`` carries and ``character`` the robot's
    ``{"persona", "body", "safety"}`` (each left out when None). ``counts`` holds what was
    ignored or dropped."""

    def __init__(
        self,
        max_bytes: int,
        session: str | None = None,
        character: dict[str, Any] | None = None,
    ) -> None:
        self.max_bytes = max_bytes
        self._session = session
        self._character = dict(character) if character is not None else None
        self.counts: Counter[str] = Counter({name: 0 for name in COUNTERS})
        self._ids = f"{next(_WIRES)}_"
        self._responses = count(1)
        self._items = count(1)
        self._hello = False
        self._ready = False
        self._language: str | None = None
        self._rate = INPUT_RATE_HZ
        self._play_rate = PLAY_RATE_HZ
        self._sent_bytes = 0  # microphone PCM sent since ``ready``
        self._situation_sent = ""
        self._situation_pending: str | None = None
        self._texts: list[tuple[str | None, str]] = []  # (item id, text) kept
        self._unsent: list[str] = []  # texts asked for before ``ready``
        self._waiting: list[str | None] = []  # event ids of texts waiting for their start
        self._heard: tuple[str, tuple[str, ...]] | None = None  # (text, emotions)
        self._open: _Response | None = None
        self._dropping = False

    def __repr__(self) -> str:
        return (
            f"VoiceServiceWire(ready={self._ready}, open={self._open is not None}, "
            f"dropping={self._dropping}, waiting={len(self._waiting)})"
        )

    # ----------------------------------------------------------------- encode

    def encode(
        self, event: dict[str, Any]
    ) -> tuple[list[dict[str, Any] | bytes], list[protocol.ServerEvent]]:
        """One client event of the subset as service messages, and the events answered here
        (see the module docstring). The client's ``event_id`` never goes to the service. An
        event outside the subset sends nothing (counted)."""
        handlers = {
            protocol.SESSION_UPDATE: self._session_update,
            protocol.SESSION_SITUATION: self._situation,
            protocol.AUDIO_APPEND: self._append,
            protocol.AUDIO_COMMIT: self._commit,
            protocol.ITEM_CREATE: self._item_create,
            protocol.ITEM_DELETE: self._item_delete,
            protocol.ITEM_TRUNCATE: self._item_truncate,
            protocol.RESPONSE_CREATE: self._response_create,
            protocol.RESPONSE_CANCEL: self._response_cancel,
        }
        handler = handlers.get(event.get("type", ""))
        if handler is None:
            self.counts["events_unsupported"] += 1
            return [], []
        messages, local = handler(event)
        if messages and self._ready:
            messages = self._take_pending() + messages
        return messages, local

    def _session_update(self, event: dict[str, Any]) -> tuple[list, list]:
        """The first update is ``hello``; a later one sends nothing (counted)."""
        if self._hello:
            self.counts["updates_ignored"] += 1
            return [], []
        self._hello = True
        audio = _dict(_dict(event.get("session")).get("audio"))
        audio_in = _dict(audio.get("input"))
        self._rate = _rate(_dict(audio_in.get("format")).get("rate"), INPUT_RATE_HZ)
        self._play_rate = _rate(
            _dict(_dict(audio.get("output")).get("format")).get("rate"), PLAY_RATE_HZ
        )
        self._language = language_name(_dict(audio_in.get("transcription")).get("language"))
        hello: dict[str, Any] = {
            "type": "hello",
            "rate": self._rate,
            "play_rate": self._play_rate,
        }
        if self._language is not None:
            hello["language"] = self._language
        if self._session is not None:
            hello["session"] = self._session
        if self._character is not None:
            hello["character"] = dict(self._character)
        hello["not_for_me"] = True
        return [hello], []

    def _situation(self, event: dict[str, Any]) -> tuple[list, list]:
        """``situation`` when its text changed; before ``ready`` the latest is kept."""
        text = event.get("text")
        if not isinstance(text, str):
            self.counts["situations_unreadable"] += 1
            return [], []
        text = text[:SITUATION_MAX_CHARS]
        current = self._situation_pending
        if text == (current if current is not None else self._situation_sent):
            return [], []
        self._situation_pending = None if text == self._situation_sent else text
        if not self._ready:
            return [], []
        return self._take_pending(), []

    def _append(self, event: dict[str, Any]) -> tuple[list, list]:
        """The PCM as one binary message; dropped before ``ready``."""
        if not self._ready:
            self.counts["audio_before_ready"] += 1
            return [], []
        data = event.get("audio")
        try:
            pcm = base64.b64decode(data, validate=True) if isinstance(data, str) else None
        except (binascii.Error, ValueError):
            pcm = None
        if not pcm or len(pcm) % protocol.PCM_SAMPLE_BYTES:
            self.counts["audio_unreadable"] += 1
            return [], []
        self._sent_bytes += len(pcm)
        return [pcm], []

    def _commit(self, _event: dict[str, Any]) -> tuple[list, list]:
        """Nothing: the service ends the turns."""
        return [], []

    def _item_create(self, event: dict[str, Any]) -> tuple[list, list]:
        """A user text is kept for the next ``response.create``; other items are not taken
        (counted)."""
        item = _dict(event.get("item"))
        content = item.get("content")
        texts = [
            part["text"]
            for part in (content if isinstance(content, list) else [])
            if isinstance(part, dict)
            and part.get("type") == "input_text"
            and isinstance(part.get("text"), str)
        ]
        if item.get("type") != "message" or not texts:
            self.counts["items_unsupported"] += 1
            return [], []
        item_id = item.get("id")
        self._texts.append((item_id if isinstance(item_id, str) else None, "".join(texts)))
        return [], []

    def _item_delete(self, event: dict[str, Any]) -> tuple[list, list]:
        """Acked here; a kept text of that item never goes."""
        item = event.get("item_id")
        if item is not None:
            self._texts = [(i, t) for i, t in self._texts if i != item]
        return [], [protocol.ItemDeleted(protocol.ITEM_DELETED, item, emulated=True)]

    def _item_truncate(self, event: dict[str, Any]) -> tuple[list, list]:
        """Acked here: the service counts what was heard itself."""
        item = event.get("item_id")
        return [], [protocol.ItemTruncated(protocol.ITEM_TRUNCATED, item, emulated=True)]

    def _response_create(self, event: dict[str, Any]) -> tuple[list, list]:
        """The kept texts as one ``text``, or a local refusal naming the event; its
        ``response.created`` comes with the service's ``start``."""
        event_id = event.get("event_id")
        event_id = event_id if isinstance(event_id, str) else None
        if "response" in event:
            self.counts["response_options_dropped"] += 1
        text = "\n".join(t for _, t in self._texts)
        code = None
        if not text:
            code = NO_TEXT
        elif len(text) > TEXT_MAX_CHARS:
            code = TEXT_TOO_LONG
        elif self._language is None:
            code = NO_LANGUAGE
        self._texts.clear()
        if code is not None:
            self.counts["texts_refused"] += 1
            return [], [protocol.ServerError(protocol.ERROR, code, event_id)]
        self._waiting.append(event_id)
        if not self._ready:
            self._unsent.append(text)
            return [], []
        return [{"type": "text", "text": text}], []

    def _response_cancel(self, event: dict[str, Any]) -> tuple[list, list]:
        """``stop`` for the open response (named or not) or, naming none, for the texts that
        wait; both end here at once (see the module docstring)."""
        rid = event.get("response_id")
        resp = self._open
        if resp is not None and (not rid or rid == resp.id):
            local: list[protocol.ServerEvent] = [self._done(resp, "cancelled")]
            self._dropping = True
        elif not rid and self._waiting:
            local = []
        else:
            self.counts["cancels_idle"] += 1
            return [], []
        for _ in self._waiting:  # ``stop`` drops every text that waits
            dropped = self._new_response()
            local += [
                protocol.ResponseCreated(protocol.RESPONSE_CREATED, dropped.id),
                protocol.ResponseDone(protocol.RESPONSE_DONE, dropped.id, "cancelled"),
            ]
        self._waiting.clear()
        self._unsent.clear()
        return ([{"type": "stop"}] if self._ready else []), local

    def _take_pending(self) -> list[dict[str, Any] | bytes]:
        """What waited for ``ready``: the latest situation, then the texts asked for."""
        out: list[dict[str, Any] | bytes] = []
        if self._situation_pending is not None:
            self._situation_sent, self._situation_pending = self._situation_pending, None
            out.append({"type": "situation", "text": self._situation_sent})
        out += [{"type": "text", "text": text} for text in self._unsent]
        self._unsent.clear()
        return out

    def _new_response(self) -> _Response:
        n = f"{self._ids}{next(self._responses)}"
        return _Response(f"{RESPONSE_PREFIX}{n}", f"{OUTPUT_ITEM_PREFIX}{n}")

    # ----------------------------------------------------------------- decode

    def decode(self, frame: str | bytes) -> list[protocol.ServerEvent]:
        """One service message as subset events: a binary one is reply sound, a text one an
        event. A bad one is ``Malformed`` (a short reason) and leaves the codec as it was."""
        if isinstance(frame, bytes | bytearray | memoryview):
            return self._sound(bytes(frame))
        if len(frame) > self.max_bytes or len(frame.encode("utf-8", "surrogatepass")) > (
            self.max_bytes
        ):
            return [protocol.Malformed(MALFORMED, "oversize")]
        try:
            data = json.loads(frame)
        except (ValueError, RecursionError):
            return [protocol.Malformed(MALFORMED, "json")]
        if not isinstance(data, dict):
            return [protocol.Malformed(MALFORMED, "shape")]
        kind = data.get("type")
        if not isinstance(kind, str):
            return [protocol.Malformed(MALFORMED, "type")]
        try:
            return self._event(kind, data)
        except _FrameError as bad:
            return [protocol.Malformed(MALFORMED, bad.reason)]

    def _event(self, kind: str, data: dict[str, Any]) -> list[protocol.ServerEvent]:
        """One text event; every field is read before the state changes."""
        if kind == "ready":
            return [self._ready_event(data)]
        if kind == "state":
            self.counts["states"] += 1
            return []
        if kind == "heard":
            emotions = _strings(data.get("emotions"))
            text = _text(data, "text")
            if self._heard is not None:
                self.counts["heard_replaced"] += 1
            self._heard = (text, emotions)
            return []
        if kind == "not_for_me":
            self._heard = None
            return [protocol.Unknown(NOT_FOR_ME)]
        if kind == "start":
            return self._start(data)
        if kind == "filler":
            self.counts["fillers"] += 1
            return []
        if kind == "passage":
            return self._passage(_text(data, "text"), _opt_text(data, "emotion"))
        if kind in ("end", "cut"):
            return self._end("completed" if kind == "end" else "cancelled")
        if kind == "error":
            return self._error(data.get("status"))
        if kind in IGNORED:
            self.counts[IGNORED[kind]] += 1
            return []
        self.counts["unknown_messages"] += 1
        return []

    def _ready_event(self, data: dict[str, Any]) -> protocol.SessionEvent:
        """``ready``: the play rate (the service's, else ``hello``'s) and its facts."""
        play = data.get("play_rate")
        valid = isinstance(play, int) and not isinstance(play, bool) and play > 0
        voice, version = data.get("voice"), data.get("version")
        self._ready = True
        return protocol.SessionEvent(
            protocol.SESSION_UPDATED,
            play if valid else self._play_rate,
            None,
            voice if isinstance(voice, str) else None,
            version if isinstance(version, str) else None,
            _strings(data.get("features")),
            data.get("llm_local") is True,
        )

    def _start(self, data: dict[str, Any]) -> list[protocol.ServerEvent]:
        """A spoken turn's input events and its response; a text's response; anything else
        dropped with its sound."""
        kind = data.get("kind")
        given = data.get("input")
        given = given if isinstance(given, dict) else {}
        if kind is None:
            heard = self._heard
            if heard is None:
                text = given.get("text")
                heard = (text if isinstance(text, str) else "", _strings(given.get("emotions")))
            out = self._close_open()
            item = f"{INPUT_ITEM_PREFIX}{self._ids}{next(self._items)}"
            ms = self._sent_bytes * 1000 // (protocol.PCM_SAMPLE_BYTES * self._rate)
            out += [
                protocol.SpeechBoundary(protocol.SPEECH_STARTED, item, None),
                protocol.SpeechBoundary(protocol.SPEECH_STOPPED, item, ms),
                protocol.InputTranscript(
                    protocol.TRANSCRIPTION_COMPLETED, item, heard[0], True, heard[1]
                ),
            ]
            self._heard = None
            return out + self._open_response()
        if kind == "text" and self._waiting:
            self._waiting.pop(0)
            return self._close_open() + self._open_response()
        self.counts["starts_unrequested"] += 1
        out = self._close_open()
        self._dropping = True
        return out

    def _close_open(self) -> list[protocol.ServerEvent]:
        """A response still open when the next starts ends cancelled."""
        self._dropping = False
        resp = self._open
        return [] if resp is None else self._finish(resp, "cancelled")

    def _open_response(self) -> list[protocol.ServerEvent]:
        self._open = self._new_response()
        return [protocol.ResponseCreated(protocol.RESPONSE_CREATED, self._open.id)]

    def _sound(self, pcm: bytes) -> list[protocol.ServerEvent]:
        if len(pcm) > self.max_bytes:
            return [protocol.Malformed(MALFORMED, "oversize")]
        if len(pcm) % protocol.PCM_SAMPLE_BYTES:
            return [protocol.Malformed(MALFORMED, "odd_pcm")]
        resp = self._target("sound_without_response")
        if resp is None:
            return []
        return [protocol.AudioDelta(protocol.AUDIO_DELTA, resp.id, resp.item, pcm)]

    def _passage(self, text: str, emotion: str | None) -> list[protocol.ServerEvent]:
        resp = self._target("passages_without_response")
        if resp is None:
            return []
        delta = f" {text}" if resp.passages else text
        resp.passages.append(text)
        return [
            protocol.ReplyTranscript(
                protocol.REPLY_TRANSCRIPT_DELTA, resp.id, resp.item, delta, False, emotion
            )
        ]

    def _target(self, counter: str) -> _Response | None:
        """The response service output belongs to; None drops it (counted)."""
        if self._dropping:
            self.counts["dropped_after_cancel"] += 1
            return None
        if self._open is None:
            self.counts[counter] += 1
        return self._open

    def _end(self, status: str) -> list[protocol.ServerEvent]:
        """``end`` or ``cut``: the open response ends; one dropped stops being dropped."""
        if self._dropping:
            self._dropping = False
            self.counts["dropped_after_cancel"] += 1
            return []
        resp = self._open
        if resp is None:
            self.counts["ends_without_response"] += 1
            return []
        return self._finish(resp, status)

    def _error(self, status: Any) -> list[protocol.ServerEvent]:
        """A numeric status is the code, about the waiting text it refused (module
        docstring); a null one fails the open response."""
        if status is None:
            resp = self._open
            if resp is not None:
                return self._finish(resp, "failed")
            return [protocol.ServerError(protocol.ERROR, None, None)]
        if isinstance(status, bool) or not isinstance(status, int):
            raise _FrameError("field")
        about = None
        if self._waiting:
            about = self._waiting.pop(-1 if status in REFUSED_TEXT_STATUSES else 0)
        return [protocol.ServerError(protocol.ERROR, str(status), about)]

    def _finish(self, resp: _Response, status: str) -> list[protocol.ServerEvent]:
        """The end of the response's output item and its one ``response.done``."""
        return [
            protocol.ReplyTranscript(
                protocol.REPLY_TRANSCRIPT_DONE,
                resp.id,
                resp.item,
                " ".join(resp.passages),
                True,
            ),
            protocol.AudioDone(protocol.AUDIO_DONE, resp.id, resp.item),
            self._done(resp, status),
        ]

    def _done(self, resp: _Response, status: str) -> protocol.ResponseDone:
        """The response's ``response.done`` (the service reports no tokens: None)."""
        if self._open is resp:
            self._open = None
        return protocol.ResponseDone(protocol.RESPONSE_DONE, resp.id, status)


# --------------------------------------------------------------------------- helpers


def language_name(code: Any) -> str | None:
    """The service's name for a transcription language code (``it`` or ``it-IT`` is
    ``Italian``); None when absent or not one the service speaks."""
    if not isinstance(code, str):
        return None
    base = code.strip().lower().replace("_", "-").split("-", 1)[0]
    return LANGUAGE_NAMES.get(base)


def _rate(value: Any, default: int) -> int:
    ok = isinstance(value, int) and not isinstance(value, bool) and value > 0
    return value if ok else default


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _text(data: dict[str, Any], key: str) -> str:
    value = data.get(key, "")
    if not isinstance(value, str):
        raise _FrameError("field")
    return value


def _opt_text(data: dict[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is not None and not isinstance(value, str):
        raise _FrameError("field")
    return value


def _strings(value: Any) -> tuple[str, ...]:
    """The strings of a list (others skipped); empty for anything else."""
    if not isinstance(value, list):
        return ()
    return tuple(v for v in value if isinstance(v, str))
