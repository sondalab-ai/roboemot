"""The voice service's ``/v1/live`` as the realtime subset the route speaks (SPEC 8, Realtime
speech route; docs/specs/2026-12-18-voice-service-design.md, The codec). Message shapes are
those of ``packages/roboemot-voice/integration/SPEC.md`` section 3.

:class:`VoiceServiceWire` is a pure, stateful codec (``wire.Wire``): no socket, no thread, no
clock, no logging. One instance serves one session; a reconnect starts a new one.

Out (``encode``):

- the first ``session.update`` is ``hello``: the input and play rates (16000 and 24000 when
  the update asks for the native rate), the input transcription's language as the service's
  language name (``it`` is ``Italian``; one the service does not speak is left out), the
  conversation id (``session``), the ``character`` when given, the update's function tools
  as nested ``{"type": "function", "function": {name, description, parameters}}`` under
  ``tools``, the constructor's skill packs under ``skills`` (an empty list is left out), and
  ``not_for_me`` true. Each tool or skill that breaks a rule of the service's
  ``Registration`` is left out and counted: more than 32 of either, a bad name, a name used
  twice across tools and skills, a skill description outside 1 to 200 characters, a tool
  description over 1000, a chat template marker, or no room left in the size (the skill
  content lengths plus the length of the JSON of the nested tools, at most 16000). Tools are
  taken first, then skills, in order; a later smaller entry can still go. The instructions
  never go (the character takes their place). A later update sends nothing;
- ``session.situation`` is ``situation`` (cut to 4000 characters), only when its text changed;
- before the service's ``ready`` only ``hello`` goes: microphone audio is dropped (never
  counted as sent), and a forget (several as one), the latest situation and the texts and
  says asked for (in order) are kept and go right before the next message after ``ready``,
  in that order;
- an append is its PCM as one binary message; a commit sends nothing (the service ends the
  turns itself);
- ``conversation.item.create`` text is kept; the next ``response.create`` sends the kept texts
  as one ``text`` (joined by a newline, without ``language``: the ``hello`` fixed it). A
  ``response.create`` with no kept text, with texts over 2000 characters, or on a session
  whose ``hello`` named no language is refused here with a server ``error`` naming its
  ``event_id``. The text then waits for its ``start`` (kind ``text``). A ``response.create``
  with kept text drops a continuation (see ``tool_call``): what the service still says of
  that reply is dropped until its ``end`` or ``cut``;
- ``response.create`` with ``say`` sends ``say`` with exactly the line's ``text`` and its
  ``emotion`` when given (never ``language``). A blank line (``no_text``), one over 6000
  characters (``text_too_long``) or a session with no language (``no_language``) is refused
  here as above. A say leaves the kept texts, a continuation and a pending cancelled answer
  as they were; it waits for its ``start`` (kind ``say``). Texts and says wait in one list,
  in the order asked;
- ``session.forget`` sends ``forget``. Here at once: the open response ends cancelled,
  every waiting text and say ends as a ``response.created`` and a cancelled
  ``response.done``, the kept texts, ``heard``, situation (the same one goes again after)
  and calls are dropped (a late tool result sends nothing, counted), and a continuation is
  dropped (one ``response.create`` then gives ``response.created`` and a cancelled
  ``response.done``). What is asked for after it goes at once; sends ``tool_result`` at once
  (``call_id``, the output as ``content`` cut to 16000 characters); one for an unknown,
  answered, cancelled or stopped call sends nothing (counted);
- ``response.create`` with no kept text while a continuation exists sends nothing: it gives
  ``response.created`` and what the continuation holds, up to and with its first
  ``response.done``. When nothing has been held yet the response stays open and what the
  service says next goes to it directly; what is held after that ``response.done`` (after
  another call) waits for the next ``response.create``. When the continuation was cut, or a
  ``response.cancel`` dropped it before the route asked, one ``response.create`` gives
  ``response.created`` and a cancelled ``response.done``, with no error (a dropped reply
  that then ends with ``end``, not ``cut``, leaves nothing to answer). A new ``start`` drops
  it with nothing to answer;
- ``response.cancel`` sends ``stop`` when it names the open response (or none), names none
  or the response its call ended while a continuation waits, or names none while a text or
  say waits: the open response ends here at once (``cancelled``) and what the service still
  says of it is dropped until its ``cut`` or ``end``; a continuation is dropped with its
  calls (the old reply's later messages are dropped until its ``end`` or ``cut``); every
  text and say that waits (``stop`` drops them on the service too) ends here as a
  ``response.created`` and a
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
- ``start`` kind ``text`` or ``say`` is the ``response.created`` of the oldest waiting entry
  of that kind; the older entries of the other kind (the service dropped them) end first as
  a ``response.created`` and a cancelled ``response.done``. With none of that kind waiting
  it and its sound are dropped until its ``end`` or ``cut``. A new start while a response is
  open first ends that one cancelled. Any new start drops a continuation and what it held
  (no held sound of the old reply reaches the route); after one of kind ``text`` or ``say``
  the next empty ``response.create`` gives ``response.created`` and a cancelled
  ``response.done`` once;
- binary messages are the open response's audio deltas (a filler's sound too); ``passage``
  is a reply transcript delta with its ``emotion`` (passages joined by one space);
  ``filler`` gives no event; ``end`` and ``cut`` end the response, completed or cancelled;
- ``tool_call`` for the open response ends its output (final transcript, audio done), then
  gives one ``FunctionCall`` (the arguments as JSON text, its own item id) and
  ``response.done`` completed. The service keeps its reply open across the call, so what it
  says next (sound, passages, ``end``, a null-status ``error``, another ``tool_call``) is the
  continuation: held in order until the route's next ``response.create``. A ``cut`` of the
  continuation drops what it held. A ``tool_call`` for a dropped reply or with no open
  response gives nothing (counted); ``tool_cancel`` gives nothing and the call is forgotten;
- ``error`` with a numeric status is a server error with the status as its code, never its
  ``detail``; it names the newest waiting text's ``response.create`` for 422 and 503 (the
  service refused the text just sent) and the oldest for other statuses, and that text no
  longer waits (a waiting say counts as a waiting text). A 404 (a tool result nobody waits
  for) gives nothing (counted) and leaves the waiting texts. One with a null status fails
  the open response;
- from the send of ``forget`` until its ``forgotten`` every service message but ``ready``
  is dropped and counted (with two forgets in flight, until the second ``forgotten``); a
  malformed frame is still ``Malformed``. The ``forgotten`` that ends the last forget is one
  wordless ``Unknown`` event (``FORGOTTEN``); one nobody asked for gives nothing (counted).
  The ``speech_stopped`` milliseconds still count all sound sent since ``ready``;
- ``looking_up``, unknown messages and other ignored or dropped frames are counted in
  ``counts`` (a fixed set of names).

Events keep text and audio out of ``repr`` (``protocol``); so does the codec, also the
character, the skills, the lines said and the conversation id (SPEC 12).
"""

from __future__ import annotations

import base64
import binascii
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import count
from typing import Any

from roboemot.realtime import protocol

INPUT_RATE_HZ = 16000  # the service's default ``rate`` (integration/SPEC.md section 3)
PLAY_RATE_HZ = 24000  # the service's default ``play_rate`` (integration/SPEC.md section 3)
SITUATION_MAX_CHARS = 4000  # integration/SPEC.md section 3, ``situation``
# the service's ``Character`` limits (integration/SPEC.md section 3, ``character``): a persona
# of 1 to 4000 characters, a body and a safety block of at most 2000 and 4000
# (``llm.prompt.service_character`` builds the character to fit them)
PERSONA_MAX_CHARS = 4000
BODY_MAX_CHARS = 2000
SAFETY_MAX_CHARS = 4000
TEXT_MAX_CHARS = 2000  # integration/SPEC.md section 3, ``text``
SAY_MAX_CHARS = 6000  # integration/SPEC.md section 3, ``say``
TOOL_RESULT_MAX_CHARS = 16000  # the ``content`` of a ``tool_result`` (cut here)
# the service's ``Registration`` rules for the skills and tools of ``hello``
# (integration/SPEC.md section 11; voice_service/context.py)
MAX_ENTRIES = 32  # skills, and tools, each
ENTRY_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SKILL_DESCRIPTION_MAX_CHARS = 200
TOOL_DESCRIPTION_MAX_CHARS = 1000
REGISTRATION_MAX_SIZE = 16000  # skill content lengths plus the JSON of the nested tools
# markers that end a turn in common chat templates (the service refuses them)
MARKERS = re.compile(
    r"<\|[a-z_]+\|?>|<[a-z_]+\|>|<(?:start|end)_of_turn>|\[/?INST\]|<</?SYS>>", re.I
)
NOT_FOUND = 404  # a tool result nobody waits for (or an expired context): no event
# the language names the service takes (integration/SPEC.md section 4, ``language``), by ISO
# 639-1 code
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
# statuses of a refused ``text`` that was just sent (an invalid one, too many waiting:
# integration/SPEC.md section 3)
REFUSED_TEXT_STATUSES = (422, 503)
NOT_FOR_ME = "voice_service.not_for_me"  # the ``Unknown`` event of a turn not for the robot
FORGOTTEN = "voice_service.forgotten"  # the ``Unknown`` event of the last ``forgotten``
FORGET = {"type": "forget"}  # the service message of ``session.forget``
CONVERSATION_ID_BYTES = 16  # a random conversation id (``session`` of ``hello``): 32 hex chars
# the kinds of a waiting entry (a ``start``'s ``kind``)
TEXT = "text"
SAY = "say"
# codes of the errors the codec answers itself to a ``response.create``
NO_TEXT = "no_text"
TEXT_TOO_LONG = "text_too_long"
NO_LANGUAGE = "no_language"
RESPONSE_PREFIX = "vresp_"
OUTPUT_ITEM_PREFIX = "vout_"
INPUT_ITEM_PREFIX = "vitem_"
CALL_ITEM_PREFIX = "vcall_"
MALFORMED = "malformed"
COUNTERS = (
    "audio_before_ready",
    "audio_unreadable",
    "updates_ignored",
    "situations_unreadable",
    "items_unsupported",
    "response_options_dropped",
    "texts_refused",
    "says_refused",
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
    "tools_left_out",
    "skills_left_out",
    "tool_calls",
    "tool_cancels",
    "results_dropped",
    "not_found_errors",
    "looking_up",
    "forgotten",
    "dropped_while_forgetting",
    "unknown_messages",
)
# messages counted and ignored, by type: the counter each one moves
IGNORED = {
    "looking_up": "looking_up",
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


@dataclass
class _Continuation:
    """What the service says of its reply after a ``tool_call`` ended the route's response:
    held (in order) until the route asks with ``response.create``. ``after`` is the id of the
    response the call ended; ``live`` while the service's reply goes on. Held items:
    ``("sound", pcm)``, ``("passage", text, emotion)``, ``("end", status)`` and
    ``("call", call_id, name, arguments)``."""

    after: str = field(repr=False)
    held: list[tuple[Any, ...]] = field(default_factory=list, repr=False)
    live: bool = True


class VoiceServiceWire:
    """See the module docstring. ``max_bytes`` caps a frame as the client caps the socket;
    ``session`` is the conversation id ``hello`` carries, ``character`` the robot's
    ``{"persona", "body", "safety"}`` (each left out when None) and ``skills`` the skill packs
    (``{"name", "description", "content"}`` each) that ``hello`` carries. ``counts`` holds
    what was ignored or dropped."""

    def __init__(
        self,
        max_bytes: int,
        session: str | None = None,
        character: dict[str, Any] | None = None,
        skills: list[dict[str, Any]] | None = None,
    ) -> None:
        self.max_bytes = max_bytes
        self._session = session
        self._character = dict(character) if character is not None else None
        self._skills = list(skills) if skills else []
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
        self._unsent: list[dict[str, Any]] = []  # texts and says asked for before ``ready``
        # (kind, event id) of the texts and says waiting for their start, oldest first
        self._waiting: list[tuple[str, str | None]] = []
        self._forget_pending = False  # a forget asked for before ``ready``
        self._forgetting = 0  # forgets sent whose ``forgotten`` has not come yet
        self._heard: tuple[str, tuple[str, ...]] | None = None  # (text, emotions)
        self._open: _Response | None = None
        self._dropping = False
        self._calls: set[str] = set()  # call ids the service waits a result for
        self._cont: _Continuation | None = None
        self._cont_cancelled = False  # the next empty ``response.create`` ends cancelled
        self._stopped = False  # a cancel dropped a live continuation: waiting for its end

    def __repr__(self) -> str:
        return (
            f"VoiceServiceWire(ready={self._ready}, open={self._open is not None}, "
            f"dropping={self._dropping}, waiting={len(self._waiting)}, "
            f"continuation={self._cont is not None}, forgetting={self._forgetting})"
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
            protocol.SESSION_FORGET: self._forget,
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
        tools, skills = self._registration(_dict(event.get("session")).get("tools"))
        if tools:
            hello["tools"] = tools
        if skills:
            hello["skills"] = skills
        hello["not_for_me"] = True
        return [hello], []

    def _registration(self, raw_tools: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """The update's function tools (nested, as Chat Completions tools) and the skills that
        keep the service's ``Registration`` rules. Each entry that breaks one is left out and
        counted: tools are taken first, then skills, in order; an entry over the size left
        goes out and a later smaller one can still go."""
        tools: list[dict[str, Any]] = []
        skills: list[dict[str, Any]] = []
        names: set[str] = set()
        for raw in raw_tools if isinstance(raw_tools, list) else []:
            tool = _nested_tool(raw)
            if (
                tool is None
                or len(tools) >= MAX_ENTRIES
                or tool["function"]["name"] in names
                or _size([*tools, tool], skills) > REGISTRATION_MAX_SIZE
            ):
                self.counts["tools_left_out"] += 1
                continue
            tools.append(tool)
            names.add(tool["function"]["name"])
        for raw in self._skills:
            entry = _skill(raw)
            if (
                entry is None
                or len(skills) >= MAX_ENTRIES
                or entry["name"] in names
                or _size(tools, [*skills, entry]) > REGISTRATION_MAX_SIZE
            ):
                self.counts["skills_left_out"] += 1
                continue
            skills.append(entry)
            names.add(entry["name"])
        return tools, skills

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
        """A user text is kept for the next ``response.create``; a tool's output is its
        ``tool_result`` at once; other items are not taken (counted)."""
        item = _dict(event.get("item"))
        if item.get("type") == "function_call_output":
            return self._tool_result(item)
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

    def _tool_result(self, item: dict[str, Any]) -> tuple[list, list]:
        """``tool_result`` (content cut to its limit) for a call the service waits on; one for
        an unknown, answered, cancelled or stopped call sends nothing (counted)."""
        call_id, output = item.get("call_id"), item.get("output")
        if (
            not isinstance(call_id, str)
            or call_id not in self._calls
            or not isinstance(output, str)
        ):
            self.counts["results_dropped"] += 1
            return [], []
        self._calls.discard(call_id)
        content = output[:TOOL_RESULT_MAX_CHARS]
        return [{"type": "tool_result", "call_id": call_id, "content": content}], []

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
        """The kept texts as one ``text`` (its ``response.created`` comes with the service's
        ``start``; a continuation is dropped), or with no text the continuation of a reply a
        tool call ended, or a local refusal naming the event. One with ``say`` is that line's
        ``say`` alone (see :meth:`_say`)."""
        event_id = event.get("event_id")
        event_id = event_id if isinstance(event_id, str) else None
        if "response" in event:
            self.counts["response_options_dropped"] += 1
        if event.get("say") is not None:
            return self._say(event["say"], event_id)
        text = "\n".join(t for _, t in self._texts)
        code = None
        if text:
            self._drop_continuation(stop=False)
        elif self._cont is not None:
            return [], self._release()
        elif self._cont_cancelled or self._stopped:
            self._cont_cancelled = self._stopped = False
            return [], self._cancelled_answer()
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
        return self._wait(TEXT, event_id, {"type": "text", "text": text})

    def _say(self, say: Any, event_id: str | None) -> tuple[list, list]:
        """``say`` with the line's text and its emotion when given (never ``language``: the
        ``hello`` fixed it), or a local refusal naming the event. The kept texts, a
        continuation and a pending cancelled answer stay as they were."""
        say = _dict(say)
        text, emotion = say.get("text"), say.get("emotion")
        text = text if isinstance(text, str) else ""
        code = None
        if not text.strip():
            code = NO_TEXT
        elif len(text) > SAY_MAX_CHARS:
            code = TEXT_TOO_LONG
        elif self._language is None:
            code = NO_LANGUAGE
        if code is not None:
            self.counts["says_refused"] += 1
            return [], [protocol.ServerError(protocol.ERROR, code, event_id)]
        message: dict[str, Any] = {"type": "say", "text": text}
        if isinstance(emotion, str) and emotion:
            message["emotion"] = emotion
        return self._wait(SAY, event_id, message)

    def _wait(self, kind: str, event_id: str | None, message: dict[str, Any]) -> tuple[list, list]:
        """A text or say waits for its ``start``; before ``ready`` it is kept, in order."""
        self._waiting.append((kind, event_id))
        if not self._ready:
            self._unsent.append(message)
            return [], []
        return [message], []

    def _response_cancel(self, event: dict[str, Any]) -> tuple[list, list]:
        """``stop`` for the open response (named or not), for a continuation (naming none or
        the response its call ended) or, naming none, for the texts that wait; all end here
        at once (see the module docstring)."""
        rid = event.get("response_id")
        resp = self._open
        cont = self._cont
        local: list[protocol.ServerEvent]
        if resp is not None and (not rid or rid == resp.id):
            local = [self._done(resp, "cancelled")]
            self._dropping = True
        elif cont is not None and (not rid or rid == cont.after):
            local = []
            self._drop_continuation(stop=True)
        elif not rid and self._waiting:
            local = []
        else:
            self.counts["cancels_idle"] += 1
            return [], []
        for _ in self._waiting:  # ``stop`` drops every text and say that waits
            local += self._cancelled_answer()
        self._waiting.clear()
        self._unsent.clear()
        self._calls.clear()  # ``stop`` drops the calls the service waits on
        return ([{"type": "stop"}] if self._ready else []), local

    def _forget(self, _event: dict[str, Any]) -> tuple[list, list]:
        """``forget`` (before ``ready`` kept, merged, and sent first after it). Here at once:
        the open response ends cancelled, every waiting text and say ends as a
        ``response.created`` and a cancelled ``response.done``, and the kept texts, ``heard``,
        situation, calls and any continuation are dropped (the next empty
        ``response.create`` then ends cancelled once). What the service sends until its
        ``forgotten`` is dropped (see :meth:`_event`)."""
        local: list[protocol.ServerEvent] = []
        resp = self._open
        if resp is not None:
            local.append(self._done(resp, "cancelled"))
        for _ in self._waiting:
            local += self._cancelled_answer()
        self._waiting.clear()
        self._unsent.clear()
        self._texts.clear()
        self._heard = None
        self._calls.clear()
        self._cont_cancelled = self._cont is not None or self._cont_cancelled or self._stopped
        self._cont = None
        self._dropping = self._stopped = False
        self._situation_sent, self._situation_pending = "", None  # the same one goes again
        if not self._ready:
            self._forget_pending = True
            return [], local
        self._forget_pending = False  # one kept before ``ready`` goes as this one
        self._forgetting += 1
        return [dict(FORGET)], local

    def _cancelled_answer(self) -> list[protocol.ServerEvent]:
        """A ``response.created`` and a cancelled ``response.done`` of a new response."""
        dropped = self._new_response()
        return [
            protocol.ResponseCreated(protocol.RESPONSE_CREATED, dropped.id),
            protocol.ResponseDone(protocol.RESPONSE_DONE, dropped.id, "cancelled"),
        ]

    def _drop_continuation(self, stop: bool) -> None:
        """The continuation is dropped with its held calls; while the service's reply goes on,
        what it still says is dropped until its ``end`` or ``cut``. Dropped by a ``stop``
        (``stop``), the next empty ``response.create`` ends cancelled: at once when the reply
        already ended, else when its ``cut`` comes (or when the route asks before)."""
        cont = self._cont
        if cont is None:
            return
        self._cont = None
        self._calls.difference_update(item[1] for item in cont.held if item[0] == "call")
        if cont.live:
            self._dropping = True
            self._stopped = stop
        elif stop:
            self._cont_cancelled = True

    def _release(self) -> list[protocol.ServerEvent]:
        """The continuation as a new response: ``response.created`` and what is held, up to
        and with its first ``response.done``; what is held after a call there stays for the
        next ``response.create``. Before that ``response.done`` arrives the response stays
        open and the service's output goes to it directly."""
        cont = self._cont
        assert cont is not None
        self._cont = None
        out = self._open_response()
        for i, item in enumerate(cont.held):
            out += self._emit(item)
            if self._open is None:  # its response.done
                if self._cont is not None:  # a held call: what follows is the next one
                    self._cont.held = cont.held[i + 1 :]
                    self._cont.live = cont.live
                return out
        return out

    def _emit(self, item: tuple[Any, ...]) -> list[protocol.ServerEvent]:
        """One held item as events of the open response."""
        resp = self._open
        assert resp is not None
        kind = item[0]
        if kind == "sound":
            return [protocol.AudioDelta(protocol.AUDIO_DELTA, resp.id, resp.item, item[1])]
        if kind == "passage":
            return [self._delta(resp, item[1], item[2])]
        if kind == "end":
            return self._finish(resp, item[1])
        return self._call(resp, item[1], item[2], item[3])

    def _take_pending(self) -> list[dict[str, Any] | bytes]:
        """What waited for ``ready``: a forget (one for all asked), the latest situation, then
        the texts and says asked for, in order."""
        out: list[dict[str, Any] | bytes] = []
        if self._forget_pending:
            self._forget_pending = False
            self._forgetting += 1
            out.append(dict(FORGET))
        if self._situation_pending is not None:
            self._situation_sent, self._situation_pending = self._situation_pending, None
            out.append({"type": "situation", "text": self._situation_sent})
        out += self._unsent
        self._unsent = []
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
        if kind == "forgotten":
            return self._forgotten()
        if self._forgetting:  # what the service says before it forgot: dropped
            _check_fields(kind, data)
            self.counts["dropped_while_forgetting"] += 1
            return []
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
        if kind == "tool_call":
            call_id, name = _text(data, "call_id"), _text(data, "name")
            if not call_id or not name:
                raise _FrameError("field")
            args = data.get("arguments", {})
            arguments = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            return self._tool_call(call_id, name, arguments)
        if kind == "tool_cancel":
            call_id = data.get("call_id")
            if isinstance(call_id, str):
                self._calls.discard(call_id)  # a late result is dropped
            self.counts["tool_cancels"] += 1
            return []
        if kind in IGNORED:
            self.counts[IGNORED[kind]] += 1
            return []
        self.counts["unknown_messages"] += 1
        return []

    def _forgotten(self) -> list[protocol.ServerEvent]:
        """The ``forgotten`` of the last forget in flight is one wordless ``Unknown`` event;
        an earlier one, or one nobody asked for, gives nothing (counted)."""
        if self._forgetting:
            self._forgetting -= 1
            if not self._forgetting:
                return [protocol.Unknown(FORGOTTEN)]
        self.counts["forgotten"] += 1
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
        """A spoken turn's input events and its response; the response of the oldest waiting
        text or say of the start's kind (the older entries of the other kind end cancelled);
        anything else dropped with its sound. A continuation, and what it held, is dropped:
        by a start of kind text or say, the next empty ``response.create`` ends cancelled."""
        kind = data.get("kind")
        given = data.get("input")
        given = given if isinstance(given, dict) else {}
        unasked = self._cont is not None
        self._drop_continuation(stop=False)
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
        if kind in (TEXT, SAY) and unasked:
            self._cont_cancelled = True
        match = next((i for i, (k, _) in enumerate(self._waiting) if k == kind), None)
        if match is not None:
            out = self._close_open()
            for _ in range(match):  # older entries of the other kind: never coming
                out += self._cancelled_answer()
            del self._waiting[: match + 1]
            return out + self._open_response()
        self.counts["starts_unrequested"] += 1
        out = self._close_open()
        self._dropping = True
        return out

    def _close_open(self) -> list[protocol.ServerEvent]:
        """A response still open when the next starts ends cancelled."""
        self._dropping = self._stopped = False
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
        if self._forgetting:
            self.counts["dropped_while_forgetting"] += 1
            return []
        if self._hold(("sound", pcm)):
            return []
        resp = self._target("sound_without_response")
        if resp is None:
            return []
        return [protocol.AudioDelta(protocol.AUDIO_DELTA, resp.id, resp.item, pcm)]

    def _passage(self, text: str, emotion: str | None) -> list[protocol.ServerEvent]:
        if self._hold(("passage", text, emotion)):
            return []
        resp = self._target("passages_without_response")
        if resp is None:
            return []
        return [self._delta(resp, text, emotion)]

    def _delta(self, resp: _Response, text: str, emotion: str | None) -> protocol.ReplyTranscript:
        delta = f" {text}" if resp.passages else text
        resp.passages.append(text)
        return protocol.ReplyTranscript(
            protocol.REPLY_TRANSCRIPT_DELTA, resp.id, resp.item, delta, False, emotion
        )

    def _hold(self, item: tuple[Any, ...]) -> bool:
        """Keep the item in a live continuation (True), in order, for the route's ask."""
        cont = self._cont
        if cont is None or not cont.live or self._dropping:
            return False
        cont.held.append(item)
        return True

    def _tool_call(self, call_id: str, name: str, arguments: str) -> list[protocol.ServerEvent]:
        """The open response's end with the call; one of a live continuation is held; one for
        a dropped reply or with no open response gives nothing (counted)."""
        if self._dropping:
            self.counts["tool_calls"] += 1
            return []
        if self._hold(("call", call_id, name, arguments)):
            self._calls.add(call_id)
            return []
        resp = self._open
        if resp is None:
            self.counts["tool_calls"] += 1
            return []
        self._calls.add(call_id)
        return self._call(resp, call_id, name, arguments)

    def _call(
        self, resp: _Response, call_id: str, name: str, arguments: str
    ) -> list[protocol.ServerEvent]:
        """The end of the response's output, the call (its own item), and ``response.done``
        completed; what the service says next is the continuation."""
        item = f"{CALL_ITEM_PREFIX}{self._ids}{next(self._items)}"
        call = protocol.FunctionCall(
            protocol.FUNCTION_CALL_DONE, resp.id, call_id, name, arguments, item
        )
        out = self._finish(resp, "completed")
        out.insert(2, call)
        self._cont = _Continuation(resp.id)
        return out

    def _target(self, counter: str) -> _Response | None:
        """The response service output belongs to; None drops it (counted)."""
        if self._dropping:
            self.counts["dropped_after_cancel"] += 1
            return None
        if self._open is None:
            self.counts[counter] += 1
        return self._open

    def _end(self, status: str) -> list[protocol.ServerEvent]:
        """``end`` or ``cut``: the open response ends; one dropped stops being dropped. A
        live continuation holds an ``end``; a ``cut`` drops it and what it held, and the next
        empty ``response.create`` ends cancelled (also for one a cancel dropped)."""
        if self._dropping:
            if self._stopped and status == "cancelled":
                self._cont_cancelled = True
            self._dropping = self._stopped = False
            self.counts["dropped_after_cancel"] += 1
            return []
        cont = self._cont
        if cont is not None and cont.live:
            if status == "cancelled":
                self._drop_continuation(stop=False)
                self._dropping = False
                self._cont_cancelled = True
            else:
                cont.held.append(("end", status))
                cont.live = False
            return []
        resp = self._open
        if resp is None:
            self.counts["ends_without_response"] += 1
            return []
        return self._finish(resp, status)

    def _error(self, status: Any) -> list[protocol.ServerEvent]:
        """A numeric status is the code, about the waiting text it refused (module
        docstring); a null one fails the open response (held in a live continuation). A 404
        (a tool result nobody waits for) gives nothing (counted)."""
        if status is None:
            cont = self._cont
            if cont is not None and cont.live:
                cont.held.append(("end", "failed"))
                cont.live = False
                return []
            resp = self._open
            if resp is not None:
                return self._finish(resp, "failed")
            return [protocol.ServerError(protocol.ERROR, None, None)]
        if isinstance(status, bool) or not isinstance(status, int):
            raise _FrameError("field")
        if status == NOT_FOUND:
            self.counts["not_found_errors"] += 1
            return []
        about = None
        if self._waiting:
            about = self._waiting.pop(-1 if status in REFUSED_TEXT_STATUSES else 0)[1]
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


def _nested_tool(raw: Any) -> dict[str, Any] | None:
    """A realtime function tool (``type``, ``name``, ``description``, ``parameters``) as the
    service's nested ``{"type": "function", "function": {...}}``; None when it breaks a rule
    of one tool (its name, its description's length, a chat template marker)."""
    if not isinstance(raw, dict) or raw.get("type") != "function":
        return None
    name = raw.get("name")
    description = raw.get("description", "")
    parameters = raw.get("parameters", {"type": "object", "properties": {}})
    if (
        not isinstance(name, str)
        or not ENTRY_NAME.match(name)
        or not isinstance(description, str)
        or len(description) > TOOL_DESCRIPTION_MAX_CHARS
        or not isinstance(parameters, dict)
    ):
        return None
    tool: dict[str, Any] = {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }
    try:
        dumped = json.dumps(tool, ensure_ascii=False)
    except (TypeError, ValueError):
        return None
    return None if MARKERS.search(dumped) else tool


def _skill(raw: Any) -> dict[str, Any] | None:
    """A skill pack as the service takes it (whitespace stripped, as the service does); None
    when it breaks a rule of one skill (its name, its description's length, a marker)."""
    if not isinstance(raw, dict):
        return None
    name, description, content = raw.get("name"), raw.get("description"), raw.get("content", "")
    if not (isinstance(name, str) and isinstance(description, str) and isinstance(content, str)):
        return None
    name, description, content = name.strip(), description.strip(), content.strip()
    if (
        not ENTRY_NAME.match(name)
        or not 1 <= len(description) <= SKILL_DESCRIPTION_MAX_CHARS
        or MARKERS.search(description)
        or MARKERS.search(content)
    ):
        return None
    return {"name": name, "description": description, "content": content}


def _size(tools: list[dict[str, Any]], skills: list[dict[str, Any]]) -> int:
    """The service's size of a registration: the skill content lengths plus the length of
    the JSON of the nested tools."""
    return sum(len(s["content"]) for s in skills) + len(json.dumps(tools))


def _check_fields(kind: str, data: dict[str, Any]) -> None:
    """Read the fields of a message dropped while forgetting, as :meth:`VoiceServiceWire._event`
    would: one of the wrong type still makes the frame ``Malformed``."""
    if kind == "heard":
        _text(data, "text")
    elif kind == "passage":
        _text(data, "text")
        _opt_text(data, "emotion")
    elif kind == "error":
        status = data.get("status")
        if status is not None and (isinstance(status, bool) or not isinstance(status, int)):
            raise _FrameError("field")
    elif kind == "tool_call" and (not _text(data, "call_id") or not _text(data, "name")):
        raise _FrameError("field")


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
