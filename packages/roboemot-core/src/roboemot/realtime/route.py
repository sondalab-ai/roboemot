"""The realtime speech route at runtime (SPEC 8, Realtime speech route; SPEC 12A, Links and
Diagnostics).

:class:`RealtimeRoute` owns the client's lifecycle: it connects at start, closes at sleep and at
the end of a conversation session, and reopens on wake and when a turn needs it. It decides
whether the route may answer at all (``blocked``: a reason code), reports the session to the
``realtime`` link of the network monitor (so a connect is retried with the
``connectivity.network`` backoff), charges the route's daily token budget, cancels a response
the robot never asked for (with server turns: hands the worker the server's own answer to a
stream that ended whole, and cancels a fragment's or a duplicate's, ``_created``), and keeps the
numbers of the ``roboemot.realtime_route`` debug section.

Session state is one small state machine guarded by one lock (``_lock``): the client (or
none), the connect in flight (or none), a revision bumped by every ``apply_config``, a close
counter bumped by every ``close``/``close_soon``, and the requests in flight. Whether a session
may be used (``_fits``: the route unchanged and not blocked, the pseudonym locality, no close
since the connect began) is decided inside that lock on every path that hands a session out or
uses it, with the newest configuration (``_with_config``). The network is never awaited while
holding it, and the configuration stack is never read while holding it (the stack notifies its
subscribers, ``apply_config`` among them, under its own lock).

Lock order: the worker's ``_rt_lock`` (asyncio) -> ``_connect_lock`` (one connect at a time,
held across the network) -> ``_lock`` -> the client's own lock, the router's and the network
monitor's locks (``_fits`` calls the router, whose reachability check reads the monitor, under
``_lock``). None of those calls back into the route; the client never calls the route while
holding its lock, and its callbacks carry a per-client token (an old client's late callback is
dropped).

Privacy is enforced at the send point (SPEC 12): every data-carrying send (``session.update``,
text items, tool results, ``response.create``) passes one gate that reads the committed
configuration and runs ``_fits`` atomically with the send under ``_lock``; refused, nothing is
sent and the session is closed. The stack commits before it notifies ``apply_config``, so the
gate, not the lifecycle, is what closes that window. The client asks the same gate right before
it sends ``session.update`` after the handshake. ``response.cancel`` and item deletes and
truncations carry no data and are not gated.

Responses are correlated explicitly (SPEC 8, Realtime speech route). Each ``response.create``
carries an ``event_id``; an ``error`` that echoes it refuses that request, any other ``error``
is only counted. ``response.created`` binds the oldest request in flight (the server answers in
order, and a new request waits until no abandoned one is in flight, ``busy``); every later
event goes to the run that owns its ``response_id`` and is dropped (counted) otherwise. A run cut
by a barge-in abandons its request: its response is cancelled and its ``response.done`` charged
then (with an event id of the robot's own: an error that nothing is active is benign). A
barge-in's stream opening sets ``interrupt_response`` (S2): while its session says it applies, a
``speech_started`` marks every live response interrupted, and none of its later audio plays.
A new request waits while an abandoned one is in flight
(``turn.wait_in_order``, before the turn's first send and before each ``response.create``);
past the route's ``stall_timeout_s`` with no event it calls ``expire``, and one that never got its
``response.created`` resets the session. A detached session's requests are settled at the
detach (charged once, their runs ended ``closed``): its close comes later, or never. Nothing
here logs or reports a key, a URL's path or query, text, audio or an identifier (SPEC 12).

A session lost on its own (not one the robot closed) and a connect that failed are retried in the
background by one reconnect worker (``_keep_connecting``), paced by the same backoff a turn's
``ready`` honours (the ``realtime`` link of ``connectivity.network``, and ``_reopen_at``), until a
session is up, the route is blocked or the robot closes it (sleep, shutdown, the budget; the
conversation's end after a loss keeps it): the status clears without waiting for the next turn,
and that turn does not pay the connect. A loss counts in the reset streak, so a server that keeps
dropping its sessions is reconnected ever more slowly. After a lasting refusal
(``LASTING_REFUSALS``: ``certificate_refused``, ``service_too_old``) each next attempt waits the
longest interval, ``probe_max_s``, and the worker never stops; the reason stays in the status and
the report, the refusal is logged once, and a changed route (``apply_config``; also only a new
certificate or key on the same address) is tried at once: its ``realtime`` link starts afresh.

A ``gemini_live`` session (SPEC 8, Gemini Live wire) starts with what a turn would send (the
tools and the turn's instructions, with the replay of the history it lacks: ``connect_session``),
since Gemini answers an audio turn before the turn's own update reaches it. Its tokens come
seconds after a response ended (``UsageReport``): each response is charged its estimate at its
``response.done``, and the report charges only what its total adds, once, also for a session
gone. A ``goAway`` closes the session once nothing runs on it (no request, no turn holding the
input) and reconnects it in the background; the next turn replays what the new session lacks. A
``cancelled`` end the robot did not ask for is Gemini cutting its own answer: the response is
marked interrupted, so its turn asks nothing more. Gemini closes a session idle for about two
minutes (code 1008, no ``goAway``; S3 run 2026-11-12): a 1008 close of a session at least
``idle_close_min_age_s`` old with nothing running on it is no loss (no backoff step, the link
stays up) and reconnects on demand (owner decision 2026-11-12): at the next speech start
(``connect_on_speech``, owner decision 2026-11-20), else at the next turn; any other close is a
loss.
``refusals_to_report`` connects in a row refused with 1008 report ``server_refused`` (the
backoff goes on). A Gemini setup without the turn's tools is never sent (``setup_unready``).
A Gemini setup carries the transcription language's ``languageCodes``
(``transcription_language_hint``): one the server closes before it is ready is sent again at
once on a new socket without them (the client's ``reopen``, same budget). When that one comes
up the connect is suspect; ``transcription_language_refusals`` suspect connects in a row
remember the route, model and code, and later connects leave the codes out
(``_language_at_connect``). If it fails too, it is one failed connect and nothing changes.

Session decisions publish a ``session`` decision event for the Live tab (``roboemot.diag``, SPEC
12A), outside ``_lock``: a reset (its reason and counter), a reconnect, a connect that failed, a
session lost (its close reason) and a server error (its code only, never its message).

Connect on speech (SPEC 8, Realtime speech route; owner decision 2026-11-20): a session the
route reopens only on demand (closed at a conversation's end, or by Gemini's idle close) would
be reopened by the turn, after the utterance ended, so its audio could not go. The audio input
calls ``connect_on_speech`` when speech starts: the connect a turn's ``ready`` makes starts now
on a thread of its own (counted ``connects_on_speech``), and ``pending_connect`` says it is in
flight, so the utterance's audio waits for it within its deadline. Only from those two closes
(the state's reason and the last close's), never from a backoff, a refusal or any other close,
and one at a time.

A ``voice_service`` route (docs/specs/2026-12-18-voice-service-design.md) owns its conversation
id: made once, it goes to every client the route builds (each connect's ``hello``), so a lost
connection goes on with the same conversation; it is never logged, reported, in a repr or in the
prompts ring. ``forget`` (never blocks, any thread) sends ``session.forget`` on the open session
and keeps the forget open until ``forgotten`` comes from the session it was last sent on (an
older session's never closes it); each session stored meanwhile sends it first, before anything
else. ``stream_silence`` sends the listener's silence beside ``stream_audio``: the stream gate
but not the robot's speech nor a turn in flight, no upload budget, no ``session.update``.

On a ``voice_service`` session the service alone decides what happens to a reply a person talks
over (step 9c): it holds the reply while a segment streams, then sends ``cut`` with the new
answer, or lets the reply go on. A barge-in's stream opening (``interrupt``) is not refused for
a turn in flight. While a segment of the session waits (``segment_waits``) nothing expires. An
unrequested cancelled ``response.done`` there marks its response interrupted (as Gemini's own
cut) and tells the worker (``service_cut``) before the next event; so does a new spoken answer,
for the turn whose reply began. The new answer is then the next turn, never a duplicate, and
the robot sends no ``response.cancel`` for the cut reply.

Step 10 part 1 (the robot's character and situation): each ``voice_service`` connect asks
``character`` for its ``hello`` and the session is charged for it once, when it is stored. A
stream's opening on such a session asks ``situation`` (the worker's, built for that moment
and bounded: None when late or failed) before its gate, and sends it right before the
segment's first sound; ``send_situation`` sends one right before a text the robot starts. Each
goes through the send gate (none while blocked or closed) and is charged when its text changed
on that session. ``renew_character`` (the idle worker calls it) opens a new session with the
same conversation id when the robot's character changed, only while no conversation is open
(a stream opened it, ``forget`` closes it), nothing is in flight or held and no segment waits.
Neither the character nor the situation is logged, reported or in a repr.

CDR-0046: a fixed line on a ``voice_service`` session goes as ``say`` (``request(say=...)``:
exactly the line, no instructions), charged once for its text. Right before the robot sends a
``response.cancel`` (the codec's ``stop``) or ``session.forget`` there, the worker is told
(``service_stop``): every robot text or line that waits for its own start ends at once.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import datetime as dt
import importlib.util
import itertools
import json
import logging
import math
import os
import secrets
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config.schema import (
    LLMRoute,
    RoboEmotConfig,
    realtime_connect_timeout_s,
    realtime_voice,
)
from ..config.voice_provider import VOICE_SERVICE as SERVICE_PROVIDER
from ..config.voice_provider import decide
from ..diag import EventSink, no_events
from ..health.network import route_endpoint
from ..llm.prompt import CHARS_PER_TOKEN, CONVERSATION_STATES, character_blocked
from ..llm.prompt_log import PromptRing
from ..llm.pseudonyms import url_is_local
from ..stats import P50, P95, summarise
from . import protocol
from .gemini_wire import REFUSED_CLOSE, language_codes
from .session import (
    DIRECT_ONLY,
    GEMINI_LIVE,
    VOICE_SERVICE,
    DirectSession,
    ProviderUnavailable,
    SessionProvider,
    load_session_provider,
)
from .turn import HeldResponse
from .voice_service_wire import CONVERSATION_ID_BYTES, FORGOTTEN, NOT_FOR_ME

log = logging.getLogger(__name__)

# "closed": the robot closed the session (conversation over, asleep); the next turn reopens it
STATES = ("off", "blocked", "connecting", "connected", "closed", "fallback_local")
# Reasons a route is blocked; the first ones hold until a restart or a config change.
# ``character``: a ``voice_service`` route whose character cannot be built (the safety block
# over the service's limit, an empty persona: ``llm.prompt.character_blocked``).
BLOCKS = ("off", "no_route", "no_opt_in", "no_extra", "provider", "pseudonyms", "budget",
          "character", "unavailable")  # fmt: skip
CHARACTER_BLOCK = "character"
UNREACHABLE_STATE = ("blocked", "unavailable")  # waited for in the background (its link's checks)
CHARACTER_CHANGED = "character_changed"  # an idle voice_service session renewed (step 10)
OWN_CLOSES = (
    "conversation_end",
    "asleep",
    "shutdown",
    "reconfigured",
    "budget",
    "expired",
    "input_reset",
    CHARACTER_CHANGED,
)  # our closes, not failures
LATENCY_LEVELS = {"p50": P50, "p95": P95}
MS_PER_S = 1000.0
LATENCY_WINDOW = 50  # turns whose latencies the report summarises
TURN_MODES = ("robot", "server")  # latency_ms.by_turns: how a turn ran (SPEC 13)
MODE_LATENCIES = ("turn", "first_audio", "transcript", "onset_to_stop")
ITEM_PREFIX = "re_"  # the client's own item ids (user text, tool results)
EVENT_PREFIX = "rq_"  # the event ids of the robot's response.create events
CANCEL_PREFIX = "rc_"  # the event ids of the robot's response.cancel events (S2)
CANCELS_KEPT = 32  # cancel event ids remembered, to tell an error about one (S2)
ESTIMATES_KEPT = 64  # responses whose charged estimate a late usage report corrects (Gemini)
RESPONSE_CANCELLED = "cancelled"  # the response.done status of a cancelled response
IDLE_CLOSE = "idle_close"  # a Gemini session its server closed while nothing ran on it
# the closes a speech start may reopen (``connect_on_speech``): those a turn reopens on demand
ON_DEMAND_CLOSES = ("conversation_end", IDLE_CLOSE)
SERVER_REFUSED = "server_refused"  # refusals_to_report connects in a row refused with 1008
# Connect failures a retry soon cannot fix (a refused certificate, a service without a feature
# the robot needs): each next attempt waits the longest ``connectivity.network`` interval, never
# stops, and the warning is logged once; a changed route (or a restart) is tried at once.
LASTING_REFUSALS = ("certificate_refused", "service_too_old")
SETUP_UNREADY = "setup_unready"  # a Gemini setup without the turn's tools: not connected
# the server's refusal of a cancel with no response active (benign: it ended or the server's
# own interrupt cancelled it first, S2)
CANCEL_NOT_ACTIVE = "response_cancel_not_active"
PCM_SAMPLE_BYTES = 2  # PCM16 mono
APPEND_SHARE_OF_CAP = (
    2  # an append carries at most 1/2 of max_message_bytes of PCM (base64 grows it)
)
UPLOAD_FILE_MODE = 0o600  # the day's upload seconds (data folder)
# the server's refusal of a response.create while a tool call has no output
PENDING_CALLS = "function_call_output_pending"
# events that carry no data (send_control): everything else goes through the send gate
CONTROL_EVENTS = (protocol.RESPONSE_CANCEL, protocol.ITEM_DELETE, protocol.ITEM_TRUNCATE)


class _Token:
    """Identifies one client's callbacks: those of a client that is not the current (or the
    connecting) one are dropped, so a late close of an old session never touches a new one.
    ``detached``: the route let go of that client itself, so its close is expected.
    ``gemini``: its session speaks Gemini Live; ``service``: it speaks to the voice service;
    ``leaving``: its server said it will close it (``goAway``), so it is closed and reconnected
    once nothing runs on it. ``character``: the character its ``hello`` carried (voice service;
    never logged, reported or in a repr)."""

    detached: bool = False
    gemini: bool = False
    service: bool = False
    leaving: bool = False
    character: dict[str, str] | None = None

    def __repr__(self) -> str:
        return f"_Token(service={self.service}, detached={self.detached})"


@dataclass
class Request:
    """A ``response.create`` in flight. ``run`` receives its events (``deliver(event)``,
    ``closed(reason)``) until it abandons it (None); ``estimate`` is charged if no usage comes."""

    event_id: str
    run: Any | None
    sent_at: float
    estimate: int = 0  # tokens charged when no usage comes (the run keeps it current)
    response_id: str | None = None
    token: _Token | None = None  # the client it was sent on
    recorder: Any | None = None  # its run after it abandoned it: still records its calls
    last_event: float = 0.0  # when its last event came (expiry ages from it)
    charged: bool = False  # charged once already (at its done, refusal, expiry or close)
    # a server-created response the robot dropped (server turns): the items it made before the
    # cancel landed are deleted at its response.done, on its session (``generation``)
    dropped: bool = False
    items: list[str] = field(default_factory=list, repr=False)
    generation: int = -1
    server_turn: bool = False  # a server turn's own request (a skill's follow-up)
    # server turns (S2): the server's VAD heard speech while it was live, and with
    # interrupt_response it cancels it on its own: its round asks nothing more, and no
    # audio of it plays from then on
    interrupted: bool = False
    cancel_sent: bool = False  # the robot cancelled it while its run followed it


# what the audio input says of a response the server created on its own (``RealtimeInput.claim``)
ANSWER = "answer"  # a stream that ended whole: its response is the turn's
WAIT = "wait"  # a stream that still streams: its response is held and judged when it ends
FRAGMENT = "fragment"  # a stream cut, revoked or still streaming: never answered
DUPLICATE = "duplicate"  # a stream already answered, or a turn's response still running


@dataclass
class ServerResponse:
    """A response the server created on its own for a stream's committed speech (server turns,
    S1b): its request (whose ``run`` is a :class:`~roboemot.realtime.turn.HeldResponse` until
    the worker's run takes it), the session, the stream's job and its items so far. The job
    carries the segment's start and end of speech (the listener's). Ids never in repr."""

    request: Request
    generation: int
    job: Any = field(repr=False)
    items: tuple[str, ...] = field(repr=False)


def select_provider(cfg: RoboEmotConfig, robot_id: str, manifest: Any) -> SessionProvider | None:
    """The session provider the decided voice's mode asks for (``decide``): direct mode is
    :class:`DirectSession` (even when the robot registers a provider); platform mode needs the
    robot's registered provider, and None (the route is blocked, ``provider``) when there is
    none or it cannot be built. Never direct mode in its place (SPEC 8)."""
    if decide(cfg).mode == "direct":
        return DirectSession()
    try:
        factory = load_session_provider(robot_id)
        if factory is None:
            log.warning("realtime route: no session provider is registered for this robot")
            return None
        provider = factory(manifest)
    except ProviderUnavailable:
        return None
    except Exception as exc:
        log.warning("realtime route: session provider: %s", type(exc).__name__)
        return None
    if not isinstance(provider, SessionProvider):
        log.warning("realtime route: the session provider breaks SessionProvider")
        return None
    return provider


def session_update(
    cfg: RoboEmotConfig,
    instructions: str,
    tools: Any = None,
    hint: str | None = None,
    *,
    create_response: bool | None = None,
    interrupt_response: bool = False,
    route: LLMRoute | None = None,
) -> dict[str, Any]:
    """``session.update``: the instructions (parts 1 to 4), PCM in at the robot's rate (null at
    the native 16 kHz, which Pollen's server requires) and out at the server's own, the voice,
    server VAD that answers on its own only with server turns (``create_response``, None:
    ``server_turns(cfg)``; the realtime check passes False) and interrupts its own answer only
    when ``interrupt_response`` (S2: a barge-in's stream over the robot's voice) and ends
    a turn after ``server_silence_ms``, with ``input: audio`` the input transcription's language
    (``transcription_language``, else ``conversation.language``), model (left out when empty)
    and ``hint`` as its ``prompt`` (the robot's name, :meth:`RealtimeRoute.hint`; left out
    when None), and the tools (left as they are when None). The voice is ``route``'s own when
    it sets one (``realtime_voice``). A ``voice_service`` route always carries the transcription
    language, also for text input: its ``hello`` fixes the conversation's language. The route
    and the realtime check (``realtime.check``, no hint) send the same one."""
    rt, vad = cfg.voice.realtime_route, cfg.voice.vad
    audio = decide(cfg).input == "audio"
    language = audio or (route is not None and route.protocol == VOICE_SERVICE)
    return protocol.session_update(
        instructions=instructions,
        input_rate_hz=None  # the server's native rate (protocol.NATIVE_INPUT_RATE_HZ)
        if cfg.voice.sample_rate_hz == protocol.NATIVE_INPUT_RATE_HZ
        else cfg.voice.sample_rate_hz,
        output_rate_hz=None,
        voice=realtime_voice(route, rt) or None,
        vad_threshold=vad.threshold,
        silence_ms=round(rt.server_silence_ms),
        create_response=server_turns(cfg) if create_response is None else create_response,
        interrupt_response=interrupt_response and server_turns(cfg),
        tools=tools,
        transcription_language=(rt.transcription_language or cfg.conversation.language)
        if language
        else None,
        transcription_model=(rt.transcription_model or None) if audio else None,
        transcription_prompt=hint if audio else None,
    )


STREAM_GATE = "server_gates"  # the audio_gate live streams go under (turns: server)
NO_UNADDRESSED = "no_unaddressed_opt_in"  # why turns: server runs as robot turns


def server_turns(cfg: RoboEmotConfig) -> bool:
    """Whether the server's VAD ends the turns: ``turns: server`` with ``input: audio`` and
    the ``privacy.realtime_audio_unaddressed`` opt-in (SPEC 12: the robot streams audio it did
    not judge addressed). The audio streams live and the robot sends no commit. Text input, or
    no such opt-in, has robot turns."""
    voice = decide(cfg)
    return turns_fallback(cfg) is None and voice.turns == "server" and voice.input == "audio"


def close_samples(rate_hz: int, cfg: RoboEmotConfig) -> int:
    """The samples of a stream's closing silence (``close_silence_ms`` at ``rate_hz``): the
    zeros sent and the budget kept for them are the same count."""
    return round(rate_hz * cfg.voice.realtime_route.close_silence_ms / MS_PER_S)


def streams_allowed(cfg: RoboEmotConfig) -> bool:
    """Whether live streams may go (server turns, the ``privacy.realtime_audio`` opt-in and
    ``audio_gate: server_gates``): only then is a response the server created on its own one
    of a stream's (``RealtimeInput.claim``)."""
    gate = decide(cfg).audio_gate
    return server_turns(cfg) and cfg.privacy.realtime_audio and gate == STREAM_GATE


def turns_fallback(cfg: RoboEmotConfig) -> str | None:
    """Why ``turns: server`` (with ``input: audio``) runs as robot turns, None when it does
    not: the ``privacy.realtime_audio_unaddressed`` opt-in is off (``NO_UNADDRESSED``)."""
    voice = decide(cfg)
    asked = voice.turns == "server" and voice.input == "audio"
    return NO_UNADDRESSED if asked and not cfg.privacy.realtime_audio_unaddressed else None


def has_hint(update: dict[str, Any]) -> bool:
    """Whether a ``session.update`` carries the transcription hint (``prompt``)."""
    audio = update.get("session", {}).get("audio", {})
    return "prompt" in audio.get("input", {}).get("transcription", {})


def without_hint(update: dict[str, Any]) -> dict[str, Any]:
    """A copy of ``update`` without the transcription hint and without its ``event_id`` (the
    resend gets an id of its own); the transcription object goes when nothing else is in it."""
    out = copy.deepcopy(update)
    out.pop("event_id", None)
    audio_in = out["session"]["audio"]["input"]
    audio_in["transcription"].pop("prompt", None)
    if not audio_in["transcription"]:
        del audio_in["transcription"]
    return out


def language_tag(cfg: RoboEmotConfig, update: dict[str, Any]) -> str | None:
    """The BCP-47 code a ``gemini_live`` setup built from ``update`` carries in
    ``languageCodes``: with ``transcription_language_hint`` on, the update's transcription
    language mapped by ``transcription_language_tags`` (the codec's own rule,
    ``gemini_wire.language_codes``); None when it carries none."""
    rt = cfg.voice.realtime_route
    if not rt.transcription_language_hint:
        return None
    codes = language_codes(update.get("session", {}), rt.transcription_language_tags)
    return codes[0] if codes else None


def sends_language(cfg: RoboEmotConfig, update: dict[str, Any]) -> bool:
    """Whether a ``gemini_live`` setup built from ``update`` carries ``languageCodes``."""
    return language_tag(cfg, update) is not None


def without_language(update: dict[str, Any]) -> dict[str, Any]:
    """A copy of ``update`` without the transcription language and without its ``event_id``
    (the resend gets an id of its own); the transcription object goes when nothing else is in
    it. A ``gemini_live`` setup built from it carries no ``languageCodes``."""
    out = copy.deepcopy(update)
    out.pop("event_id", None)
    audio_in = out["session"]["audio"]["input"]
    transcription = audio_in.get("transcription")
    if transcription is not None:
        transcription.pop("language", None)
        if not transcription:
            del audio_in["transcription"]
    return out


def streak_delay(n: int, policy: Any) -> float:
    """The wait before the next connect after the ``n``-th reset or loss in a row (the
    ``connectivity.network`` backoff): none after the first, then ``probe_initial_s`` growing by
    ``probe_backoff`` up to ``probe_max_s``."""
    if n <= 1:
        return 0.0
    return min(policy.probe_max_s, policy.probe_initial_s * policy.probe_backoff ** (n - 2))


def realtime_extra() -> bool:
    """Whether the ``realtime`` extra (``websockets``) is installed."""
    return importlib.util.find_spec("websockets") is not None


class RealtimeRoute:
    """See the module docstring. ``router()`` returns the current router (the hub rebuilds it,
    so it is read at each use); ``network`` is the runtime's ``NetworkMonitor``;
    ``client_factory`` builds a :class:`~roboemot.realtime.client.RealtimeClient` (tests)."""

    def __init__(
        self,
        stack: Any,
        router: Callable[[], Any],
        network: Any,
        provider: SessionProvider | None,
        *,
        client_factory: Callable[..., Any] | None = None,
        extra: Callable[[], bool] = realtime_extra,
        clock: Callable[[], float] = time.monotonic,
        today: Callable[[], dt.date] = dt.date.today,
        upload_path: Path | None = None,
    ) -> None:
        self.stack, self._router, self.network, self.provider = stack, router, network, provider
        self._today = today
        self._upload_path = upload_path  # where the day's upload seconds survive a restart
        self._upload_day: dt.date | None = None
        self._upload_s = 0.0  # microphone audio sent on _upload_day (the closing silence too)
        self._load_upload()
        self._input_holds = 0  # realtime turns in flight: no burst meanwhile (their tool rounds)
        self._burst_at: float | None = None  # a burst sent and no turn held since (monotonic)
        self._refusals = 0  # connects in a row the server refused with 1008
        self._audio_blocked: str | None = None  # why the last burst was refused, if it was
        self.input: Any = None  # the audio input (``on_event``) the input events go to
        self._egress = False  # audio may leave now (kept current: the Live tab reads it often)
        self._client_factory = client_factory
        # voice_service: the conversation id every client of this route sends in ``hello``, made
        # once, so a lost connection goes on with the same conversation; never logged, reported,
        # in a repr or in the prompts ring
        self._conversation = secrets.token_hex(CONVERSATION_ID_BYTES)
        # voice_service: a forget asked for (``forget``) whose ``forgotten`` has not come from
        # the session it was last sent on (``_forget_on``): each next session sends it first
        self._forget_open = False
        self._forget_on: _Token | None = None
        # the Live tab's LLM prompts ring (``PromptRing``), set by the runtime: every client this
        # route builds (a reconnect too) records the frames it sends (SPEC 11A, 12)
        self.prompts: PromptRing | None = None
        self._extra = extra
        self._extra_ok = False  # the extra is installed (read outside _lock, used under it)
        self.clock = clock
        self._lock = threading.Lock()  # the session state machine (see the module docstring)
        self._connect_lock = threading.Lock()  # one connect at a time, held across the network
        self._client: Any = None
        self._connecting: Any = None  # the client of a connect in flight
        self._token: _Token | None = None  # the current client's callback token
        self._connecting_token: _Token | None = None  # the connecting client's
        self._close_reason = "closed"  # the reason of the last close (the report)
        self._rev = 0  # bumped by apply_config: a check made with an older config is redone
        self._closes = 0  # bumped by close/close_soon: a connect begun before never stores
        self.generation = 0  # one per server session: item ids belong to one generation
        self.output_rate_hz: int | None = None
        self._pending: list[Request] = []  # sent, response.created (or a refusal) not yet seen
        self._live: dict[str, Request] = {}  # created, response.done not yet seen
        # ids of the responses whose response.done was counted (and its usage charged)
        self._charged: collections.deque[str] = collections.deque(maxlen=LATENCY_WINDOW)
        # the estimate charged per response a server reports its tokens for later (Gemini)
        self._estimated: collections.OrderedDict[str, int] = collections.OrderedDict()
        self._reported: collections.deque[str] = collections.deque(maxlen=ESTIMATES_KEPT)
        # the codec counts of the clients let go so far (``_detach``): the report's totals
        self._wire_totals: collections.Counter[str] = collections.Counter()
        self._ids = itertools.count(1)
        self._events = itertools.count(1)
        self.state = "off"
        self.reason: str | None = None
        self._closed = False
        self._lost = False
        # resets and losses since the server last answered (a response, a transcript): each one
        # after the first waits the connectivity.network backoff before the next connect
        self._resets_in_row = 0
        self._opened_at = 0.0  # when the current session was stored (clock)
        self._reopen_at = 0.0  # no reconnect before (clock) after a repeated reset
        # a lasting refusal (``LASTING_REFUSALS``) of this route: no connect before (clock)
        self._refused_until = 0.0
        self._lasting: tuple[LLMRoute, str] | None = None  # (route, reason) it was refused for
        self._outputs: set[str] = set()  # event ids of the settling tool results on this session
        self._reopens = 0  # reconnects a reset started that have not returned yet
        self._speech_connects = 0  # connects a speech start began that have not returned yet
        self.last_reset: tuple[str, float] | None = None  # (reason, clock) of the last reset
        self._reopen_after: str | None = None  # a reset or loss the next session follows
        self._retrying = False  # the background reconnect worker runs (one at a time)
        self._retry_closes = 0  # the close count it follows: any later close ends it
        self._retry_wake = threading.Event()  # cuts its wait short (a close, a new start)
        self._retry_thread: threading.Thread | None = None  # the last worker (tests join it)
        self.events: EventSink = no_events  # the Live tab's decision events (wired at start)
        self.base_instructions: Callable[[], str] = lambda: ""
        # voice_service: the robot's character for a new session's ``hello`` (``{"persona",
        # "body", "safety"}``, ``llm.prompt.service_character``; set by the worker), asked on
        # the client thread at each connect; never logged, reported or in a repr (SPEC 12)
        self.character: Callable[[], dict[str, str] | None] = lambda: None
        # voice_service: the situation built for this moment (the worker's, bounded: None when
        # it is late or failed), asked on the stream thread right before a stream's opening
        # piece; never logged, reported or in a repr (SPEC 12)
        self.situation: Callable[[], str | None] = lambda: None
        # voice_service: a conversation is open (a stream opened; ``forget`` closes it): a
        # changed character waits for it to close (``renew_character``)
        self._conversation_open = False
        # voice_service: the session and text of the last situation sent: the codec sends a
        # text only when it changed, and only then is it charged (``_situation_send``)
        self._situation_last: tuple[_Token | None, str] = (None, "")
        # the robot's name as the wake word resolves it, sanitised and capped ('' without one):
        # the transcription hint (``voice.realtime_route.transcription_name_hint``, SPEC 8)
        self.transcription_name: Callable[[], str] = lambda: ""
        # (route name, base_url, transcription_model, connect origin) whose server refused the
        # hint: a connect there sends the update without it. Cleared when the switch or the
        # model changes (apply_config); _lock guards it
        self._hint_refused: set[tuple[str, str, str, str]] = set()
        self._hint_settings: tuple[bool, str] | None = None  # (switch, model) last applied
        # (route name, base_url, model, BCP-47 code) of the gemini_live routes whose server
        # closed transcription_language_refusals setups in a row that carried that code and
        # accepted each without it: their connects leave the code out. ``_language_streak``:
        # such connects in a row so far per key (a connect that came up with the code clears
        # it). Both cleared when the switch or the codes change (apply_config); _lock guards them
        self._language_refused: set[tuple[str, str, str, str]] = set()
        self._language_streak: collections.Counter[tuple[str, str, str, str]] = (
            collections.Counter()
        )
        self._language_settings: tuple[bool, dict[str, str]] | None = None
        # the hint the current session's connect update carried and the server confirmed
        # (session.updated): its later updates carry the same one; None: no hint this session
        self._session_hint: str | None = None
        # the function tools the current session was last given (session.update), by name: the
        # instructions carry a tool's rule only while the session holds the tool (SPEC 8)
        self.tools_offered: frozenset[str] = frozenset()
        self._counts: collections.Counter[str] = collections.Counter()
        self._statuses: collections.Counter[str] = collections.Counter()
        self._failures: collections.Counter[str] = collections.Counter()
        # turns and skips by conversation state (SPEC 8, Conversation start): kind -> state -> n
        self._by_state: dict[str, collections.Counter[str]] = {
            kind: collections.Counter() for kind in STATE_COUNTS
        }
        self._first_audio_ms: collections.deque[float] = collections.deque(maxlen=LATENCY_WINDOW)
        # the same latencies per turn mode, for QA to compare robot and server turns (SPEC 13)
        self._by_turns: dict[str, dict[str, collections.deque[float]]] = {
            mode: {key: collections.deque(maxlen=LATENCY_WINDOW) for key in MODE_LATENCIES}
            for mode in TURN_MODES
        }
        self._transcript_ms: collections.deque[float] = collections.deque(maxlen=LATENCY_WINDOW)
        self._stages: dict[str, collections.deque[float]] = {
            stage: collections.deque(maxlen=LATENCY_WINDOW) for stage in protocol.LATENCY_STAGES
        }
        self._client_snapshot: dict[str, Any] = {}
        self._turns_fallback: str | None = None  # why turns: server runs as robot turns (logged)
        # end of speech to the first audio of the turn's answer, in both turn modes (SPEC 13)
        self._turn_ms: collections.deque[float] = collections.deque(maxlen=LATENCY_WINDOW)
        # the worker's entry for a response the server created for a stream that ended whole
        # (``server_turn(ServerResponse) -> bool``: taken, or refused while a turn runs);
        # None (no worker) drops every such response
        self.server_turn: Callable[[ServerResponse], bool] | None = None
        # voice_service (step 9c): the worker's entry for a reply the service cut (``service_cut
        # (request)``: the route's request whose response ended cancelled unasked, or None for
        # the reply of the turn running when a new spoken answer comes), on the client thread
        # before the next event is handled; None (no worker): nothing to mark
        self.service_cut: Callable[[Request | None], None] | None = None
        # voice_service (CDR-0046): the worker's entry told right before the robot sends a
        # ``response.cancel`` (the codec's ``stop``) or ``session.forget`` there: every robot
        # text or line that waits for its start ends at once; None (no worker): nothing waits
        self.service_stop: Callable[[], None] | None = None
        # responses held while their stream still streams, by the stream's job (``judged``)
        self._held: dict[Any, Request] = {}
        # S2: the interrupt_response last sent to a session, and whether its session.updated
        # said it applies, each as (that session's token, the flag): only then does the server
        # cancel its own answer when its VAD hears speech
        self._interrupt_sent: tuple[Any, bool] = (None, False)
        self._interrupt_honoured: tuple[Any, bool] = (None, False)
        # the event ids of the robot's own cancels: an error about one is benign (nothing was
        # active any more, the server's own interrupt came first), never a declined answer
        self._cancel_ids: collections.deque[str] = collections.deque(maxlen=CANCELS_KEPT)
        # what an audio burst's session.update carries (the worker's: parts 1 to 4 and the
        # burst's conversation hint), so a server that answers its commit reads its state
        self.burst_instructions: Callable[[Any], str] = lambda job: self.base_instructions()
        # what a stream's opening session.update carries: the instructions and tools a turn
        # would send (the worker's), so the server's own answer reads them
        self.stream_session: Callable[[Any], tuple[str, Any]] = lambda job: (
            self.base_instructions(),
            None,
        )
        # what a gemini_live connect carries (the worker's): the instructions and tools a turn
        # would send, with the replay of the turns the session being opened (its generation)
        # lacks
        # (the generation and the seconds it may take: what is left of the connect budget)
        self.connect_session: Callable[[int, float], tuple[str, Any]] = lambda gen, wait_s: (
            self.base_instructions(),
            None,
        )
        self.apply_config(stack.effective())

    def __repr__(self) -> str:
        return f"RealtimeRoute(state={self.state!r})"

    # ----------------------------------------------------------------- config

    def apply_config(self, cfg: RoboEmotConfig) -> None:
        """Hot reload: whether realtime mode counts for the network aggregate follows the
        blocking state (a block makes the chat routes the only ones that answer). A session
        that the new config would not open is closed now, and the local pipeline answers: the
        route changed, the route is blocked, or ``privacy.pseudonyms_to_cloud`` came on while
        the session is on a cloud host (SPEC 12). A connect in flight sees the new revision and
        checks again before it stores its session."""
        route = self.route(cfg)
        self._extra_ok = self._extra()  # find_spec takes the import lock: never under _lock
        endpoint = route_endpoint(route) if route is not None else None
        reason = self.blocked(cfg, self._extra_ok)
        self._note_egress(cfg, reason)
        fallback = turns_fallback(cfg)
        if fallback is not None and fallback != self._turns_fallback:
            log.warning("realtime route: turns: server needs %s; robot turns run", fallback)
        self._turns_fallback = fallback
        rt = cfg.voice.realtime_route
        settings = (rt.transcription_name_hint, rt.transcription_model)
        language = (rt.transcription_language_hint, dict(rt.transcription_language_tags))
        with self._lock:
            # a changed route is tried at once: neither the longest wait of a lasting refusal
            # nor the realtime link's network backoff holds it (the link starts afresh even on
            # the same address, e.g. only a new certificate or key); another setting's save
            # leaves both waits as they are
            refused_changed = self._lasting is not None and self._lasting[0] != route
            if refused_changed:
                self._clear_refusal()
            if settings != self._hint_settings:  # a new switch or model: try the hint again
                self._hint_refused.clear()
                self._hint_settings = settings
            if language != self._language_settings:  # new switch or codes: try them again
                self._language_refused.clear()
                self._language_streak.clear()
                self._language_settings = language
        self.network.set_realtime(reason is None, endpoint, fresh=refused_changed)
        with self._lock:
            self._rev += 1
            stale = self._client is not None and not self._fits(cfg, self._client)
            client, orphans = self._detach() if stale else (None, [])
        self._settle(orphans, "reconfigured")
        if client is not None:
            self._close_client(client, "reconfigured")
        # the reconnect worker re-reads the backoff (a new endpoint's fresh link is due now) and
        # the block: a reload that blocks the route ends it, one that unblocks a lost route
        # starts it
        self._retry_wake.set()
        with self._lock:
            lost, closes = self.state == "fallback_local", self._closes
        if reason is None and lost:
            self._reconnect_soon(closes)
        if self.input is not None:  # live streams no longer allowed are cancelled (SPEC 12)
            self.input.apply_config(cfg)
        if not streams_allowed(cfg):
            # a revoke while the server's own answer to a stream runs: the session is reset, so
            # that answer stops (as an S1a revoke stops the stream itself)
            with self._lock:
                answering = any(
                    (not r.event_id or r.server_turn) and r.run is not None
                    for r in (*self._live.values(), *self._pending)
                    if r.token is self._token
                )
                generation = self.generation
            if answering:
                self._reset("revoked", "revoke_resets", generation)

    def _fits(self, cfg: RoboEmotConfig, client: Any) -> bool:
        """Whether ``cfg`` would open ``client``'s session (``_lock`` held): the route is not
        blocked, it is the same route, and with ``privacy.pseudonyms_to_cloud`` the connected
        host is local."""
        cloud = client.snapshot().get("local") is not True
        return (
            self.blocked(cfg, self._extra_ok) is None
            and client.route == self.route(cfg)
            and not (cfg.privacy.pseudonyms_to_cloud and cloud)
        )

    def _with_config(self, fn: Callable[[RoboEmotConfig], Any]) -> Any:
        """``fn(cfg)`` under ``_lock`` with the newest configuration: read outside the lock (the
        stack notifies under its own), redone when ``apply_config`` ran meanwhile."""
        while True:
            with self._lock:
                rev = self._rev
            cfg = self.stack.effective()
            with self._lock:
                if self._rev == rev:
                    return fn(cfg)

    def settings(self, cfg: RoboEmotConfig | None = None) -> Any:
        """The route's tuning settings (timeouts, retry, voice); what selects the voice comes
        from ``voice_provider.decide``."""
        return (cfg or self.stack.effective()).voice.realtime_route

    def route(self, cfg: RoboEmotConfig | None = None) -> LLMRoute | None:
        return decide(cfg or self.stack.effective()).entry

    def blocked(self, cfg: RoboEmotConfig, extra: bool | None = None) -> str | None:
        """Why the route cannot answer now (a ``BLOCKS`` code), or None when it may; ``extra``
        is whether the realtime extra is installed (looked up when None)."""
        voice = decide(cfg)
        if not voice.realtime:
            return "off"
        route = self.route(cfg)
        if route is None:
            return "no_route"
        if voice.input == "audio" and not cfg.privacy.realtime_audio:
            return "no_opt_in"  # audio input needs its own admin opt-in: fail closed
        if voice.provider == SERVICE_PROVIDER and not cfg.privacy.realtime_audio_unaddressed:
            # the service hears every segment the server gates let stream: it never runs as
            # robot turns in its place (``turns_fallback``), it is blocked
            return "no_opt_in"
        if not (self._extra() if extra is None else extra):
            return "no_extra"
        if self.provider is None:
            return "provider"
        if route.protocol in DIRECT_ONLY and not isinstance(self.provider, DirectSession):
            return "provider"  # a runtime switch to Gemini keeps the platform's until a restart
        if cfg.privacy.pseudonyms_to_cloud and not url_is_local(route.base_url, route.locality):
            return "pseudonyms"  # the server would see real names (owner decision: block)
        if route.protocol == VOICE_SERVICE and character_blocked(cfg) is not None:
            return CHARACTER_BLOCK  # no hello without a character the service takes
        router = self._router()
        if router is None or router.realtime_route(route.name) is None:
            if router is not None and router.used(route.name) >= route.daily_token_budget:
                return "budget"
            return "unavailable"
        return None

    @property
    def key_hosts(self) -> list[str]:
        """The provider's declared key hosts (the web UI's key confirmation)."""
        return list(self.provider.key_hosts) if self.provider is not None else []

    # ----------------------------------------------------------------- lifecycle

    @property
    def connected(self) -> bool:
        """A session is open (whether it may be used is ``up``)."""
        with self._lock:
            client = self._client
        return client is not None and client.state == "connected"

    def up(self) -> bool:
        """Connected, and the newest configuration would open this session (not blocked, the
        same route, the pseudonym locality): the session may be used now."""

        def check(cfg: RoboEmotConfig) -> bool:
            client = self._client
            return client is not None and client.state == "connected" and self._fits(cfg, client)

        return bool(self._with_config(check))

    def ready(self, cfg: RoboEmotConfig | None = None, *, closes: int | None = None) -> bool:
        """Whether a turn can be answered through the route, connecting if needed (blocking up
        to the route's ``connect_timeout_s``, else the shared one: never call it on an event
        loop). A blocked route, one closed
        since this call began (or since ``closes``, the close count a reset saw), or one whose
        last connect failed and whose retry is not due, is not ready. A session the newest
        configuration would not open is closed, not used."""
        with self._lock:
            if closes is None:
                closes = self._closes  # a close from now on means no session for this call
        cfg = cfg or self.stack.effective()
        self._extra_ok = self._extra()
        reason = self.blocked(cfg, self._extra_ok)
        committed = self.stack.effective()  # a turn's cfg may be older than the last reload
        self._note_egress(committed, self.blocked(committed, self._extra_ok))
        route = self.route(cfg)
        self.network.set_realtime(
            reason is None, route_endpoint(route) if route is not None else None
        )
        if reason is not None:
            self._set_state("off" if reason == "off" else "blocked", reason)
            return False

        def check(now: RoboEmotConfig) -> tuple[bool, Any]:
            client = self._client
            if client is None:
                return False, None
            if client.state == "connected" and self._fits(now, client):
                return True, None
            return False, self._detach()  # lost, or a reload this session missed

        ok, stale = self._with_config(check)
        if stale is not None:
            client, orphans = stale
            self._settle(orphans, "reconfigured")
            if client is not None:
                self._close_client(client, "reconfigured")
        if ok:
            return True
        if self._closed:
            return False
        with self._lock:
            backoff = self.clock() < max(self._reopen_at, self._refused_until)
        if backoff:
            return False  # the server keeps not answering: the reopen waits (expire)
        retry = self.state == "fallback_local" or self.reason == "pseudonyms"
        if retry and not self.network.realtime_due():
            return False  # the last connect failed: retried with the network backoff
        return self._connect(cfg, closes)

    def start(self) -> None:
        """Connect in the background (start, wake): nothing waits for it. The background
        reconnect worker makes the attempt, so a failed one (or one the backoff still holds
        after a loss before sleep) is retried without waiting for a turn."""
        if self.blocked(self.stack.effective()) is None and not self._closed:
            with self._lock:
                closes = self._closes
            self._reconnect_soon(closes)
        else:
            self.ready()  # records the state

    def close(self, reason: str = "shutdown") -> None:
        """Close the server session (blocking, bounded by the client's own timeouts). A connect
        in flight, or a ``ready`` waiting for one, never stores its session after this."""
        with self._lock:
            self._closes += 1
            self._close_reason = reason
            if reason == "shutdown":
                self._closed = True
            client, orphans = self._detach()
        self._retry_wake.set()  # the reconnect worker sees the close now and ends
        self._settle(orphans, reason)
        if client is not None:
            client.close()
            self._closed_state(reason)

    def close_soon(self, reason: str) -> None:
        """``close`` without waiting: the session is detached now (no later turn uses it: a new
        person never inherits the server's history), its socket closes on a thread of its own
        (the caller is an event loop). The conversation's end after a lost session keeps the
        reconnect worker (it follows the new close count): the next session is a new one anyway;
        any other close ends it."""
        with self._lock:
            self._closes += 1
            self._close_reason = reason
            client, orphans = self._detach()
            lost = (
                reason == "conversation_end"
                and self._retrying
                and not self._closed
                and self.state == "fallback_local"
                and (client is None or client.state != "connected")
            )
            if lost:
                self._retry_closes = self._closes
        self._retry_wake.set()  # the reconnect worker sees the close now (and ends, or not)
        self._settle(orphans, reason)
        if client is not None:
            self._close_client(client, reason)

    def _detach(self) -> tuple[Any, list[Request]]:
        """Take the client out of the state (``_lock`` held) with its requests in flight; the
        caller settles them (``_settle``, outside the lock) and closes the client. Its
        callbacks no longer count (its token is no longer current), its close is expected."""
        client, token = self._client, self._token
        self._client = self._token = None
        if client is not None:  # its codec counts join the totals (a new client per session)
            gone = client.snapshot().get("wire")
            if gone is not None:
                self._wire_totals.update(gone["total"])
        self._outputs.clear()  # their errors would come from a client that no longer counts
        self._session_hint = None  # the next session decides at its own connect
        if token is None:
            return client, []
        token.detached = True
        return client, self._take(token)

    def _take(self, token: _Token) -> list[Request]:
        """Remove ``token``'s requests from the requests in flight (``_lock`` held)."""
        reqs = [r for r in (*self._pending, *self._live.values()) if r.token is token]
        if reqs:
            self._pending = [r for r in self._pending if r.token is not token]
            self._live = {k: r for k, r in self._live.items() if r.token is not token}
        return reqs

    def _settle(self, reqs: list[Request], reason: str) -> None:
        """Requests whose session is gone (outside ``_lock``): each is charged once (its
        estimate) and its run ends now with ``closed: reason``, not at its stall timeout (the
        client's own close comes later, or never)."""
        self._give_up(reqs)
        for r in reqs:
            if r.run is not None:
                r.run.closed(reason)

    def _close_client(self, client: Any, reason: str) -> None:
        self._closed_state(reason)
        threading.Thread(target=client.close, name="realtime-close", daemon=True).start()

    def _closed_state(self, reason: str) -> None:
        with self._lock:
            if self.state == "connected":
                self.state, self.reason = "closed", reason

    def _connect(self, cfg: RoboEmotConfig, closes: int) -> bool:
        """Open a session (``_connect_lock`` held across the network, ``_lock`` never). The
        final check and the store are one critical section: the newest config must fit, and no
        close may have come since ``closes`` was read."""
        with self._connect_lock:
            route, router = self.route(cfg), self._router()
            if route is None or router is None or self.provider is None:
                return False

            def precheck(now: RoboEmotConfig) -> tuple[str, Any]:
                if self._closes != closes or self._closed:
                    return "closed", None  # closed (asleep, shutdown) while this call waited
                cur = self._client
                if cur is not None and cur.state == "connected" and self._fits(now, cur):
                    return "ok", None  # another call connected meanwhile
                if self._held_back():
                    return "wait", None  # a connect this call queued behind failed meanwhile
                return "connect", self._detach()

            verdict, stale = self._with_config(precheck)
            if stale is not None:
                old, orphans = stale
                self._settle(orphans, "reconfigured")
                if old is not None:
                    old.close()
            if verdict != "connect":
                return verdict == "ok"
            started = time.monotonic()  # one connect budget for the setup and the socket
            budget = realtime_connect_timeout_s(route, cfg.voice.realtime_route)
            tools: Any = None
            instructions: str | None = None
            if route.protocol == GEMINI_LIVE:  # its setup is all a session ever gets
                instructions, tools = self.connect_session(self.generation + 1, budget)
                if tools is None:  # without the turn's tools the session could not skip or act
                    return self._setup_unready(closes)
            token = _Token()  # the callbacks of this client, and nothing else's
            client = self._make_client(cfg, route, router, token)
            with self._lock:
                if self._closes != closes or self._closed:
                    return False
                self._connecting, self._connecting_token = client, token
                self.state, self.reason = "connecting", None
            self.tools_offered = frozenset(t["name"] for t in tools or ())
            if instructions is None:  # read with the tools reset: a new session holds none
                instructions = self.base_instructions()
            hint = self.hint(cfg)
            update = session_update(cfg, instructions, tools, hint=hint, route=route)
            fallback: dict[str, Any] = {}
            key = (route.name, route.base_url, cfg.voice.realtime_route.transcription_model)
            if hint is not None:  # the client sends this one instead where the hint is refused
                fallback = {
                    "fallback": without_hint(update),
                    "prefer_fallback": lambda origin: self._hint_is_refused((*key, origin)),
                }
            tag = language_tag(cfg, update) if route.protocol == GEMINI_LIVE else None
            lang_key = (route.name, route.base_url, route.model, tag or "")
            reopen: dict[str, Any] = {}
            if tag is not None:  # a setup closed with the codes goes again without them
                reopen = {
                    "reopen": without_language(update),
                    "prefer_reopen": lambda: self._language_is_refused(lang_key),
                }
            if route.protocol == GEMINI_LIVE:  # what the setup's build left of the budget
                fallback["timeout_s"] = max(0.0, budget - (time.monotonic() - started))
            try:
                ok = client.connect(update, **fallback, **reopen)
            finally:
                with self._lock:
                    self._connecting = self._connecting_token = None
            snap = client.snapshot()
            confirmed = self._hint_at_connect(key, snap, ok) if fallback else False
            if reopen:
                self._language_at_connect(lang_key, snap, ok)
            if not ok:  # the client's close hook already reported the failure
                with self._lock:
                    self._client_snapshot = snap
                    token.detached = True
                    orphans = self._take(token)  # an unrequested response during the connect
                self._settle(orphans, client.reason or "closed")
                self._count("connect_failures")
                why = self._refused(route, client)
                self.events("session", "connect_failed", why=why)
                client.close()
                if client.reason in ("pseudonyms", CHARACTER_BLOCK):
                    # the allocated host is a cloud one, or no character could be built
                    self._set_state("blocked", client.reason)
                elif client.reason == "reconfigured":  # the gate before session.update
                    with self._lock:
                        why = self._close_reason if self._closes != closes else "reconfigured"
                    self._set_state("closed", why)
                else:
                    if why in LASTING_REFUSALS:
                        self._hold_refusal(route, why)
                    self._set_state("fallback_local", why)
                    self._reconnect_soon(closes)  # retried in the background (the backoff)
                return False

            def store(now: RoboEmotConfig) -> bool:
                self._client_snapshot = snap
                if self._closes != closes or self._closed:
                    self.state, self.reason = "closed", self._close_reason
                    return False
                if not self._fits(now, client):
                    self.state, self.reason = "closed", "reconfigured"
                    return False
                self._client, self._token = client, token
                self._session_hint = hint if confirmed else None
                self._opened_at = self.clock()
                self.generation += 1
                self._counts["opened"] += 1
                if self._lost:  # the last session was lost, not closed by the robot
                    self._counts["reconnects"] += 1
                self._lost = False
                after.append(self._reopen_after)
                self._reopen_after = None
                self.state, self.reason = "connected", None
                self._refusals = 0
                self._clear_refusal()
                if self._forget_open and token.service:
                    # an open forget goes first, before any audio, text, line or situation (the
                    # sends that follow take this lock); only queued: never blocks
                    self._forget_on = token
                    client.send(protocol.session_forget())
                return True

            after: list[str | None] = []  # the reset or loss this session follows (store)
            if not self._with_config(store):
                with self._lock:
                    token.detached = True
                    orphans = self._take(token)
                self._settle(orphans, "closed")
                client.close()
                return False
            self.network.report_realtime(True)
            if after and after[0] is not None:
                self.events("session", "reconnected", after=after[0])
            if token.service and token.character:
                # the character its hello carried, once per session (step 10)
                self.charge(sum(len(v) for v in token.character.values()) // CHARS_PER_TOKEN)
            return True

    def _refused(self, route: LLMRoute, client: Any) -> str | None:
        """The reason a connect failed: the client's, or ``server_refused`` once
        ``refusals_to_report`` connects in a row of a ``gemini_live`` route were closed with
        1008 (a key, quota or access refusal; the backoff still applies). Any other outcome
        ends the run."""
        refused = route.protocol == GEMINI_LIVE and client.close_code == REFUSED_CLOSE
        limit = self.stack.effective().voice.realtime_route.refusals_to_report
        with self._lock:
            self._refusals = self._refusals + 1 if refused else 0
            over = self._refusals >= limit
        if refused and over:
            log.warning("realtime: the server refused %d connects in a row", self._refusals)
            return SERVER_REFUSED
        return client.reason

    def _setup_unready(self, closes: int) -> bool:
        """A ``gemini_live`` setup could not get the turn's tools (the worker's loop busy or
        not started): no session is opened without them. Retried in the background after the
        ``connectivity.network`` first delay (``_lock`` never held here). Always False."""
        policy = self.stack.effective().connectivity.network
        with self._lock:
            self._counts["setup_unready"] += 1
            self._reopen_at = max(self._reopen_at, self.clock() + policy.probe_initial_s)
            self.state, self.reason = "fallback_local", SETUP_UNREADY
        self._reconnect_soon(closes)
        return False

    def _hold_refusal(self, route: LLMRoute, why: str) -> None:
        """``route``'s connect failed for a lasting reason ``why`` (``LASTING_REFUSALS``): the
        next attempt waits the longest ``connectivity.network`` interval (``probe_max_s``), each
        time; the refusal is logged once for the same route and reason (``_lock`` never held)."""
        policy = self.stack.effective().connectivity.network
        with self._lock:
            again = self._lasting == (route, why)
            self._lasting = (route, why)
            self._refused_until = max(self._refused_until, self.clock() + policy.probe_max_s)
        if not again:  # the client warned of the refusal itself (once: ``_warned``)
            log.info(
                "realtime route %s: connect refused (%s); retried every %g s",
                route.name,
                why,
                policy.probe_max_s,
            )

    def _warned(self, route: LLMRoute, why: str) -> bool:
        """Whether ``route``'s lasting refusal ``why`` was already warned of (the client's
        retries then log it at debug)."""
        with self._lock:
            return self._lasting == (route, why)

    def _clear_refusal(self) -> None:
        """(``_lock`` held.) No lasting refusal holds the next connect any more."""
        self._lasting, self._refused_until = None, 0.0

    def _may_send_update(self, token: _Token, closes: int, client: Any) -> bool:
        """The client's gate right before it sends ``session.update`` (after the handshake):
        the committed config still fits and nothing closed or reloaded the route meanwhile."""

        def check(cfg: RoboEmotConfig) -> bool:
            if self._closes != closes or self._closed or self._connecting_token is not token:
                return False
            return self._fits(cfg, client)

        return bool(self._with_config(check))

    def _make_client(self, cfg: RoboEmotConfig, route: LLMRoute, router: Any, token: _Token) -> Any:
        if self._client_factory is not None:
            factory = self._client_factory
        else:
            from .client import RealtimeClient  # needs the realtime extra

            factory = RealtimeClient
        with self._lock:
            closes = self._closes
        token.gemini = route.protocol == GEMINI_LIVE
        token.service = route.protocol == VOICE_SERVICE
        box: list[Any] = []
        client = factory(
            route,
            cfg.voice.realtime_route,
            self.provider,
            auth_headers=lambda: self._router().auth_headers(route),
            on_event=lambda event: self._on_event(event, token),
            on_close=lambda reason: self._on_close(
                reason, token, box[0].close_code if box and token.gemini else None
            ),
            local_only=lambda: self.stack.effective().privacy.pseudonyms_to_cloud,
            # read at each allocation (a reconnect after the opt-in went off sends no identifier)
            platform_id=lambda: self.stack.effective().privacy.realtime_platform_id,
            may_send=lambda: bool(box) and self._may_send_update(token, closes, box[0]),
            prompts=self.prompts,
            # one conversation for all of this route's sessions and the robot's character for
            # each session's hello (the other protocols get neither)
            **(
                {
                    "conversation": self._conversation,
                    "quiet": lambda why: self._warned(route, why),
                    "character": lambda: self._character_for(token),
                }
                if token.service
                else {}
            ),
        )
        box.append(client)
        return client

    def _character_for(self, token: _Token) -> dict[str, str] | None:
        """The character for the ``hello`` of ``token``'s session (``character``, asked on the
        client thread at its connect), kept on the token: the session is charged for it once
        when it is stored, and a changed character is told apart from it
        (``renew_character``). ``CharacterBlocked`` passes on (the client refuses)."""
        token.character = None
        character = self.character()
        token.character = dict(character) if character is not None else None
        return character

    def session_update(
        self,
        cfg: RoboEmotConfig,
        instructions: str,
        tools: Any = None,
        *,
        interrupt: bool | None = None,
    ) -> Any:
        """``session.update`` for this route (:func:`session_update`), with the transcription
        hint only when this session's connect update carried it and the server confirmed it
        (and ``transcription_name_hint`` is still on, with ``input: audio``): a name that
        arrives later applies from the next connect. With ``tools`` it records their names
        (``tools_offered``), None leaves the session's tools as they are. ``interrupt``: the
        ``interrupt_response`` a stream's opening sets (S2: a barge-in's stream only); None
        keeps what this session was last sent, so no other update changes it."""
        if tools is not None:
            self.tools_offered = frozenset(t["name"] for t in tools)
        rt = cfg.voice.realtime_route
        # read without _lock (this also runs under it, in the audio burst): one reference, set
        # at the store and cleared at the detach of the session it belongs to
        hint = self._session_hint if rt.transcription_name_hint else None
        sent_to, sent = self._interrupt_sent  # one reference: read without _lock
        if interrupt is None:
            interrupt = sent and sent_to is self._token
        return session_update(
            cfg, instructions, tools, hint, interrupt_response=interrupt, route=self.route(cfg)
        )

    def hint(self, cfg: RoboEmotConfig) -> str | None:
        """The transcription hint a connect offers: the robot's name alone
        (``transcription_name``, the wake word's resolution), with ``input: audio`` and
        ``transcription_name_hint`` on; None without a name (the generic wake phrases only).
        The name alone is a valid prompt for every transcription model: a keyword list for
        whisper-1, free text for gpt-4o-transcribe, and no sentence in one language biases the
        transcript of another."""
        rt = cfg.voice.realtime_route
        if not rt.transcription_name_hint or decide(cfg).input != "audio":
            return None
        return self.transcription_name() or None

    def _hint_is_refused(self, key: tuple[str, str, str, str]) -> bool:
        """Whether the server at ``key`` (route, model, connect origin) refused the hint."""
        with self._lock:
            return key in self._hint_refused

    def _hint_at_connect(self, key: tuple[str, str, str], snap: dict[str, Any], ok: bool) -> bool:
        """Count the hint of a connect's ``session.update`` and say whether the session holds
        it (True: sent first and confirmed). The client's ``update_fallback``: ``preferred``
        (this endpoint refused it before: sent without it), ``resent`` (refused now: the
        session came up on the update without it, so that endpoint is remembered), None."""
        how = snap.get("update_fallback")
        refused = ok and how == "resent"
        with self._lock:
            if snap.get("sent", 0) > 0 and how != "preferred":
                self._counts["hint_sent"] += 1
            if refused:
                self._counts["hint_refused"] += 1
                self._hint_refused.add((*key, snap.get("endpoint") or ""))
        if refused:
            log.warning("realtime: the server refused the transcription hint; sent without it")
            self.events("session", "hint_refused")
        return ok and how is None

    def _language_is_refused(self, key: tuple[str, str, str, str]) -> bool:
        """Whether the ``gemini_live`` route at ``key`` (name, base_url, model, BCP-47 code)
        refused the setup's ``languageCodes``; counted ``language_skipped`` when it did (the
        connect leaves them out)."""
        with self._lock:
            refused = key in self._language_refused
            if refused:
                self._counts["language_skipped"] += 1
            return refused

    def _language_at_connect(
        self, key: tuple[str, str, str, str], snap: dict[str, Any], ok: bool
    ) -> None:
        """Count a ``gemini_live`` connect whose setup carried ``languageCodes``, by the
        client's ``reopen``:

        - None and up: the session holds them (``language_sent``); the streak at ``key`` ends;
        - ``reopened`` and up: the server closed that setup before it was ready and the one
          without them came up (``language_suspect``, the streak grows); only after
          ``transcription_language_refusals`` such connects in a row is ``key`` remembered
          (``language_refused``), so one transient close (the probe saw a 1008) changes
          nothing: the next connect sends the codes again;
        - ``preferred``: left out (refused before, counted at the choice).

        A connect that failed either way changes nothing: the codes are not shown to be the
        cause, and it costs one failed connect like any other."""
        how = snap.get("reopen")
        limit = self.stack.effective().voice.realtime_route.transcription_language_refusals
        suspect = ok and how == "reopened"
        refused = False
        with self._lock:
            if ok and how is None:
                self._counts["language_sent"] += 1
                self._language_streak.pop(key, None)
            if suspect:
                self._counts["language_suspect"] += 1
                self._language_streak[key] += 1
                refused = self._language_streak[key] >= limit
            if refused:
                self._counts["language_refused"] += 1
                self._language_refused.add(key)
                self._language_streak.pop(key, None)
        if suspect and not refused:
            log.info(
                "realtime: the server closed the setup with the transcription language; "
                "connected without it this time"
            )
        if refused:
            log.warning(
                "realtime: the server closed the setup with the transcription language; "
                "connected without it"
            )
            self.events("session", "language_refused")

    def _set_state(self, state: str, reason: str | None) -> None:
        with self._lock:
            self.state, self.reason = state, reason

    def timeouts(self) -> tuple[float, float]:
        """The route's ``first_token_timeout_s`` and ``stall_timeout_s`` (a run's waits)."""
        route = self.route()
        if route is None:
            return 0.0, 0.0
        return route.first_token_timeout_s, route.stall_timeout_s

    # ----------------------------------------------------------------- responses

    def request(
        self,
        run: Any,
        instructions: str,
        tool_choice: str | None = None,
        *,
        input_chars: int = 0,
        generation: int | None = None,
        server_turn: bool = False,
        say: str | None = None,
    ) -> Request | None:
        """Send ``response.create`` for ``run`` (its ``deliver``/``closed`` get the response's
        events) through the send gate; None when there is no session or the gate refuses it
        (nothing is sent). ``input_chars`` (the utterance) counts in its first estimate.
        ``generation``: the session that holds the turn's words; another one is refused.
        ``say`` (a ``voice_service`` fixed line): the request asks for exactly that line and
        carries nothing else (no instructions, no ``tool_choice``); its text is the estimate."""
        now = self.clock()
        event_id = f"{EVENT_PREFIX}{next(self._events)}"
        estimate = (len(instructions) + len(say or "") + input_chars) // CHARS_PER_TOKEN
        req = Request(event_id, run, now, estimate, last_event=now, server_turn=server_turn)
        if say is not None:
            event = protocol.response_create(event_id=event_id, say=say)
        else:
            event = protocol.response_create(instructions, tool_choice, event_id=event_id)  # type: ignore[arg-type]

        def track() -> None:  # under _lock, with the send
            req.token = self._token
            self._pending.append(req)

        return req if self._gated(event, track, generation) else None

    def busy(self) -> bool:
        """An abandoned request is still in flight, or the server may still create a response
        on its own (server turns: a stream still streaming, or one whose committed speech has
        no response yet, for at most ``first_token_timeout_s``): a new request waits, so a
        ``response.created`` is never taken for the wrong one (correlation by order)."""
        with self._lock:
            if any(r.run is None for r in (*self._pending, *self._live.values())):
                return True
            sink, generation = self.input, self.generation
        if sink is None:
            return False
        wait = self.stack.effective().voice.realtime_route.server_answer_wait_s
        return bool(sink.unsettled(generation, wait))

    def segment_waits(self) -> bool:
        """On a ``voice_service`` session: a segment of the person's speech streams, or an ended
        one is not settled yet (``RealtimeInput.service_waiting``). The service then holds the
        robot's reply (step 9c), so no stall wait runs and nothing expires (``expire``,
        ``turn.wait_in_order``, a run's watchdog). False on any other session."""
        with self._lock:
            sink, generation, token = self.input, self.generation, self._token
        if sink is None or token is None or not token.service:
            return False
        return bool(sink.service_waiting(generation))

    def segment_quiet_at(self) -> float | None:
        """On a ``voice_service`` session: when (``time.monotonic``) a segment was last settled
        (``RealtimeInput.service_quiet_at``), so a stall wait counts from then, also for a hold
        that began and ended between two looks; None on any other session or before any."""
        with self._lock:
            sink, token = self.input, self._token
        if sink is None or token is None or not token.service:
            return None
        return sink.service_quiet_at()

    def expire(self) -> None:
        """Abandoned requests with no event for the route's ``stall_timeout_s`` are given up:
        charged once (their estimate), counted, their late events dropped. One that never got
        its ``response.created`` on the current session resets it: its late
        ``response.created`` could otherwise take the next request's place (no order
        guessing). The first reset reopens at once; while the server answers nothing, each
        further one waits the ``connectivity.network`` backoff before the next connect. With
        server turns, a session the server may still answer on its own (``unsettled``) after
        that wait is reset too (``unsettled_resets``): a request of the robot's sent now could
        be taken for the server's own response, or the reverse. Nothing expires while a
        segment of a ``voice_service`` session waits (``segment_waits``)."""
        if self.segment_waits():
            return
        _, stall = self.timeouts()
        now = self.clock()
        with self._lock:
            never = [r for r in self._pending if r.run is None and now - r.last_event >= stall]
            live = [r for r in self._live.values() if r.run is None and now - r.last_event >= stall]
            for r in (*never, *live):
                self._forget(r)
            reset = any(r.token is not None and r.token is self._token for r in never)
            generation, sink = self.generation, self.input
        self._give_up([*never, *live])
        if reset:
            self._reset("expired", "resets", generation)
            return
        wait = self.stack.effective().voice.realtime_route.server_answer_wait_s
        if sink is not None and sink.unsettled(generation, wait):
            self._reset("unsettled", "unsettled_resets", generation)

    def _reset(self, reason: str, counter: str, generation: int) -> bool:
        """Close ``generation``'s session and open a new one in the background, when it is
        still the current one (False otherwise: nothing done). The check, the count and the
        detach are one critical section, and the reconnect is refused if any close came after
        it (``ready(closes=...)``): a session the robot closed meanwhile (asleep, the
        conversation over) is never reopened. The first reset in a row reopens at once; while
        the server answers nothing (no response, no transcript), each further one waits the
        ``connectivity.network`` backoff before the next connect (``ready`` then reopens)."""
        policy = self.stack.effective().connectivity.network
        now = self.clock()
        with self._lock:
            if generation != self.generation or self._client is None:
                return False
            self._counts[counter] += 1
            self._resets_in_row += 1
            n = self._resets_in_row
            delay = streak_delay(n, policy)
            self._reopen_at = now + delay
            self._closes += 1
            self._close_reason = reason
            client, orphans = self._detach()
            closes = self._closes
            if delay == 0.0:
                self._reopens += 1
            self.last_reset = (reason, now)
            self._reopen_after = reason
        self._retry_wake.set()
        self.events("session", "reset", why=reason, counter=counter, in_row=n, delay_s=delay)
        self._settle(orphans, reason)
        if client is not None:
            self._close_client(client, reason)
        if delay == 0.0:
            threading.Thread(
                target=self._reopen, args=(closes,), name="realtime-connect", daemon=True
            ).start()
        return True

    def _reopen(self, closes: int) -> None:
        """A reset's reconnect (its own thread): refused if a close came after the reset."""
        try:
            self.ready(closes=closes)
        finally:
            with self._lock:
                self._reopens -= 1

    def opening(self) -> bool:
        """A reset's reconnect, a speech start's connect, or any connect, is in flight: a
        session may come soon."""
        with self._lock:
            return self._in_flight()

    def pending_connect(self) -> str | None:
        """The connect an utterance's audio may wait for (SPEC 8, Connect on speech):
        ``reopening`` while a reset's reconnect is in flight, ``connecting`` while a speech
        start's is, else None. Any other connect (the background retry after a loss or a
        refusal, a turn's own ``ready``) is not waited for: the local recognizer hears the
        utterance as before."""
        with self._lock:
            if self._reopens > 0:
                return "reopening"
            return "connecting" if self._speech_connects > 0 else None

    def _in_flight(self) -> bool:
        """(``_lock`` held.) A connect is in flight, or a thread is about to make one."""
        return self._reopens > 0 or self._speech_connects > 0 or self._connecting is not None

    def connect_on_speech(self) -> bool:
        """Speech starts and the audio input would send it but for the session (SPEC 8,
        Realtime speech route; owner decision 2026-11-20): when the route waits for a turn to
        reopen it (closed at a conversation's end or by Gemini's idle close,
        ``ON_DEMAND_CLOSES``), start that turn's connect now, off the caller's thread (never
        blocks). Not with ``input: text``, nor when the route is blocked (the opt-in off, the
        budget, ...), shut down, held by a backoff, or closed for any
        other reason (asleep, the budget, a reload); not from ``fallback_local`` (a loss, a
        refusal, ``server_refused``, ``setup_unready``: the reconnect worker and its backoff own
        it); not while any connect is in flight (one at a time). True when it started one. The
        connect is ``ready``'s, with the close count read here: a close after this call (sleep,
        shutdown) means no session."""
        cfg = self.stack.effective()  # never under _lock
        if decide(cfg).input != "audio":
            return False  # text input: the turn's own connect is soon enough (no audio waits)
        if self.blocked(cfg, self._extra_ok) is not None:
            return False
        with self._lock:
            client = self._client
            if self._closed or (client is not None and client.state == "connected"):
                return False
            if self._in_flight() or self.clock() < self._reopen_at:
                return False
            # both: the state's reason (a later detach, reconfigured, rewrites only it) and the
            # last close's (a close of a session already closed, asleep, rewrites only that)
            if self.state != "closed" or self.reason not in ON_DEMAND_CLOSES:
                return False
            if self._close_reason not in ON_DEMAND_CLOSES:
                return False
            self._speech_connects += 1
            self._counts["connects_on_speech"] += 1
            closes = self._closes
        threading.Thread(
            target=self._speech_connect, args=(closes,), name="realtime-connect", daemon=True
        ).start()
        return True

    def _speech_connect(self, closes: int) -> None:
        """A speech start's connect (its own thread): ``ready`` with the close count it saw."""
        try:
            self.ready(closes=closes)
        except Exception as exc:
            log.warning("realtime route: connect on speech: %s", type(exc).__name__)
        finally:
            with self._lock:
                self._speech_connects -= 1

    def _streak_loss(self) -> None:
        """A stored session was lost: one more step of the reset streak (``_reopen_at``)."""
        policy = self.stack.effective().connectivity.network  # never under _lock
        now = self.clock()
        with self._lock:
            if now - self._opened_at >= policy.probe_max_s:
                self._resets_in_row = 0  # it held long enough: not a flapping server
            self._resets_in_row += 1
            self._reopen_at = max(self._reopen_at, now + streak_delay(self._resets_in_row, policy))

    def _held_back(self) -> bool:
        """The backoff holds the next connect (``_lock`` held): a reset streak's ``_reopen_at``,
        or, after a failure, the ``realtime`` link's ``connectivity.network`` backoff."""
        if self.clock() < max(self._reopen_at, self._refused_until):
            return True
        retry = self.state == "fallback_local" or self.reason == "pseudonyms"
        return retry and not self.network.realtime_due()

    def _reconnect_soon(self, closes: int) -> None:
        """Have the background reconnect worker follow ``closes`` (the close count of the loss,
        the failed connect or the start), starting it when none runs. Nothing when a close came
        since: a session the robot closed is never reopened in the background."""
        with self._lock:
            if self._closed or self._closes != closes:
                return
            self._retry_closes = closes
            spawn = not self._retrying
            self._retrying = True
        self._retry_wake.set()
        if spawn:
            thread = threading.Thread(
                target=self._keep_connecting, name="realtime-reconnect", daemon=True
            )
            self._retry_thread = thread
            thread.start()

    def _keep_connecting(self) -> None:
        """The reconnect worker (its own thread): steps until ``_reconnect_step`` says it is
        over, waiting between steps on ``_retry_wake`` (a close cuts the wait short)."""
        try:
            while True:
                self._retry_wake.clear()
                wait = self._reconnect_step()
                if wait is None:
                    return
                if wait > 0:
                    self._retry_wake.wait(wait)
        except Exception as exc:
            log.warning("realtime route: background reconnect: %s", type(exc).__name__)
            with self._lock:
                self._retrying = False

    def _reconnect_step(self) -> float | None:
        """One step of the reconnect worker: the seconds to wait before the next one, or None
        when it is over (marked in the same critical section that decides it). An attempt is
        ``ready`` with the worker's close count (a turn's locks, checks and backoff). Over when:

        - a session is up;
        - a close came since the worker's close count;
        - there is no router or no session provider;
        - an attempt left the route blocked (except ``unavailable`` while the route's own link
          is offline: waited for, never connected through).
        """
        absent = self._router() is None or self.provider is None
        with self._lock:
            closes = self._retry_closes
            if absent or self._retry_over(closes):
                self._retrying = False
                return None
        blocked = self.blocked(self.stack.effective()) is not None
        wait = 0.0 if blocked else self._retry_wait()  # a block is recorded (ready) at once
        if wait > 0:
            return wait
        if self.ready(closes=closes):
            return 0.0  # the next step sees the session and ends
        route = self.route()
        offline = route is not None and not self.network.is_online(route.name)
        with self._lock:
            if self._retry_closes != closes or self._retry_over(closes):
                return 0.0  # a new start, a close or a session meanwhile: the next step decides
            down = self.state == "fallback_local"
            if not (down or (offline and (self.state, self.reason) == UNREACHABLE_STATE)):
                self._retrying = False
                return None
        # an attempt that scheduled no backoff (it changed nothing) waits its first step
        policy = self.stack.effective().connectivity.network
        return self._retry_wait() or policy.probe_initial_s

    def _retry_over(self, closes: int) -> bool:
        """(``_lock`` held.) A close came since ``closes``, or a session is up."""
        client = self._client
        up = client is not None and client.state == "connected"
        return self._closed or self._closes != closes or up

    def _retry_wait(self) -> float:
        """Seconds until the next attempt is due: ``_reopen_at``, and the backoff of the link
        that holds it (the ``realtime`` link after a failure, the route's own link while it is
        known unreachable)."""
        route = self.route()
        with self._lock:
            state, reason = self.state, self.reason
            reopen_in = max(self._reopen_at, self._refused_until) - self.clock()
        due_in = 0.0
        if state == "fallback_local":
            due_in = self.network.realtime_due_in()
        elif (
            (state, reason) == UNREACHABLE_STATE
            and route is not None
            and not self.network.is_online(route.name)  # back online: try now
        ):
            due_in = self.network.due_in(route.name)
        return max(0.0, reopen_in, due_in)

    def abandon(self, req: Request, estimate: int) -> None:
        """``req``'s run stops following it (barge-in, a failure, its own timeout): the
        response is cancelled when it is still in flight, and charged once when its
        ``response.done`` comes, when it expires, or when the session closes."""
        with self._lock:
            req.recorder = req.recorder or req.run
            req.run, req.estimate = None, max(req.estimate, estimate)
            in_flight = req in self._pending or (
                req.response_id is not None and self._live.get(req.response_id) is req
            )
            # its own client only: a gone one took the response with it
            client = self._client if in_flight and req.token is self._token else None
        if client is not None:
            # the plain subset cancel, no response_id: Pollen's server refuses one it does not
            # expect (an error, nothing cancelled), and this is the only active response
            self._cancel(client)

    def finish(self, req: Request) -> None:
        """``req``'s run is over (its ``response.done`` came, or the session is gone)."""
        with self._lock:
            self._forget(req)

    def _forget(self, req: Request) -> None:
        """(``_lock`` held.)"""
        if req in self._pending:
            self._pending.remove(req)
        if req.response_id is not None and self._live.get(req.response_id) is req:
            del self._live[req.response_id]

    def _give_up(self, reqs: list[Request]) -> None:
        """Requests that will get no ``response.done``: their estimate, once each."""
        for r in reqs:
            if self._first_charge(r, r.response_id, r.estimate):
                self.charge(r.estimate)
                self.note_response(None)

    def _note_estimate(self, response_id: str | None, tokens: int) -> None:
        """(``_lock`` held.) Remember the estimate charged for ``response_id`` (the last
        ``ESTIMATES_KEPT``), so a usage report that comes later charges only what its total
        adds."""
        if response_id is None:
            return
        self._estimated[response_id] = tokens
        while len(self._estimated) > ESTIMATES_KEPT:
            self._estimated.popitem(last=False)

    def _usage(self, report: protocol.UsageReport) -> None:
        """A server's token count for responses that ended before it (Gemini's
        ``turnComplete``), on any session, also one gone: the estimates already charged for its
        responses are taken off its total, the rest is charged (never below zero). A response
        is reported once: a report that names only responses already reported charges nothing;
        a report that names none charges its whole total."""
        with self._lock:
            fresh = [i for i in report.response_ids if i not in self._reported]
            if report.response_ids and not fresh:
                self._counts["usage_repeats"] += 1
                return
            self._reported.extend(fresh)
            charged = sum(self._estimated.pop(i, 0) for i in fresh)
            self._counts["usage_reports"] += 1
        self.charge(max(0, report.total_tokens - charged))

    def _first_charge(
        self, req: Request | None, response_id: str | None, estimate: int | None = None
    ) -> bool:
        """Whether this response is charged now (False when it already was): keyed by its
        request, and by its response id (a late ``response.done`` of a request given up).
        ``estimate``: the tokens about to be charged without the server's count, recorded in
        the same critical section, so a usage report that races the charge never misses it."""
        with self._lock:
            if req is not None and req.charged:
                return False
            if response_id is not None and response_id in self._charged:
                return False
            if req is not None:
                req.charged = True
            if response_id is not None:
                self._charged.append(response_id)
            if estimate is not None:
                self._note_estimate(response_id, estimate)
            return True

    def _current(self, token: _Token | None) -> bool:
        """Whether a callback comes from the current or the connecting client (``_lock`` held);
        None (a direct call) counts as current."""
        return token is None or token is self._token or token is self._connecting_token

    def _on_event(self, event: protocol.ServerEvent, token: _Token | None = None) -> None:
        """Route one server event (client thread) to the run that owns it; an event of a
        client that is no longer current is dropped and counted. Each handler checks the
        token in the same critical section that acts on it (a detach may come in between)."""
        if isinstance(event, protocol.SessionEvent):
            with self._lock:
                current = self._current(token)
                if current and event.output_rate_hz:
                    self.output_rate_hz = event.output_rate_hz
                if current and event.type == protocol.SESSION_UPDATED:
                    # S2: an echo without interrupt_response true is not honoured
                    honoured = event.interrupt_response is True
                    self._interrupt_honoured = (token or self._token, honoured)
            if not current and event.output_rate_hz:
                self._count("stale_callbacks")
            return
        if isinstance(event, protocol.UsageReport):
            self._usage(event)  # spent tokens, whichever session they were spent on
        elif isinstance(event, protocol.GoAway):
            self._go_away(token)
        elif isinstance(event, protocol.ResponseCreated):
            self._created(event, token)
        elif isinstance(event, protocol.ServerError):
            self._error(event, token)
        elif isinstance(event, OF_A_RESPONSE):
            self._response_event(event, token)
        elif isinstance(event, tuple(CONFIRMATIONS)):
            with self._lock:
                current = self._current(token)
                if current:  # the server confirmed a delete or a truncate (the HIL reads them)
                    acked = isinstance(event, protocol.ItemDeleted | protocol.ItemTruncated)
                    table = EMULATED if acked and event.emulated else CONFIRMATIONS
                    self._counts[table[type(event)]] += 1
            if not current:
                self._count("stale_callbacks")
        elif isinstance(event, OF_THE_INPUT):
            started = event.type == protocol.SPEECH_STARTED
            with self._lock:
                current = self._current(token)
                sink = self.input
                if current and started and self._interrupts(token or self._token):
                    self._interrupted(token or self._token)
                # the session the event is of, read with the check (a reset may follow at once)
                connecting = token is not None and token is self._connecting_token
                generation = self.generation + 1 if connecting else self.generation
                if current and isinstance(event, protocol.InputTranscript):
                    self._resets_in_row = 0  # the server answers: the reset streak ends
            if not current:
                self._count("stale_callbacks")
            elif sink is not None:
                sink.on_event(event, generation)
        elif isinstance(event, protocol.Unknown) and event.type == NOT_FOR_ME:
            # the voice service's turn was not for the robot: it settles the waiting streams
            with self._lock:
                current = self._current(token)
                sink = self.input
                connecting = token is not None and token is self._connecting_token
                generation = self.generation + 1 if connecting else self.generation
            if not current:
                self._count("stale_callbacks")
            elif sink is not None:
                sink.on_event(event, generation)
        elif isinstance(event, protocol.Unknown) and event.type == FORGOTTEN:
            self._forgotten(token)
        else:
            with self._lock:
                current = self._current(token)
            if not current:
                self._count("stale_callbacks")

    def _go_away(self, token: _Token | None) -> None:
        """The server will close this session soon (``goAway``): it is closed once nothing runs
        on it (``_leave``), and the server's own close is the backstop."""
        with self._lock:
            tok = token or self._token
            if tok is None or not self._current(token):
                self._counts["stale_callbacks"] += 1
                return
            tok.leaving = True
            self._counts["go_aways"] += 1
        self._leave(tok)

    def _leave(self, token: _Token | None) -> None:
        """Close a session its server is leaving (``goAway``) when nothing runs on it
        (``_hand_over``); the next one opens in the background. A burst whose turn has not
        begun yet is waited for: checked again once its transcript wait is over."""
        if token is None or not token.leaving:
            return
        if not self._hand_over(token, "go_away", "go_away_reconnects", reconnect=True):
            left = self._burst_left()
            if left > 0:
                timer = threading.Timer(left, self._leave, args=(token,))
                timer.daemon = True
                timer.start()

    def _burst_left(self) -> float:
        """Seconds a burst sent with no turn held since still counts as running (its
        ``transcript_timeout_s``), 0 when none does."""
        wait = self.stack.effective().voice.realtime_route.transcript_timeout_s
        with self._lock:
            at = self._burst_at
        return 0.0 if at is None else max(0.0, at + wait - time.monotonic())

    def _hand_over(self, token: _Token, reason: str, counter: str, *, reconnect: bool) -> bool:
        """Swap ``token``'s session for a new one when nothing runs on it: no request in flight,
        no turn holding the input (a tool round sends several requests), no burst waiting for
        its turn, nothing the server may still answer on its own (``busy``'s checks). It is
        detached and closed: not a loss (no backoff step, the link stays up); the next one
        opens in the background (``reconnect``) or on demand (the next speech start or turn),
        and the worker replays the
        history it lacks. False when it is busy or not the current session (nothing done)."""
        rt = self.stack.effective().voice.realtime_route
        sink = self.input
        unsettled = sink is not None and sink.unsettled(self.generation, rt.server_answer_wait_s)
        burst = self._burst_left() > 0
        with self._lock:
            busy = unsettled or burst or bool(self._held) or self._input_holds > 0
            busy = busy or any(r.token is token for r in (*self._pending, *self._live.values()))
            if busy or token is not self._token:
                return False
            self._counts[counter] += 1
            self._closes += 1
            self._close_reason = reason
            client, orphans = self._detach()
            closes = self._closes
            self._lost = True  # the next session is a reconnect
            self._reopen_after = reason
        self._retry_wake.set()
        self.events("session", reason)
        self._settle(orphans, reason)
        if client is not None:
            self._close_client(client, reason)
        if reconnect:
            self._reconnect_soon(closes)
        return True

    def _interrupts(self, token: _Token | None) -> bool:
        """Whether ``token``'s session interrupts its own answer when its VAD hears speech
        (``_lock`` held): ``interrupt_response`` true was the last sent to it (a barge-in's
        stream, S2) and its ``session.updated`` said so."""
        return self._interrupt_sent == (token, True) and self._interrupt_honoured == (token, True)

    def _interrupted(self, token: _Token | None) -> None:
        """The server's VAD heard speech on ``token``'s session while it interrupts (``_lock``
        held, S2, SPEC 8): it cancels the response it is generating on its own. Every response
        live there is marked: none of its later audio reaches the speaker, and a round it ends
        asks nothing more. The robot still cancels it when it stops (fail-safe); an error about
        that cancel is benign (``_error``)."""
        for req in self._live.values():
            if req.token is token and not req.interrupted:
                req.interrupted = True
                self._counts["server_interrupts"] += 1

    def _created(self, event: protocol.ResponseCreated, token: _Token | None) -> None:
        """Bind a ``response.created``. While live streams are allowed the audio input says
        first whether the server created it on its own for a stream's committed speech
        (``claim``): a stream that ended whole is answered by it (the worker's server turn
        takes it, a ``HeldResponse`` keeping its events until the run does); one that still
        streams is held and judged when it ends (``judged``); one cut, revoked or ambiguous is
        a fragment; a second response for a stream, or one while a turn runs, is a duplicate.
        Otherwise it is the oldest request the robot sent on that session. Anything else (a
        fragment, a duplicate, a response nobody asked for) is cancelled and its events are
        dropped: it never reaches the speaker."""
        rid = event.response_id or f"anon_{next(self._ids)}"
        now = self.clock()
        cfg = self.stack.effective()  # never under _lock
        with self._lock:
            if not self._current(token):
                self._counts["stale_callbacks"] += 1
                return
            connecting = token is not None and token is self._connecting_token
            generation = self.generation + 1 if connecting else self.generation
            sink = self.input
        own = streams_allowed(cfg) and sink is not None
        wait = cfg.voice.realtime_route.server_answer_wait_s
        claim = sink.claim(generation, wait) if own else None
        held: HeldResponse | None = None
        with self._lock:
            if not self._current(token):  # detached in between
                self._counts["stale_callbacks"] += 1
                return
            tok = token or self._token
            mine = [r for r in self._pending if r.token is tok]
            req = mine[0] if mine and claim is None else None
            if req is not None:
                self._pending.remove(req)
            else:  # the server answered on its own
                if claim is not None and claim.verdict in (ANSWER, WAIT) and self.server_turn:
                    held = HeldResponse()
                req = Request("", held, now, token=tok, generation=generation)
                if claim is not None and claim.verdict == WAIT and held is not None:
                    self._held[claim.job] = req
            req.response_id, req.last_event = rid, now
            self._live[rid] = req
            run = req.run
        if held is not None and claim is not None:
            held.deliver(event)  # first: the run that takes it reads its id
            if claim.verdict == WAIT:
                # judged when its stream ends (judged); a stream that ended between the claim
                # and the hold's registration above was judged with nobody to hear it
                if claim.job.judged is not None:
                    self.judged(claim.job, claim.job.judged, claim.items)
                return
            self._take_answer(req, generation, claim.job, claim.items)
            return
        if run is not None:
            run.deliver(event)
            return
        if req.event_id:
            reason = "abandoned"  # the robot's request, its run cut before it began
        elif claim is not None:
            reason = claim.verdict
        else:  # nothing owed: a second response on a streams session, else nobody asked
            reason = DUPLICATE if own else "unrequested"
        self._drop(req, reason)

    def judged(self, job: Any, verdict: str, items: tuple[str, ...]) -> None:
        """A response held while its stream still streamed (``WAIT``), judged now that the
        stream ended (any thread): the stream's answer, or a fragment. One whose session went
        meanwhile was settled with it: nothing more."""
        with self._lock:
            req = self._held.pop(job, None)
            live = req is not None and req.token is not None and req.token is self._token
        if req is None or not live:
            return
        if verdict == ANSWER:
            self._take_answer(req, req.generation, job, items)
        else:
            self._drop(req, verdict)

    def _take_answer(self, req: Request, generation: int, job: Any, items: Any) -> None:
        """A stream's whole answer: the worker's server turn takes it, or it is a duplicate
        (a turn runs; its words join that turn) and dropped. On a ``voice_service`` session a
        new spoken answer ends the reply the service gave before (it has one reply at a time:
        a ``start`` cuts the open one and drops a tool call's continuation), so the turn whose
        reply began is marked cut first (``service_cut``) and the answer is the next turn."""
        if req.token is not None and req.token.service:
            self._cut_by_service(None)
        if self._offer(ServerResponse(req, generation, job, tuple(items))):
            self._count("server_responses")
        else:
            self._drop(req, DUPLICATE)

    def _cut_by_service(self, req: Request | None) -> None:
        """Tell the worker the voice service cut a reply (``service_cut``; client thread, no
        lock held): ``req``'s, or (None) the one of the turn running now."""
        cut = self.service_cut
        if cut is None:
            return
        try:
            cut(req)
        except Exception as exc:
            log.warning("realtime route: service cut: %s", type(exc).__name__)

    def _offer(self, offer: ServerResponse) -> bool:
        """Hand a server-created response to the worker; False when it is refused (a turn runs)
        or the worker raised."""
        take = self.server_turn
        if take is None:
            return False
        try:
            return bool(take(offer))
        except Exception as exc:
            log.warning("realtime route: server turn: %s", type(exc).__name__)
            return False

    def release(self, req: Request) -> None:
        """A server-created response the worker took but never followed (a failure or a cut
        before its run adopted it): dropped like a fragment's, so it stops and its items go
        (now when it already ended, else at its ``response.done``)."""
        self._drop(req, "abandoned")

    def _drop(self, req: Request, reason: str) -> None:
        """A response no run follows: its events are dropped (none reaches the speaker), it is
        cancelled and charged at its ``response.done``; a server-created one's items are deleted
        then (``_response_event``). The cancel names it (``response_id``) only when the server
        created it while another response the robot follows (live or sent) is on that session:
        a bare cancel could then stop that one instead (otherwise the plain subset event). A
        held one's items kept so far join them, or go now when it already ended."""
        held = req.run if isinstance(req.run, HeldResponse) else None
        kept = held.item_ids() if held is not None else []
        with self._lock:
            req.run = None
            server = not req.event_id
            req.dropped = server
            others = any(
                r is not req and r.run is not None and r.token is req.token
                for r in (*self._live.values(), *self._pending)
            )
            in_flight = req.response_id is not None and self._live.get(req.response_id) is req
            if req.token is self._token:
                client = self._client
            elif req.token is self._connecting_token:
                client = self._connecting
            else:
                client = None  # its session is gone, and its response with it
            rid = req.response_id if server and others else None
            gone = kept if not in_flight else []
            if in_flight:
                req.items += [i for i in kept if i not in req.items]
        if gone:
            self.delete_items(req.generation, gone)
        if reason in (FRAGMENT, DUPLICATE):
            self._count("server_fragments" if reason == FRAGMENT else "server_duplicates")
            self.events("turn", "server_response_dropped", why=reason)
        elif reason == "unrequested":
            self._count("unrequested")
        if client is not None and in_flight:
            self._cancel(client, rid)

    def _cancel(self, client: Any, response_id: str | None = None) -> None:
        """Send ``response.cancel`` with an event id of the robot's own (S2): an error about it
        names it, so it is never taken for the server declining a stream's answer."""
        event_id = f"{CANCEL_PREFIX}{next(self._ids)}"
        with self._lock:
            self._cancel_ids.append(event_id)
            if client is self._client:
                tok = self._token
            elif client is self._connecting:
                tok = self._connecting_token
            else:
                tok = None
            service = tok is not None and tok.service
        if service:
            self._service_stopped()  # the codec's stop drops every waiting text and say
        client.send(protocol.response_cancel(response_id, event_id))

    def _service_stopped(self) -> None:
        """Tell the worker the robot sends ``stop`` or ``forget`` on a ``voice_service``
        session (``service_stop``, no lock held): every text and say waiting there ends."""
        hook = self.service_stop
        if hook is None:
            return
        try:
            hook()
        except Exception as exc:
            log.warning("realtime route: service stop: %s", type(exc).__name__)

    def cancel_response(self) -> bool:
        """Cancel the response in flight (a call that ends the turn), as ``send_control``
        would, with the robot's own event id (``_cancel``)."""
        with self._lock:
            client = self._client or self._connecting
            for req in self._live.values():
                if req.run is not None and req.token is self._token:
                    req.cancel_sent = True  # its cancelled end is the robot's, not the server's
        if client is None:
            return False
        self._cancel(client)
        return True

    def _error(self, event: protocol.ServerError, token: _Token | None) -> None:
        """An ``error`` refuses the request whose ``event_id`` it echoes; others are only
        counted (by the client). A refusal for a tool call left open
        (``function_call_output_pending``, also one whose request is no longer tracked) and an
        error about a settling tool result (``send_output``: the call may still be open) reset
        the session (``pending_call_resets``, the reset streak's backoff applies): the server
        would refuse every later response on it. An error about one of the robot's own cancels
        (its event id, or the server's no-active-response code) is benign: the response ended,
        or the server's own interrupt cancelled it first (S2); it resolves no owed answer. On a
        ``voice_service`` session an error that names no event resolves the waiting streams
        only while no response is open there (else it fails that response)."""
        with self._lock:
            if not self._current(token):
                self._counts["stale_callbacks"] += 1
                return
            mine = event.event_id is not None and event.event_id in self._cancel_ids
            if mine or event.code == CANCEL_NOT_ACTIVE:
                self._counts["cancels_not_active"] += 1
                return
            tok = token or self._token
            req = next(
                (r for r in self._pending if r.event_id == event.event_id and r.token is tok),
                None,
            )
            if req is not None:
                self._pending.remove(req)
            run = req.run if req is not None else None
            generation = self.generation
            output = req is None and event.event_id in self._outputs
            self._outputs.discard(event.event_id or "")
            if event.code == PENDING_CALLS or output:
                # marked before the run hears the error: its fallback cue then names the reset
                self.last_reset = ("pending_calls", self.clock())
            # a voice_service error that names no event while a response is open fails that
            # response (the codec's), not the speech its streams wait to have answered
            replying = (
                tok is not None and tok.service and any(r.token is tok for r in self._live.values())
            )
        self.events("session", "server_error", code=event.code, request=req is not None)
        nameless = req is None and not output and event.event_id is None and not replying
        if nameless and self.input is not None:
            # about no client event: it may be the server declining to answer owed stream
            # speech (an active response); that entry is resolved (an error that names an
            # event the robot sent, a delete or a truncate, is about that event)
            self.input.poison(generation)
        if req is None:
            self._count("outputs_refused" if output else "errors_unrelated")
        else:
            self._count("refused")
            self._give_up([req])
            if run is not None:
                run.deliver(event)
        if (event.code == PENDING_CALLS or output) and self._reset(
            "pending_calls", "pending_call_resets", generation
        ):
            # a tool call is (or may be) still open: the server would refuse every later response
            log.warning("realtime: a tool call was left open; the session is reset")

    def _response_event(self, event: Any, token: _Token | None) -> None:
        done = isinstance(event, protocol.ResponseDone)
        with self._lock:
            if not self._current(token):
                self._counts["stale_callbacks"] += 1
                return
            tok = token or self._token
            mine = {k: r for k, r in self._live.items() if r.token is tok}
            rid = event.response_id
            if rid is None and len(mine) == 1:
                rid = next(iter(mine))
            req = mine.get(rid) if rid is not None else None
            if req is not None:
                req.last_event = self.clock()
                if done:
                    del self._live[rid]
                    self._resets_in_row = 0  # the server answers: the reset streak ends
            run = req.run if req is not None else None
            late = req is not None and req.interrupted and isinstance(event, protocol.AudioDelta)
            if late:  # the server cancelled it on the person's speech: none of it plays (S2)
                self._counts["late_audio_dropped"] += 1
                run = None
            own_cut = (
                done
                and run is not None
                and tok is not None
                and (tok.gemini or tok.service)
                and event.status == RESPONSE_CANCELLED
                and not (req.cancel_sent or req.interrupted)
                # a forget ends the open reply here: the robot asked for it
                and not (tok.service and self._forget_open)
            )
            if own_cut and req is not None:  # the server cut its answer: the turn asks no more
                req.interrupted = True
                self._counts["server_interrupts"] += 1
            # the voice service cut the reply (a person talked over it): the worker marks the
            # turn interrupted before the next event (the new answer's response.created)
            service_cut = own_cut and tok is not None and tok.service
            recorder = req.recorder if req is not None and run is None else None
            gone: list[str] = []
            if req is not None and req.dropped:
                item = protocol.response_item(event)
                if item and item not in req.items:
                    req.items.append(item)
                if done:
                    gone, req.items = list(req.items), []
        if service_cut:
            self._cut_by_service(req)
        if recorder is not None and isinstance(event, protocol.FunctionCall):
            recorder.note_call(event)  # a call after the cut still needs its output
        if done:
            self.network.report_realtime(True)  # real traffic: the session works
            self._account(event, req)
        if gone and req is not None:
            # a dropped response's audio and call items: the next answer must not read them,
            # and a call left open would refuse every later response (SPEC 8)
            self.delete_items(req.generation, gone)
        if req is None:
            self._count("foreign_events")
            return
        if run is not None:
            run.deliver(event)
        if done:
            self._leave(tok)

    def _account(self, done: protocol.ResponseDone, req: Request | None) -> None:
        """Every ``response.done`` is counted and charged once (keyed by its response id, or
        its request without one): its usage, or its request's estimate without one. The route
        is the one place that charges a response: the turn's, an abandoned one and an
        unrequested one alike."""
        estimate = req.estimate if req is not None and done.total_tokens is None else None
        if not self._first_charge(req, done.response_id, estimate):
            return
        self.note_response(done)
        if done.total_tokens is not None:
            self.charge(done.total_tokens)
        elif estimate is not None:
            self.charge(estimate)

    def _on_close(self, reason: str, token: _Token | None = None, code: int | None = None) -> None:
        """A client's socket closed. A session that was up and is lost on its own (not a close
        of the robot's) is reconnected in the background (``_reconnect_soon``); a connect that
        failed is handled by ``_connect``, which knows the close count it began with. A loss
        counts in the reset streak (``streak_delay``): a server that accepts sessions and drops
        them, never answering, is reconnected ever more slowly. A session that lived
        ``probe_max_s`` or more starts a new streak. A Gemini idle close (``_idle``) is no
        loss: the next speech start (``connect_on_speech``) or turn reconnects."""
        with self._lock:
            age = self.clock() - self._opened_at
            current = self._current(token)
            tok = token or self._token
            expected = tok is not None and tok.detached
            stored = tok is not None and tok is self._token  # an open session, not a connect
            closes = self._closes
            # the current client's requests; a detached client's were settled at the detach
            # (none should be left: swept anyway)
            reqs = self._take(tok) if tok is not None else []
        if not current:  # an old client's late close: the current session is not touched
            if not expected:
                self._count("stale_callbacks")
            self._settle(reqs, reason)
            return
        idle = stored and not reqs and tok is not None and self._idle(tok, reason, code, age)
        if (
            idle
            and tok is not None
            and self._hand_over(tok, IDLE_CLOSE, "idle_closes", reconnect=False)
        ):
            return  # Gemini closes a session idle for about two minutes: not a loss
        self._give_up(reqs)
        if reason not in OWN_CLOSES and reason != "closed":
            self.network.report_realtime(False)
            with self._lock:
                self._failures[reason] += 1
                self._lost = self._lost or self.state == "connected"
                self._reopen_after = reason
            self._set_state("fallback_local", reason)
            self.events("session", "lost", why=reason)
            if stored:
                self._streak_loss()
                self._reconnect_soon(closes)
        for r in reqs:
            if r.run is not None:
                r.run.closed(reason)

    def _idle(self, token: _Token, reason: str, code: int | None, age_s: float) -> bool:
        """Whether a server close is Gemini closing an idle session (S3 run 2026-11-12: 120 s,
        code 1008, no ``goAway``): a ``gemini_live`` session, code 1008 and at least
        ``idle_close_min_age_s`` old. A younger one (a refusal, a quota) or another code is a
        loss. ``_hand_over`` then checks that nothing ran on it."""
        min_age = self.stack.effective().voice.realtime_route.idle_close_min_age_s
        return (
            token.gemini
            and reason == "closed_by_server"
            and code == REFUSED_CLOSE
            and age_s >= min_age
        )

    # ----------------------------------------------------------------- sending

    def send(self, event: dict[str, Any], *, generation: int | None = None) -> bool:
        """Send a data-carrying event (text items, tool results, ``session.update``) through the
        send gate: the committed configuration must still fit the session, checked atomically
        with the send (SPEC 12). Refused: nothing is sent and the session is closed.
        ``generation``: only on that session (another one: nothing sent, False)."""
        return self._gated(event, generation=generation)

    def send_output(self, call_id: str, output: str, item_id: str, generation: int | None) -> bool:
        """Send the ``function_call_output`` of a call a cut or failed turn settles, on
        ``generation``'s session only, through the send gate. Its ``event_id`` is kept, so an
        error the server sends about it resets the session (``_error``)."""
        event_id = f"{EVENT_PREFIX}{next(self._events)}"
        event = protocol.function_output(call_id, output, item_id)
        event["event_id"] = event_id

        def track() -> None:  # under _lock, with the send
            self._outputs.add(event_id)

        return self._gated(event, track, generation)

    def _gated(
        self,
        event: dict[str, Any],
        track: Callable[[], None] | None = None,
        generation: int | None = None,
    ) -> bool:
        def gate(cfg: RoboEmotConfig) -> tuple[bool, Any]:
            client = self._client
            if client is None or client.state != "connected":
                return False, None
            if generation is not None and generation != self.generation:
                return False, None  # the session that holds the turn's words is gone
            if not self._fits(cfg, client):
                self._counts["sends_refused"] += 1
                return False, self._detach()
            if track is not None:
                track()
            if event.get("type") == protocol.SESSION_UPDATE and has_hint(event):
                self._counts["hint_sent"] += 1
            client.send(event)  # only queued on the client's loop: never blocks
            return True, None

        ok, stale = self._with_config(gate)
        if stale is not None:
            client, orphans = stale
            self._settle(orphans, "reconfigured")
            if client is not None:
                self._close_client(client, "reconfigured")
        return bool(ok)

    def hold_input(self) -> None:
        """A realtime turn begins: no audio burst until it ends (``release_input``), so another
        utterance's words never land between its ``response.create`` calls (a tool round)."""
        with self._lock:
            self._input_holds += 1
            self._burst_at = None  # its burst's turn began

    def hold_idle_input(self) -> bool:
        """``hold_input`` for a robot request that is no turn (a voice clip's recording),
        only while no burst sent waits for its turn (``_burst_left``): False, nothing held,
        when one does. Atomic with the bursts' own check of the hold."""
        wait = self.stack.effective().voice.realtime_route.transcript_timeout_s
        with self._lock:
            at = self._burst_at
            if at is not None and at + wait > time.monotonic():
                return False
            self._input_holds += 1
            return True

    def release_input(self) -> None:
        """The turn ended: bursts may go again, and a session its server is leaving closes
        now if nothing else runs on it (``_leave``)."""
        with self._lock:
            self._input_holds = max(0, self._input_holds - 1)
            token = self._token
        self._leave(token)

    def input_held(self) -> bool:
        with self._lock:
            return self._input_holds > 0

    def send_audio(
        self,
        pcm: bytes,
        *,
        gate: str,
        instructions: str,
        hold: Callable[[], str | None] = lambda: None,
        track: Callable[[int], None] | None = None,
    ) -> str | None:
        """Send one utterance's audio (PCM16 at ``voice.sample_rate_hz``, the closing silence
        included) as one burst: ``session.update`` with fresh ``instructions`` (a server that
        answers on its own then answers with them), the appends (each under half the message
        cap) and the commit. One gate decides the whole burst atomically with the send, on the
        committed configuration: the session fits (as ``send``), ``input: audio`` with the
        ``privacy.realtime_audio`` opt-in, ``gate`` is the configured ``audio_gate``, and the
        burst fits today's upload budget, which it then uses. None when it was queued, else the
        reason it was refused (nothing was sent): ``no_session``, ``input``, ``no_opt_in``,
        ``gate``, ``upload_budget``, ``turn`` (a realtime turn is in flight), what ``hold()``
        returns (``asleep``, ``speaking``, ``cancelled``: evaluated with the send, it may take
        only leaf locks) or ``refused`` (the session no longer fits: closed). ``track(generation)``
        runs with the send, under this lock: the session the burst goes to (the audio input
        reads where that session's input buffer ends in the same step, under its own lock)."""

        def burst(cfg: RoboEmotConfig) -> tuple[str | None, Any]:
            rt, voice = cfg.voice.realtime_route, decide(cfg)
            client = self._client
            if client is None or client.state != "connected":
                return "no_session", None
            if not self._fits(cfg, client):
                self._counts["sends_refused"] += 1
                return "refused", self._detach()
            seconds = len(pcm) / PCM_SAMPLE_BYTES / cfg.voice.sample_rate_hz
            if voice.input != "audio":
                why = "input"
            elif (held := hold()) is not None:
                why = held
            elif self._input_holds > 0:
                why = "turn"
            elif not cfg.privacy.realtime_audio:
                why = "no_opt_in"
            elif server_turns(cfg):
                why = "turns"  # the server ends the turns: audio only streams (stream_audio)
            elif voice.audio_gate not in (gate, STREAM_GATE):  # robot turns run: either gate
                why = "gate"
            elif self._uploaded() + seconds > rt.daily_upload_budget_s:
                why = "upload_budget"
            else:
                why = None
            self._audio_blocked = why
            if why is not None:
                return why, None
            self._upload_s += seconds
            self._burst_at = time.monotonic()  # a goAway waits for its turn (``_leave``)
            if track is not None:
                track(self.generation)
            update = self.session_update(cfg, instructions)
            if has_hint(update):
                self._counts["hint_sent"] += 1
            client.send(update)  # only queued: never blocks
            step = (
                rt.max_message_bytes // APPEND_SHARE_OF_CAP // PCM_SAMPLE_BYTES * PCM_SAMPLE_BYTES
            )
            for start in range(0, len(pcm), step):
                client.send(protocol.audio_append(pcm[start : start + step]))
            client.send(protocol.audio_commit())
            return None, (self._upload_day, self._upload_s)

        why, stale = self._with_config(burst)
        if why is None:
            self._save_upload(*stale)
            stale = None
        if stale is not None:
            client, orphans = stale
            self._settle(orphans, "reconfigured")
            if client is not None:
                self._close_client(client, "reconfigured")
        if why != "turn":  # a hold is not a refusal: the input counts it once (audio_held)
            self._count("audio_refused" if why is not None else "audio_sent")
        return why

    def stream_audio(
        self,
        pcm: bytes,
        *,
        instructions: str | None = None,
        tools: Any = None,
        closing: bool = False,
        hold: Callable[[], str | None] = lambda: None,
        track: Callable[[int], None] | None = None,
        generation: int | None = None,
        interrupt: bool = False,
    ) -> str | None:
        """Send one piece of a live stream (``turns: server``, SPEC 8 and 12): PCM16 at
        ``voice.sample_rate_hz`` in appends of at most half the message cap, never a commit
        (the server's VAD ends the turn). Every piece passes the gate of ``send_audio`` on the
        committed configuration, atomically with its send: the session fits, ``input: audio``
        with server turns (which need ``privacy.realtime_audio_unaddressed``; refused
        ``no_unaddressed_opt_in`` without it), the ``privacy.realtime_audio`` opt-in,
        ``audio_gate: server_gates`` (else ``gate``), what ``hold()`` returns
        (``speaking``, ``asleep``, ``cancelled``; not asked for the ``closing`` silence, which
        carries no sound) and today's upload budget, which each piece uses. The opening piece
        (``instructions`` given) goes first with a ``session.update`` carrying them (and
        ``tools``, None: left as they are; the server's own answer reads both), is refused
        while a realtime turn is in flight (``turn``) and keeps ``close_silence_ms`` of the
        budget in reserve, so the stream's closing silence always fits (on a ``voice_service``
        session a barge-in's opening, ``interrupt``, is not refused for the turn: step 9c);
        ``track(generation)``
        runs with it. A later piece names its stream's session (``generation``): on another
        one (a reconnect between pieces) it is refused ``no_session``. The day's count is saved
        with the opening and the closing piece. None when it was queued, else the reason it was
        refused (nothing sent)."""

        def piece(cfg: RoboEmotConfig) -> tuple[str | None, Any]:
            rt = cfg.voice.realtime_route
            client = self._client
            if client is None or client.state != "connected":
                return "no_session", None
            if generation is not None and generation != self.generation:
                return "no_session", None  # the stream's session is gone: not on a new one
            if not self._fits(cfg, client):
                self._counts["sends_refused"] += 1
                return "refused", self._detach()
            rate = cfg.voice.sample_rate_hz
            seconds = len(pcm) / PCM_SAMPLE_BYTES / rate
            opening = instructions is not None
            # a barge-in's stream on a voice_service session (step 9c): a segment over the
            # reply opens while a turn holds the input; the service decides about the reply
            token = self._token
            over_reply = interrupt and token is not None and token.service
            reserve = 0.0 if closing else close_samples(rate, cfg) / rate
            if not server_turns(cfg):
                why: str | None = turns_fallback(cfg) or "turns"
            elif not cfg.privacy.realtime_audio:
                why = "no_opt_in"
            elif decide(cfg).audio_gate != STREAM_GATE:
                why = "gate"
            elif not closing and (held := hold()) is not None:
                why = held
            elif opening and self._input_holds > 0 and not over_reply:
                why = "turn"
            elif self._uploaded() + seconds + reserve > rt.daily_upload_budget_s:
                why = "upload_budget"
            else:
                why = None
            if not closing or why is not None:  # the closing silence keeps why audio stopped
                self._audio_blocked = why
            if why is not None:
                return why, None
            self._upload_s += seconds
            if track is not None:
                track(self.generation)
            if opening:
                # S2: only a barge-in's stream lets the server interrupt its own answer
                update = self.session_update(cfg, instructions, tools, interrupt=interrupt)
                self._interrupt_sent = (self._token, interrupt and server_turns(cfg))
                if has_hint(update):
                    self._counts["hint_sent"] += 1
                client.send(update)  # only queued: never blocks
                if token is not None and token.service:
                    self._conversation_open = True  # ``forget`` closes it
                    if situation is not None:  # right before the segment's first sound
                        charged.append(self._note_situation(situation))
                        client.send(protocol.session_situation(situation))
            step = (
                rt.max_message_bytes // APPEND_SHARE_OF_CAP // PCM_SAMPLE_BYTES * PCM_SAMPLE_BYTES
            )
            for start in range(0, len(pcm), step):
                client.send(protocol.audio_append(pcm[start : start + step]))
            return None, (self._upload_day, self._upload_s) if opening or closing else None

        # voice_service: the situation of this moment, built before the gate (never under
        # _lock); None when it is late or failed: the sound goes without a new one
        situation = self._opening_situation() if instructions is not None else None
        charged: list[int] = []
        why, stale = self._with_config(piece)
        if why is None:
            if stale is not None:
                self._save_upload(*stale)
            stale = None
            if charged and charged[0]:
                self.charge(charged[0])  # the situation, when sent (step 10)
        if stale is not None:
            client, orphans = stale
            self._settle(orphans, "reconfigured")
            if client is not None:
                self._close_client(client, "reconfigured")
        if instructions is not None:
            self._count("streams_refused" if why is not None else "streams")
        elif why is not None:
            self._count("stream_pieces_refused")
        return why

    def save_upload(self) -> None:
        """Save the day's upload seconds now (a stream cut or revoked part way)."""
        with self._lock:
            day, seconds = self._upload_day, self._upload_s
        self._save_upload(day, seconds)

    def _uploaded(self) -> float:
        """Seconds of audio sent today (``_lock`` held). Only a later date starts from zero: a
        clock that jumps back (no RTC, an NTP fix, a time zone) keeps the day's count."""
        today = self._today()
        if self._upload_day is None or today > self._upload_day:
            self._upload_day, self._upload_s = today, 0.0
        return self._upload_s

    def _load_upload(self) -> None:
        """The day's upload seconds from the data folder, so a restart keeps the cap. A file
        that cannot be read counts today as spent (fail closed); none is a fresh day."""
        path = self._upload_path
        if path is None or not path.exists():
            return
        try:
            data = json.loads(path.read_text())
            day = dt.date.fromisoformat(data["day"])
            seconds = data["seconds"]
            number = isinstance(seconds, int | float) and not isinstance(seconds, bool)
            if not number or not math.isfinite(seconds) or seconds < 0:
                raise ValueError("upload seconds")  # a value that would open the cap
            # a stored day after today (a clock that jumped forward, then back) is today: its
            # seconds count until the date really moves forward
            self._upload_day, self._upload_s = min(day, self._today()), float(seconds)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("realtime route: upload count unreadable (%s): today counts as spent",
                        type(exc).__name__)  # fmt: skip
            self._upload_day, self._upload_s = self._today(), float("inf")

    def _save_upload(self, day: dt.date | None, seconds: float) -> None:
        """Write ``(day, seconds)`` atomically, mode 0600 (outside ``_lock``: disk, not the
        network). A failure is logged by type; the count in memory still holds."""
        path = self._upload_path
        if path is None or day is None:
            return
        try:
            fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
            tmp = Path(name)
            try:
                with os.fdopen(fd, "w") as handle:
                    os.fchmod(handle.fileno(), UPLOAD_FILE_MODE)
                    record = {"day": day.isoformat(), "seconds": seconds}
                    handle.write(json.dumps(record, allow_nan=False))
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, path)
            except BaseException:
                with contextlib.suppress(OSError):
                    tmp.unlink()
                raise
        except (OSError, ValueError) as exc:  # ValueError: a count that is not finite
            log.warning("realtime route: upload count not saved (%s)", type(exc).__name__)

    def upload_left_s(self, cfg: RoboEmotConfig) -> float:
        """Seconds of audio today's upload budget still allows."""
        with self._lock:
            used = self._uploaded()
        return max(0.0, cfg.voice.realtime_route.daily_upload_budget_s - used)

    def forget(self) -> None:
        """Ask the voice service to forget the conversation (``session.forget``): sent now on
        an open ``voice_service`` session, and kept open until ``forgotten`` comes from the
        session it was last sent on; until then each next session sends it first (a connection
        lost meanwhile, a reset, sleep, a close). Asked again before its ``forgotten`` it does
        no harm (one open forget). Never blocks (no connect is waited for, nothing is read from
        the configuration stack: the send is only queued) and may be called from any thread.
        It carries no data and is not gated."""
        with self._lock:
            self._forget_open = True
            self._conversation_open = False  # the conversation closed: a renewal may follow
            self._situation_last = (None, "")  # the codec sends (and charges) the next again
            client, token = self._client, self._token
            up = client is not None and token is not None and token.service
            if up:
                self._forget_on = token
        if up:
            self._service_stopped()  # the forget ends every text and say that waits
            client.send(protocol.session_forget())

    def _opening_situation(self) -> str | None:
        """The situation for a stream's opening on a ``voice_service`` session (``situation``,
        the worker's: bounded, None when late or failed); None on any other session. Never
        called under ``_lock``; a failure is logged by type only."""
        with self._lock:
            token = self._token
        if token is None or not token.service:
            return None
        try:
            return self.situation()
        except Exception as exc:
            log.warning("realtime route: situation: %s", type(exc).__name__)
            return None

    def _note_situation(self, text: str) -> int:
        """(``_lock`` held, with the send of ``text``.) The tokens to charge for a situation:
        its estimate when its text differs from the last one sent on this session (the codec
        sends only a changed text), else 0."""
        fresh = self._situation_last != (self._token, text)
        self._situation_last = (self._token, text)
        if not fresh:
            return 0
        self._counts["situations_sent"] += 1
        return len(text) // CHARS_PER_TOKEN

    def send_situation(self, text: str) -> bool:
        """Send ``text`` as ``session.situation`` on the open ``voice_service`` session through
        the send gate (right before a text the robot starts, step 10), charged when it changed.
        False, nothing sent, on any other session, with none open or when the gate refuses."""
        with self._lock:
            token = self._token
        if token is None or not token.service:
            return False
        charged: list[int] = []
        sent = self._gated(
            protocol.session_situation(text), lambda: charged.append(self._note_situation(text))
        )
        if sent and charged and charged[0]:
            self.charge(charged[0])
        return sent

    def renew_character(self) -> bool:
        """A changed robot character (persona, name, register or safety, step 10): when the open
        ``voice_service`` session's ``hello`` carried another character, close it and open a
        new one (the same conversation id, the new character) in the background, but only
        while no conversation is open, no request is in flight or held, no turn holds the
        input, no segment waits and no connect is in flight. Several changes before this call
        give one new session; a character equal to the session's gives none. True when it
        renewed. The worker calls it when it is idle; never blocks on the network."""
        with self._lock:
            token = self._token
            if not (token is not None and token.service and self._idle_for_renewal()):
                return False
            sent = token.character
        if self.segment_waits():
            return False
        try:
            character = self.character()
        except Exception:  # CharacterBlocked: the route's block closes the session instead
            return False
        if sent is None or character is None or dict(character) == sent:
            return False  # (a session whose hello carried none is not renewed for one)
        with self._lock:
            if self._token is not token or not self._idle_for_renewal():
                return False  # something started meanwhile: the next idle moment decides
            self._counts["character_renewals"] += 1
            self._closes += 1
            self._close_reason = CHARACTER_CHANGED
            client, orphans = self._detach()
            closes = self._closes
            self._reopens += 1
        self._retry_wake.set()
        self._settle(orphans, CHARACTER_CHANGED)
        if client is not None:
            self._close_client(client, CHARACTER_CHANGED)
        threading.Thread(
            target=self._reopen, args=(closes,), name="realtime-connect", daemon=True
        ).start()
        return True

    def _idle_for_renewal(self) -> bool:
        """(``_lock`` held.) The open session runs nothing a renewal would cut: no conversation,
        no request in flight or held, no turn holding the input, no connect in flight."""
        client = self._client
        return (
            client is not None
            and client.state == "connected"
            and not self._closed
            and not self._conversation_open
            and not self._pending
            and not self._live
            and not self._held
            and self._input_holds == 0
            and not self._in_flight()
        )

    def _forgotten(self, token: _Token | None) -> None:
        """The voice service's ``forgotten`` (client thread): it closes the open forget only
        when it comes from the session the forget was last sent on and that session is still
        the current one; an older session's never does."""
        with self._lock:
            tok = token or self._token
            mine = tok is not None and tok is self._token and tok is self._forget_on
            if mine:
                self._forget_open, self._forget_on = False, None
            current = self._current(token)
        if not current:
            self._count("stale_callbacks")

    def stream_silence(
        self, samples: int, *, hold: Callable[[], str | None] = lambda: None
    ) -> str | None:
        """Send ``samples`` of zero-valued PCM16 on the open ``voice_service`` session (the
        listener's silence in place of a segment that fails its check, SPEC 8): appends of at
        most half the message cap, beside ``stream_audio``. The live stream gate is kept, on
        the committed configuration and atomically with the send (the session fits, server
        turns with the ``privacy.realtime_audio`` opt-in, ``audio_gate: server_gates``, and
        what ``hold()`` returns: ``asleep``), but not the robot's speech nor a realtime turn in
        flight: silence carries no sound. It uses no upload budget, sends no
        ``session.update`` and opens no stream. None when it was queued, else why it was
        refused (nothing sent): ``no_session`` (none open: it is dropped, never kept for the
        next one), ``protocol`` (not a ``voice_service`` route), ``refused`` (the session no
        longer fits: closed) or the stream gate's reason."""
        pcm = bytes(max(0, int(samples)) * PCM_SAMPLE_BYTES)

        def piece(cfg: RoboEmotConfig) -> tuple[str | None, Any]:
            rt, route = cfg.voice.realtime_route, self.route(cfg)
            client = self._client
            if client is None or client.state != "connected" or not pcm:
                return "no_session", None
            if not self._fits(cfg, client):
                self._counts["sends_refused"] += 1
                return "refused", self._detach()
            if route is None or route.protocol != VOICE_SERVICE:
                why: str | None = "protocol"
            elif not server_turns(cfg):
                why = turns_fallback(cfg) or "turns"
            elif not cfg.privacy.realtime_audio:
                why = "no_opt_in"
            elif decide(cfg).audio_gate != STREAM_GATE:
                why = "gate"
            else:
                why = hold()
            if why is not None:
                return why, None
            step = (
                rt.max_message_bytes // APPEND_SHARE_OF_CAP // PCM_SAMPLE_BYTES * PCM_SAMPLE_BYTES
            )
            for start in range(0, len(pcm), step):
                client.send(protocol.audio_append(pcm[start : start + step]))
            return None, None

        why, stale = self._with_config(piece)
        if stale is not None:
            client, orphans = stale
            self._settle(orphans, "reconfigured")
            if client is not None:
                self._close_client(client, "reconfigured")
        return why

    def send_control(self, event: dict[str, Any]) -> bool:
        """Send an event that carries no data (``response.cancel``, ``conversation.item.delete``
        and ``.truncate``; any other is refused): ungated, also on a client still connecting."""
        if event.get("type") not in CONTROL_EVENTS:
            return False
        with self._lock:
            client = self._client or self._connecting
        if client is None:
            return False
        client.send(event)
        if event["type"] == protocol.ITEM_TRUNCATE:
            self._count("items_truncated")
        return True

    def new_item_id(self) -> str:
        """An id for an item the robot creates (user text, a tool result)."""
        return f"{ITEM_PREFIX}{self.generation}_{next(self._ids)}"

    def delete_items(self, generation: int, item_ids: list[str]) -> int:
        """Delete items of the current server session (older ones died with theirs)."""
        if generation != self.generation or not self.connected:
            return 0
        sent = sum(self.send_control(protocol.item_delete(item)) for item in item_ids)
        self._count("items_deleted", sent)
        return sent

    # ----------------------------------------------------------------- accounting

    def charge(self, tokens: int) -> None:
        """Count ``tokens`` against the route's daily budget (usage, or the chars/4 estimate)."""
        route, router = self.route(), self._router()
        if route is not None and router is not None and tokens > 0:
            router.charge(route.name, tokens)
            if router.used(route.name) >= route.daily_token_budget:
                self._egress = False  # blocked (budget) until a new day's ready()
                self.close_soon("budget")  # spent: nothing more goes to the route today

    def note_response(self, done: protocol.ResponseDone | None) -> None:
        with self._lock:
            self._statuses[done.status if done is not None else "none"] += 1
            if done is not None:
                for stage, value in done.latency_s.items():
                    self._stages[stage].append(value)

    def note_first_audio(self, ms: float, *, turns: str) -> None:
        """A turn's first audio delta, from the end of speech it answers (``latency_ms
        .first_audio``); ``turns``: the mode it ran in (``by_turns``)."""
        with self._lock:
            self._first_audio_ms.append(ms)
            self._by_turns[turns]["first_audio"].append(ms)

    def note_turn(self, ms: float, *, turns: str) -> None:
        """The local VAD end of speech of the utterance a turn answers to the first audio of
        its answer handed to the speech output, in both turn modes (``latency_ms.turn``);
        ``turns``: the mode the turn ran in (``by_turns``)."""
        with self._lock:
            self._turn_ms.append(ms)
            self._by_turns[turns]["turn"].append(ms)

    def note_transcript(self, ms: float, *, turns: str) -> None:
        """End of the user's speech to the server's transcript of it (SPEC 13, the HIL);
        ``turns``: ``server`` for a stream's, ``robot`` for a burst's (``by_turns``)."""
        with self._lock:
            self._transcript_ms.append(ms)
            self._by_turns[turns]["transcript"].append(ms)

    def note_barge_in(self, turns: str, seconds: float) -> None:
        """A barge-in stopped the robot's voice ``seconds`` after the person's speech onset, in
        the turn mode its episode started in (``by_turns.<mode>.onset_to_stop``, SPEC 13); the
        voice section keeps its own figures (``bargein.latency``)."""
        with self._lock:
            self._by_turns[turns]["onset_to_stop"].append(seconds * MS_PER_S)

    def reset_session(self, generation: int) -> bool:
        """Reset ``generation``'s session (``_reset``, counted ``input_resets``): an audio burst
        ended without its result while the server may still report on it, and its late items
        must never be taken for the next burst's (their callbacks are stale once the session is
        detached). False when that session is no longer the current one: nothing done."""
        return self._reset("input_reset", "input_resets", generation)

    def count(self, key: str, n: int = 1) -> None:
        self._count(key, n)

    def count_state(self, kind: str, state: str) -> None:
        """Count a turn (``kind`` ``turns``) or a skip (``skipped``) in its conversation state
        (SPEC 8, Conversation start); reported as ``<kind>_by_state``."""
        assert kind in self._by_state, kind
        with self._lock:
            self._by_state[kind][state] += 1

    def _count(self, key: str, n: int = 1) -> None:
        with self._lock:
            self._counts[key] += n

    # ----------------------------------------------------------------- report

    @property
    def audio_egress(self) -> bool:
        """Whether microphone audio may leave the robot now: ``input: audio`` with its opt-in
        and the route not blocked (never in text mode). Kept current by ``apply_config``,
        ``ready`` and a spent budget, so reading it never reads the configuration stack (the
        Live tab polls it)."""
        return self._egress

    def _note_egress(self, cfg: RoboEmotConfig, reason: str | None) -> None:
        audio = decide(cfg).input == "audio"
        self._egress = audio and cfg.privacy.realtime_audio and reason is None

    def _wire_report(self, current: dict[str, Any] | None) -> dict[str, Any] | None:
        """The Gemini codec's counts: the current session's and the totals of every session
        (``_lock`` held); None when no session spoke Gemini."""
        if current is None and not self._wire_totals:
            return None
        session = current["session"] if current is not None else {}
        more = current["total"] if current is not None else {}
        return {"session": session, "total": _merged(self._wire_totals, more)}

    def snapshot(self) -> dict[str, Any]:
        """The ``roboemot.realtime_route`` debug section (SPEC 12A): states, reason codes,
        counts and numbers only; the endpoint as ``scheme://host:port``."""
        cfg = self.stack.effective()
        rt, voice = cfg.voice.realtime_route, decide(cfg)
        with self._lock:
            client = self._client
        snap = client.snapshot() if client is not None else None
        with self._lock:
            if snap is not None:
                self._client_snapshot = snap
            snap = dict(self._client_snapshot)
            counts = dict(self._counts)
            by_state = {
                f"{kind}_by_state": {s: n[s] for s in CONVERSATION_STATES}
                for kind, n in self._by_state.items()
            }
            audio = voice.input == "audio"
            out = {
                "state": self.state,
                "reason": self.reason,
                "mode": voice.mode,
                "input": voice.input,
                "gate": voice.audio_gate if audio else None,  # text input: no audio gate
                "turns": "server" if server_turns(cfg) else "robot",  # who ends a turn
                "turns_fallback": turns_fallback(cfg),  # why turns: server runs as robot turns
                "endpoint": snap.get("endpoint"),
                "audio_egress": self._egress,
                "audio_blocked": self._audio_blocked,  # why the last burst was refused
                "platform_id_sent": bool(snap.get("platform_id_sent", False)),
                "provider_hosts": self.key_hosts,  # report keys must avoid "key"
                "generation": self.generation,  # server sessions opened so far
                "responses": dict(self._statuses),
                "failures": dict(self._failures),
                # an unreadable count is "spent": shown as the budget (the report is JSON)
                "upload_s_today": min(self._uploaded(), rt.daily_upload_budget_s),
                "upload_budget_s": rt.daily_upload_budget_s,
                "transcription_hint": {
                    "sent": counts.get("hint_sent", 0),
                    "refused": counts.get("hint_refused", 0),
                },
                # gemini_live: sessions that came up with languageCodes (the wire's
                # language_codes_sent counts setups sent with them, closed ones too), connects
                # whose setup with them was closed and the one without came up, the times that
                # made them refused, connects that left them out since
                "transcription_language": {
                    "sent": counts.get("language_sent", 0),
                    "suspect": counts.get("language_suspect", 0),
                    "refused": counts.get("language_refused", 0),
                    "skipped": counts.get("language_skipped", 0),
                },
                "latency_ms": {
                    "first_audio": summarise(list(self._first_audio_ms), LATENCY_LEVELS),
                    "transcript": summarise(list(self._transcript_ms), LATENCY_LEVELS),
                    "turn": summarise(list(self._turn_ms), LATENCY_LEVELS),
                    "by_turns": {
                        mode: {key: summarise(list(v), LATENCY_LEVELS) for key, v in keys.items()}
                        for mode, keys in self._by_turns.items()
                    },
                    "server": {
                        stage: summarise([v * MS_PER_S for v in values], LATENCY_LEVELS)
                        for stage, values in self._stages.items()
                        if values
                    },
                },
            }
        for key in COUNTERS:
            out[key] = counts.get(key, 0)
        out["unknown_events"] = snap.get("unknown", 0)
        out["oversize"] = snap.get("oversize", 0)
        out.update(by_state)
        with self._lock:  # a client let go is in the totals already, not the session's
            out["wire"] = self._wire_report(snap.get("wire") if client is not None else None)
        out["client"] = {k: v for k, v in snap.items() if k not in ("key_hosts", "wire")}
        return out


def _merged(totals: collections.Counter[str], more: dict[str, int]) -> dict[str, int]:
    """``totals`` plus ``more``, zero counts kept."""
    out = collections.Counter(totals)
    out.update(more)
    return dict(out)


STATE_COUNTS = ("turns", "skipped")  # counted by conversation state (count_state)
COUNTERS = (
    "opened",
    "reconnects",
    "connect_failures",
    "utterances_sent",
    "audio_sent",
    "audio_refused",
    "audio_held",
    "audio_reopen_wait",
    "streams",  # live streams opened (turns: server)
    "streams_refused",  # ... refused at their opening piece (nothing sent)
    "stream_pieces_refused",  # a later piece refused: the stream was cut
    "streams_revoked",  # open streams cancelled by a reload that no longer allows them
    "streams_cut",  # cut part way (a refused piece, the robot speaking, a gap): items deleted
    "audio_items",
    "audio_items_deleted",
    "audio_items_unnamed",
    "audio_items_undeletable",
    "audio_items_ambiguous",
    "items_deleted",
    "items_delete_confirmed",
    "items_truncated",
    "items_truncate_confirmed",
    "items_delete_emulated",  # acked by the wire codec: the server has no item delete (Gemini)
    "items_truncate_emulated",  # ... no item truncate
    "usage_reports",  # token counts that came after their responses ended (Gemini)
    "usage_repeats",  # ... naming only responses already reported: not charged again
    "go_aways",  # the server said it would close the session (Gemini goAway)
    "go_away_reconnects",  # ... closed once idle, reconnected in the background
    "idle_closes",  # Gemini closed an idle session (no loss): reconnected on demand
    # connects a speech start began on a session reopened on demand (connect_on_speech)
    "connects_on_speech",
    "audio_connect_wait",  # bursts that waited for a speech start's connect
    # bursts that waited for a session that failed or came within connect_wait_reserve_s of
    # their deadline: decoded locally, and answered
    "audio_connect_fallbacks",
    "setup_unready",  # a Gemini setup without the turn's tools: not sent, retried
    "transcripts",
    "transcript_timeouts",
    # transcripts that came after the listener stopped waiting (late, not missing)
    "transcripts_after_timeout",
    "unrequested",
    "server_responses",  # server-created responses a server turn took (turns: server)
    "server_fragments",  # ... for a stream cut, revoked or still streaming: cancelled, unheard
    "server_duplicates",  # ... a second for one stream, or one while a turn ran: cancelled
    "tool_calls",
    "skipped",  # the model called ignore_utterance before any of its audio played
    "skipped_late",  # ... after some played: cut like a barge-in
    "skips_refused",  # ignore_utterance after a skill acted in the turn: an error result
    "lines",
    "fallbacks_start",
    "fallbacks_mid_turn",
    "cut_mid_turn",
    "cuts",
    "refused",
    "errors_unrelated",
    "foreign_events",
    "stale_callbacks",
    "sends_refused",
    "resets",
    "input_resets",
    "pending_call_resets",  # a response refused for a tool call left open: session reset
    "unsettled_resets",  # the server could still answer a stream past the robot's wait: reset
    "revoke_resets",  # a revoke while the server's own answer ran: reset, its audio stops
    "outputs_refused",  # the server refused a settling tool result (the session is reset)
    # S2 (turns: server): live responses the server's VAD interrupted on its own, the robot's
    # cancels it left out for them, and their audio dropped after the interruption
    "server_interrupts",
    "cancels_not_active",  # errors about the robot's own cancels: benign, never poison
    "late_audio_dropped",
    "playback_confirms",  # speech_started of a barge-in's stream: the barge-in is confirmed
    "playback_unconfirmed_late",  # ... after the listener dropped it unconfirmed: ignored (S3)
    # voice_service (step 10): situations sent with a changed text (charged), and sessions
    # renewed once idle because the robot's character changed
    "situations_sent",
    "character_renewals",
)

# the server's confirmations of a delete and a truncate, and the counter each one moves
CONFIRMATIONS: dict[type, str] = {
    protocol.ItemDeleted: "items_delete_confirmed",
    protocol.ItemTruncated: "items_truncate_confirmed",
}
# ... and the counter of one a wire codec acknowledged itself (``emulated``)
EMULATED: dict[type, str] = {
    protocol.ItemDeleted: "items_delete_emulated",
    protocol.ItemTruncated: "items_truncate_emulated",
}

# the server events about the input audio (the audio input collects them)
OF_THE_INPUT = (protocol.SpeechBoundary, protocol.InputTranscript)

# the server events that name the response they belong to
OF_A_RESPONSE = (
    protocol.AudioDelta,
    protocol.AudioDone,
    protocol.ReplyTranscript,
    protocol.FunctionCall,
    protocol.ResponseDone,
)
