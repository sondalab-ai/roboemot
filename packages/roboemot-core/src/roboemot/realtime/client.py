"""WebSocket client of the realtime speech route (SPEC 8, Realtime speech route; SPEC 12, 12A).

:class:`RealtimeClient` runs on its own thread with its own event loop, like ``SpeechOutput``.
``connect`` allocates a session through the :class:`~roboemot.realtime.session.SessionProvider`,
checks the URL (``connect_target``), opens the socket and sends ``session.update``; it returns
once the server answered ``session.updated``, within the route's ``connect_timeout_s`` (else
``voice.realtime_route.connect_timeout_s``) for the whole sequence. Server events are parsed
and handed to ``on_event`` on the client thread; unknown ones are only counted.

Each session speaks through a wire codec (``wire``): ``OpenAIWire`` (the subset as is, every
``openai_realtime`` route) or, for a ``gemini_live`` route, a new ``GeminiWire`` per session (a
reconnect starts a new one: what the last one held, an answer, calls, outputs, is lost). The
codec runs on the client's loop only: ``encode`` inside the loop's send, and the events it
answers itself go through the same path as the server's (the response watchdog, then
``on_event``), on the loop, before its messages are written, so a fast server's answer never
reaches the owner before the ``response.created`` the codec made for it.

A ``voice_service`` route (the voice service's ``/v1/live``) gets a new ``VoiceServiceWire`` per
session with the client's conversation id (the owner's ``conversation``: the route's one id for
all its clients; random per client when none is given, as for the route check; the same across
its sessions, never logged, reported, in a repr or in the prompts ring) and the owner's
``character`` (asked at each connect; one that cannot be built refuses the session with
``character`` before the socket opens, so nothing is sent). Its codec's
``NOT_FOR_ME`` and ``FORGOTTEN`` events are handed out; every other ``Unknown`` is dropped. It
always allocates through ``DirectSession``, never sends the platform identifier, and has no
fallback or reopen update.
Its codec's bytes go as binary messages (never in the prompts ring), its dicts as text. On
``ready``, before the owner hears of it and before any audio, the service must list every
feature of ``VOICE_SERVICE_FEATURES`` (else ``service_too_old``) and, while ``local_only()``,
say ``llm_local: true`` (else ``pseudonyms``); a refusal closes the socket with only ``hello``
sent. A service whose ``llm_local`` is not true counts as not local after ``ready``. Its
version, voice, features and ``llm_local`` go in the snapshot, bounded.

A ``voice_service`` route over https with a stored ``certificate`` trusts that certificate and
nothing else (``_tls``: certificate, expiry and host name checks on); without one, the system's
certificates as for any route. A certificate the checks refuse ends the connect with
``certificate_refused`` before any HTTP request (no key, no ``hello``); other protocols keep
``connect_failed``. The certificate text is never logged, reported or in a repr: the snapshot's
``tls.fingerprint`` is its SHA-256 (capital hex pairs with colons), or None.

Transport rules:

- the only credential is one header, sent only when the URL rules allow it: ``Authorization``,
  or the bare key in ``x-goog-api-key`` for a ``gemini_live`` route (never in its URL); a route
  with a key whose header resolves empty never connects (``key_unavailable``);
- a provider that cannot allocate raises ``ProviderRefused``: the client closes with its reason
  code (``provider_http_<code>``, ...). ``platform_id()`` (the opt-in) is read at each
  allocation, and the snapshot keeps whether the last allocation request carried the platform
  identifier (``platform_id_sent``, also when the allocator then failed), never its value;
- no redirect is followed (the library would re-send the header to the new host), no proxy is
  used (websockets 15 would read the system's, which would see the key and the audio; 13 and
  14 have no proxy support), no compression, ``max_size`` is
  ``voice.realtime_route.max_message_bytes`` (a bigger message closes the socket, counted as
  ``oversize``);
- keepalive pings every ``send_timeout_s``, answered within ``send_timeout_s``;
- a send stuck longer than ``send_timeout_s`` aborts the socket (``send_stuck``); a socket lost
  while a write is blocked (the keepalive gave up first) is ``send_stuck`` too;
- after ``response.create`` the first server event must come within the route's
  ``first_token_timeout_s``, and every later one, until ``response.done``, within its
  ``stall_timeout_s``; otherwise the socket is closed (``stall``). Not on a ``voice_service``
  session: a text or say there waits for its ``start`` behind what the service is busy with (a
  segment, a person's answer), and the worker's response run bounds that wait and the reply's
  stalls (paused while the service is busy), so no clock of the client runs out meanwhile.

Nothing here logs or reports a key, the URL's path or query, audio, text or an identifier: the
library's own logger is silenced, exceptions are logged by type, and ``snapshot`` holds states,
reason codes, counts and the ``scheme://host:port`` endpoint only.
"""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import contextlib
import dataclasses
import inspect
import itertools
import logging
import secrets
import ssl
import threading
from collections import Counter
from collections.abc import Callable
from typing import Any

import httpx
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed

from .. import shutdown
from ..config.schema import (
    LLMRoute,
    RealtimeRouteConfig,
    certificate_fingerprint,
    realtime_connect_timeout_s,
    realtime_voice,
)
from ..llm.prompt import CharacterBlocked
from ..llm.prompt_log import PromptRing
from ..llm.pseudonyms import url_is_local
from . import protocol
from .gemini_wire import KEY_HEADER, GeminiWire
from .session import (
    GEMINI_LIVE,
    NO_KEY,
    VOICE_SERVICE,
    AllocationRequest,
    ConnectTarget,
    DirectSession,
    ProviderRefused,
    SessionProvider,
    UrlRefused,
    connect_target,
)
from .voice_service_wire import CONVERSATION_ID_BYTES, FORGOTTEN, NOT_FOR_ME, VoiceServiceWire
from .wire import OpenAIWire, Wire

log = logging.getLogger(__name__)
# The WebSocket library logs the request line (path and query), every header (the key) and
# frame previews (audio, text) at DEBUG: its logger is held silent whatever the root level is.
WIRE_LOG = logging.getLogger("roboemot.realtime.wire")
WIRE_LOG.setLevel(logging.CRITICAL + 1)
WIRE_LOG.propagate = False
# websockets 15 uses the system's proxy settings unless told not to; 13 and 14 have no proxy
# support (and would hand an unknown ``proxy`` argument to the socket layer), so there is
# nothing to turn off there. The realtime extra allows >=13,<16 (the robot's version is kept).
NO_PROXY: dict[str, Any] = (
    {"proxy": None} if "proxy" in inspect.signature(ws_connect.__init__).parameters else {}
)

AUTH_HEADER = "Authorization"
# Sent events whose type a server error can name by event_id (the client sends few per turn).
SENT_TYPES_KEPT = 64
BEARER = "Bearer "
CLOSE_TOO_BIG = 1009  # RFC 6455: message too big
BASE64_CHARS = 4  # every 4 base64 characters
BASE64_BYTES = 3  # carry 3 bytes
EVENT_PREFIX = "ev_"  # the client's own event ids (a refusal echoes the one it refuses)
# the server events of a response (they move the response watchdog)
RESPONSE_EVENTS = (
    protocol.ResponseCreated,
    protocol.AudioDelta,
    protocol.AudioDone,
    protocol.ReplyTranscript,
    protocol.FunctionCall,
    protocol.ResponseDone,
)
STATES = ("idle", "connecting", "connected", "closed")
# every Gemini session of this process, numbered: its codec's ids never repeat across sessions
_SESSIONS = itertools.count(1)
# the optional features of the voice service's ``ready`` the client needs (else service_too_old)
VOICE_SERVICE_FEATURES = ("character", "situation", "say", "text", "forget", "not_for_me")
# bounds of the service's own facts in the snapshot (its text is not trusted to be short)
SERVICE_TEXT_MAX_CHARS = 64
SERVICE_FEATURES_MAX = 32
_DIRECT = DirectSession()  # a voice_service route's provider, whatever the client was given
# the codec's wordless events a voice_service session hands out (every other Unknown is dropped)
SERVICE_UNKNOWNS = (NOT_FOR_ME, FORGOTTEN)
# a voice_service session whose character could not be built (the route's ``character`` block)
CHARACTER_REFUSED = "character"


class _NoRedirect(ws_connect):
    """``connect`` that never follows a redirect: a 3xx answer is a failed handshake."""

    def process_redirect(self, exc: Exception) -> Exception | str:
        return exc


class RealtimeClient:
    """One realtime session at a time over one WebSocket (see the module docstring).

    ``auth_headers`` (required) returns the route's ``Authorization`` header
    (``Router.auth_headers``); anything but that header is dropped. A route with a key whose
    header resolves empty (or cannot be read) is refused before anything is allocated or sent
    (``key_unavailable``); the header is sent only when the URL rules allow it. ``on_event``
    runs on the client thread for every server event of the subset, ``Malformed`` included;
    ``Unknown`` events are only counted (a ``voice_service`` session's ``NOT_FOR_ME`` and
    ``FORGOTTEN`` are also handed out). An exception it raises is counted and logged by type.
    ``conversation``: the id a ``voice_service`` session's ``hello`` carries (None: a random
    one of this client's own). ``on_close(reason)`` runs when a session fails or closes (a
    connect that fails, a socket lost, a stall, a stuck send, ``close``), on whichever thread
    saw it. ``may_send()`` is the owner's gate, asked right before ``session.update`` (the
    first data) is sent after the handshake; False refuses the session (``reconfigured``). While
    ``local_only()`` is true (``privacy.pseudonyms_to_cloud``: real names may not reach a cloud
    host) a connect host that is not local is refused (``pseudonyms``) before the socket opens:
    a provider may allocate a cloud host for a local ``base_url`` (SPEC 12).
    """

    def __init__(
        self,
        route: LLMRoute,
        settings: RealtimeRouteConfig,
        provider: SessionProvider,
        *,
        auth_headers: Callable[[], dict[str, str]],
        on_event: Callable[[protocol.ServerEvent], None] = lambda _ev: None,
        on_close: Callable[[str], None] = lambda _reason: None,
        local_only: Callable[[], bool] = lambda: False,
        may_send: Callable[[], bool] = lambda: True,
        platform_id: Callable[[], bool] = lambda: False,
        http_client_factory: Callable[[], httpx.AsyncClient] | None = None,
        prompts: PromptRing | None = None,
        conversation: str | None = None,
        quiet: Callable[[str], bool] = lambda _reason: False,
        character: Callable[[], dict[str, Any] | None] = lambda: None,
    ) -> None:
        self.route, self.settings, self.provider = route, settings, provider
        # whether the route already warned of the lasting refusal ``reason`` (its retries log
        # the refusal at debug, not again as a warning)
        self._quiet = quiet
        self._prompts = prompts  # the Live tab's LLM prompts ring: each sent frame (``_tap``)
        self._auth_headers = auth_headers
        self._on_event = on_event
        self._on_close = on_close
        self._local_only = local_only
        self._may_send = may_send
        self._platform_id = platform_id
        self._http_client_factory = http_client_factory
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready = threading.Event()
        self._ws: ClientConnection | None = None
        self._send_lock: asyncio.Lock | None = None
        self._receiver: asyncio.Task[None] | None = None
        self._awaiting = False  # a response.create was sent and its response.done not seen
        self._awaiting_id: str | None = None  # event_id of that response.create
        self._event_ids = itertools.count(1)
        self._watchdog: asyncio.TimerHandle | None = None
        self._dropping: asyncio.Future[None] | None = None
        self._sending = False  # a write is in flight (a socket lost meanwhile is a stuck send)
        self._target: ConnectTarget | None = None
        self._refused_host: str | None = None  # the connect host the key was refused for
        # the last server error: its code and the type of our event it names (never its text)
        self._server_error: tuple[str | None, str | None] = (None, None)
        self._sent_types: collections.OrderedDict[str, str] = collections.OrderedDict()
        self._platform_id_sent = False  # the last allocation request carried the identifier
        # connect's fallback update: None (not sent), "preferred" (sent first), "resent"
        self._update_fallback: str | None = None
        # connect's reopen update (gemini_live): None (not sent), "preferred", "reopened"
        self._reopen_how: str | None = None
        self._wire: Wire = OpenAIWire(settings.max_message_bytes)  # the session's (``_connect``)
        # voice_service: the conversation id ``hello`` carries: the owner's (``conversation``,
        # the route's one id for all its clients), else random per client; the same across the
        # client's sessions; never logged, reported or in a repr
        self._conversation = conversation or secrets.token_hex(CONVERSATION_ID_BYTES)
        # voice_service: the robot's character for each session's ``hello`` (asked at each
        # connect); one that cannot be built (it raises) refuses the session (``character``)
        # before the socket opens. Never logged, reported or in a repr
        self._character = character
        self._character_refused = False
        # voice_service: what the last ``ready`` said (bounded), None before one or elsewhere
        self._service: dict[str, Any] | None = None
        # the stored certificate's SHA-256 for the report (never its text), None without one
        self._fingerprint = certificate_fingerprint(route.certificate)
        self.state = "idle"
        self.reason: str | None = None
        self.close_code: int | None = None  # the server's close code of the last failure
        # the codec counts of the sessions before the current one (``_connect`` adds them)
        self._wire_totals: collections.Counter[str] = collections.Counter()
        self._counts: collections.Counter[str] = collections.Counter()
        self._failures: collections.Counter[str] = collections.Counter()
        self._malformed: collections.Counter[str] = collections.Counter()

    def __repr__(self) -> str:
        return f"RealtimeClient(route={self.route.name!r}, state={self.state!r})"

    def _log_refusal(self, reason: str) -> Callable[..., None]:
        """The log call for a refusal ``reason``: a warning, or debug when the route already
        warned of this lasting refusal (``quiet``), so its retries do not repeat it."""
        try:
            quiet = self._quiet(reason)
        except Exception:
            quiet = False
        return log.debug if quiet else log.warning

    # ----------------------------------------------------------------- lifecycle

    def start(self) -> None:
        """Start the client thread and its loop (idempotent)."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="realtime-client", daemon=True)
        self._thread.start()
        self._ready.wait()

    def _run(self) -> None:
        loop = self._loop = asyncio.new_event_loop()
        loop.set_exception_handler(_quiet_exception)
        asyncio.set_event_loop(loop)
        self._send_lock = asyncio.Lock()
        loop.call_soon(self._ready.set)
        try:
            loop.run_forever()
        finally:
            with contextlib.suppress(Exception):
                loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()

    def _submit(self, coro: Any) -> concurrent.futures.Future[Any]:
        if self._loop is None:
            coro.close()
            raise RuntimeError("realtime client not started")
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def _submit_send(self, coro: Any) -> concurrent.futures.Future[bool]:
        """``_submit`` for a send: without a running loop (never started, or closed) the future
        is already resolved to False and the send is counted as dropped."""
        try:
            return self._submit(coro)
        except RuntimeError:
            self._count("dropped")
            done: concurrent.futures.Future[bool] = concurrent.futures.Future()
            done.set_result(False)
            return done

    def connect(
        self,
        session_update: dict[str, Any],
        fallback: dict[str, Any] | None = None,
        prefer_fallback: Callable[[str], bool] = lambda _origin: False,
        timeout_s: float | None = None,
        reopen: dict[str, Any] | None = None,
        prefer_reopen: Callable[[], bool] = lambda: False,
    ) -> bool:
        """Open a session and wait for ``session.updated`` (blocking; never call it from the
        client thread). False on any failure, with ``reason`` set to a code (and
        ``close_code`` to the server's close code when it closed the socket). The wait is
        bounded by ``timeout_s`` (what is left of the owner's connect budget; None: the route's
        ``connect_timeout_s``) plus ``send_timeout_s`` for the socket's own close: a close
        from another thread stops the loop, and the connect's future would never resolve.
        ``fallback``: the update sent once, on the same socket, when the server answers the first
        with an ``error`` (the only event sent yet, so the error is about it) whose code is not
        an account error (``protocol.ACCOUNT_ERRORS``), or sent in its place when
        ``prefer_fallback(origin)`` holds for the connect endpoint; the snapshot's
        ``update_fallback`` says which (``resent``, ``preferred``) or None.
        ``reopen`` (``gemini_live`` only, which refuses a setup by closing the socket: one setup
        per socket): the update sent once on a new socket (and codec) when the server closes
        the first with a close code before ``setupComplete`` (also while the setup is being
        written), within the same deadline, or sent in the first one's place when
        ``prefer_reopen()``; a close without a close code (1006: no close frame, a network
        loss) is a connect failure as before. The snapshot's ``reopen`` says which
        (``reopened``, ``preferred``) or None."""
        self.start()
        budget = self._connect_timeout_s() if timeout_s is None else timeout_s
        future = self._submit(
            self._connect(session_update, fallback, prefer_fallback, budget, reopen, prefer_reopen)
        )
        s = self.settings
        try:
            return bool(future.result(budget + s.send_timeout_s))
        except (concurrent.futures.TimeoutError, concurrent.futures.CancelledError):
            future.cancel()
            with self._lock:
                fire = self.state != "closed"
                if fire:
                    self._failures["connect_timeout"] += 1
                    self.state, self.reason = "closed", "connect_timeout"
            if fire:
                self._closed_cb("connect_timeout")
            return False

    def send(self, event: dict[str, Any]) -> concurrent.futures.Future[bool]:
        """Queue a client event (thread-safe). The future is True once it is written, False when
        there is no open socket or the send failed (a stuck send aborts the socket). The client
        does not judge what it sends: audio, like any data, leaves only through the owner's
        send gate (``RealtimeRoute``, SPEC 12)."""
        return self._submit_send(self._send(event))

    def close(self) -> None:
        """Close the socket and stop the thread (bounded by ``send_timeout_s`` each)."""
        loop, thread = self._loop, self._thread
        if loop is None or thread is None:
            return
        with contextlib.suppress(RuntimeError, concurrent.futures.TimeoutError):
            self._submit(self._close("closed")).result(self.settings.send_timeout_s * 2)
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(loop.stop)
        shutdown.join(thread, self.settings.send_timeout_s)
        self._thread = self._loop = None
        self._ready.clear()

    # ----------------------------------------------------------------- report

    def snapshot(self) -> dict[str, Any]:
        """States, reason codes and counts for the debug report (SPEC 12A): never a key, a
        path or query, audio, text or an identifier."""
        with self._lock:
            target = self._target
            service = self._service or {}
            return {
                "state": self.state,
                "reason": self.reason,
                "endpoint": target.origin if target else None,
                "refused_host": self._refused_host,  # url_key_host: a host only, never a path
                "server_error_code": self._server_error[0],
                "server_error_about": self._server_error[1],
                "local": target.local if target else None,
                "key_sent": target.send_key if target else False,
                "platform_id_sent": self._platform_id_sent,
                "update_fallback": self._update_fallback,
                "reopen": self._reopen_how,
                "key_hosts": list(self._session_provider().key_hosts),
                "close_code": self.close_code,
                "failures": dict(self._failures),
                "malformed": dict(self._malformed),
                "wire": self._wire_report(),
                # voice_service: its ``ready``'s facts, bounded (None or empty elsewhere)
                "service_version": service.get("version"),
                "service_voice": service.get("voice"),
                "service_features": list(service.get("features", ())),
                "service_llm_local": service.get("llm_local"),
                # the stored certificate the connection trusts, by SHA-256 (None: the system's)
                "tls": {"fingerprint": self._fingerprint},
                **{k: self._counts[k] for k in _COUNTERS},
            }

    # ----------------------------------------------------------------- loop side

    def _fail(self, reason: str, code: int | None = None) -> None:
        """The session failed or closed (``reason``; ``code``: the server's close code, kept as
        ``close_code`` for the owner, which reads it in its close hook)."""
        with self._lock:
            self._failures[reason] += 1
            self.reason, self.close_code = reason, code
            self.state = "closed"
        self._closed_cb(reason)

    def _closed_cb(self, reason: str) -> None:
        try:
            self._on_close(reason)
        except Exception as exc:
            self._count("callback_errors")
            log.warning("realtime route %s: close handler: %s", self.route.name, type(exc).__name__)

    def _count(self, key: str, n: int = 1) -> None:
        with self._lock:
            self._counts[key] += n

    def _note_platform_id(self) -> None:
        """The provider is about to send the platform identifier (the report says so)."""
        with self._lock:
            self._platform_id_sent = True

    def _note_sent(self, event: dict[str, Any]) -> None:
        """Remember the type of a client event by its ``event_id``, so a server error that names
        it can say which of our events it is about (the last ``SENT_TYPES_KEPT``)."""
        with self._lock:
            self._sent_types[event["event_id"]] = str(event.get("type"))
            while len(self._sent_types) > SENT_TYPES_KEPT:
                self._sent_types.popitem(last=False)

    def _tap(self, frame: dict[str, Any] | bytes) -> None:
        """Record a frame that left (after the codec) in the prompts ring, unless the connect
        host is local (real names, not a cloud request). The payload only: never the URL, a
        header or the key; the ring summarizes audio. A binary frame (the voice service's
        audio) never goes in, nor the conversation id (a ``session`` of ``hello``). A ring
        error never fails a send. Fails closed: no known target counts as local."""
        prompts, target = self._prompts, self._target
        if prompts is None or not prompts.enabled or target is None or ws_target_local(target):
            return
        if not isinstance(frame, dict):
            return
        if self.route.protocol == VOICE_SERVICE and "session" in frame:
            frame = {k: v for k, v in frame.items() if k != "session"}
        with contextlib.suppress(Exception):
            prompts.frame(self.route.name, self.route.protocol, frame)

    def _session_provider(self) -> SessionProvider:
        """The provider that allocates this route's sessions: a ``voice_service`` route always
        uses :class:`DirectSession` (its key goes to its own origin only)."""
        if self.route.protocol == VOICE_SERVICE:
            return _DIRECT
        return self.provider

    def _connect_timeout_s(self) -> float:
        """The connect budget of this route: its own ``connect_timeout_s`` when set, else the
        shared ``voice.realtime_route.connect_timeout_s`` (``realtime_connect_timeout_s``)."""
        return realtime_connect_timeout_s(self.route, self.settings)

    def _key(self) -> dict[str, str]:
        """The route's key as the one header its protocol takes, or nothing: the
        ``Authorization`` header as the router gives it, or for a ``gemini_live`` route the bare
        key in ``x-goog-api-key``."""
        value = self._auth_headers().get(AUTH_HEADER)
        if not value:
            return {}
        if self.route.protocol == GEMINI_LIVE:
            bare = value.removeprefix(BEARER).strip()
            return {KEY_HEADER: bare} if bare else {}
        return {AUTH_HEADER: value}

    def _wire_report(self) -> dict[str, dict[str, int]] | None:
        """The codec's counts (``_lock`` held): this session's and the totals since the client
        was built; None for the plain subset."""
        session = _wire_counts(self._wire)
        if session is None:
            return None
        total = Counter(self._wire_totals)
        total.update(session)  # update keeps the zero counts
        return {"session": session, "total": dict(total)}

    def _new_wire(self) -> Wire:
        """The codec of one session: a new ``GeminiWire`` (the route's model, the message cap,
        its voice, a process-wide session number, the BCP-47 codes of the transcription
        language while ``transcription_language_hint`` is on) for a ``gemini_live`` route, a
        new ``VoiceServiceWire`` (the message cap, the client's conversation id, the owner's
        ``character``) for a ``voice_service`` route, else the identity ``OpenAIWire``, which
        is stateless (a new one changes nothing). A character that cannot be built marks the
        session refused (``_open_gated`` ends it before the socket opens)."""
        if self.route.protocol == VOICE_SERVICE:
            self._character_refused = False
            try:
                character = self._character()
            except Exception as exc:  # CharacterBlocked, or a broken builder: never the text
                character, self._character_refused = None, True
                log.warning(
                    "realtime route %s: no character for the voice service (%s)",
                    self.route.name,
                    exc.reason if isinstance(exc, CharacterBlocked) else type(exc).__name__,
                )
            return VoiceServiceWire(self.settings.max_message_bytes, self._conversation, character)
        if self.route.protocol == GEMINI_LIVE:
            s = self.settings
            voice = realtime_voice(self.route, s) or None
            tags = s.transcription_language_tags if s.transcription_language_hint else {}
            return GeminiWire(self.route.model, s.max_message_bytes, voice, next(_SESSIONS), tags)
        return OpenAIWire(self.settings.max_message_bytes)

    def _swap_wire(self) -> None:
        """Start a new codec for the next socket; the last one's counts join the totals."""
        wire = self._new_wire()
        with self._lock:
            self._wire_totals.update(_wire_counts(self._wire) or {})
            self._wire = wire

    async def _open_gated(self, loop: asyncio.AbstractEventLoop, deadline: float) -> Any:
        """Open the socket, then ask the owner's gate right before the first data leaves (after
        the handshake): a reload meanwhile (pseudonyms on, the route changed) sends nothing
        (SPEC 12). A ``voice_service`` session without a character opens nothing
        (``character``)."""
        if self._character_refused:
            raise _SessionRefused(CHARACTER_REFUSED)
        ws = await self._open(loop, deadline)
        self._ws = ws
        if self._local_only() and not ws_target_local(self._target):
            raise _SessionRefused("pseudonyms")
        if not await loop.run_in_executor(None, self._may_send):
            raise _SessionRefused("reconfigured")
        return ws

    async def _setup(
        self,
        ws: ClientConnection,
        update: dict[str, Any],
        fallback: dict[str, Any] | None,
        reopen: dict[str, Any] | None,
        loop: Any,
        deadline: float,
    ) -> None:
        """Send the connect's update and wait for ``session.updated``. On a ``gemini_live``
        route with a ``reopen`` update left, a server close with a close code before
        ``setupComplete`` (raised while the setup is written or while it is awaited) sends the
        ``reopen`` update once on a new socket (``_reopen``); any other close fails the connect.
        """
        try:
            await self._send_update(ws, update)
            await self._await_session(ws, fallback)
        except ConnectionClosed as exc:
            if reopen is None or exc.rcvd is None or self.route.protocol != GEMINI_LIVE:
                raise
            ws = await self._reopen(exc, reopen, loop, deadline)
            await self._await_session(ws)

    async def _reopen(
        self, exc: ConnectionClosed, update: dict[str, Any], loop: Any, deadline: float
    ) -> ClientConnection:
        """A ``gemini_live`` setup the server closed before ``setupComplete``: a new socket
        (and codec, a new allocation) gets ``update``'s setup, once, within the same deadline;
        the snapshot's ``reopen`` is ``reopened``. A first close that took most of the budget
        can leave the second attempt no time: that connect ends as ``connect_timeout`` and the
        owner learns nothing about the first setup (``reopen`` is still ``reopened``, but the
        connect failed). Only the close code is logged."""
        log.info(
            "realtime route %s: setup closed (code %s) before it was ready; sent again on a new "
            "socket with the reopen setup",
            self.route.name,
            exc.rcvd.code if exc.rcvd else None,
        )
        await self._drop_socket()
        self._swap_wire()
        with self._lock:
            self._reopen_how = "reopened"
        ws = await self._open_gated(loop, deadline)
        await self._send_update(ws, update)
        return ws

    async def _connect(
        self,
        session_update: dict[str, Any],
        fallback: dict[str, Any] | None = None,
        prefer_fallback: Callable[[str], bool] = lambda _origin: False,
        budget_s: float | None = None,
        reopen: dict[str, Any] | None = None,
        prefer_reopen: Callable[[], bool] = lambda: False,
    ) -> bool:
        await self._close(None)
        self._swap_wire()
        if self.route.protocol == VOICE_SERVICE:
            # the service has one hello per socket and no setup to fall back to or reopen with
            fallback = reopen = None
        with self._lock:
            self._service = None
            self.close_code = None
            self.state, self.reason, self._target = "connecting", None, None
            self._refused_host = None
            self._update_fallback = None
            self._reopen_how = None
            self._server_error = (None, None)
            self._sent_types.clear()
            self._counts["connects"] += 1
        loop = asyncio.get_running_loop()
        deadline = loop.time() + (self._connect_timeout_s() if budget_s is None else budget_s)
        try:
            async with asyncio.timeout_at(deadline):
                ws = await self._open_gated(loop, deadline)
                if fallback is not None and await loop.run_in_executor(
                    None, prefer_fallback, self._origin()
                ):
                    session_update, fallback = fallback, None
                    with self._lock:
                        self._update_fallback = "preferred"
                if reopen is not None and await loop.run_in_executor(None, prefer_reopen):
                    session_update, reopen = reopen, None
                    with self._lock:
                        self._reopen_how = "preferred"
                await self._setup(ws, session_update, fallback, reopen, loop, deadline)
        except _KeyUnavailable:
            log.warning("realtime route %s: its key is not available", self.route.name)
            self._fail("key_unavailable")
        except UrlRefused as exc:
            with self._lock:
                self._refused_host = exc.host
            log.warning(
                "realtime route %s: connect URL refused (%s)%s",
                self.route.name,
                exc.reason,
                f": host {exc.host} may not get the key" if exc.host else "",
            )
            self._fail(f"url_{exc.reason}")
        except ProviderRefused as exc:
            log.warning("realtime route %s: no session allocated (%s)", self.route.name, exc.reason)
            self._fail(exc.reason)
        except TimeoutError:
            log.warning("realtime route %s: no session within the connect timeout", self.route.name)
            self._fail("connect_timeout")
        except _SessionRefused as exc:
            self._log_refusal(exc.reason)(
                "realtime route %s: session refused (%s)", self.route.name, exc.reason
            )
            self._fail(exc.reason)
        except Exception as exc:  # a library error can embed the URL: the type only
            refused = isinstance(exc, ssl.SSLCertVerificationError)
            if refused and self.route.protocol == VOICE_SERVICE:
                # the TLS checks refused the server before any HTTP request: nothing was sent
                self._log_refusal("certificate_refused")(
                    "realtime route %s: the service's certificate was refused (%s)",
                    self.route.name,
                    "not the stored certificate, expired or not for this address"
                    if self._fingerprint
                    else "not trusted by the system",
                )
                self._fail("certificate_refused")
                await self._drop_socket()
                return False
            # a close during the connect (Gemini's intermittent 1008, S0) is a connect failure
            # the route retries; its code is logged, never its reason text
            code = exc.rcvd.code if isinstance(exc, ConnectionClosed) and exc.rcvd else None
            log.warning(
                "realtime route %s: connect failed: %s%s",
                self.route.name,
                type(exc).__name__,
                f" (close code {code})" if code is not None else "",
            )
            self._fail("connect_failed", code)
        else:
            with self._lock:
                self.state = "connected"
            self._receiver = asyncio.ensure_future(self._receive(ws))
            log.info("realtime route %s: connected to %s", self.route.name, self._origin())
            return True
        await self._drop_socket()
        return False

    def _origin(self) -> str:
        return self._target.origin if self._target else ""

    async def _open(self, loop: asyncio.AbstractEventLoop, deadline: float) -> ClientConnection:
        try:
            headers = self._key()
        except Exception:
            headers = {}
        key = next(iter(headers.values()), "")
        if self.route.api_key not in NO_KEY and not key.removeprefix(BEARER).strip():
            raise _KeyUnavailable  # never connect a keyed route without its key
        if self._local_only() and not url_is_local(self.route.base_url, self.route.locality):
            raise _SessionRefused("pseudonyms")  # the provider's endpoint gets nothing either
        with self._lock:
            self._platform_id_sent = False
        request = AllocationRequest(
            self.route,
            key.removeprefix(BEARER) or None,
            # the opt-in now, not when the client was built; never to the voice service
            self.route.protocol != VOICE_SERVICE and self._platform_id() is True,
            max(0.0, deadline - loop.time()),
            self._http_client_factory,
            self._note_platform_id,
            self.settings.max_message_bytes,
        )
        provider = self._session_provider()
        allocation = await provider.allocate(request)
        target = connect_target(self.route, allocation, tuple(provider.key_hosts))
        with self._lock:
            self._target = target
        if self._local_only() and not target.local:
            raise _SessionRefused("pseudonyms")  # nothing is sent to the cloud host
        s = self.settings
        tls = self._tls(target.url)
        return await _NoRedirect(
            target.url,
            **({"ssl": tls} if tls is not None else {}),
            additional_headers=headers if target.send_key else None,
            user_agent_header=None,
            compression=None,
            **NO_PROXY,
            open_timeout=max(0.0, deadline - loop.time()),
            ping_interval=s.send_timeout_s,
            ping_timeout=s.send_timeout_s,
            close_timeout=s.send_timeout_s,
            max_size=s.max_message_bytes,
            logger=WIRE_LOG,
        )

    def _tls(self, url: str) -> ssl.SSLContext | None:
        """The TLS context of a ``voice_service`` route with a stored certificate on a ``wss``
        URL: that certificate is the only trust (a self-signed one is its own anchor), with the
        certificate, its dates and the host name against its names checked. None elsewhere: the
        library's default context, the system's certificates. Checking is never switched off."""
        if self.route.protocol != VOICE_SERVICE or not self._fingerprint:
            return None
        if not url.lower().startswith("wss://"):
            return None  # the schema allows a certificate on an https base_url only
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)  # CERT_REQUIRED, check_hostname on
        ctx.load_verify_locations(cadata=self.route.certificate.strip())
        # the stored certificate is a trust anchor itself, also when it is no CA
        ctx.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
        return ctx

    async def _send_update(self, ws: ClientConnection, update: dict[str, Any]) -> None:
        """Send a connect's ``session.update`` through the codec (Gemini's ``setup``), with an
        ``event_id`` of the client's own unless it carries one."""
        update = {"event_id": f"{EVENT_PREFIX}{next(self._event_ids)}", **update}
        self._note_sent(update)
        frames, local = self._wire.encode(update)
        for event in local:
            self._handle(event, local=True)
        for frame in frames:
            await ws.send(_frame_data(frame))
            self._count("sent")
            self._tap(frame)

    async def _await_session(
        self, ws: ClientConnection, fallback: dict[str, Any] | None = None
    ) -> None:
        """Read until ``session.updated``; a server error before it refuses the session, unless
        a ``fallback`` update is left and the error is not an account error: the fallback is
        sent (once, through the owner's gate again) and the wait goes on. That error is not
        handed to the owner (it would count as unexplained): ``update_fallback`` reports it.
        A frame's events are all handed out before the wait ends on its ``session.updated``."""
        while True:
            updated = False
            for event in self._parse(await ws.recv()):
                resend = (
                    isinstance(event, protocol.ServerError)
                    and fallback is not None
                    and event.code not in protocol.ACCOUNT_ERRORS
                )
                if resend and fallback is not None:
                    if not await asyncio.get_running_loop().run_in_executor(None, self._may_send):
                        raise _SessionRefused("reconfigured")
                    log.info(
                        "realtime route %s: server error %s on session.update (cause not "
                        "given); sent the fallback update",
                        self.route.name,
                        event.code,
                    )
                    await self._send_update(ws, fallback)
                    fallback = None
                    with self._lock:
                        self._update_fallback = "resent"
                    continue
                if (
                    self.route.protocol == VOICE_SERVICE
                    and isinstance(event, protocol.SessionEvent)
                    and event.type == protocol.SESSION_UPDATED
                ):
                    self._service_ready(event)
                self._deliver(event)
                updated = updated or event.type == protocol.SESSION_UPDATED
                if isinstance(event, protocol.ServerError):
                    log.warning(
                        "realtime route %s: server error %s about %s",
                        self.route.name,
                        event.code,
                        self._server_error[1],
                    )
                    raise _SessionRefused("server_error")
            if updated:
                return

    def _service_ready(self, event: protocol.SessionEvent) -> None:
        """The voice service's ``ready``, checked before the owner hears of it and before any
        audio: its facts go in the snapshot (bounded); a service without every feature of
        ``VOICE_SERVICE_FEATURES`` is refused (``service_too_old``), and while ``local_only()``
        one whose language models are not local (``llm_local`` not true) is refused
        (``pseudonyms``): the socket is then closed with only ``hello`` sent. A service whose
        ``llm_local`` is not true counts as not local from here on, whatever its host."""
        with self._lock:
            self._service = _service_facts(event)
        missing = [f for f in VOICE_SERVICE_FEATURES if f not in event.features]
        if missing:
            self._log_refusal("service_too_old")(
                "realtime route %s: the voice service lacks %s",
                self.route.name,
                ", ".join(missing),
            )
            raise _SessionRefused("service_too_old")
        if self._local_only() and not event.llm_local:
            raise _SessionRefused("pseudonyms")
        if not event.llm_local:
            with self._lock:
                if self._target is not None:
                    self._target = dataclasses.replace(self._target, local=False)

    def _parse(self, frame: str | bytes) -> list[protocol.ServerEvent]:
        """One server frame through the session's codec, its events counted (``received`` per
        frame; unknown, malformed, errors and audio bytes per event)."""
        events = self._wire.decode(frame)
        with self._lock:
            self._counts["received"] += 1
            for event in events:
                if isinstance(event, protocol.Unknown):
                    self._counts["unknown"] += 1
                elif isinstance(event, protocol.Malformed):
                    self._malformed[event.reason] += 1
                elif isinstance(event, protocol.ServerError):
                    self._counts["server_errors"] += 1
                    about = self._sent_types.get(event.event_id or "")
                    self._server_error = (event.code, about)
                elif isinstance(event, protocol.AudioDelta):
                    self._counts["audio_bytes_received"] += len(event.pcm)
        return events

    def _handle(self, event: protocol.ServerEvent, *, local: bool = False) -> None:
        """One event of an open session, the server's or one the codec answered itself
        (``local``): ``Unknown`` is only counted (``_parse``), except a ``voice_service``
        session's ``NOT_FOR_ME`` and ``FORGOTTEN``, which are handed out as they are; while a
        response is due it moves the watchdog (``_watch``), then it is handed out. A local
        ``response.created`` is not the server's first word: the first-token wait goes on."""
        if isinstance(event, protocol.Unknown):
            if event.type in SERVICE_UNKNOWNS and self.route.protocol == VOICE_SERVICE:
                # the service's wordless turn verdict (settles segments) or the end of a forget
                self._deliver(event)
            return
        if self._awaiting and not (local and isinstance(event, protocol.ResponseCreated)):
            self._watch(event)
        self._deliver(event)

    def _deliver(self, event: protocol.ServerEvent) -> None:
        try:
            self._on_event(event)
        except Exception as exc:
            self._count("callback_errors")
            log.warning("realtime route %s: event handler: %s", self.route.name, type(exc).__name__)

    def _arm(self, timeout_s: float | None) -> None:
        """(Re)start the response watchdog: ``None`` stops it."""
        if self._watchdog is not None:
            self._watchdog.cancel()
            self._watchdog = None
        if timeout_s is not None and self._loop is not None:
            self._watchdog = self._loop.call_later(timeout_s, self._stalled)

    def _stalled(self) -> None:
        """No server event in time while a response was due: close the socket (``stall``)."""
        self._watchdog = None
        self._awaiting = False
        if self._ws is None:
            return
        self._count("stalls")
        log.warning("realtime route %s: response stalled", self.route.name)
        self._fail("stall")
        self._dropping = asyncio.ensure_future(self._drop_socket())  # held: not collected early

    async def _receive(self, ws: ClientConnection) -> None:
        """The receive loop: parse, track the response in progress, hand events out."""
        reason, code = "closed", None
        try:
            while True:
                for event in self._parse(await ws.recv()):
                    self._handle(event)
        except ConnectionClosed as exc:
            sent = exc.sent.code if exc.sent is not None else None
            if sent == CLOSE_TOO_BIG:
                reason = "oversize"
                self._count("oversize")
                log.warning("realtime route %s: server message over the size cap", self.route.name)
            elif self._sending and exc.rcvd is None:
                # Lost while a write was blocked (the keepalive gave up first): a stuck send,
                # whichever timer fired first. Counted here only when the send's own timeout
                # has not already dropped this socket.
                reason = "send_stuck"
                if self._ws is ws:
                    self._count("send_stuck")
                    log.warning("realtime route %s: send stuck, socket lost", self.route.name)
            else:
                reason = "closed_by_server" if exc.rcvd is not None else "connection_lost"
                code = exc.rcvd.code if exc.rcvd is not None else None  # never its reason text
                log.info(
                    "realtime route %s: socket closed (%s, code %s)", self.route.name, reason, code
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            reason = "receive_failed"
            log.warning("realtime route %s: receive: %s", self.route.name, type(exc).__name__)
        self._arm(None)
        self._awaiting = False
        if self._ws is ws:
            self._fail(reason, code)
            self._receiver = None  # ending on its own: nothing to cancel
            await self._drop_socket()

    def _watch(self, event: protocol.ServerEvent) -> None:
        """The response watchdog while a response is due: only events of a response move it
        (``response.done`` ends it, others re-arm it with ``stall_timeout_s``); an ``error``
        ends it only when it echoes that ``response.create``'s ``event_id`` (a refusal: no
        response is coming). Other events (``session.updated``, other errors) leave it."""
        if isinstance(event, protocol.ServerError):
            if event.event_id is not None and event.event_id == self._awaiting_id:
                self._awaiting = False
                self._arm(None)
            return
        if isinstance(event, RESPONSE_EVENTS):
            done = event.type == protocol.RESPONSE_DONE
            self._awaiting = not done
            self._arm(None if done else self.route.stall_timeout_s)

    async def _send(self, event: dict[str, Any]) -> bool:
        assert self._send_lock is not None
        async with self._send_lock:
            ws = self._ws
            if ws is None or self.state != "connected":
                self._count("dropped")
                return False
            if "event_id" not in event:  # every client event carries one
                event = {**event, "event_id": f"{EVENT_PREFIX}{next(self._event_ids)}"}
            self._note_sent(event)
            service = self.route.protocol == VOICE_SERVICE  # its run bounds the wait (above)
            if event.get("type") == protocol.RESPONSE_CREATE and not service:
                # armed before the write: a fast server may answer while the send still drains
                self._awaiting, self._awaiting_id = True, event["event_id"]
                self._arm(self.route.first_token_timeout_s)
            frames, local = self._wire.encode(event)
            for answered in local:  # before the write: they precede what the server answers
                self._handle(answered, local=True)
            self._sending = True
            try:
                for frame in frames:
                    await asyncio.wait_for(
                        ws.send(_frame_data(frame)), self.settings.send_timeout_s
                    )
                    self._tap(frame)
            except TimeoutError:
                self._count("send_stuck")
                log.warning("realtime route %s: send stuck, socket aborted", self.route.name)
                self._fail("send_stuck")
                await self._drop_socket()
                return False
            except ConnectionClosed:
                self._count("dropped")
                return False
            except Exception as exc:
                log.warning("realtime route %s: send: %s", self.route.name, type(exc).__name__)
                self._fail("send_failed")
                await self._drop_socket()
                return False
            finally:
                self._sending = False
            if _lost_while_writing(ws):
                # The library wakes a blocked write when the socket is lost (the keepalive gave
                # up while the send waited): the data never left, so this is a stuck send,
                # recorded here unless the receive loop already did.
                if self._ws is ws:
                    self._count("send_stuck")
                    log.warning("realtime route %s: send stuck, socket lost", self.route.name)
                    self._fail("send_stuck")
                    await self._drop_socket()
                return False
        self._count("sent", len(frames))
        if self.route.protocol == VOICE_SERVICE:  # the PCM that left, as binary messages
            sent_audio = sum(len(f) for f in frames if isinstance(f, bytes))
        else:
            sent_audio = audio_bytes(event)
        if sent_audio:
            self._count("audio_bytes_sent", sent_audio)
        return True

    async def _drop_socket(self) -> None:
        """Abort the socket at once (no close handshake) and forget it."""
        self._arm(None)
        self._awaiting = False
        ws, self._ws = self._ws, None
        if ws is not None:
            with contextlib.suppress(Exception):
                ws.transport.abort()
        receiver, self._receiver = self._receiver, None
        current = asyncio.current_task()
        if receiver is not None and receiver is not current and not receiver.done():
            receiver.cancel()
            with contextlib.suppress(BaseException):
                await receiver

    async def _close(self, reason: str | None) -> None:
        """Close the socket with a close handshake bounded by ``send_timeout_s``."""
        ws = self._ws
        receiver, self._receiver = self._receiver, None
        if receiver is not None and not receiver.done():
            receiver.cancel()
            with contextlib.suppress(BaseException):
                await receiver
        if ws is not None:
            try:
                await asyncio.wait_for(ws.close(), self.settings.send_timeout_s)
            except Exception:
                with contextlib.suppress(Exception):
                    ws.transport.abort()
            self._ws = None
        self._arm(None)
        self._awaiting = False
        if reason is not None:
            with self._lock:
                closing = self.state != "closed"
                if closing:
                    self.state, self.reason = "closed", reason
            if closing:
                self._closed_cb(reason)


def audio_bytes(event: dict[str, Any]) -> int:
    """The PCM bytes an ``input_audio_buffer.append`` carries (0 for any other event), read
    from the length of its base64 text without decoding it."""
    if event.get("type") != protocol.AUDIO_APPEND:
        return 0
    text = event.get("audio", "")
    padding = len(text) - len(text.rstrip("="))
    return len(text) // BASE64_CHARS * BASE64_BYTES - padding


def _frame_data(frame: dict[str, Any] | bytes) -> str | bytes:
    """What goes on the socket for one codec frame: bytes as a binary message, a dict as the
    text of its JSON."""
    return frame if isinstance(frame, bytes) else protocol.encode(frame)


def _wire_counts(wire: Wire) -> dict[str, int] | None:
    """What a session's codec ignored, dropped or emulated (``GeminiWire.counts`` or
    ``VoiceServiceWire.counts``, a fixed set of keys, so the copy is safe off the loop), or
    None for the plain subset."""
    return dict(wire.counts) if isinstance(wire, GeminiWire | VoiceServiceWire) else None


def _service_text(value: str | None) -> str | None:
    """A text of the voice service's ``ready``, cut for the snapshot."""
    return value[:SERVICE_TEXT_MAX_CHARS] if isinstance(value, str) else None


def _service_facts(event: protocol.SessionEvent) -> dict[str, Any]:
    """The voice service's facts from its ``ready`` as the snapshot holds them: its version
    and voice, its features (at most ``SERVICE_FEATURES_MAX``) and ``llm_local``, each text cut
    to ``SERVICE_TEXT_MAX_CHARS``."""
    features = [f[:SERVICE_TEXT_MAX_CHARS] for f in event.features[:SERVICE_FEATURES_MAX]]
    return {
        "version": _service_text(event.version),
        "voice": _service_text(event.voice),
        "features": features,
        "llm_local": event.llm_local,
    }


def ws_target_local(target: ConnectTarget | None) -> bool:
    return target is not None and target.local


def _lost_while_writing(ws: ClientConnection) -> bool:
    """Whether the socket went down without a close frame from the server while a write was
    waiting: an aborted transport (keepalive timeout, network loss), not a server close."""
    return ws.transport.is_closing() and ws.protocol.close_rcvd is None


class _KeyUnavailable(Exception):
    """A route with a key whose header resolved empty (internal)."""


class _SessionRefused(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


_COUNTERS = (
    "connects",
    "sent",
    "received",
    "dropped",
    "unknown",
    "server_errors",
    "oversize",
    "stalls",
    "send_stuck",
    "callback_errors",
    "audio_bytes_sent",
    "audio_bytes_received",
)


def _quiet_exception(loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
    """The loop's exception handler: the exception's type only (a message can carry a URL)."""
    exc = context.get("exception")
    log.warning("realtime client loop: %s", type(exc).__name__ if exc else "error")
