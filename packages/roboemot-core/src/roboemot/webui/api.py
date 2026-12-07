"""The web UI's JSON API: routing, auth, CSRF and handlers, independent of the HTTP server.

SPEC 6 (Enrollment, registry management), 11A (admin confirmation), 12 (Data, Behaviour,
privacy) and 12A (the debug report as JSON).

The operator PIN gates the registry and enrollment. Configuration is edited through the field
catalogue (``settings.py``, SPEC 11A): each write re-enters the PIN and goes through the config
stack's guardrails (the runtime layer only tightens safety; a loosening, such as removing a
blocklist word, is retried once on the app layer under the same PIN and audited). Responses
carry summaries and whitelisted status fields, never images, crops or embeddings; a last-line
guard refuses any response that holds a long list of numbers.
"""

from __future__ import annotations

import base64
import binascii
import hmac
import json
import logging
import re
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from typing import Any, NoReturn, Protocol
from urllib.parse import parse_qsl

from roboemot.config.catalogue import FieldDescriptor
from roboemot.config.schema import (
    CONNECT_TIMEOUT_MAX_S,
    CONNECT_TIMEOUT_MIN_S,
    ROUTE_NAME_MAX_CHARS,
    RoboEmotConfig,
    WebUIConfig,
)
from roboemot.config.stack import ConfigError, GuardrailError
from roboemot.llm.conformance import (
    RouteBudgetExhausted,
    RouteKeyUnavailable,
    RouteKindUnsupported,
)
from roboemot.realtime.preview import KNOWN_VOICES, PreviewFailed
from roboemot.registry.records import Consent, ConsentError
from roboemot.secret_store import MAX_VALUE_CHARS, SecretUnavailable

from ..skill_packs.admin import SkillPacksError
from . import validation as v
from .auth import LoginLimiter, PinStore, Sessions
from .descriptions import localize
from .guard import same_origin
from .robot_section import PATH_ROOT
from .routes import PreviewRate, RouteBusy
from .secrets_admin import SecretInUse, secret_name, secret_value
from .settings import EntryGuardrailError, SettingNotAllowed, batch_shape
from .strings import STRINGS, language_for

log = logging.getLogger(__name__)

COOKIE = "roboemot_session"
LIVE_VIEWERS = "/api/live/viewers"  # polled by every page
LIVE_PROMPTS = "/api/live/prompts"  # the LLM prompts panel, polled while it is open
# Polls that never extend the idle session on their own (SPEC 11A, 12): an unattended Live tab
# still times out after ``webui.session_ttl_s``. The page marks a poll with ``ACTIVE_HEADER``
# when it saw a click, key or touch since its previous poll; only that poll counts as activity.
EMOTIONS_STATE = "/api/emotions/state"
TOOLS_STATE = "/api/tools/state"
PASSIVE_POLLS = frozenset(
    {
        "/api/live/state",
        "/api/live/audio",
        LIVE_PROMPTS,
        "/api/live/frame.jpg",
        "/api/live/surroundings.jpg",
        LIVE_VIEWERS,
        EMOTIONS_STATE,
        TOOLS_STATE,
    }
)
# A refused Emotions control (``runtime.emotions``): its status; the code is the error name.
EMOTIONS_STATUS = {
    "emotions_disabled": HTTPStatus.NOT_FOUND,
    "robot_asleep": HTTPStatus.CONFLICT,
    "motors_off": HTTPStatus.CONFLICT,
    "external_control": HTTPStatus.CONFLICT,
    "unknown_expression": HTTPStatus.UNPROCESSABLE_ENTITY,
    "unknown_rule": HTTPStatus.UNPROCESSABLE_ENTITY,
}
# A refused Tools write (``runtime.tools_state``): its status; the code is the error name.
TOOLS_STATUS = {
    "scheduler_unavailable": HTTPStatus.SERVICE_UNAVAILABLE,
    "radio_unavailable": HTTPStatus.SERVICE_UNAVAILABLE,
    "radio_disabled": HTTPStatus.CONFLICT,
    "unknown_item": HTTPStatus.NOT_FOUND,
    "unknown_station": HTTPStatus.NOT_FOUND,
    "geocode_unreachable": HTTPStatus.BAD_GATEWAY,
    "geocode_failed": HTTPStatus.BAD_GATEWAY,
    "tools_too_soon": HTTPStatus.TOO_MANY_REQUESTS,
    "radio_catalogue_unavailable": HTTPStatus.SERVICE_UNAVAILABLE,
}
# A timer or reminder id as the scheduler gives them (``t<n>``, ``r<n>``) or a hand edit made.
TOOLS_ITEM_ID = re.compile(r"[A-Za-z0-9_-]{1,32}")
SKILL_PACKS = "/api/tools/skill_packs"
SKILL_PACKS_UPLOAD = f"{SKILL_PACKS}/upload"
SKILL_PACK_PATH = re.compile(rf"{SKILL_PACKS}/([a-z0-9-]{{1,64}})(?:/(enable|remove))?")
SKILL_PACK_ACTIONS = {("GET", None), ("POST", "enable"), ("POST", "remove")}
SKILL_PACK_UPLOAD_SLACK_BYTES = 4096  # the JSON keys, the filename and the PIN around the data
SKILL_PACK_FILENAME_MAX_CHARS = 255
SKILL_PACKS_STATUS = {
    "skill_packs_unavailable": HTTPStatus.SERVICE_UNAVAILABLE,
    "unknown_pack": HTTPStatus.NOT_FOUND,
    "llm_skills_missing": HTTPStatus.CONFLICT,
    "max_enabled": HTTPStatus.CONFLICT,
    "too_large_for_route": HTTPStatus.CONFLICT,
    "exists": HTTPStatus.CONFLICT,
}
GEOCODE_QUERY_MAX_CHARS = 100  # a place name typed in the search box; the page has no copy
ACTIVE_HEADER = "x-roboemot-active"
CSRF_HEADER = "x-csrf-token"
VECTOR_GUARD_LEN = 32
MAX_PIN_CHARS = 64
ENROLLMENT_ID_BYTES = 8
STATE_PATTERN = re.compile(r"[a-z_]{1,32}")
ENTITY_KINDS = frozenset({"animal", "object"})
ROUTE_FIELDS = frozenset(
    {"name", "base_url", "model", "locality", "kind", "protocol", "voice", "connect_timeout_s"}
)
ROUTE_NAME = re.compile(rf"[A-Za-z0-9_-]{{1,{ROUTE_NAME_MAX_CHARS}}}")
# a server voice name the preview may ask for: empty (the route's default), or at most 64
# characters that start with a letter, digit or underscore (never only spaces, a dot or a dash)
VOICE_NAME = re.compile(r"(?:[A-Za-z0-9_][A-Za-z0-9_. -]{0,63})?")
JSON_TYPE = "application/json; charset=utf-8"
CATALOGUE_IMPORT = "/api/catalogue/import"
LIVE_CURSOR_DIGITS = 15  # digits of the transcript cursor a client may send
BASE64_GROUP_IN = 3
BASE64_GROUP_OUT = 4
CATALOGUE_STATUS = {
    "import_busy": HTTPStatus.SERVICE_UNAVAILABLE,
    "not_pending": HTTPStatus.CONFLICT,
    "entry_gone": HTTPStatus.CONFLICT,
    "no_appearance": HTTPStatus.CONFLICT,
    "kind_mismatch": HTTPStatus.UNPROCESSABLE_ENTITY,
    "category_mismatch": HTTPStatus.UNPROCESSABLE_ENTITY,
}


class EnrollmentPort(Protocol):
    """What the web UI needs from ``roboemot.registry.enrollment.EnrollmentService``.

    ``status()`` returns a mapping with ``state``, ``collected``, ``target``, ``can_complete``,
    ``face_visible`` and ``hint``; the UI copies only those, as codes and counts. ``delete``
    erases a person (``forget``), an animal, an object or a quarantined key; an unknown id
    raises ``KeyError``.
    """

    def start(self, session_id: str) -> Any: ...
    def status(self) -> Any: ...
    def complete(
        self,
        name: str,
        consent: Consent,
        pending_id: str | None = None,
    ) -> Any: ...
    def cancel(self) -> Any: ...
    def list_records(self) -> list[Any]: ...
    def rename(self, record_id: str, display_name: str) -> Any: ...
    def merge(self, keep_id: str, drop_id: str) -> Any: ...
    def delete(self, record_id: str) -> Any: ...
    def quarantined(self) -> list[str]: ...


class RoutesPort(Protocol):
    """What the web UI needs from ``roboemot.webui.routes.RouteChecker`` (SPEC 8).

    ``start`` returns at once and raises ``KeyError`` for an unknown route, ``RouteBusy``,
    ``RouteKindUnsupported`` or ``RouteBudgetExhausted``; the outcome shows up in
    ``list_routes``. The UI copies what these return as is: they hold no key, prompt or reply
    text. ``preview`` blocks for at most ``wait_s`` and returns a voice preview's WAV, or
    raises as ``start`` does and ``PreviewFailed`` (a code only).
    """

    def list_routes(self) -> list[dict[str, Any]]: ...
    def start(self, name: str) -> None: ...
    def preview(self, name: str, voice: str, wait_s: float) -> bytes: ...


class SettingsPort(Protocol):
    """``roboemot.webui.settings.SettingsEditor``: the guarded settings over the field catalogue."""

    def fields(self) -> list[FieldDescriptor]: ...
    def robot_split(
        self, fields: list[FieldDescriptor]
    ) -> tuple[list[FieldDescriptor], dict[str, Any] | None]: ...
    def restart_hook(self) -> Callable[[], None] | None: ...
    def reveal(self) -> list[FieldDescriptor]: ...
    def change(
        self, path: object, value: object, source: str, ack: object = None
    ) -> dict[str, Any]: ...
    def change_many(self, changes: object, source: str) -> dict[str, Any]: ...
    def preview_many(self, changes: object) -> list[dict[str, Any]]: ...
    def voice_switch(self, revealed: bool = False, language: str = "") -> dict[str, Any]: ...
    def route_presets(self, language: str = "") -> list[dict[str, Any]]: ...
    def add_entry(
        self, path: object, key: object, value: object, source: str
    ) -> dict[str, Any]: ...
    def remove_entry(self, path: object, source: str) -> dict[str, Any]: ...
    def reset(self, path: object, source: str) -> dict[str, Any]: ...
    def add_route(
        self, value: object, secret: object, ack: object, source: str
    ) -> dict[str, Any]: ...
    def set_route_key(
        self, name: object, secret: object, ack: object, source: str
    ) -> dict[str, Any]: ...
    def removable_routes(self) -> list[str]: ...

    def realtime_key_hosts(self) -> list[str]: ...


class SecretsPort(Protocol):
    """``roboemot.webui.secrets_admin.SecretsAdmin`` (SPEC 8 Secrets): secret names with the
    routes that use them, and write-only set/remove. Nothing here returns a value."""

    def listing(self) -> list[dict[str, Any]]: ...
    def set(self, name: str, value: str) -> tuple[bool, list[str]]: ...
    def remove(self, name: str) -> bool: ...


class CataloguePort(Protocol):
    """What the web UI needs from ``roboemot.registry.catalogue.CatalogueService``.

    ``import_sidecar`` raises an exception with a ``code`` attribute for refused input;
    ``confirm`` raises ``KeyError`` for an unknown record. The UI copies only whitelisted
    fields of what these return: never embeddings, images or paths.
    """

    def import_sidecar(self, xmp: bytes | str, image: bytes | None = None) -> Any: ...
    def list_entities(self) -> list[Any]: ...
    def live_entries(self) -> list[Any]: ...
    def confirm(self, record_id: str, entry_id: str | None = None) -> Any: ...
    def purge_candidates(self) -> int: ...
    def tombstone_count(self) -> int: ...
    def clear_tombstones(self) -> int: ...


class PseudonymsPort(Protocol):
    """``roboemot.llm.pseudonyms.NameSource``: ``refused_names`` lists the registry names that
    cannot be aliased for cloud routes (empty when the option is off). Admin only."""

    def refused_names(self, cfg: RoboEmotConfig) -> list[str]: ...


class LivePort(Protocol):
    """``roboemot.runtime.live.LiveState`` (SPEC 11A, 12): ``state()`` is the Live tab's payload,
    or None while ``webui.live.enabled`` is off, and holds no media, text, ids or positions.
    ``audio()`` adds the levels and the opt-in transcript text; ``video_frame()`` is one opt-in
    preview JPEG."""

    def state(self) -> dict[str, Any] | None: ...
    def audio(self, after: int, epoch: str = "") -> dict[str, Any] | None: ...
    def clear_transcript(self) -> bool: ...
    def prompts(self, after: int, epoch: str = "") -> dict[str, Any] | None:
        """The opt-in cloud LLM requests after the cursor, or None while the tab is off."""
        ...

    def clear_prompts(self) -> bool: ...
    def video_frame(self, client: str) -> tuple[bytes | None, str | None]:
        """One preview JPEG, or ``(None, code)``; the code is a stable error name."""
        ...

    def video_viewers(self) -> dict[str, Any]:
        """``{"video_viewers_active", "count", "poll_ms"}``: is a page watching (the banner)."""
        ...

    def joint_faults(self, language: str) -> list[dict[str, str | None]]:
        """``[{"name", "part"}]``: the joints that do not respond, in plain words (SPEC 12A)."""
        ...

    def surroundings_jpeg(self, client: str) -> tuple[bytes | None, str | None]:
        """The last surroundings snapshot sent for ``client``, or ``(None, code)``."""
        ...


class EmotionsPort(Protocol):
    """``roboemot.runtime.emotions.EmotionsState`` (SPEC 11A, 12): ``state()`` is the Emotions
    tab's payload, or None while ``webui.emotions.enabled`` is off (codes and numbers, no person);
    ``play`` and ``inject`` are its test controls and raise an error with a ``code`` when
    refused."""

    def state(self) -> dict[str, Any] | None: ...
    def play(self, label: str) -> bool: ...
    def inject(self, index: int) -> bool: ...


class ToolsError(Exception):
    """A Tools write was refused (``runtime.tools_state``): ``code`` is a ``TOOLS_STATUS`` key;
    ``retry_after`` the seconds left of a minimum interval, when that refused it."""

    def __init__(self, code: str, retry_after: float | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.retry_after = retry_after


class ToolsPort(Protocol):
    """``roboemot.runtime.tools_state.ToolsState`` (SPEC 11, 11A, 12): ``state()`` is the Tools
    tab's payload (station names, never URLs); the writes raise an error with a ``code`` when
    refused. ``geocode`` is the admin's place search, its query never logged. ``catalogue()`` is
    the shipped station catalogue with its own URLs (for the Add buttons) and ``added`` marks."""

    def state(self) -> dict[str, Any]: ...
    def cancel(self, item_id: str) -> bool: ...
    def clear_missed(self) -> None: ...
    def radio_stop(self) -> None: ...
    def radio_test(self, name: str) -> str: ...
    def geocode(self, query: str) -> list[dict[str, Any]]: ...
    def catalogue(self) -> dict[str, Any]: ...


class SkillPacksPort(Protocol):
    """``roboemot.skill_packs.admin.SkillPacksAdmin`` (SPEC 11A, 12): the Skills section. The
    list never carries a skill pack's text; ``detail`` does, for the admin to read. Writes raise
    ``SkillPacksError`` with a ``code`` and an ``extra`` field (``route``, ``reason``)."""

    def listing(self) -> dict[str, Any]: ...
    def detail(self, name: str) -> dict[str, Any]: ...
    def enable(self, name: str, on: bool) -> None: ...
    def upload(self, filename: str, data_b64: str, replace: bool) -> str: ...
    def remove(self, name: str) -> None: ...
    def rescan(self) -> None: ...
    def end(self) -> bool: ...


class DebugReport(Protocol):
    """``roboemot.diagnostics.Diagnostics``: ``report()`` is the SPEC 12A JSON."""

    def report(self) -> dict[str, Any]: ...


@dataclass
class Request:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes
    client_ip: str
    query: str = ""  # the raw query string (only the Live audio cursor reads it)


@dataclass
class Response:
    status: HTTPStatus
    data: Any = None
    headers: dict[str, str] = field(default_factory=dict)
    cookies: list[str] = field(default_factory=list)
    # Run by the server only after the response was written and flushed (not after a failed
    # write), on the connection's thread: it must return quickly; start a thread for real work.
    after: Callable[[], None] | None = None
    # Set with ``bytes`` data (a JPEG): the body is sent as is with this media type.
    content_type: str | None = None
    # Objects inside ``data`` that already passed ``holds_vector`` (shared, never changed after
    # the check): the guard skips them by identity instead of scanning them again.
    vetted: tuple[Any, ...] = ()
    # ``data`` already serialised (exactly ``json.dumps(data, allow_nan=False)``): sent as is.
    body: bytes | None = None


@dataclass(frozen=True)
class StringsPage:
    """GET /api/strings for one language and consent mode: the data (never changed) and its
    JSON."""

    lang: str
    pseudonyms: bool
    data: dict[str, Any]
    body: bytes


@dataclass(frozen=True)
class SettingsPage:
    """The core rows of GET /api/settings for one port result (``rest``) and language: the
    localized copy (passed ``holds_vector``, never changed) and its JSON."""

    rest: list[FieldDescriptor]
    lang: str
    fields: list[Any]
    encoded: bytes

    def body(self, robot: Any) -> bytes | None:
        """The whole response as ``json.dumps`` would write it, with the robot block of this
        request serialised now; ``None`` when that block does not serialise (the server then
        answers its usual error)."""
        try:
            block = json.dumps(robot, allow_nan=False).encode()
        except (TypeError, ValueError):
            return None
        return b'{"fields": ' + self.encoded + b', "robot": ' + block + b', "pin_required": true}'


def live_cursor(query: str) -> tuple[int, str]:
    """The ``after`` and ``epoch`` of the Live audio poll. ``after`` absent is 0, otherwise one
    plain unsigned integer; ``epoch`` absent is "", otherwise the ring's ``<hex>.<number>`` token.
    Anything else, or a repeated key, is ``bad_request``."""
    pairs = parse_qsl(query, keep_blank_values=True)
    after, epoch = [v for k, v in pairs if k == "after"], [v for k, v in pairs if k == "epoch"]
    if len(after) > 1 or len(epoch) > 1:
        raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
    if after and not re.fullmatch(rf"[0-9]{{1,{LIVE_CURSOR_DIGITS}}}", after[0]):
        raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
    if epoch and not re.fullmatch(r"[0-9a-f]{1,16}\.[0-9]{1,12}", epoch[0]):
        raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
    return (int(after[0]) if after else 0), (epoch[0] if epoch else "")


class ApiError(Exception):
    def __init__(
        self,
        status: HTTPStatus,
        code: str,
        retry_after: float | None = None,
        field: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(code)
        self.status = status
        self.code = code
        self.retry_after = retry_after
        self.field = field
        self.extra = extra or {}


def entry_path(path: str | None) -> dict[str, Any]:
    """``{"path": path}`` for the failing entry a batch refusal names
    (``SettingsEditor.change_many``), else empty: only the path, never the value."""
    return {"path": path} if path is not None else {}


def holds_vector(value: Any, vetted: tuple[Any, ...] = ()) -> bool:
    """True if ``value`` contains a list of ``VECTOR_GUARD_LEN`` or more numbers. An object in
    ``vetted`` (matched by identity) was checked before and is not scanned again."""
    if any(value is done for done in vetted):
        return False
    if isinstance(value, dict):
        return any(holds_vector(x, vetted) for x in value.values())
    if isinstance(value, list | tuple):
        numbers = sum(isinstance(x, int | float) and not isinstance(x, bool) for x in value)
        return numbers >= VECTOR_GUARD_LEN or any(holds_vector(x, vetted) for x in value)
    return False


def parse_cookie(header: str | None) -> str | None:
    if not header:
        return None
    jar: SimpleCookie = SimpleCookie()
    try:
        jar.load(header)
    except CookieError:
        return None
    morsel = jar.get(COOKIE)
    return morsel.value if morsel else None


class WebApi:
    """Handles one request at a time, thread-safe through its collaborators."""

    def __init__(
        self,
        service: EnrollmentPort,
        diagnostics: DebugReport,
        cfg: RoboEmotConfig | Callable[[], RoboEmotConfig],
        pin_store: PinStore,
        *,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        catalogue: CataloguePort | None = None,
        routes: RoutesPort | None = None,
        settings: SettingsPort | None = None,
        pseudonyms: PseudonymsPort | None = None,
        secrets: SecretsPort | None = None,
        live: LivePort | None = None,
        emotions: EmotionsPort | None = None,
        tools: ToolsPort | None = None,
        skill_packs: SkillPacksPort | None = None,
    ) -> None:
        self.skill_packs = skill_packs
        self.live = live
        self.emotions = emotions
        self.tools = tools
        self.service = service
        self.settings = settings
        self.secrets = secrets
        self.pseudonyms = pseudonyms
        self.catalogue = catalogue
        self.routes = routes
        self.diagnostics = diagnostics
        self._cfg = cfg
        self.pins = pin_store
        self.clock = clock
        self.now = now
        self.sessions = Sessions(lambda: self.web)
        self.limiter = LoginLimiter(lambda: self.web, pin_store.version())
        self._hashing = threading.Semaphore(1)
        self._settings_page: SettingsPage | None = None
        self._strings_page: StringsPage | None = None

    @property
    def config(self) -> RoboEmotConfig:
        return self._cfg() if callable(self._cfg) else self._cfg

    @property
    def web(self) -> WebUIConfig:
        return self.config.webui

    # ------------------------------------------------------------------ entry point

    def handle(self, req: Request) -> Response:
        """Route ``req``; every failure becomes a JSON error with a stable code."""
        try:
            resp = self._dispatch(req)
        except ApiError as exc:
            body: dict[str, Any] = {"error": exc.code}
            if exc.field:
                body["field"] = exc.field
            body.update(exc.extra)
            resp = Response(exc.status, body)
            if exc.retry_after is not None:
                resp.headers["Retry-After"] = str(int(exc.retry_after) + 1)
        except v.ValidationError as exc:
            resp = Response(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {"error": exc.code, "field": exc.field, **exc.extra},
            )
        except Exception as exc:
            log.error("web ui handler failed: %s", type(exc).__name__)
            resp = Response(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "generic"})
        if holds_vector(resp.data, resp.vetted):
            log.error("web ui response blocked: it held a long list of numbers")
            return Response(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "vector_leak"})
        return resp

    def body_limit(self, method: str, path: str, headers: dict[str, str]) -> int:
        """Largest body to read for this request.

        The catalogue import carries a photo, so it gets ``webui.catalogue_max_body_bytes``,
        but only when the request already holds a live session: an anonymous client never
        makes the server read more than ``max_body_bytes``.
        """
        web = self.web
        big = {
            CATALOGUE_IMPORT: web.catalogue_max_body_bytes,
            SKILL_PACKS_UPLOAD: self._upload_body_bytes(),
        }
        if method == "POST" and path in big:
            token = parse_cookie(headers.get("cookie"))
            if self.sessions.get(token, self.clock(), self.pins.version()) is not None:
                return max(web.max_body_bytes, big[path])
        return web.max_body_bytes

    def _upload_body_bytes(self) -> int:
        """The skill pack upload's body: ``skill_packs.upload_max_bytes`` as base64, plus room
        for the rest of the JSON (SPEC 11A; design 2026-11-24-skill-packs 5.2)."""
        raw = self.config.skill_packs.upload_max_bytes
        return -(-raw // BASE64_GROUP_IN) * BASE64_GROUP_OUT + SKILL_PACK_UPLOAD_SLACK_BYTES

    def _dispatch(self, req: Request) -> Response:
        method, path = req.method, req.path
        if method not in ("GET", "POST"):
            raise ApiError(HTTPStatus.METHOD_NOT_ALLOWED, "bad_request")
        if method == "POST":
            self._check_origin(req)
        public = {
            ("GET", "/api/strings"): self._strings,
            ("GET", "/api/session"): self._session,
            ("POST", "/api/login"): self._login,
        }
        if (method, path) in public:
            return public[(method, path)](req)
        token = parse_cookie(req.headers.get("cookie"))
        passive = (
            method == "GET" and path in PASSIVE_POLLS and req.headers.get(ACTIVE_HEADER) != "1"
        )
        session = self.sessions.get(token, self.clock(), self.pins.version(), refresh=not passive)
        if session is None:
            if not path.startswith("/api/"):
                raise ApiError(HTTPStatus.NOT_FOUND, "not_found")
            raise ApiError(HTTPStatus.UNAUTHORIZED, "unauthorized")
        if method == "POST":
            sent = req.headers.get(CSRF_HEADER, "")
            if not hmac.compare_digest(sent.encode(), session.csrf.encode()):
                raise ApiError(HTTPStatus.FORBIDDEN, "csrf")
        return self._protected(req, token)

    def _protected(self, req: Request, token: str | None) -> Response:
        method, path = req.method, req.path
        if (method, path) == ("POST", "/api/logout"):
            self.sessions.drop(token)
            return Response(HTTPStatus.OK, {"ok": True}, cookies=[self._cookie("", expire=True)])
        simple: dict[tuple[str, str], Callable[[Request], Response]] = {
            ("POST", "/api/enrollment/start"): self._enroll_start,
            ("GET", "/api/enrollment/status"): self._enroll_status,
            ("POST", "/api/enrollment/complete"): self._enroll_complete,
            ("POST", "/api/enrollment/cancel"): self._enroll_cancel,
            ("GET", "/api/registry"): self._registry_list,
            ("POST", "/api/registry/merge"): self._merge,
            ("GET", "/api/registry/quarantined"): self._quarantined,
            ("POST", "/api/registry/quarantined/purge"): self._purge,
            ("GET", "/api/debug"): self._debug,
            ("GET", "/api/live/state"): self._live_state,
            ("GET", "/api/live/audio"): self._live_audio,
            ("GET", "/api/live/frame.jpg"): self._live_frame,
            ("GET", "/api/live/surroundings.jpg"): self._live_surroundings,
            ("GET", LIVE_VIEWERS): self._live_viewers,
            ("POST", "/api/live/transcript/clear"): self._live_transcript_clear,
            ("GET", LIVE_PROMPTS): self._live_prompts,
            ("POST", "/api/live/prompts/clear"): self._live_prompts_clear,
            ("GET", EMOTIONS_STATE): self._emotions_state,
            ("POST", "/api/emotions/play"): self._emotions_play,
            ("POST", "/api/emotions/inject"): self._emotions_inject,
            ("GET", TOOLS_STATE): self._tools_state,
            ("GET", "/api/tools/radio/catalogue"): self._tools_catalogue,
            ("POST", "/api/tools/cancel"): self._tools_cancel,
            ("POST", "/api/tools/missed/clear"): self._tools_missed_clear,
            ("POST", "/api/tools/radio/stop"): self._tools_radio_stop,
            ("POST", "/api/tools/radio/test"): self._tools_radio_test,
            ("POST", "/api/tools/geocode"): self._tools_geocode,
            ("GET", SKILL_PACKS): self._skill_packs_list,
            ("POST", SKILL_PACKS_UPLOAD): self._skill_packs_upload,
            ("POST", f"{SKILL_PACKS}/rescan"): self._skill_packs_rescan,
            ("POST", f"{SKILL_PACKS}/end"): self._skill_packs_end,
            ("GET", "/api/routes"): self._routes,
            ("POST", "/api/routes/add"): self._route_add,
            ("POST", "/api/routes/key"): self._route_key,
            ("POST", "/api/routes/remove"): self._route_remove,
            ("POST", "/api/routes/voice_preview"): self._route_voice_preview,
            ("GET", "/api/secrets"): self._secrets_list,
            ("POST", "/api/secrets/set"): self._secret_set,
            ("POST", "/api/secrets/remove"): self._secret_remove,
            ("GET", "/api/settings"): self._settings_list,
            ("POST", "/api/settings"): self._settings_change,
            ("POST", "/api/settings/batch"): self._settings_batch,
            ("POST", "/api/settings/batch/preview"): self._settings_batch_preview,
            ("GET", "/api/settings/voice"): self._settings_voice,
            ("POST", "/api/settings/voice"): self._settings_voice_reveal,
            ("POST", "/api/settings/reveal"): self._settings_reveal,
            ("POST", "/api/robot/restart"): self._robot_restart,
            ("POST", "/api/settings/reset"): self._settings_reset,
            ("POST", "/api/settings/entry"): self._settings_entry_add,
            ("POST", "/api/settings/entry/remove"): self._settings_entry_remove,
            ("POST", "/api/pseudonyms/refused"): self._pseudonyms_refused,
            ("GET", "/api/catalogue"): self._catalogue,
            ("POST", CATALOGUE_IMPORT): self._catalogue_import,
            ("POST", "/api/catalogue/candidates/clear"): self._catalogue_clear,
            ("POST", "/api/catalogue/tombstones/clear"): self._tombstones_clear,
        }
        if (method, path) in simple:
            return simple[(method, path)](req)
        check = re.fullmatch(
            rf"/api/routes/([A-Za-z0-9_-]{{1,{ROUTE_NAME_MAX_CHARS}}})/check", path
        )
        if method == "POST" and check:
            return self._route_check(check.group(1))
        pack = SKILL_PACK_PATH.fullmatch(path)
        if pack and (method, pack.group(2)) in (
            ("GET", None),
            ("POST", "enable"),
            ("POST", "remove"),
        ):
            return self._skill_pack(req, pack.group(1), pack.group(2))
        confirm = re.fullmatch(r"/api/catalogue/([^/]+)/confirm", path)
        if method == "POST" and confirm:
            return self._catalogue_confirm(req, v.record_id(confirm.group(1)))
        match = re.fullmatch(r"/api/registry/([^/]+)/(rename|forget|delete)", path)
        if method == "POST" and match:
            rid = v.record_id(match.group(1))
            return {
                "rename": self._rename,
                "forget": self._forget,
                "delete": self._delete,
            }[match.group(2)](req, rid)
        raise ApiError(HTTPStatus.NOT_FOUND, "not_found")

    # ------------------------------------------------------------------ helpers

    def _check_origin(self, req: Request) -> None:
        origin = req.headers.get("origin")
        if origin is not None and not same_origin(origin, req.headers.get("host", "")):
            raise ApiError(HTTPStatus.FORBIDDEN, "origin")

    def _json_body(self, req: Request) -> dict[str, Any]:
        if not req.body:
            return {}
        if req.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            raise ApiError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "bad_request")
        try:
            body = json.loads(req.body, parse_constant=_reject_constant)
        except (ValueError, RecursionError, UnicodeDecodeError) as exc:
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request") from exc
        if not isinstance(body, dict):
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        return body

    def _cookie(self, token: str, expire: bool = False) -> str:
        """A session cookie (no Max-Age: it dies with the browser); ``expire`` clears it."""
        base = f"{COOKIE}={token}; HttpOnly; SameSite=Strict; Path=/"
        return f"{base}; Max-Age=0" if expire else base

    def _open_session(self) -> Response:
        token, session = self.sessions.create(self.clock(), self.pins.version())
        return Response(
            HTTPStatus.OK,
            {"ok": True, "csrf": session.csrf},
            cookies=[self._cookie(token)],
        )

    def _kind_of(self, rid: str) -> str:
        for row in self.service.list_records():
            if row.id == rid:
                return str(row.kind)
        raise ApiError(HTTPStatus.NOT_FOUND, "not_found")

    # ------------------------------------------------------------------ open routes

    def _language(self) -> str:
        """The page language (``conversation.language``): the strings and the descriptions."""
        return language_for(self.config.conversation.language)

    def _strings(self, req: Request) -> Response:
        """The page strings in the page language. The body depends only on the language and
        ``privacy.pseudonyms_to_cloud`` (which consent text is shown), so it is built and
        serialised once per pair of them; the table itself is a constant."""
        lang, pseudonyms = self._language(), self.config.privacy.pseudonyms_to_cloud
        page = self._strings_page
        if page is None or page.lang != lang or page.pseudonyms != pseudonyms:
            strings = dict(STRINGS[lang])
            cloud = "consent_cloud_pseudonyms" if pseudonyms else "consent_cloud_names"
            strings["consent_cloud"] = strings[cloud]
            data = {"language": lang, "strings": strings}
            page = StringsPage(lang, pseudonyms, data, json.dumps(data, allow_nan=False).encode())
            self._strings_page = page
        return Response(HTTPStatus.OK, page.data, body=page.body)

    def _session(self, req: Request) -> Response:
        session = self.sessions.get(
            parse_cookie(req.headers.get("cookie")), self.clock(), self.pins.version()
        )
        data: dict[str, Any] = {
            "authenticated": session is not None,
            "pin_set": self.pins.is_set(),
            "status_poll_ms": self.web.status_poll_ms,
            "name_max_chars": self.web.name_max_chars,
            "pin_min_length": self.web.pin_min_length,
        }
        if session is not None:
            data["csrf"] = session.csrf
        return Response(HTTPStatus.OK, data)

    def _login(self, req: Request) -> Response:
        body = self._json_body(req)
        v.only_keys(body, {"pin"})
        self._check_pin(req, body.get("pin"))
        return self._open_session()

    def _check_pin(self, req: Request, pin: object) -> None:
        """Verify the operator PIN under the guess limits (login and destructive re-auth).

        The attempt is reserved and counted before the hash runs, only one hash runs at a
        time, and a right PIN refunds the attempt.
        """
        if not isinstance(pin, str) or not 0 < len(pin) <= MAX_PIN_CHARS:
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        if not self.pins.is_set():
            raise ApiError(HTTPStatus.CONFLICT, "pin_not_set")
        self.limiter.sync(self.pins.version())
        wait = self.limiter.reserve(req.client_ip, self.clock())
        if wait > 0:
            raise ApiError(HTTPStatus.TOO_MANY_REQUESTS, "locked", retry_after=wait)
        if not self._hashing.acquire(blocking=False):
            self.limiter.cancel(req.client_ip)
            raise ApiError(HTTPStatus.TOO_MANY_REQUESTS, "busy", retry_after=0)
        try:
            ok = self.pins.verify(pin)
        finally:
            self._hashing.release()
        if not ok:
            raise ApiError(HTTPStatus.UNAUTHORIZED, "bad_pin")
        self.limiter.succeeded(req.client_ip)

    # ------------------------------------------------------------------ enrollment

    def _enroll_start(self, req: Request) -> Response:
        v.only_keys(self._json_body(req), set())
        try:
            self.service.start(secrets.token_hex(ENROLLMENT_ID_BYTES))
        except (RuntimeError, ValueError) as exc:
            raise ApiError(HTTPStatus.CONFLICT, "enrollment_not_ready") from exc
        return Response(HTTPStatus.OK, self._status_view())

    def _enroll_status(self, req: Request) -> Response:
        return Response(HTTPStatus.OK, self._status_view())

    def _status_view(self) -> dict[str, Any]:
        """The enrollment status as counts, flags and hint codes; nothing else is copied."""
        raw = self.service.status()
        raw = raw if isinstance(raw, dict) else {}
        state, collected, target = raw.get("state"), raw.get("collected"), raw.get("target")
        state = str(state) if STATE_PATTERN.fullmatch(str(state)) else "idle"
        hints = []
        if state == "collecting" and raw.get("face_visible") is False:
            hints.append("no_face")
        if raw.get("hint"):
            hints.append("turn_head")
        return {
            "state": state,
            "frames_collected": collected if isinstance(collected, int) else 0,
            "frames_needed": target if isinstance(target, int) else 0,
            "can_complete": raw.get("can_complete") is True,
            "hints": hints,
        }

    def _enroll_complete(self, req: Request) -> Response:
        form = v.enrollment_form(self._json_body(req), self.web)
        pending = form["pending_id"]
        if pending is not None and not any(
            r.id == pending and r.kind == "person" and r.status == "pending"
            for r in self.service.list_records()
        ):
            raise ApiError(HTTPStatus.UNPROCESSABLE_ENTITY, "pending_invalid", field="pending_id")
        try:
            consent = Consent(
                who=form["who"],
                when=self.now(),
                scope=form["scope"],
            )
            self.service.complete(form["display_name"], consent, form["pending_id"])
        except ConsentError as exc:
            raise ApiError(HTTPStatus.UNPROCESSABLE_ENTITY, "consent_refused") from exc
        except (RuntimeError, ValueError) as exc:
            raise ApiError(HTTPStatus.CONFLICT, "enrollment_not_ready") from exc
        return Response(HTTPStatus.OK, {"ok": True})

    def _enroll_cancel(self, req: Request) -> Response:
        v.only_keys(self._json_body(req), set())
        self.service.cancel()
        return Response(HTTPStatus.OK, {"ok": True})

    # ------------------------------------------------------------------ registry

    def _registry_list(self, req: Request) -> Response:
        rows = [
            {
                "id": str(r.id),
                "display_name": str(r.display_name),
                "status": str(r.status),
                "kind": str(r.kind),
                "last_seen": None if r.last_seen is None else r.last_seen.isoformat(),
            }
            for r in self.service.list_records()
        ]
        return Response(HTTPStatus.OK, {"records": rows})

    def _rename(self, req: Request, rid: str) -> Response:
        body = self._json_body(req)
        v.only_keys(body, {"display_name"})
        display = v.name(body.get("display_name"), "display_name", self.web)
        self._kind_of(rid)
        self._call(self.service.rename, rid, display)
        return Response(HTTPStatus.OK, {"ok": True})

    def _merge(self, req: Request) -> Response:
        body = self._json_body(req)
        v.only_keys(body, {"keep_id", "drop_id"})
        keep, drop = (
            v.record_id(body.get("keep_id"), "keep_id"),
            v.record_id(body.get("drop_id"), "drop_id"),
        )
        if keep == drop:
            raise ApiError(HTTPStatus.UNPROCESSABLE_ENTITY, "id_invalid", field="drop_id")
        if self._kind_of(keep) not in ENTITY_KINDS or self._kind_of(drop) not in ENTITY_KINDS:
            raise ApiError(HTTPStatus.UNPROCESSABLE_ENTITY, "wrong_kind")
        self._call(self.service.merge, keep, drop)
        return Response(HTTPStatus.OK, {"ok": True})

    def _forget(self, req: Request, rid: str) -> Response:
        body = self._json_body(req)
        v.only_keys(body, {"confirm", "pin"})
        if self._kind_of(rid) != "person":
            raise ApiError(HTTPStatus.UNPROCESSABLE_ENTITY, "wrong_kind")
        if not v.confirmed(body):
            raise ApiError(HTTPStatus.CONFLICT, "confirm_required")
        self._check_pin(req, body.get("pin"))
        self._erase(self.service.delete, rid)
        return Response(HTTPStatus.OK, {"ok": True})

    def _delete(self, req: Request, rid: str) -> Response:
        body = self._json_body(req)
        v.only_keys(body, {"confirm"})
        if self._kind_of(rid) not in ENTITY_KINDS:
            raise ApiError(HTTPStatus.UNPROCESSABLE_ENTITY, "wrong_kind")
        if not v.confirmed(body):
            raise ApiError(HTTPStatus.CONFLICT, "confirm_required")
        self._call(self.service.delete, rid)
        return Response(HTTPStatus.OK, {"ok": True})

    def _quarantined(self, req: Request) -> Response:
        return Response(HTTPStatus.OK, {"keys": [str(k) for k in self.service.quarantined()]})

    def _purge(self, req: Request) -> Response:
        body = self._json_body(req)
        v.only_keys(body, {"key", "confirm", "pin"})
        key = v.quarantine_key(body.get("key"))
        if key not in self.service.quarantined():
            raise ApiError(HTTPStatus.NOT_FOUND, "not_found")
        if not v.confirmed(body):
            raise ApiError(HTTPStatus.CONFLICT, "confirm_required")
        self._check_pin(req, body.get("pin"))
        self._erase(self.service.delete, key)
        return Response(HTTPStatus.OK, {"ok": True})

    def _call(self, fn: Callable[..., Any], *args: Any) -> Any:
        try:
            return fn(*args)
        except KeyError as exc:
            raise ApiError(HTTPStatus.NOT_FOUND, "not_found") from exc
        except ValueError as exc:
            raise ApiError(HTTPStatus.UNPROCESSABLE_ENTITY, "bad_request") from exc

    def _erase(self, fn: Callable[[str], Any], key: str) -> None:
        """Synchronous erasure; a partial failure is reported so the operator retries."""
        try:
            found = fn(key)
        except KeyError as exc:
            raise ApiError(HTTPStatus.NOT_FOUND, "not_found") from exc
        except Exception as exc:
            log.error("erasure incomplete: %s", type(exc).__name__)
            raise ApiError(HTTPStatus.INTERNAL_SERVER_ERROR, "forget_incomplete") from exc
        if found is False:
            raise ApiError(HTTPStatus.NOT_FOUND, "not_found")

    # ------------------------------------------------------------------ other

    def _debug(self, req: Request) -> Response:
        """The 12A report; a section that holds a long list of numbers is withheld, not the rest."""
        report = self.diagnostics.report()
        sections = report.get("sections")
        if isinstance(sections, dict):
            for name, section in list(sections.items()):
                if holds_vector(section):
                    log.error("debug section %r withheld: it held a long list of numbers", name)
                    sections[name] = {
                        "scope": section.get("scope") if isinstance(section, dict) else None,
                        "ok": False,
                        "error": "withheld",
                    }
        return Response(HTTPStatus.OK, report)

    def _live_state(self, req: Request) -> Response:
        """The Live tab's inner state. ``live_disabled`` (404) while ``webui.live.enabled`` is off,
        ``live_unavailable`` (503) when the host built no source. Read-only, nothing stored."""
        if self.live is None:
            raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "live_unavailable")
        data = self.live.state()
        if data is None:
            raise ApiError(HTTPStatus.NOT_FOUND, "live_disabled")
        return Response(HTTPStatus.OK, data)

    def _live_source(self) -> LivePort:
        if self.live is None:
            raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "live_unavailable")
        return self.live

    def _live_audio(self, req: Request) -> Response:
        """Audio levels in dBFS and the live transcript turns added or changed after
        ``?after=<rev>`` (``&epoch=`` is the ring's, so a cursor from another life starts over).
        Same disabled codes as the state; levels and text only, never samples; nothing stored."""
        data = self._live_source().audio(*live_cursor(req.query))
        if data is None:
            raise ApiError(HTTPStatus.NOT_FOUND, "live_disabled")
        return Response(HTTPStatus.OK, data)

    def _live_frame(self, req: Request) -> Response:
        """One preview JPEG (the vision pump's newest frame, faces drawn), or a JSON error with no
        picture: ``live_disabled`` / ``video_off`` (404), ``video_asleep`` / ``video_no_vision`` /
        ``video_no_frame`` (503). Never wakes the robot or the pump; nothing is stored."""
        site = req.headers.get("sec-fetch-site", "same-origin")
        if site not in ("same-origin", "none"):  # an <img> or fetch from another origin or port
            raise ApiError(HTTPStatus.FORBIDDEN, "cross_site")
        jpeg, code = self._live_source().video_frame(req.client_ip)
        if jpeg is None:
            status = (
                HTTPStatus.NOT_FOUND
                if code in ("live_disabled", "video_off")
                else HTTPStatus.SERVICE_UNAVAILABLE
            )
            raise ApiError(status, code or "generic")
        return Response(HTTPStatus.OK, jpeg, content_type="image/jpeg")

    def _live_surroundings(self, req: Request) -> Response:
        """The last snapshot the robot sent to an image route (SPEC 8, Surroundings snapshots;
        12), or a JSON error with no picture: ``live_disabled``, ``video_off``,
        ``surroundings_off``, ``surroundings_none`` (404), ``video_asleep`` (503). Same-origin
        only, like the preview, and it counts the client as a video viewer (the banner); from
        RAM, nothing stored or logged."""
        site = req.headers.get("sec-fetch-site", "same-origin")
        if site not in ("same-origin", "none"):
            raise ApiError(HTTPStatus.FORBIDDEN, "cross_site")
        jpeg, code = self._live_source().surroundings_jpeg(req.client_ip)
        if jpeg is None:
            status = (
                HTTPStatus.SERVICE_UNAVAILABLE if code == "video_asleep" else HTTPStatus.NOT_FOUND
            )
            raise ApiError(status, code or "generic")
        return Response(HTTPStatus.OK, jpeg, content_type="image/jpeg")

    def _live_viewers(self, req: Request) -> Response:
        """The banner poll every open page makes: is anyone watching the video, and (only while
        a joint does not respond, SPEC 12A) ``joint_warning``, the text to show. Cheap; answers
        ``video_viewers_active: false`` when there is no live source."""
        if self.live is None:
            return Response(
                HTTPStatus.OK,
                {
                    "video_viewers_active": False,
                    "count": 0,
                    "poll_ms": self.web.live.banner_poll_ms,
                },
            )
        data = dict(self.live.video_viewers())
        lang = self._language()
        words = STRINGS[lang]
        warnings = [
            words["joint_fault"].format(
                name=fault["name"], part=fault["part"] or words["joint_fault_part"]
            )
            for fault in self.live.joint_faults(lang)
        ]
        if warnings:
            data["joint_warning"] = " ".join(warnings)
        return Response(HTTPStatus.OK, data)

    def _live_transcript_clear(self, req: Request) -> Response:
        """The Clear button: forget the live transcript (PIN session and CSRF were checked)."""
        if not self._live_source().clear_transcript():
            raise ApiError(HTTPStatus.NOT_FOUND, "live_disabled")
        return Response(HTTPStatus.OK, {"ok": True})

    def _live_prompts(self, req: Request) -> Response:
        """The LLM prompts panel: the cloud requests recorded after the ``after``/``epoch``
        cursor (``webui.live.prompts``, opt-in; its ``enabled`` false while off). Same session
        and disabled codes as the audio poll; nothing stored, nothing logged."""
        data = self._live_source().prompts(*live_cursor(req.query))
        if data is None:
            raise ApiError(HTTPStatus.NOT_FOUND, "live_disabled")
        if data["prompts"] is None:  # the flag is on but this host keeps no ring
            raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "live_unavailable")
        return Response(HTTPStatus.OK, data)

    def _live_prompts_clear(self, req: Request) -> Response:
        """The panel's Clear button (PIN session and CSRF were checked)."""
        if not self._live_source().clear_prompts():
            raise ApiError(HTTPStatus.NOT_FOUND, "live_disabled")
        return Response(HTTPStatus.OK, {"ok": True})

    # ------------------------------------------------------------------ emotions

    def _emotions_source(self) -> EmotionsPort:
        if self.emotions is None:
            raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "emotions_unavailable")
        return self.emotions

    def _emotions_state(self, req: Request) -> Response:
        """The Emotions tab's state: ``emotions_disabled`` (404) while off,
        ``emotions_unavailable`` (503) when the host built no source. Read-only."""
        data = self._emotions_source().state()
        if data is None:
            raise ApiError(HTTPStatus.NOT_FOUND, "emotions_disabled")
        return Response(HTTPStatus.OK, data)

    def _emotions_play(self, req: Request) -> Response:
        """Play an expression or gesture through the ``play`` skill's path (SPEC 7, 11). A write:
        PIN session and CSRF were checked, and the body re-enters the PIN."""
        source = self._emotions_source()
        body = self._json_body(req)
        v.only_keys(body, {"label", "pin"})
        label = body.get("label")
        if not isinstance(label, str):  # any name the robot lacks is unknown_expression
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        self._check_pin(req, body.get("pin"))
        return Response(HTTPStatus.OK, {"queued": self._emotions_call(source.play, label)})

    def _emotions_inject(self, req: Request) -> Response:
        """Fire one appraisal rule as if its event happened (SPEC 7). A write, as above."""
        source = self._emotions_source()
        body = self._json_body(req)
        v.only_keys(body, {"rule", "pin"})
        rule = body.get("rule")
        if not isinstance(rule, int) or isinstance(rule, bool):
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        self._check_pin(req, body.get("pin"))
        return Response(HTTPStatus.OK, {"fired": self._emotions_call(source.inject, rule)})

    @staticmethod
    def _emotions_call(fn: Callable[[Any], bool], arg: Any) -> bool:
        """Run a control; a refusal with a known ``code`` becomes that error."""
        try:
            return bool(fn(arg))
        except Exception as exc:
            code = getattr(exc, "code", None)
            if code in EMOTIONS_STATUS:
                raise ApiError(EMOTIONS_STATUS[code], code) from exc
            raise

    # ------------------------------------------------------------------ tools

    def _tools_source(self) -> ToolsPort:
        if self.tools is None:
            raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "tools_unavailable")
        return self.tools

    def _tools_state(self, req: Request) -> Response:
        """The Tools tab's state (SPEC 11A): tools, timers and reminders with their text,
        missed items and what plays. Behind the PIN session only; read-only."""
        return Response(HTTPStatus.OK, self._tools_source().state())

    def _tools_catalogue(self, req: Request) -> Response:
        """The shipped station catalogue (SPEC 11, Radio; 11A) with the stations already added
        marked. Behind the PIN session only; read-only and not a poll. Adding one is the settings
        entry route."""
        return Response(
            HTTPStatus.OK, self._tools_call(lambda _: self._tools_source().catalogue(), None)
        )

    def _tools_body(self, req: Request, keys: set[str]) -> dict[str, Any]:
        """A Tools write's body with exactly ``keys`` plus ``pin`` allowed; the PIN is checked
        by the caller after the shape, so a malformed body costs no PIN attempt."""
        body = self._json_body(req)
        v.only_keys(body, keys | {"pin"})
        return body

    def _tools_cancel(self, req: Request) -> Response:
        """Cancel one timer or reminder. Body: ``id``, ``pin``."""
        source = self._tools_source()
        body = self._tools_body(req, {"id"})
        item_id = body.get("id")
        if not isinstance(item_id, str) or not TOOLS_ITEM_ID.fullmatch(item_id):
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        self._check_pin(req, body.get("pin"))
        if not self._tools_call(source.cancel, item_id):
            raise ApiError(HTTPStatus.NOT_FOUND, "unknown_item")
        return Response(HTTPStatus.OK, {"ok": True})

    def _tools_missed_clear(self, req: Request) -> Response:
        """Forget the missed items. Body: ``pin``."""
        source = self._tools_source()
        body = self._tools_body(req, set())
        self._check_pin(req, body.get("pin"))
        self._tools_call(lambda _: source.clear_missed(), None)
        return Response(HTTPStatus.OK, {"ok": True})

    def _tools_radio_stop(self, req: Request) -> Response:
        """Stop the radio. Body: ``pin``."""
        source = self._tools_source()
        body = self._tools_body(req, set())
        self._check_pin(req, body.get("pin"))
        self._tools_call(lambda _: source.radio_stop(), None)
        return Response(HTTPStatus.OK, {"ok": True})

    def _tools_radio_test(self, req: Request) -> Response:
        """Play a listed station by its exact name (SPEC 11A). Body: ``name``, ``pin``. The
        answer is the player's status; ``radio_disabled`` before the admin opt-in."""
        source = self._tools_source()
        body = self._tools_body(req, {"name"})
        name = body.get("name")
        if not isinstance(name, str) or not name:
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        self._check_pin(req, body.get("pin"))
        return Response(HTTPStatus.OK, {"status": self._tools_call(source.radio_test, name)})

    def _tools_geocode(self, req: Request) -> Response:
        """The place search (SPEC 11A, 12): a POST, because the query is private and never goes
        in a URL. Body: ``query``, ``pin``. Nothing about the query is logged."""
        source = self._tools_source()
        body = self._tools_body(req, {"query"})
        query = body.get("query")
        if not isinstance(query, str):
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        query = query.strip()
        if not query or len(query) > GEOCODE_QUERY_MAX_CHARS:
            raise ApiError(HTTPStatus.UNPROCESSABLE_ENTITY, "query_invalid", field="query")
        self._check_pin(req, body.get("pin"))
        return Response(HTTPStatus.OK, {"places": self._tools_call(source.geocode, query)})

    @staticmethod
    def _tools_call(fn: Callable[[Any], Any], arg: Any) -> Any:
        """Run a Tools write; a refusal with a known ``code`` becomes that error, and a store
        that cannot be written is ``persist_failed`` (nothing changed)."""
        try:
            return fn(arg)
        except OSError as exc:
            raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "persist_failed") from exc
        except ToolsError as exc:
            if exc.code not in TOOLS_STATUS:
                raise
            raise ApiError(TOOLS_STATUS[exc.code], exc.code, retry_after=exc.retry_after) from exc

    # ------------------------------------------------------------------ skill packs

    def _skill_packs_port(self) -> SkillPacksPort:
        if self.skill_packs is None:
            raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "skill_packs_unavailable")
        return self.skill_packs

    @staticmethod
    def _skill_packs_call(fn: Callable[[], Any]) -> Any:
        """Run a Skills action; a ``SkillPacksError`` becomes its status (an upload refusal is
        422) with its ``extra`` field; a folder that cannot be written is ``persist_failed``."""
        try:
            return fn()
        except SkillPacksError as exc:
            status = SKILL_PACKS_STATUS.get(exc.code, HTTPStatus.UNPROCESSABLE_ENTITY)
            raise ApiError(status, exc.code, extra=exc.extra) from exc
        except OSError as exc:
            raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "persist_failed") from exc

    def _skill_packs_write(self, req: Request, keys: set[str]) -> dict[str, Any]:
        """A Skills write's body: exactly ``keys`` plus ``pin`` and ``confirm``; the shape is
        checked before the PIN, so a malformed body costs no attempt (SPEC 11A)."""
        body = self._json_body(req)
        v.only_keys(body, keys | {"pin", "confirm"})
        if not v.confirmed(body):
            raise ApiError(HTTPStatus.CONFLICT, "confirm_required")
        return body

    def _skill_packs_list(self, req: Request) -> Response:
        """The Skills section (SPEC 11A): every skill pack with its state, never its text."""
        port = self._skill_packs_port()
        return Response(HTTPStatus.OK, self._skill_packs_call(port.listing))

    def _skill_pack(self, req: Request, name: str, action: str | None) -> Response:
        """``GET`` one skill pack with its text; ``POST .../enable`` (body ``on``) and
        ``POST .../remove``, both with ``pin`` and ``confirm``."""
        port = self._skill_packs_port()
        if action is None:
            return Response(HTTPStatus.OK, self._skill_packs_call(lambda: port.detail(name)))
        if action == "remove":
            body = self._skill_packs_write(req, set())
            self._check_pin(req, body.get("pin"))
            self._skill_packs_call(lambda: port.remove(name))
            return Response(HTTPStatus.OK, {"ok": True})
        body = self._skill_packs_write(req, {"on"})
        on = body.get("on")
        if not isinstance(on, bool):
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        self._check_pin(req, body.get("pin"))
        self._skill_packs_call(lambda: port.enable(name, on))
        return Response(HTTPStatus.OK, {"ok": True})

    def _skill_packs_upload(self, req: Request) -> Response:
        """Add a skill pack (SPEC 11A, 12). Body: ``filename`` (``.md`` or ``.zip``),
        ``data_b64``, ``replace``, ``pin``, ``confirm``. A new skill pack is off."""
        port = self._skill_packs_port()
        body = self._skill_packs_write(req, {"filename", "data_b64", "replace"})
        filename, data, replace = body.get("filename"), body.get("data_b64"), body.get("replace")
        if not isinstance(filename, str) or not 0 < len(filename) <= SKILL_PACK_FILENAME_MAX_CHARS:
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        if not isinstance(data, str) or not isinstance(replace, bool):
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        self._check_pin(req, body.get("pin"))
        name = self._skill_packs_call(lambda: port.upload(filename, data, replace))
        return Response(HTTPStatus.OK, {"name": name})

    def _skill_packs_rescan(self, req: Request) -> Response:
        """Read the skill pack folders again. Body: ``pin``."""
        port = self._skill_packs_port()
        body = self._tools_body(req, set())
        self._check_pin(req, body.get("pin"))
        self._skill_packs_call(port.rescan)
        return Response(HTTPStatus.OK, {"ok": True})

    def _skill_packs_end(self, req: Request) -> Response:
        """End the active skill pack (the End button). Body: ``pin``."""
        port = self._skill_packs_port()
        body = self._tools_body(req, set())
        self._check_pin(req, body.get("pin"))
        return Response(HTTPStatus.OK, {"ended": self._skill_packs_call(port.end)})

    # ------------------------------------------------------------------ settings

    def _settings_port(self) -> SettingsPort:
        if self.settings is None:
            raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "settings_unavailable")
        return self.settings

    def _settings_list(self, req: Request) -> Response:
        """``fields``: the whole field catalogue (``config.catalogue``, secrets redacted);
        ``robot``: null or the robot plugin's section (read-only hardware rows plus the config
        rows it claims, which are then absent from ``fields``); ``pin_required``: the note that
        every write re-enters the PIN."""
        port = self._settings_port()
        rest, robot = port.robot_split(port.fields())
        lang = self._language()
        if robot is not None:
            prefix = f"{PATH_ROOT}.{robot['id']}."
            own = frozenset(f["path"] for f in robot["fields"] if f["path"].startswith(prefix))
            robot = {**robot, "fields": localize(robot["fields"], lang, own)}
        page = self._localized(rest, lang)
        if page is None:  # not kept: sent unvetted, so the guard scans (and blocks) it
            data = {"fields": list(localize(rest, lang)), "robot": robot, "pin_required": True}
            return Response(HTTPStatus.OK, data)
        data = {"fields": page.fields, "robot": robot, "pin_required": True}
        return Response(HTTPStatus.OK, data, vetted=(page.fields,), body=page.body(robot))

    def _localized(self, rest: list[FieldDescriptor], lang: str) -> SettingsPage | None:
        """``rest`` localized, reused while the port hands back the same list (held, ``is``) for
        the same language. Only a copy that passed ``holds_vector`` and serialises is kept (the
        response guard may then skip it); otherwise ``None``. The robot block, built per
        request, is scanned and serialised every time."""
        page = self._settings_page
        if page is not None and page.rest is rest and page.lang == lang:
            return page
        fields = list(localize(rest, lang))
        if holds_vector(fields):
            return None
        try:
            encoded = json.dumps(fields, allow_nan=False).encode()
        except (TypeError, ValueError):
            return None
        page = SettingsPage(rest, lang, fields, encoded)
        self._settings_page = page
        return page

    def _settings_reveal(self, req: Request) -> Response:
        """The private fields (privacy, location) with their real values. Admin only: the
        PIN is re-entered under the login limits, so it is a POST (every response is no-store).
        Secrets stay redacted."""
        port = self._settings_port()
        body = self._json_body(req)
        v.only_keys(body, {"pin"})
        self._check_pin(req, body.get("pin"))
        return Response(HTTPStatus.OK, {"fields": localize(port.reveal(), self._language())})

    def _settings_change(self, req: Request) -> Response:
        """Change one catalogue field (SPEC 11A). The body holds exactly ``path``, ``value``
        and the re-entered ``pin`` (checked under the login limits), plus ``ack_endpoint`` when a
        route with an API key moves to another endpoint (the server names the one it expects in
        the ``endpoint_ack_required`` error). The value is never echoed
        in an error, and the stack's guardrails refuse what the runtime layer may not do. The
        server picks the layer; the response names it."""
        port = self._settings_port()
        body = self._json_body(req)
        v.only_keys(body, {"path", "value", "pin", "ack_endpoint"})
        if "value" not in body or "path" not in body:
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        self._check_pin(req, body.get("pin"))
        return self._settings_call(
            lambda: port.change(
                body["path"], body["value"], self._who(req), body.get("ack_endpoint")
            )
        )

    def _settings_batch(self, req: Request) -> Response:
        """Change several catalogue fields as one all-or-nothing save (SPEC 11A). Body:
        ``changes`` (a list of ``{path, value}``) and the re-entered ``pin`` (checked once for the
        batch, after the shape check so a malformed body costs no attempt). A keyed route's
        endpoint never moves in a batch (``batch_endpoint_move``): that stays a single save with
        its confirmation. The response names ``layer``, ``persisted``, ``applied`` and
        ``restart_required`` over the batch and per path in ``results``."""
        port = self._settings_port()
        body = self._batch_body(req)
        return self._settings_call(lambda: port.change_many(body["changes"], self._who(req)))

    def _settings_batch_preview(self, req: Request) -> Response:
        """The diff a batch save would make, nothing written (SPEC 11A): ``changes`` lists
        ``{path, old, new, restart, opt_in}`` for each field whose value changes. Same body and
        PIN check as ``/api/settings/batch``; secret and private values are masked."""
        port = self._settings_port()
        body = self._batch_body(req)
        return self._settings_call(lambda: {"changes": port.preview_many(body["changes"])})

    def _settings_voice(self, req: Request) -> Response:
        """The voice-provider switch (SPEC 8, 11A): ``value`` (the current choice id, or
        ``custom``) and ``choices`` with each one's availability and full change list, which the
        page sends to the batch preview and save. Without the PIN the privacy opt-ins (private
        fields) do not decide ``value`` (``revealed: false``); the writes take the PIN there."""
        port = self._settings_port()
        return Response(HTTPStatus.OK, port.voice_switch(language=self._language()))

    def _settings_voice_reveal(self, req: Request) -> Response:
        """The voice-provider switch with ``value`` matched on the private keys too
        (``revealed: true``). Body: ``pin``, checked under the login limits like the reveal of
        the private fields, which the page calls it with."""
        port = self._settings_port()
        body = self._json_body(req)
        v.only_keys(body, {"pin"})
        self._check_pin(req, body.get("pin"))
        return Response(HTTPStatus.OK, port.voice_switch(revealed=True, language=self._language()))

    def _batch_body(self, req: Request) -> dict[str, Any]:
        """The body of a batch call with its shape checked (``batch_shape``), then the PIN."""
        body = self._json_body(req)
        v.only_keys(body, {"changes", "pin"})
        if "changes" not in body:
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        batch_shape(body["changes"])
        self._check_pin(req, body.get("pin"))
        return body

    def _robot_restart(self, req: Request) -> Response:
        """Restart RoboEmot through the robot plugin (SPEC 4A, 12). Body: ``pin``. The plugin's
        hook runs on its own thread after the response is sent, since it ends this process; its
        outcome is not reported. 404 when the plugin has no restart or cannot restart now."""
        port = self._settings_port()
        body = self._json_body(req)
        v.only_keys(body, {"pin"})
        self._check_pin(req, body.get("pin"))
        hook = port.restart_hook()
        if hook is None:
            raise ApiError(HTTPStatus.NOT_FOUND, "restart_unavailable")
        log.warning("restart requested from the web UI by %s", req.client_ip)
        return Response(HTTPStatus.OK, {"ok": True}, after=lambda: self._fire(hook))

    @staticmethod
    def _fire(hook: Callable[[], None]) -> None:
        """Run ``hook`` on a daemon thread; a failure is logged by type only."""

        def run() -> None:
            try:
                hook()
            except Exception as exc:
                log.error("restart hook failed: %s", type(exc).__name__)

        threading.Thread(target=run, name="roboemot-restart", daemon=True).start()

    def _settings_reset(self, req: Request) -> Response:
        """Drop the runtime value of a field so the lower layer shows again. Body: ``path``,
        ``pin``."""
        port = self._settings_port()
        body = self._json_body(req)
        v.only_keys(body, {"path", "pin"})
        if "path" not in body:
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        self._check_pin(req, body.get("pin"))
        return self._settings_call(lambda: port.reset(body["path"], self._who(req)))

    def _settings_entry_add(self, req: Request) -> Response:
        """Add an entry to a collection. Body: ``path`` (the collection), ``key`` (dict
        collections; a list entry carries its identity in ``value``), ``value`` (the entry),
        ``pin``."""
        port = self._settings_port()
        body = self._json_body(req)
        v.only_keys(body, {"path", "key", "value", "pin"})
        if "value" not in body or "path" not in body:
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        self._check_pin(req, body.get("pin"))
        return self._settings_call(
            lambda: port.add_entry(body["path"], body.get("key"), body["value"], self._who(req))
        )

    def _settings_entry_remove(self, req: Request) -> Response:
        """Remove an entry only the runtime layer holds. Body: ``path`` (the entry), ``pin``."""
        port = self._settings_port()
        body = self._json_body(req)
        v.only_keys(body, {"path", "pin"})
        if "path" not in body:
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        self._check_pin(req, body.get("pin"))
        return self._settings_call(lambda: port.remove_entry(body["path"], self._who(req)))

    @staticmethod
    def _who(req: Request) -> str:
        return f"webui:{req.client_ip}"

    @staticmethod
    def _settings_call(call: Callable[[], dict[str, Any]]) -> Response:
        """Run a settings write and map its refusals to bare codes (no value, no stack message)."""
        try:
            return Response(HTTPStatus.OK, call())
        except SettingNotAllowed as exc:
            raise ApiError(
                HTTPStatus.FORBIDDEN,
                "setting_not_allowed",
                field="path",
                extra=entry_path(exc.path),
            ) from exc
        except GuardrailError as exc:
            path = exc.path if isinstance(exc, EntryGuardrailError) else None
            raise ApiError(
                HTTPStatus.FORBIDDEN, "setting_guardrail", field="value", extra=entry_path(path)
            ) from exc
        except ConfigError as exc:
            raise ApiError(
                HTTPStatus.UNPROCESSABLE_ENTITY, "setting_invalid", field="value"
            ) from exc
        except OSError as exc:  # the app file could not be written: nothing was changed
            raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "persist_failed") from exc

    # ------------------------------------------------------------------ pseudonyms

    def _pseudonyms_refused(self, req: Request) -> Response:
        """The registry names that cannot be aliased for cloud routes (SPEC 8, Pseudonyms).
        Admin only: the operator PIN is re-entered on top of the session (the names are the
        sensitive part), so it is a POST and the PIN never travels in a URL. Nothing is logged."""
        body = self._json_body(req)
        v.only_keys(body, {"pin"})
        self._check_pin(req, body.get("pin"))
        if self.pseudonyms is None:
            raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "pseudonyms_unavailable")
        cfg = self.config
        try:
            names = self.pseudonyms.refused_names(cfg)
        except Exception as exc:  # the registry could not be read: say so, never the cause
            log.error("pseudonyms: refused names unavailable (%s)", type(exc).__name__)
            raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "pseudonyms_unavailable") from exc
        return Response(HTTPStatus.OK, {"enabled": cfg.privacy.pseudonyms_to_cloud, "names": names})

    # ------------------------------------------------------------------ llm routes

    def _routes_port(self) -> RoutesPort:
        if self.routes is None:
            raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "routes_unavailable")
        return self.routes

    def _routes(self, req: Request) -> Response:
        """Routes by name, model and host, with the last conformance report and ``removable``
        (only the runtime layer holds the route, so the page may remove it), and the host
        suffixes the realtime session provider declares (``realtime_key_hosts``), the presets
        of the add card (``presets``: id, label, fields, secret name; none whose route exists)
        and the range of a route's ``connect_timeout_s``, plus the stored
        ``image_route_order`` that the page's "Move up" / "Move down" merge into (SPEC 8)."""
        rows = self._routes_port().list_routes()
        removable = set(self.settings.removable_routes()) if self.settings else set()
        hosts = self.settings.realtime_key_hosts() if self.settings else []
        presets = self.settings.route_presets(self._language()) if self.settings else []
        return Response(
            HTTPStatus.OK,
            {
                "routes": [{**r, "removable": r["name"] in removable} for r in rows],
                "realtime_key_hosts": hosts,  # where a realtime route's key may also go
                "voices": {p: list(names) for p, names in KNOWN_VOICES.items()},
                "presets": presets,
                "connect_timeout_s": {"min": CONNECT_TIMEOUT_MIN_S, "max": CONNECT_TIMEOUT_MAX_S},
                "image_route_order": list(self.config.surroundings.image_route_order),
            },
        )

    def _route_add(self, req: Request) -> Response:
        """Add a route (SPEC 8, 11A). Body: ``name``, ``base_url``, ``model`` and optionally
        ``locality``, ``kind`` (``chat`` or ``realtime``), ``protocol`` (``openai_realtime`` or
        ``gemini_live``), ``voice`` (a realtime route's server voice), ``connect_timeout_s`` (a
        realtime route's own connect timeout), ``secret`` (a name in the
        secret store; omitted or null for no key), ``ack_endpoint`` (required with a key: the
        endpoint the server names in ``endpoint_ack_required``) and ``pin``. A key typed into any
        field is refused."""
        port = self._settings_port()
        body = self._json_body(req)
        v.only_keys(body, ROUTE_FIELDS | {"secret", "ack_endpoint", "pin"})
        if not {"name", "base_url", "model"} <= set(body):
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        self._check_pin(req, body.get("pin"))
        value = {k: body[k] for k in ROUTE_FIELDS if k in body}
        return self._route_call(
            lambda: port.add_route(
                value, body.get("secret"), body.get("ack_endpoint"), self._who(req)
            )
        )

    def _route_key(self, req: Request) -> Response:
        """Choose the key of a route. Body: ``name``, ``secret`` (a stored name, or null for no
        key), ``ack_endpoint`` (required unless null) and ``pin``."""
        port = self._settings_port()
        body = self._json_body(req)
        v.only_keys(body, {"name", "secret", "ack_endpoint", "pin"})
        if "name" not in body or "secret" not in body:
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        self._check_pin(req, body.get("pin"))
        return self._route_call(
            lambda: port.set_route_key(
                body["name"], body["secret"], body.get("ack_endpoint"), self._who(req)
            )
        )

    def _route_remove(self, req: Request) -> Response:
        """Remove a route that only the runtime layer holds. Body: ``name``, ``pin``."""
        port = self._settings_port()
        body = self._json_body(req)
        v.only_keys(body, {"name", "pin"})
        name = body.get("name")
        if not isinstance(name, str) or ROUTE_NAME.fullmatch(name) is None:
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        self._check_pin(req, body.get("pin"))
        return self._route_call(lambda: port.remove_entry(f"llm_routes.{name}", self._who(req)))

    def _route_call(self, call: Callable[[], dict[str, Any]]) -> Response:
        """A route write: the settings refusals, plus an unusable secret store as a bare code."""
        try:
            return self._settings_call(call)
        except SecretUnavailable as exc:
            raise ApiError(HTTPStatus.CONFLICT, "secret_store") from exc

    def _route_check(self, name: str) -> Response:
        """Start the conformance test of one route in the background (it outlives the request
        deadline); advisory, it does not enable or gate the route. The list shows the outcome."""
        port = self._routes_port()
        try:
            port.start(name)
        except KeyError as exc:
            raise ApiError(HTTPStatus.NOT_FOUND, "route_unknown") from exc
        except RouteBusy as exc:
            raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "route_busy") from exc
        except RouteKindUnsupported as exc:
            raise ApiError(HTTPStatus.CONFLICT, "route_kind") from exc
        except RouteBudgetExhausted as exc:
            raise ApiError(HTTPStatus.CONFLICT, "route_budget") from exc
        except RouteKeyUnavailable as exc:
            raise ApiError(HTTPStatus.CONFLICT, "route_secret") from exc
        return Response(HTTPStatus.ACCEPTED, {"running": True})

    def _route_voice_preview(self, req: Request) -> Response:
        """One voice preview of a realtime route (SPEC 8, Voice preview): body ``route`` (its
        name) and ``voice`` (any server voice name; empty: the route's default). Session and
        CSRF as for the route check. Returns ``audio/wav``; a failure is a code only
        (``preview_failed`` with ``code`` and the server's ``close_code``), never a reason
        text, a transcript or a key. Refused before anything is sent as the check is."""
        port = self._routes_port()
        body = self._json_body(req)
        extra = sorted(set(body) - {"route", "voice"})
        if extra:
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request", field=extra[0])
        name, voice = body.get("route"), body.get("voice", "")
        if not isinstance(name, str) or not ROUTE_NAME.fullmatch(name):
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request", field="route")
        if not isinstance(voice, str) or not VOICE_NAME.fullmatch(voice):
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request", field="voice")
        web = self.web
        try:
            wav = port.preview(
                name, voice.rstrip(), web.request_deadline_s * web.request_work_share
            )
        except KeyError as exc:
            raise ApiError(HTTPStatus.NOT_FOUND, "route_unknown") from exc
        except RouteBusy as exc:
            raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "route_busy") from exc
        except PreviewRate as exc:
            raise ApiError(
                HTTPStatus.TOO_MANY_REQUESTS, "preview_rate", retry_after=exc.retry_after_s
            ) from exc
        except RouteKindUnsupported as exc:
            raise ApiError(HTTPStatus.CONFLICT, "route_kind") from exc
        except RouteBudgetExhausted as exc:
            raise ApiError(HTTPStatus.CONFLICT, "route_budget") from exc
        except RouteKeyUnavailable as exc:
            raise ApiError(HTTPStatus.CONFLICT, "route_secret") from exc
        except PreviewFailed as exc:
            failed = {"error": "preview_failed", "code": exc.code, "close_code": exc.close_code}
            return Response(HTTPStatus.BAD_GATEWAY, failed)
        return Response(HTTPStatus.OK, wav, content_type="audio/wav")

    # ------------------------------------------------------------------ secrets

    def _secrets_port(self) -> SecretsPort:
        if self.secrets is None:
            raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "secrets_unavailable")
        return self.secrets

    def _secrets_list(self, req: Request) -> Response:
        """Secret names with the routes that use each. Never a value, length or prefix."""
        port = self._secrets_port()
        try:
            rows = port.listing()
        except SecretUnavailable as exc:
            raise ApiError(HTTPStatus.CONFLICT, "secret_store") from exc
        return Response(
            HTTPStatus.OK,
            {
                "secrets": rows,
                "max_value_chars": MAX_VALUE_CHARS,
                "max_name_chars": self.web.secret_name_max_chars,
            },
        )

    def _secret_set(self, req: Request) -> Response:
        """Add or replace a secret (SPEC 8 Secrets). Body: ``name``, ``value``, ``pin``. The PIN is
        checked first; the value is validated, stored and never echoed, logged or kept (not even
        its length is returned)."""
        port = self._secrets_port()
        body = self._json_body(req)
        v.only_keys(body, {"name", "value", "pin"})
        if "name" not in body or "value" not in body:
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        self._check_pin(req, body.get("pin"))
        name = secret_name(body["name"], self.web.secret_name_max_chars)
        value = secret_value(body["value"])
        replaced, users = self._secret_call(lambda: port.set(name, value), name)
        log.info(
            "secret %r %s from the web UI by %s%s",
            name,
            "replaced" if replaced else "added",
            self._who(req),
            f"; used by routes {users}" if replaced and users else "",
        )
        return Response(HTTPStatus.OK, {"name": name, "set": True})

    def _secret_remove(self, req: Request) -> Response:
        """Delete a secret no route uses. Body: ``name``, ``pin``."""
        port = self._secrets_port()
        body = self._json_body(req)
        v.only_keys(body, {"name", "pin"})
        if "name" not in body:
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad_request")
        self._check_pin(req, body.get("pin"))
        name = secret_name(body["name"], self.web.secret_name_max_chars)
        gone = self._secret_call(lambda: port.remove(name), name)
        if not gone:
            raise ApiError(HTTPStatus.NOT_FOUND, "secret_unknown")
        log.info("secret %r removed from the web UI by %s", name, self._who(req))
        return Response(HTTPStatus.OK, {"name": name, "set": False})

    @staticmethod
    def _secret_call(call: Callable[[], Any], name: str) -> Any:
        """Run a store write; refusals become bare codes (no value, no path, no store message)."""
        try:
            return call()
        except SecretInUse as exc:
            raise ApiError(HTTPStatus.CONFLICT, "secret_in_use") from exc
        except SecretUnavailable as exc:
            log.warning("secret %r: store not usable", name)
            raise ApiError(HTTPStatus.CONFLICT, "secret_store") from exc
        except OSError as exc:
            log.error("secret store write failed (%s)", type(exc).__name__)
            raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "persist_failed") from exc

    # ------------------------------------------------------------------ catalogue

    def _port(self) -> CataloguePort:
        if self.catalogue is None:
            raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "catalogue_unavailable")
        return self.catalogue

    def _catalogue(self, req: Request) -> Response:
        """Pending and auto-enrolled records plus the animals and objects seen right now."""
        port = self._port()
        records = [
            {
                "id": str(r.id),
                "display_name": str(r.display_name),
                "kind": str(r.kind),
                "category": str(r.category),
                "status": str(r.status),
                "origin": str(r.origin),
                "has_appearance": r.has_appearance is True,
                "last_seen": None if r.last_seen is None else r.last_seen.isoformat(),
            }
            for r in port.list_entities()
        ]
        live = [
            {
                "entry_id": str(e.entry_id),
                "kind": str(e.kind),
                "category": str(e.category),
                "age_s": round(float(e.age_s), 1),
                "identified": e.identified is True,
            }
            for e in port.live_entries()
        ]
        cat = self.config.catalogue
        limits = {
            "max_xmp_bytes": cat.max_xmp_bytes,
            "max_image_bytes": cat.max_image_bytes,
            "max_items": cat.max_items,
        }
        return Response(
            HTTPStatus.OK,
            {
                "records": records,
                "live": live,
                "limits": limits,
                "tombstones": int(port.tombstone_count()),
            },
        )

    def _catalogue_import(self, req: Request) -> Response:
        """One XMP sidecar, optionally with its photo (base64), per request (SPEC 6)."""
        port = self._port()
        body = self._json_body(req)
        v.only_keys(body, {"xmp", "image_b64"})
        cat = self.config.catalogue
        xmp = body.get("xmp")
        if not isinstance(xmp, str) or not xmp.strip():
            raise v.ValidationError("xmp_required", "xmp")
        if len(xmp) > cat.max_xmp_bytes:
            raise v.ValidationError("xmp_too_large", "xmp")
        image = self._image_bytes(body.get("image_b64"), cat.max_image_bytes)
        try:
            report = port.import_sidecar(xmp, image)
        except Exception as exc:
            self._catalogue_error(exc)
        return Response(
            HTTPStatus.OK,
            {
                "items": [
                    {
                        "id": str(i.id),
                        "display_name": str(i.display_name),
                        "kind": str(i.kind),
                        "category": str(i.category),
                        "created": i.created is True,
                        "embeddings": int(i.embeddings),
                    }
                    for i in report.items
                ],
                "conflicts": [{"name": str(c.name), "code": str(c.code)} for c in report.conflicts],
                "skipped": {str(k): int(n) for k, n in report.skipped.items()},
                "photo": str(report.photo),
                "truncated": report.truncated is True,
            },
        )

    @staticmethod
    def _image_bytes(value: object, max_bytes: int) -> bytes | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value:
            raise v.ValidationError("image_corrupt", "image_b64")
        if len(value) > -(-max_bytes // BASE64_GROUP_IN) * BASE64_GROUP_OUT:
            raise v.ValidationError("image_too_large", "image_b64")
        try:
            return base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise v.ValidationError("image_corrupt", "image_b64") from exc

    def _catalogue_error(self, exc: Exception) -> NoReturn:
        """Map a refused import or confirmation to a stable code; anything else is a 500."""
        code = getattr(exc, "code", None)
        if isinstance(exc, KeyError):
            raise ApiError(HTTPStatus.NOT_FOUND, "not_found") from exc
        if isinstance(code, str) and re.fullmatch(r"[a-z_]{1,48}", code):
            status = CATALOGUE_STATUS.get(code, HTTPStatus.UNPROCESSABLE_ENTITY)
            raise ApiError(status, code) from exc
        raise exc

    def _catalogue_confirm(self, req: Request, rid: str) -> Response:
        """ "This is Mia": activate a pending record from a live entry or its photo rows."""
        port = self._port()
        body = self._json_body(req)
        v.only_keys(body, {"entry_id"})
        entry = body.get("entry_id")
        entry_id = None if entry is None else v.record_id(entry, "entry_id")
        try:
            port.confirm(rid, entry_id)
        except Exception as exc:
            self._catalogue_error(exc)
        return Response(HTTPStatus.OK, {"ok": True})

    def _catalogue_clear(self, req: Request) -> Response:
        """Forget what auto-enrollment has collected so far (PIN again)."""
        port = self._port()
        body = self._json_body(req)
        v.only_keys(body, {"confirm", "pin"})
        if not v.confirmed(body):
            raise ApiError(HTTPStatus.CONFLICT, "confirm_required")
        self._check_pin(req, body.get("pin"))
        return Response(HTTPStatus.OK, {"cleared": int(port.purge_candidates())})

    def _tombstones_clear(self, req: Request) -> Response:
        """Let a catalogue import bring back records the owner deleted (PIN again)."""
        port = self._port()
        body = self._json_body(req)
        v.only_keys(body, {"confirm", "pin"})
        if not v.confirmed(body):
            raise ApiError(HTTPStatus.CONFLICT, "confirm_required")
        self._check_pin(req, body.get("pin"))
        return Response(HTTPStatus.OK, {"cleared": int(port.clear_tombstones())})


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite number {name}")
