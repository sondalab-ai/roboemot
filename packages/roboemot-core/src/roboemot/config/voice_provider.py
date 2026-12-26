"""The voice provider (SPEC 11A, Single voice provider setting): ``voice.provider`` and
``voice.route`` (with ``voice.backend`` for the local voice) are the only voice settings.

At runtime :func:`decide` turns the effective configuration into one :class:`DecidedVoice`: the
realtime route on or off, its session mode, input, turns and audio gate, and the local backends.
Every other module asks it.

Older files (``convert``): the old voice keys (``OLD_KEYS``: ``voice.fallback_backend`` and
``voice.realtime_route``'s ``enabled``, ``route``, ``mode``, ``input``, ``turns`` and
``audio_gate``) left the schema. ``take_old_keys`` (a file's tree) and ``take_old_settings`` (the
web settings file's keys) take them out before the dropped settings are, and ``convert`` derives
the provider and the route from the old keys of that file and of every layer below it together:
the realtime route on, with the utterance's audio as its input and a route named, gives ``cloud``
through that route; anything else gives ``local``. An input that is not set is text, its old
default. So an old robot that sent text never starts to send audio, whatever its opt-ins say. A
``voice.backend`` of ``none`` or ``kokoro`` becomes ``piper``; an unknown one is dropped. Each key
is logged by name, never its value, at INFO (an older file is expected, not a fault). A file, or
a layer below it, that sets a provider keeps it: the old keys are then dropped.

Nothing here reads or writes a file, sets a ``privacy.*`` key or raises on a bad value. The web
settings file is saved converted at the first start (``SettingsEditor.restore``); ``app.yaml``
keeps its old keys until the next write of the app layer.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from importlib.metadata import entry_points
from typing import Any

from ..redact import origin
from .schema import VOICE_SERVICE_PROTOCOL, LLMRoute, RoboEmotConfig

log = logging.getLogger(__name__)

PROVIDER_KEY = "voice.provider"
ROUTE_KEY = "voice.route"
LOCAL = "local"
CLOUD = "cloud"
REALTIME_KIND = "realtime"
BACKEND = "voice.backend"
PIPER = "piper"
NO_VOICE = "none"  # a decided backend: no local voice (the cloud provider's)
BACKENDS = ("piper", "openai_speech")  # what voice.backend takes
OLD_BACKENDS = ("none", "kokoro")  # older voice.backend values: converted to Piper

# The old voice keys, by their old dotted path: converted on load, never in the schema again.
RT = "voice.realtime_route"
ENABLED = f"{RT}.enabled"
OLD_ROUTE = f"{RT}.route"
MODE = f"{RT}.mode"
INPUT = f"{RT}.input"
TURNS = f"{RT}.turns"
AUDIO_GATE = f"{RT}.audio_gate"
FALLBACK = "voice.fallback_backend"
OLD_RT_KEYS = (ENABLED, OLD_ROUTE, MODE, INPUT, TURNS, AUDIO_GATE)
OLD_KEYS = (*OLD_RT_KEYS, FALLBACK)
# The keys of a robot platform's voice profile (``VoiceProfile.keys``) that say how its own route
# runs: its session mode and its input. They are profile data, not settings.
ROUTE_KEYS = (MODE, INPUT)
AUDIO = "audio"
PLATFORM_MODE = "platform"  # an old mode: the robot platform's own session provider

# The group of the robots' settings plugins, whose ``voice_profile`` is the one source of the
# platform route's keys. Read through the entry point: nothing here imports a robot or the web UI.
PLATFORM_GROUP = "roboemot.settings"
LABEL_LANGUAGE = "en"  # the profile's label is not used here

# The decided voice of each provider, as ``DecidedVoice`` fields. The cloud provider's route takes
# its own ``route`` and ``entry``, and the platform's own route its mode and input on top
# (``route_fields``). Robot turns and the addressed gate always: server turns need a provider
# setting of their own, which does not exist.
LOCAL_VOICE: dict[str, Any] = {
    "realtime": False,
    "mode": "direct",
    "input": "text",
    "turns": "robot",
    "audio_gate": "addressed",
    "fallback": PIPER,
}
CLOUD_VOICE: dict[str, Any] = {
    "realtime": True,
    "mode": "direct",
    "input": AUDIO,
    "turns": "robot",
    "audio_gate": "addressed",
    "backend": NO_VOICE,
    "fallback": NO_VOICE,
}
# The voice service (``voice_service``): its own route only, which ends the turns itself and
# hears every segment the server gates let stream.
VOICE_SERVICE = VOICE_SERVICE_PROTOCOL
PROVIDERS = (LOCAL, CLOUD, VOICE_SERVICE)  # what voice.provider takes
SERVICE_VOICE: dict[str, Any] = {
    "realtime": True,
    "mode": "direct",
    "input": AUDIO,
    "turns": "server",
    "audio_gate": "server_gates",
    "backend": NO_VOICE,
    "fallback": NO_VOICE,
}

# Why a key is logged in a conversion; a text names no value.
CONVERTED = "converted: voice.provider and voice.route decide the voice now"
IGNORED = "ignored: removed from the configuration, the voice provider that is set decides"
TEXT_INPUT = (
    "converted: the realtime route did not send the utterance's audio, so the voice is local now "
    "and no audio leaves the robot; to turn cloud voice on again set voice.provider: cloud and "
    "voice.route to the realtime route (privacy.realtime_audio still decides whether audio goes)"
)
BACKEND_CONVERTED = "converted: the local voice is Piper"
BACKEND_DROPPED = "dropped: not a speech backend, the schema default applies"


@dataclass(frozen=True)
class DecidedVoice:
    """How the robot speaks under one configuration. The values are the configured ones: the
    ``privacy.*`` opt-ins that can still block a route, or turn server turns into robot turns,
    are the realtime route's to check (``realtime.route``)."""

    provider: str  # LOCAL, CLOUD or VOICE_SERVICE
    route: str  # the realtime route's name, "" for none
    entry: LLMRoute | None = field(repr=False)  # its llm_routes entry (it may hold a key)
    realtime: bool  # the realtime route runs
    mode: str  # direct or platform: which session provider it uses
    input: str  # audio or text: what leaves the robot
    turns: str  # robot or server: who ends a turn
    audio_gate: str  # which utterances' audio may go
    backend: str  # the local speech backend, "none" for no local voice
    fallback: str  # the backend behind it, "none" for none
    piper: bool  # Piper is the local backend or the one behind it


def decide(cfg: RoboEmotConfig) -> DecidedVoice:
    """The voice the effective configuration ``cfg`` amounts to (cheap: no I/O, no lock): the
    local voice through ``voice.backend``, the cloud voice through ``voice.route``, its
    ``llm_routes`` entry and, for the robot platform's own route, the platform's mode, or the
    voice service through ``voice.route`` with server turns and the server gates. A route that
    names no realtime entry gives an empty route, so the route is blocked with ``no_route``; so
    does a route of the wrong protocol for the provider (``fits``: a save refuses that pair,
    ``pair_problem``, but one found at load must not stop the robot), logged once."""
    voice = cfg.voice
    if voice.provider == LOCAL:
        return _decided(LOCAL, "", None, {**LOCAL_VOICE, "backend": voice.backend})
    entry = next((r for r in cfg.llm_routes if r.name == voice.route and selectable(r)), None)
    if entry is not None and not fits(voice.provider, entry):
        _say_wrong_pair(voice.provider, entry)
        entry = None
    if voice.provider == VOICE_SERVICE:
        name = entry.name if entry is not None else ""
        return _decided(VOICE_SERVICE, name, entry, SERVICE_VOICE)
    if entry is None:
        return _decided(CLOUD, "", None, CLOUD_VOICE)
    found = _platform_keys({"name": entry.name, "base_url": entry.base_url})
    return _decided(CLOUD, entry.name, entry, {**CLOUD_VOICE, **route_fields(found)})


def selectable(route: LLMRoute) -> bool:
    """Whether ``route`` can be the route of a voice (a choice of ``voice.route``): a realtime
    route. Which provider takes it is ``fits``."""
    return route.kind == REALTIME_KIND


def fits(provider: str, route: LLMRoute) -> bool:
    """The pair rule: whether ``provider`` speaks through ``route``. The voice service takes only
    a ``voice_service`` route, the cloud voice any other; the local voice ignores the route, so
    it takes any."""
    if provider == LOCAL:
        return True
    return (route.protocol == VOICE_SERVICE_PROTOCOL) == (provider == VOICE_SERVICE)


def pair_problem(cfg: RoboEmotConfig) -> str | None:
    """Why ``cfg``'s ``voice.provider`` and ``voice.route`` do not fit (``fits``), or None: a
    non-empty route of the wrong protocol for the provider. An empty route, an unknown name (the
    route choices refuse it) and the local voice always fit. A save refuses a pair that does not
    fit (``ConfigStack``); a load lets it through as ``no_route`` (``decide``)."""
    voice = cfg.voice
    entry = next((r for r in cfg.llm_routes if r.name == voice.route), None)
    if not voice.route or entry is None or fits(voice.provider, entry):
        return None
    wanted = (
        f"a route of protocol {VOICE_SERVICE_PROTOCOL}"
        if voice.provider == VOICE_SERVICE
        else f"a realtime route that is not of protocol {VOICE_SERVICE_PROTOCOL}"
    )
    return (
        f"voice.route {voice.route!r} is a {entry.protocol} route: voice.provider "
        f"{voice.provider} needs {wanted}, or an empty route"
    )


def pair_key(cfg: RoboEmotConfig) -> tuple[str, str, str | None]:
    """What the pair rule judges in ``cfg``: the provider, the route and that route's protocol
    (None for no such route). A save that leaves it as it was is not judged again."""
    voice = cfg.voice
    entry = next((r for r in cfg.llm_routes if r.name == voice.route), None)
    return voice.provider, voice.route, entry.protocol if entry is not None else None


_said: set[tuple[str, str, str]] = set()  # the wrong pairs already logged (``_say_wrong_pair``)
_said_lock = threading.Lock()


def _say_wrong_pair(provider: str, entry: LLMRoute) -> None:
    """Log once per pair that ``provider`` does not take the route ``entry`` (blocked
    ``no_route``); the route's name and protocol only, never its address or key."""
    key = (provider, entry.name, entry.protocol)
    with _said_lock:
        if key in _said:
            return
        _said.add(key)
    log.warning(
        "voice.provider %s does not take voice.route %r (a %s route): the voice route is "
        "blocked (no_route) until one of them changes",
        provider,
        entry.name,
        entry.protocol,
    )


def _decided(
    provider: str, route: str, entry: LLMRoute | None, values: dict[str, Any]
) -> DecidedVoice:
    """The ``DecidedVoice`` of ``provider`` through ``route`` from its other fields' ``values``."""
    backend, fallback = values["backend"], values["fallback"]
    return DecidedVoice(
        provider=provider,
        route=route,
        entry=entry,
        realtime=values["realtime"],
        mode=values["mode"],
        input=values["input"],
        turns=values["turns"],
        audio_gate=values["audio_gate"],
        backend=backend,
        fallback=fallback,
        piper=PIPER in (backend, fallback),
    )


def route_fields(keys: Mapping[str, Any]) -> dict[str, Any]:
    """The ``DecidedVoice`` fields a robot platform's profile keys (``VoiceProfile.keys``) give
    its own route: its mode and its input (``ROUTE_KEYS``), each that the profile names."""
    return {key.rpartition(".")[2]: keys[key] for key in ROUTE_KEYS if key in keys}


def _platform_keys(entry: Mapping[str, Any]) -> dict[str, Any]:
    """The profile keys of the robot platform whose own route ``entry`` is: the same name at the
    same origin. Empty for any other route."""
    url = entry.get("base_url")
    target = origin(url) if isinstance(url, str) else ""
    for name, home, keys in _platform_profiles():
        if target and (name, home) == (entry.get("name"), target):
            return keys
    return {}


@cache
def _platform_profiles() -> tuple[tuple[str, str, dict[str, Any]], ...]:
    """``(route name, origin, keys)`` of every installed robot platform with a realtime route of
    its own, read once. A plugin without one, or a broken one, gives none (logged by type only)."""
    found = []
    for ep in entry_points(group=PLATFORM_GROUP):
        try:
            profile = ep.load().voice_profile(RoboEmotConfig(), LABEL_LANGUAGE)
            if profile is not None:
                found.append((profile.route, origin(profile.base_url), dict(profile.keys)))
        except Exception as exc:
            log.debug("no platform voice route from %s: %s", ep.name, type(exc).__name__)
    return tuple(found)


# ----------------------------------------------------------------------------- older files


def _backend_ok(value: Any) -> bool:
    return isinstance(value, str) and value in BACKENDS


def take_old_keys(data: Any) -> dict[str, Any]:
    """Take the old voice keys (``OLD_KEYS``) and an old or unknown ``voice.backend`` out of a
    file's nested tree ``data``, in place, and return them by dotted path. A section they leave
    empty goes too. A null ``voice.provider`` (it meant "derived" before) is taken out and not
    returned: the conversion decides the provider now."""
    voice = data.get("voice") if isinstance(data, dict) else None
    if not isinstance(voice, dict):
        return {}
    found: dict[str, Any] = {}
    if "provider" in voice and voice["provider"] is None:
        del voice["provider"]
    if "backend" in voice and not _backend_ok(voice["backend"]):
        found[BACKEND] = voice.pop("backend")
    if "fallback_backend" in voice:
        found[FALLBACK] = voice.pop("fallback_backend")
    rt = voice.get("realtime_route")
    if isinstance(rt, dict):
        for key in OLD_RT_KEYS:
            leaf = key.rpartition(".")[2]
            if leaf in rt:
                found[key] = rt.pop(leaf)
        if not rt:
            del voice["realtime_route"]
    if found and not voice:
        del data["voice"]
    return found


def take_old_settings(stored: dict[str, Any]) -> dict[str, Any]:
    """``take_old_keys`` for the web settings file's flat ``{dotted key: value}`` entries."""
    found: dict[str, Any] = {}
    for key in list(stored):
        value = stored[key]
        if key in OLD_KEYS or (key == BACKEND and not _backend_ok(value)):
            found[key] = stored.pop(key)
        elif key == PROVIDER_KEY and value not in PROVIDERS:
            del stored[key]  # null meant "derived"; an invalid one must not hide the old keys
    return found


def convert_settings(
    stored: dict[str, Any],
    below: Mapping[str, Any] | None,
    source: str,
) -> dict[str, Any]:
    """The web settings file's entries ``stored`` with their old voice keys converted
    (``convert``) together with ``below``, the old keys of the file layers under it (``None``
    when one of them sets a provider). A file that sets no provider gets the derived
    ``voice.provider`` and ``voice.route`` in their place. ``stored`` itself is returned when it
    holds nothing to convert."""
    out = dict(stored)
    found = take_old_settings(out)
    if not found and out.keys() == stored.keys():
        return stored
    values, _ = convert(found, below, source, provider_set=PROVIDER_KEY in out)
    out.update(values)
    return out


def derive(old: Mapping[str, Any]) -> tuple[str, str]:
    """``(provider, route)`` the old keys ``old`` (every layer's, a higher one winning) amount
    to: ``cloud`` through the old route only while the realtime route was on, sent the
    utterance's audio (``input: audio``; not set was text) and named a route; else ``local`` with
    no route. The privacy opt-in never counts: a layer above may still set it. Nor do the old
    turns and audio gate: a cloud route runs robot turns. The old platform mode on a route that is
    not the platform's own gives ``local``: that route would run in direct mode now, which would
    send its key and the audio to a session provider's endpoint as if it were a realtime server
    (``realtime.session.ProviderUnavailable``)."""
    route = old.get(OLD_ROUTE)
    on = old.get(ENABLED) is True and old.get(INPUT) == AUDIO
    if on and old.get(MODE) == PLATFORM_MODE:
        on = route in {name for name, _, _ in _platform_profiles()}
    if on and isinstance(route, str) and route:
        return CLOUD, route
    return LOCAL, ""


def convert(
    found: dict[str, Any],
    below: Mapping[str, Any] | None,
    source: str,
    *,
    provider_set: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Convert the old keys ``found`` in one file (``source``, named in the log lines). ``below``
    holds the old keys of the layers below it together, ``None`` when one of them sets a
    provider; ``provider_set`` says whether this file sets one. Returns the settings to write
    into the file's layer (by dotted path) and the old keys for the layers above: this file's on
    top of ``below``, or ``None`` when a provider is set here or below (the old keys are then
    dropped, logged as ignored). Every key found is logged by name, never its value."""
    found = dict(found)
    out: dict[str, Any] = {}
    if BACKEND in found:
        backend = found.pop(BACKEND)
        if isinstance(backend, str) and backend in OLD_BACKENDS:
            out[BACKEND] = PIPER
            log.info("%s: setting %s %s", source, BACKEND, BACKEND_CONVERTED)
        else:
            log.info("%s: setting %s %s", source, BACKEND, BACKEND_DROPPED)
    if provider_set or below is None:
        for key in sorted(found):
            log.info("%s: setting %s %s", source, key, IGNORED)
        return out, None
    old = {**below, **found}
    if not found:
        return out, old
    out[PROVIDER_KEY], out[ROUTE_KEY] = derive(old)
    text_input = old.get(ENABLED) is True and old.get(INPUT) != AUDIO
    for key in sorted(found):
        if key != INPUT or not text_input:
            log.info("%s: setting %s %s", source, key, CONVERTED)
    if text_input:
        log.info("%s: setting %s %s", source, INPUT, TEXT_INPUT)
    return out, old
