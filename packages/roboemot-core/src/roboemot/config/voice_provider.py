"""The voice provider (SPEC 11A, Single voice provider setting): ``voice.provider`` and
``voice.route`` decided in one place, on the merged configuration tree before validation.

* No provider set: the provider and the route are derived from the old keys
  (``voice.realtime_route.enabled`` and ``route``), which keep their values and still decide the
  voice. The tree is marked (``DERIVED_MARK``), so the configuration knows it.
* A provider set: it decides the voice alone, with its route entry and, for the robot platform's
  own route, the platform's keys. The old keys keep their values and have no effect; one that says
  something else is reported by name.

Nothing here reads or writes a file, sets a ``privacy.*`` key or raises on a bad value: what is
malformed is left for the schema's validation to refuse. A cloud route that names no realtime entry
gives an empty route, so the route is blocked with ``no_route``.

At runtime :func:`decide` turns the effective configuration into one :class:`DecidedVoice`. It is
the only runtime code that reads the old keys (``voice.fallback_backend`` and
``voice.realtime_route``'s ``enabled``, ``route``, ``mode``, ``input``, ``turns`` and
``audio_gate``), and only for a derived provider: every other module asks it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import cache
from importlib.metadata import entry_points
from typing import Any

from ..redact import origin
from .schema import PROVIDER_DERIVED_MARK, LLMRoute, ProviderDerived, RoboEmotConfig

log = logging.getLogger(__name__)

PROVIDER_KEY = "voice.provider"
ROUTE_KEY = "voice.route"
LOCAL = "local"
CLOUD = "cloud"
REALTIME_KIND = "realtime"
BACKEND = "voice.backend"
FALLBACK = "voice.fallback_backend"
RT = "voice.realtime_route"
PIPER = "piper"
SILENT_BACKENDS = ("none", "kokoro")  # cannot speak for the local provider: Piper does
# The group of the robots' settings plugins, whose ``voice_profile`` is the one source of the
# platform route's keys. Read through the entry point: nothing here imports a robot or the web UI.
PLATFORM_GROUP = "roboemot.settings"
LABEL_LANGUAGE = "en"  # the profile's label is not used here

# Set in the voice section of a tree whose provider was derived (``apply``); the schema takes it
# out before validation and keeps it as ``VoiceConfig.provider_derived``.
DERIVED_MARK = PROVIDER_DERIVED_MARK

# Why a key is reported; a text names no value.
NO_EFFECT = "has no effect, the voice provider that is set decides it"
ROUTE_UNUSED = "ignored, it counts only when a voice provider is set"
NO_ROUTE = "names no realtime route, so the voice route is blocked (no_route)"

LOCAL_VALUES: dict[str, Any] = {
    f"{RT}.enabled": False,
    f"{RT}.route": "",
    f"{RT}.mode": "direct",
    f"{RT}.input": "text",
    f"{RT}.turns": "robot",
    f"{RT}.audio_gate": "addressed",
    FALLBACK: PIPER,
}
# A route connected to its own URL. The robot platform's own route takes ``ROUTE_KEYS`` from its
# profile on top, as the Settings voice switch does.
CLOUD_VALUES: dict[str, Any] = {
    f"{RT}.enabled": True,
    f"{RT}.mode": "direct",
    f"{RT}.input": "audio",
    f"{RT}.turns": "robot",
    f"{RT}.audio_gate": "addressed",
    BACKEND: "none",
    FALLBACK: "none",
}
ROUTE_KEYS = (f"{RT}.mode", f"{RT}.input", f"{RT}.turns", f"{RT}.audio_gate")

Note = tuple[str, str]  # (key, why): a key to report by name, never its value


@dataclass(frozen=True)
class DecidedVoice:
    """How the robot speaks under one configuration. The values are the configured ones: the
    ``privacy.*`` opt-ins that can still block a route, or turn server turns into robot turns,
    are the realtime route's to check (``realtime.route``)."""

    provider: str  # LOCAL or CLOUD: cloud while the realtime route is on
    route: str  # the realtime route's name, "" for none; kept while the route is off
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
    """The voice the effective configuration ``cfg`` amounts to (cheap: no I/O, no lock). A set
    provider decides it from ``voice.route``, its ``llm_routes`` entry and the platform's keys;
    only a derived provider (none set) takes it from the old keys."""
    voice = cfg.voice
    if voice.provider is None or voice.provider_derived:
        return _from_old_keys(cfg)
    if voice.provider == LOCAL:
        backend = PIPER if voice.backend in SILENT_BACKENDS else voice.backend
        return _decided(LOCAL, None, {**LOCAL_VALUES, BACKEND: backend})
    entry = next(
        (r for r in cfg.llm_routes if r.name == voice.route and r.kind == REALTIME_KIND), None
    )
    if entry is None:
        return _decided(CLOUD, None, CLOUD_VALUES)
    keys = _platform_keys({"name": entry.name, "base_url": entry.base_url})
    return _decided(CLOUD, entry, {**CLOUD_VALUES, **keys, f"{RT}.route": entry.name})


def _decided(provider: str, entry: LLMRoute | None, values: dict[str, Any]) -> DecidedVoice:
    """The ``DecidedVoice`` of a set ``provider`` from ``values``, keyed like the old keys
    (``LOCAL_VALUES`` or ``CLOUD_VALUES`` with the route's keys on top). A missing route name is
    empty: the route is then blocked with ``no_route``."""
    backend, fallback = values[BACKEND], values[FALLBACK]
    return DecidedVoice(
        provider=provider,
        route=values.get(f"{RT}.route", ""),
        entry=entry,
        realtime=values[f"{RT}.enabled"],
        mode=values[f"{RT}.mode"],
        input=values[f"{RT}.input"],
        turns=values[f"{RT}.turns"],
        audio_gate=values[f"{RT}.audio_gate"],
        backend=backend,
        fallback=fallback,
        piper=PIPER in (backend, fallback),
    )


def _from_old_keys(cfg: RoboEmotConfig) -> DecidedVoice:
    """The voice of a configuration whose provider was derived: the old keys decide it, as they
    did before ``voice.provider`` existed."""
    voice, rt = cfg.voice, cfg.voice.realtime_route
    return DecidedVoice(
        provider=CLOUD if rt.enabled else LOCAL,
        route=rt.route,
        entry=next((r for r in cfg.llm_routes if r.name == rt.route), None),
        realtime=rt.enabled,
        mode=rt.mode,
        input=rt.input,
        turns=rt.turns,
        audio_gate=rt.audio_gate,
        backend=voice.backend,
        fallback=voice.fallback_backend,
        piper=PIPER in (voice.backend, voice.fallback_backend),
    )


def decided_leaves(cfg: RoboEmotConfig) -> dict[str, Any]:
    """The old keys with the decided voice's values (``decide``), for the guardrails: what the
    robot does, never a stored value that a set provider makes inert."""
    voice = decide(cfg)
    return {
        f"{RT}.enabled": voice.realtime,
        f"{RT}.route": voice.route,
        f"{RT}.mode": voice.mode,
        f"{RT}.input": voice.input,
        f"{RT}.turns": voice.turns,
        f"{RT}.audio_gate": voice.audio_gate,
        BACKEND: voice.backend,
        FALLBACK: voice.fallback,
    }


def apply(tree: dict[str, Any]) -> list[Note]:
    """Decide the provider in ``tree`` (a merged configuration, edited in place) and return the
    keys to report. Without a provider the derived one is filled in and the tree is marked
    (``DERIVED_MARK``). With one, the old keys are left as they are: each that differs from the
    provider's value is reported as having no effect."""
    voice = tree.get("voice")
    rt = voice.get("realtime_route") if isinstance(voice, dict) else None
    if not isinstance(voice, dict) or not isinstance(rt, dict):
        return []
    if voice.pop(DERIVED_MARK, None) is ProviderDerived:  # derived earlier: derive again
        voice["provider"] = None
    if voice.get("route") is None:
        voice["route"] = ""
    provider = voice.get("provider")
    if provider is None:
        return _derive(voice, rt)
    notes: list[Note] = []
    if provider == LOCAL:
        values = dict(LOCAL_VALUES)
        if voice.get("backend") in SILENT_BACKENDS:
            values[BACKEND] = PIPER
    elif provider == CLOUD:
        values, notes = _cloud_values(voice["route"], tree.get("llm_routes"))
    else:
        return []  # the schema refuses it
    for key, value in values.items():
        section, _, leaf = key.rpartition(".")
        node = rt if section == RT else voice
        if node.get(leaf) != value:
            notes.append((key, NO_EFFECT))
    return notes


def _derive(voice: dict[str, Any], rt: dict[str, Any]) -> list[Note]:
    """Fill in the provider and the route the old keys amount to, and mark the tree. A
    ``voice.route`` set without a provider does not count."""
    route = rt.get("route") if rt.get("enabled") else ""
    chosen = voice["route"]
    voice[DERIVED_MARK] = ProviderDerived
    voice["provider"] = CLOUD if rt.get("enabled") else LOCAL
    voice["route"] = route if isinstance(route, str) else ""
    return [(ROUTE_KEY, ROUTE_UNUSED)] if chosen and chosen != voice["route"] else []


def _cloud_values(name: Any, routes: Any) -> tuple[dict[str, Any], list[Note]]:
    """The old keys' values for the cloud provider through the route ``name`` of ``routes``."""
    entry = next(
        (
            r
            for r in (routes if isinstance(routes, list) else [])
            if isinstance(r, dict) and r.get("name") == name and r.get("kind") == REALTIME_KIND
        ),
        None,
    )
    if entry is None:
        return {**CLOUD_VALUES, f"{RT}.route": ""}, [(ROUTE_KEY, NO_ROUTE)]
    return {**CLOUD_VALUES, **_platform_keys(entry), f"{RT}.route": name}, []


def _platform_keys(entry: dict[str, Any]) -> dict[str, Any]:
    """The ``ROUTE_KEYS`` a robot platform sets for its own route, when ``entry`` is that route:
    the same name at the same origin. Empty for any other route."""
    url = entry.get("base_url")
    target = origin(url) if isinstance(url, str) else ""
    for name, home, keys in _platform_profiles():
        if target and (name, home) == (entry.get("name"), target):
            return {k: keys[k] for k in ROUTE_KEYS if k in keys}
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
