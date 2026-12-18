"""The voice provider (SPEC 11A, Single voice provider setting): ``voice.provider`` and
``voice.route`` decided in one place, on the merged configuration tree before validation.

* No provider set: the provider and the route are derived from the old keys
  (``voice.realtime_route.enabled`` and ``route``), which keep their values.
* A provider set: it gives the values of the old keys that select a voice, so every reader of those
  keys works unchanged. An old key that says something else is overridden and reported by name.

Nothing here reads or writes a file, sets a ``privacy.*`` key or raises on a bad value: what is
malformed is left for the schema's validation to refuse. A route that cannot be used leaves
``voice.realtime_route.route`` empty, so the route is blocked with ``no_route``.
"""

from __future__ import annotations

import logging
from functools import cache
from importlib.metadata import entry_points
from typing import Any

from ..redact import origin
from .schema import RoboEmotConfig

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

# Why a key is reported; a text names no value.
OVERRIDDEN = "ignored, the voice provider that is set decides it"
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


def apply(tree: dict[str, Any]) -> list[Note]:
    """Decide the voice in ``tree`` (a merged configuration, edited in place) and return the keys
    to report."""
    voice = tree.get("voice")
    rt = voice.get("realtime_route") if isinstance(voice, dict) else None
    if not isinstance(voice, dict) or not isinstance(rt, dict):
        return []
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
            notes.append((key, OVERRIDDEN))
            node[leaf] = value
    return notes


def _derive(voice: dict[str, Any], rt: dict[str, Any]) -> list[Note]:
    """Fill in the provider and the route the old keys amount to. A ``voice.route`` set without
    a provider does not count."""
    route = rt.get("route") if rt.get("enabled") else ""
    chosen = voice["route"]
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
