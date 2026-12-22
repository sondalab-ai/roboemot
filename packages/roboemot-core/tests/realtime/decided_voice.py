"""The decided cloud voice of a test (SPEC 11A, Single voice provider setting). No setting picks
the text input, server turns or the stream gate any more, but the realtime route still runs them,
so a test sets them on the decision itself (``voice_provider.CLOUD_VOICE``). The ``conftest``
fixture ``decided_cloud_voice`` undoes it after each test."""

from __future__ import annotations

from typing import Any

from roboemot.config import voice_provider

DECIDED = ("mode", "input", "turns", "audio_gate")


def decide_cloud(**fields: str) -> None:
    """Every cloud voice decided from now on has ``fields`` (``DECIDED`` names)."""
    unknown = set(fields) - set(DECIDED)
    if unknown:
        raise ValueError(f"not a decided field: {sorted(unknown)}")
    voice_provider.CLOUD_VOICE.update(fields)


def split(rt: dict[str, Any]) -> dict[str, Any]:
    """The ``voice.realtime_route`` settings of ``rt``, its decided fields taken out and set
    (``decide_cloud``)."""
    decide_cloud(**{k: v for k, v in rt.items() if k in DECIDED})
    return {k: v for k, v in rt.items() if k not in DECIDED}
