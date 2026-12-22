"""CDR-0021 (kept by CDR-0027): runtime readers use one decided voice object.

``roboemot.config.voice_provider.decide(cfg)`` returns a frozen ``DecidedVoice`` with the fields
``provider`` (``local``/``cloud``), ``route`` (name, ``""`` for none), ``entry`` (the
``llm_routes`` entry or None), ``realtime`` (bool), ``mode`` (``direct``/``platform``),
``input`` (``audio``/``text``), ``turns`` (``robot``/``server``), ``audio_gate``, ``backend``
(the local speech backend that speaks) and ``piper`` (Piper is behind it). Since CDR-0027 the
schema has no old voice keys, so the configuration is built from ``voice.provider`` and
``voice.route`` and a guard test fails if a module reads an old key.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
from pathlib import Path

import pytest
from roboemot.config import voice_provider
from roboemot.config.stack import ConfigStack

ROUTES = [
    {"name": "pollen", "kind": "realtime", "base_url": "https://pollen.example/s", "model": "s2s"},
    {
        "name": "g",
        "kind": "realtime",
        "protocol": "gemini_live",
        "base_url": "wss://g.example/ws",
        "model": "m",
    },
    {"name": "o", "kind": "realtime", "base_url": "https://o.example", "model": "m"},
    {"name": "chat", "kind": "chat", "base_url": "https://c.example", "model": "m"},
]
OPT_INS = {"realtime_audio": True, "realtime_audio_unaddressed": True}

SCENARIOS = {
    "piper": {"voice": {"enabled": True}},
    "openai_speech": {
        "voice": {"enabled": True, "backend": "openai_speech", "openai_speech": {"route": "chat"}}
    },
    "gemini": {"privacy": OPT_INS, "voice": {"provider": "cloud", "route": "g"}},
    "other": {"privacy": OPT_INS, "voice": {"provider": "cloud", "route": "o"}},
}


def build(app):
    return ConfigStack(app={**copy.deepcopy(app), "llm_routes": copy.deepcopy(ROUTES)}).effective()


def decide(cfg):
    return voice_provider.decide(cfg)


def test_decide_returns_a_frozen_object():
    d = decide(build(SCENARIOS["piper"]))
    assert dataclasses.is_dataclass(d)
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.provider = "cloud"
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.realtime = True


def test_piper_local_voice_has_no_realtime_route_and_piper_behind_the_backend():
    d = decide(build(SCENARIOS["piper"]))
    assert d.provider == "local"
    assert d.realtime is False
    assert d.piper is True
    assert d.backend == "piper"
    assert d.entry is None


def test_openai_speech_voice_is_local_with_no_route():
    d = decide(build(SCENARIOS["openai_speech"]))
    assert d.realtime is False
    assert d.provider == "local"
    assert d.backend == "openai_speech"


@pytest.mark.parametrize(("name", "route"), [("gemini", "g"), ("other", "o")])
def test_cloud_voices_give_the_provider_the_entry_and_the_route_values(name, route):
    cfg = build(SCENARIOS[name])
    d = decide(cfg)
    assert d.provider == "cloud"
    assert d.realtime is True
    assert d.route == cfg.voice.route == route
    assert d.entry is not None and d.entry.name == route
    assert (d.mode, d.input, d.turns, d.audio_gate) == ("direct", "audio", "robot", "addressed")


def test_a_local_provider_is_not_realtime_whatever_the_route_says():
    cfg = build({"voice": {"provider": "local", "route": "o"}})
    assert decide(cfg).realtime is False


# ------------------------------------------------------------------ guard

SRC = Path(__file__).resolve().parents[2]
SRC_DIRS = [SRC / "roboemot-core" / "src", SRC / "roboemot-reachymini" / "src"]
RT_KEYS = {"enabled", "route", "mode", "input", "turns", "audio_gate"}
VOICE_KEYS = {"fallback_backend"}
# module path suffix -> reason it may keep reading the old keys
EXCEPTIONS = {
    "roboemot/config/voice_provider.py": "the conversion of older files",
}


def _is_rt(node: ast.AST, rt_names: set[str]) -> bool:
    if isinstance(node, ast.Attribute):
        return node.attr == "realtime_route"
    return isinstance(node, ast.Name) and node.id in rt_names


def _is_voice(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute):
        return node.attr == "voice"
    return isinstance(node, ast.Name) and node.id == "voice"


def old_key_reads(tree: ast.Module) -> list[int]:
    rt_names = {
        t.id
        for n in ast.walk(tree)
        if isinstance(n, (ast.Assign, ast.AnnAssign))
        for t in (n.targets if isinstance(n, ast.Assign) else [n.target])
        if isinstance(t, ast.Name)
        and n.value is not None
        and isinstance(n.value, ast.Attribute)
        and n.value.attr == "realtime_route"
    }
    hits = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.Attribute) or not isinstance(n.ctx, ast.Load):
            continue
        if (n.attr in RT_KEYS and _is_rt(n.value, rt_names)) or (
            n.attr in VOICE_KEYS and _is_voice(n.value)
        ):
            hits.append(n.lineno)
    return hits


def test_no_module_reads_an_old_key():
    offenders = []
    for root in SRC_DIRS:
        for path in sorted(root.rglob("*.py")):
            posix = path.as_posix()
            if any(posix.endswith(s) for s in EXCEPTIONS):
                continue
            offenders += [
                f"{path.relative_to(SRC)}:{line}"
                for line in old_key_reads(ast.parse(path.read_text()))
            ]
    listing = "\n".join(offenders)
    assert not offenders, f"read the decided voice (voice_provider.decide) instead:\n{listing}"


def test_the_exception_list_is_short_and_each_has_a_reason():
    assert len(EXCEPTIONS) <= 2
    assert all(reason for reason in EXCEPTIONS.values())


def test_the_guard_detects_a_read():
    code = "rt = cfg.voice.realtime_route\nx = rt.input\ny = cfg.voice.fallback_backend\n"
    tree = ast.parse(code)
    assert old_key_reads(tree) == [2, 3]
    assert old_key_reads(ast.parse("t = cfg.voice.realtime_route.close_silence_ms")) == []
    assert old_key_reads(ast.parse("t = cfg.voice.backend")) == []
