"""CDR-0026 (kept by CDR-0027): ``decide()`` reads ``voice.provider``, ``voice.route``, the
``llm_routes`` entry and the platform ``voice_profile``. The old keys are gone from the schema
(CDR-0027): what the old-key tests of CDR-0026 pinned (stored but inert keys, the derived flag) is
replaced by the conversion on load, tested in ``test_voice_old_keys_removed_cdr0027``.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml
from roboemot.config import voice_provider as vp
from roboemot.config.schema import RoboEmotConfig
from roboemot.config.stack import ConfigStack
from roboemot.realtime.route import RealtimeRoute
from roboemot.webui import voice_switch as vs

COMPAT = Path(__file__).resolve().parent / "compat"
ROUTES = [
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


def validated(voice: dict, routes: list | None = None, **extra) -> RoboEmotConfig:
    return RoboEmotConfig.model_validate(
        {"voice": voice, "llm_routes": copy.deepcopy(routes or ROUTES), **extra}
    )


def values(d: vp.DecidedVoice) -> tuple:
    return (d.realtime, d.mode, d.input, d.turns, d.audio_gate)


# ------------------------------------------------------------------ decide


def test_cloud_provider_decides_from_provider_and_route():
    d = vp.decide(validated({"provider": "cloud", "route": "o"}))
    assert (d.provider, d.route) == ("cloud", "o")
    assert d.entry is not None and d.entry.name == "o"
    assert values(d) == (True, "direct", "audio", "robot", "addressed")


def test_local_provider_decides_local_values():
    d = vp.decide(validated({"provider": "local"}))
    assert d.provider == "local" and d.route == ""
    assert values(d) == (False, "direct", "text", "robot", "addressed")


def test_a_cloud_route_that_names_no_realtime_entry_decides_no_route():
    d = vp.decide(validated({"provider": "cloud", "route": "chat"}))
    assert d.provider == "cloud" and d.route == ""


def test_the_platform_route_takes_its_keys_from_the_voice_profile():
    profiles = vp._platform_profiles()
    if not profiles:
        pytest.skip("no robot platform installed")
    name, origin, keys = profiles[0]
    route = {"name": name, "kind": "realtime", "base_url": origin + "/session", "model": "m"}
    d = vp.decide(validated({"provider": "cloud", "route": name}, routes=[route]))
    for field in ("mode", "input", "turns", "audio_gate"):
        want = keys.get(f"voice.realtime_route.{field}")
        if want is not None:
            assert getattr(d, field) == want, field


def test_local_provider_keeps_a_real_backend():
    app = {"provider": "local", "backend": "openai_speech", "openai_speech": {"route": "chat"}}
    d = vp.decide(validated(app))
    assert d.provider == "local" and d.backend == "openai_speech"


@pytest.mark.parametrize("backend", ["piper", "openai_speech"])
def test_cloud_provider_runs_no_local_voice_whatever_the_backend(backend):
    voice = {"provider": "cloud", "route": "o", "backend": backend}
    if backend == "openai_speech":
        voice["openai_speech"] = {"route": "chat"}
    d = vp.decide(validated(voice))
    assert d.provider == "cloud" and d.realtime is True


# ------------------------------------------------------------------ fixtures and the switch


@pytest.mark.parametrize(
    ("name", "provider", "route", "mode"),
    [
        ("cloud_voice", "cloud", "pollen", "platform"),
        ("local_voice", "local", "", "direct"),
    ],
)
def test_compat_fixtures_decide_as_before(name, provider, route, mode):
    app = yaml.safe_load((COMPAT / name / "app.yaml").read_text())
    d = vp.decide(ConfigStack(app=app).effective())
    assert (d.provider, d.route, d.mode) == (provider, route, mode)
    assert d.realtime is (provider == "cloud")


def test_each_switch_choice_decides_as_before():
    app = {"privacy": OPT_INS, "voice": {"enabled": True, "provider": "cloud", "route": "o"}}
    stack = ConfigStack(app={**app, "llm_routes": copy.deepcopy(ROUTES)})
    options = {c.id: c for c in vs.choices(stack.effective(), None)}
    expected = {
        vs.LOCAL: (False, "direct", "text", "robot", "addressed"),
        "route:g": (True, "direct", "audio", "robot", "addressed"),
        "route:o": (True, "direct", "audio", "robot", "addressed"),
    }
    for choice, want in expected.items():
        stack.set_many(dict(options[choice].values), admin=True, source="web")
        d = vp.decide(stack.effective())
        assert values(d) == want, choice
        assert d.provider == ("local" if choice == vs.LOCAL else "cloud")


# ------------------------------------------------------------------ privacy


def blocked(cfg: RoboEmotConfig) -> str | None:
    import types

    fake = types.SimpleNamespace(provider=object())
    fake.settings = lambda c=None: RealtimeRoute.settings(fake, c)
    fake.route = lambda c=None: RealtimeRoute.route(fake, c)
    fake._router = lambda: None  # no router here: a route past every privacy check is unavailable
    return RealtimeRoute.blocked(fake, cfg, extra=True)


def test_no_audio_leaves_without_the_opt_in_on_the_decided_values():
    cfg = validated({"provider": "cloud", "route": "o"})
    assert blocked(cfg) == "no_opt_in"
    assert vp.decide(cfg).realtime is True  # the decision is cloud: the opt-in still blocks it
