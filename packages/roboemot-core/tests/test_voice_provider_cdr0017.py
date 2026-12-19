"""CDR-0017: one provider setting (``voice.provider``, ``voice.route``) over the old voice keys.

Design: docs/specs/2026-12-18-voice-service-design.md, step 1. The module
``roboemot.config.voice_provider`` decides; ``ConfigStack`` applies it to the merged tree before
validation. These tests go through the stack and the effective configuration: with no provider set
the effective ``voice.provider`` and ``voice.route`` are the ones derived from the old keys.
"""

from __future__ import annotations

import ast
import copy
import logging
import types
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from roboemot.config import schema
from roboemot.config.schema import RoboEmotConfig, VoiceConfig
from roboemot.config.stack import ConfigError, ConfigStack, deep_merge
from roboemot.realtime.route import RealtimeRoute
from roboemot.webui import voice_switch as vs

ROUTES = [
    {
        "name": "pollen",
        "kind": "realtime",
        "base_url": "https://pollen.example/session",
        "api_key": "${secret:hf_token}",
        "model": "s2s",
    },
    {
        "name": "g",
        "kind": "realtime",
        "protocol": "gemini_live",
        "base_url": "wss://g.example/ws",
        "model": "m",
    },
    {"name": "o", "kind": "realtime", "base_url": "https://o.example", "model": "m"},
    {"name": "zq-marker-route", "kind": "realtime", "base_url": "https://z.example", "model": "m"},
    {"name": "chat", "kind": "chat", "base_url": "https://c.example", "model": "m"},
]
OPT_INS = {"realtime_audio": True, "realtime_audio_unaddressed": True}

# name -> (app config, provider, route) for the keys of a robot before this change
SCENARIOS = {
    "local_piper": ({"voice": {"enabled": True}}, "local", ""),
    "openai_speech": (
        {
            "voice": {
                "enabled": True,
                "backend": "openai_speech",
                "openai_speech": {"route": "chat"},
            }
        },
        "local",
        "",
    ),
    "platform_cloud": (
        {
            "privacy": OPT_INS,
            "voice": {
                "enabled": True,
                "backend": "none",
                "fallback_backend": "none",
                "wake_word_policy": "never",
                "realtime_route": {
                    "enabled": True,
                    "input": "audio",
                    "mode": "platform",
                    "route": "pollen",
                },
            },
        },
        "cloud",
        "pollen",
    ),
    "gemini_live": (
        {
            "privacy": {"realtime_audio": True},
            "voice": {
                "enabled": True,
                "backend": "none",
                "fallback_backend": "none",
                "realtime_route": {
                    "enabled": True,
                    "input": "audio",
                    "mode": "direct",
                    "turns": "robot",
                    "route": "g",
                },
            },
        },
        "cloud",
        "g",
    ),
    "custom_mix": (
        {
            "voice": {
                "enabled": True,
                "backend": "kokoro",
                "fallback_backend": "none",
                "realtime_route": {"enabled": False, "route": "o"},
            }
        },
        "local",
        "",
    ),
}


def full(app: dict) -> dict:
    return {**copy.deepcopy(app), "llm_routes": copy.deepcopy(ROUTES)}


def build(app: dict) -> RoboEmotConfig:
    return ConfigStack(app=full(app)).effective()


def old_behaviour(app: dict) -> dict:
    """The configuration the old code gives: the schema defaults with the layers on top, no
    provider module. Dumped without the two new keys."""
    tree = deep_merge(RoboEmotConfig().model_dump(mode="python"), full(app))
    return settings(RoboEmotConfig.model_validate(tree))


def settings(cfg: RoboEmotConfig) -> dict:
    dumped = cfg.model_dump(mode="python")
    dumped["voice"].pop("provider", None)
    dumped["voice"].pop("route", None)
    return dumped


def leaves(tree: dict, prefix: str = "") -> dict:
    out: dict = {}
    for key, value in tree.items():
        path = f"{prefix}.{key}" if prefix else key
        out.update(leaves(value, path) if isinstance(value, dict) else {path: value})
    return out


def blocked(cfg: RoboEmotConfig) -> str | None:
    fake = types.SimpleNamespace(provider=object())
    fake.settings = lambda c=None: RealtimeRoute.settings(fake, c)
    fake.route = lambda c=None: RealtimeRoute.route(fake, c)
    return RealtimeRoute.blocked(fake, cfg, extra=True)


# ------------------------------------------------------------------ the schema


def test_provider_and_route_are_in_the_schema_with_a_description_and_a_default():
    for name in ("provider", "route"):
        info = VoiceConfig.model_fields[name]
        assert info.description, name
        assert not info.is_required(), name


def test_the_provider_takes_local_and_cloud_and_refuses_voice_service():
    for value in ("local", "cloud"):
        assert VoiceConfig.model_validate({"provider": value}).provider == value
    with pytest.raises(ValidationError):
        VoiceConfig.model_validate({"provider": "voice_service"})
    with pytest.raises(ConfigError):
        build({"voice": {"provider": "voice_service"}})


def test_the_provider_module_imports_nothing_of_the_web_ui_the_installer_or_a_robot():
    path = Path(schema.__file__).with_name("voice_provider.py")
    assert path.exists()
    imported = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            imported += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = "." * node.level + (node.module or "")
            imported += [base, *[f"{base}.{a.name}" for a in node.names]]
    for name in imported:
        parts = name.replace(".", " . ").split()
        words = {p for p in parts if p != "."}
        assert not words & {"webui", "install"}, name
        assert not any(w.startswith("roboemot_") for w in words), name


# ------------------------------------------------------------------ no provider set


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_with_no_provider_the_settings_are_the_old_ones_and_the_choice_is_derived(name):
    app, provider, route = SCENARIOS[name]
    cfg = build(app)
    assert settings(cfg) == old_behaviour(app)
    assert cfg.voice.provider == provider
    assert (cfg.voice.route or "") == route


def test_the_old_keys_give_the_same_result_in_app_yaml_in_the_web_settings_or_both():
    app, provider, route = SCENARIOS["platform_cloud"]
    flat = leaves(app)
    web = ConfigStack(app={"llm_routes": copy.deepcopy(ROUTES)})
    web.set_many(dict(flat), admin=True, source="web")
    half = dict(list(flat.items())[::2])
    both = ConfigStack(app=deep_merge(full({}), _nest(half)))
    both.set_many(dict(flat), admin=True, source="web")
    expected = old_behaviour(app)
    for cfg in (build(app), web.effective(), both.effective()):
        assert settings(cfg) == expected
        assert (cfg.voice.provider, cfg.voice.route) == (provider, route)


def _nest(flat: dict) -> dict:
    tree: dict = {}
    for path, value in flat.items():
        node = tree
        *parents, leaf = path.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return tree


def test_the_conversion_writes_nothing_to_a_file(tmp_path):
    app, _, _ = SCENARIOS["platform_cloud"]
    path = tmp_path / "app.yaml"
    path.write_text(yaml.safe_dump(full(app)))
    before = path.read_bytes()
    stack = ConfigStack.from_files(app=path)
    loaded = copy.deepcopy(stack.app)
    cfg = stack.effective()
    assert cfg.voice.provider == "cloud"
    assert path.read_bytes() == before
    assert stack.app == loaded and "provider" not in stack.app.get("voice", {})


# ------------------------------------------------------------------ a provider is set


def test_a_set_provider_wins_over_old_keys_and_the_log_names_each_key_once(caplog):
    app = {
        "privacy": OPT_INS,
        "voice": {
            "provider": "cloud",
            "route": "o",
            "backend": "piper",
            "fallback_backend": "piper",
            "realtime_route": {"enabled": False, "route": "zq-marker-route"},
        },
    }
    stack = ConfigStack(app=full(app))
    with caplog.at_level(logging.DEBUG):
        cfg = stack.effective()
        stack.app = copy.deepcopy(stack.app)  # a rebuild
        stack.effective()
    rt = cfg.voice.realtime_route
    assert (rt.enabled, rt.route) == (True, "o")
    assert (cfg.voice.backend, cfg.voice.fallback_backend) == ("none", "none")
    text = "\n".join(r.getMessage() for r in caplog.records)
    for key in (
        "voice.backend",
        "voice.fallback_backend",
        "voice.realtime_route.enabled",
        "voice.realtime_route.route",
    ):
        assert text.count(key) == 1, key
    assert "zq-marker-route" not in text


def test_provider_local_turns_the_realtime_route_off_and_the_backend_speaks():
    cfg = build({"voice": {"provider": "local", "backend": "piper"}})
    assert not cfg.voice.realtime_route.enabled
    assert (cfg.voice.backend, cfg.voice.fallback_backend) == ("piper", "piper")
    app = {"voice": {"provider": "local", "backend": "openai_speech"}}
    app["voice"]["openai_speech"] = {"route": "chat"}
    cfg = build(app)
    assert not cfg.voice.realtime_route.enabled
    assert (cfg.voice.backend, cfg.voice.fallback_backend) == ("openai_speech", "piper")


@pytest.mark.parametrize("route", ["o", "g"])
def test_provider_cloud_turns_the_route_on_as_the_switch_writes_it_today(route):
    cfg = build({"privacy": OPT_INS, "voice": {"provider": "cloud", "route": route}})
    choice = next(
        c
        for c in vs.choices(RoboEmotConfig.model_validate({"llm_routes": ROUTES}), None)
        if c.id == vs.ROUTE_CHOICE + route
    )
    for key in ("enabled", "route", "mode", "input", "turns"):
        path = f"voice.realtime_route.{key}"
        assert getattr(cfg.voice.realtime_route, key) == choice.values[path], path
    assert (cfg.voice.backend, cfg.voice.fallback_backend) == ("none", "none")
    assert (cfg.voice.provider, cfg.voice.route) == ("cloud", route)


def test_the_provider_never_sets_a_privacy_key_and_an_off_opt_in_stays_blocked():
    cfg = build({"voice": {"provider": "cloud", "route": "o"}})
    assert not cfg.privacy.realtime_audio and not cfg.privacy.realtime_audio_unaddressed
    assert cfg.privacy == RoboEmotConfig().privacy
    assert blocked(cfg) == "no_opt_in"


@pytest.mark.parametrize("route", ["missing", "chat", ""])
def test_a_route_that_names_no_realtime_route_loads_and_is_blocked_no_route(route):
    cfg = build({"privacy": OPT_INS, "voice": {"provider": "cloud", "route": route}})
    assert blocked(cfg) == "no_route"


# ------------------------------------------------------------------ the switch


def test_the_switch_writes_the_provider_and_the_route_with_todays_keys():
    keys = vs.profiles().keys
    assert "voice.provider" in keys and "voice.route" in keys
    assert "voice.realtime_route.enabled" in keys and "voice.backend" in keys
    cfg = RoboEmotConfig.model_validate({"llm_routes": ROUTES})
    by_id = {c.id: c.values for c in vs.choices(cfg, None)}
    assert by_id[vs.LOCAL]["voice.provider"] == "local"
    assert not by_id[vs.LOCAL]["voice.route"]
    for route in ("o", "g", "pollen"):
        values = by_id[vs.ROUTE_CHOICE + route]
        assert (values["voice.provider"], values["voice.route"]) == ("cloud", route)
    assert all(list(v) == list(keys) for v in by_id.values())


def test_a_set_provider_does_not_override_the_switch():
    app = {"privacy": OPT_INS, "voice": {"enabled": True, "provider": "cloud", "route": "o"}}
    stack = ConfigStack(app=full(app))
    options = {c.id: c for c in vs.choices(stack.effective(), None)}
    stack.set_many(dict(options[vs.LOCAL].values), admin=True, source="web")
    cfg = stack.effective()
    assert (cfg.voice.provider, cfg.voice.realtime_route.enabled) == ("local", False)
    assert (cfg.voice.backend, cfg.voice.fallback_backend) == ("piper", "piper")
    stack.set_many(dict(options["route:g"].values), admin=True, source="web")
    cfg = stack.effective()
    rt = cfg.voice.realtime_route
    assert (cfg.voice.provider, cfg.voice.route) == ("cloud", "g")
    assert (rt.enabled, rt.route, rt.mode, rt.turns) == (True, "g", "direct", "robot")
    assert (cfg.voice.backend, cfg.voice.fallback_backend) == ("none", "none")
