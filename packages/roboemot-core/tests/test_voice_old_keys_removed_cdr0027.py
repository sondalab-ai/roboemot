"""CDR-0027: the old voice keys leave the schema; older files are converted on load.

``voice.provider`` and ``voice.route`` (and ``voice.backend`` for the local voice) are the only
voice settings. An older ``app.yaml`` or web settings file with the old keys still loads: the
provider and the route are derived from the old keys of all layers together, and an old
``input: text`` robot never starts to send audio.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import shutil
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from roboemot import paths
from roboemot.config import ConfigStack, schema
from roboemot.config.schema import RealtimeRouteConfig, RoboEmotConfig, VoiceConfig
from roboemot.config.stack import DROPPED_SETTINGS, ConfigError
from roboemot.config.voice_provider import decide
from roboemot.runtime.webui import restore_settings
from roboemot.webui import voice_switch as vs
from roboemot.webui.settings import SettingsEditor

REPO = Path(__file__).resolve().parents[3]
COMPAT = Path(__file__).resolve().parent / "compat"
MANIFEST = REPO / "configs" / "manifests" / "reachy-mini-wireless.yaml"
PRESET_DIRS = [REPO / "configs" / "presets"]
OPT_INS = {"realtime_audio": True, "realtime_audio_unaddressed": True}
MARKER = "zq-marker-value"
OLD_RT = ("enabled", "route", "mode", "input", "turns", "audio_gate")
ROUTES = [
    {"name": "o", "kind": "realtime", "base_url": "https://o.example", "model": "m"},
    {"name": "chat", "kind": "chat", "base_url": "https://c.example", "model": "m"},
]


def build(app: dict, web: dict | None = None) -> RoboEmotConfig:
    """The effective configuration of an app layer and, when given, a web settings file."""
    app = {**copy.deepcopy(app), "llm_routes": copy.deepcopy(ROUTES)}
    paths.data_dir()
    path = paths.app_config_path()
    path.write_text(yaml.safe_dump(app))
    if web is not None:
        overrides = paths.settings_overrides_path()
        saved = {"v": 1, "acks": {}, "keys": {}, "overrides": web}
        overrides.write_text(json.dumps(saved))
        os.chmod(overrides, 0o600)
    stack = ConfigStack.from_files(app=path, preset="default", preset_dirs=PRESET_DIRS)
    if web is not None:
        from roboemot.manifest import load_manifest

        manifest = load_manifest(MANIFEST, allow_unmeasured_dynamics=True)
        assert restore_settings(stack, manifest, lambda: []) is not None
    return stack.effective()


def fixture_cfg(name: str) -> RoboEmotConfig:
    src = COMPAT / name
    paths.data_dir()
    shutil.copyfile(src / "app.yaml", paths.app_config_path())
    overrides = paths.settings_overrides_path()
    shutil.copyfile(src / "webui_settings.json", overrides)
    os.chmod(overrides, 0o600)
    from roboemot.manifest import load_manifest
    from roboemot.secret_store import SecretStore

    store = SecretStore.for_data_dir()
    for secret in json.loads((src / "secrets.json").read_text()):
        store.set(secret, "dummy-not-a-key")
    stack = ConfigStack.from_files(
        app=paths.app_config_path(), preset="default", preset_dirs=PRESET_DIRS
    )
    manifest = load_manifest(MANIFEST, allow_unmeasured_dynamics=True)
    assert restore_settings(stack, manifest, lambda: []) is not None
    return stack.effective()


# ------------------------------------------------------------------ the schema


def test_the_schema_has_no_old_voice_keys():
    assert "fallback_backend" not in VoiceConfig.model_fields
    for name in OLD_RT:
        assert name not in RealtimeRouteConfig.model_fields, name
    # the realtime server-turn tuning stays
    assert "server_silence_ms" in RealtimeRouteConfig.model_fields


def test_the_backend_refuses_none_and_kokoro_as_new_values():
    for value in ("none", "kokoro"):
        with pytest.raises(ValidationError):
            VoiceConfig.model_validate({"backend": value})
    for value in ("piper", "openai_speech"):
        assert VoiceConfig.model_validate({"backend": value}).backend == value


def test_the_provider_defaults_to_local_and_is_never_null():
    assert VoiceConfig().provider == "local"
    assert RoboEmotConfig().voice.provider == "local"
    assert VoiceConfig.model_fields["provider"].default == "local"
    with pytest.raises(ValidationError):
        VoiceConfig.model_validate({"provider": None})


def test_the_derived_provider_machinery_is_gone():
    assert not hasattr(VoiceConfig, "provider_derived")
    assert not hasattr(schema, "ProviderDerived")
    assert not hasattr(schema, "PROVIDER_DERIVED_MARK")


def test_the_old_keys_are_listed_as_dropped():
    for leaf in OLD_RT:
        assert f"voice.realtime_route.{leaf}" in DROPPED_SETTINGS, leaf
    assert "voice.fallback_backend" in DROPPED_SETTINGS


def test_the_voice_profiles_file_is_gone():
    assert not (Path(vs.__file__).with_name("voice_profiles.yaml")).exists()


# ------------------------------------------------------------------ older files load


def test_an_old_cloud_app_converts_to_the_cloud_provider():
    app = {
        "privacy": OPT_INS,
        "voice": {
            "enabled": True,
            "backend": "none",
            "fallback_backend": "none",
            "realtime_route": {"enabled": True, "input": "audio", "mode": "direct", "route": "o"},
        },
    }
    cfg = build(app)
    assert (cfg.voice.provider, cfg.voice.route) == ("cloud", "o")
    voice = decide(cfg)
    got = (voice.provider, voice.realtime, voice.route, voice.turns)
    assert got == ("cloud", True, "o", "robot")
    assert cfg.voice.backend in ("piper", "openai_speech")


def test_an_old_local_app_with_silent_backends_converts_to_piper(caplog):
    app = {
        "voice": {
            "enabled": True,
            "backend": "kokoro",
            "fallback_backend": "none",
            "realtime_route": {"enabled": False, "route": "o"},
        }
    }
    with caplog.at_level(logging.DEBUG):
        cfg = build(app)
    assert (cfg.voice.provider, cfg.voice.route) == ("local", "")
    assert cfg.voice.backend == "piper"
    assert not decide(cfg).realtime


def test_the_provider_comes_from_the_old_keys_of_app_yaml_and_the_web_file_together():
    app = {
        "privacy": OPT_INS,
        "voice": {"enabled": True, "realtime_route": {"enabled": True, "route": "o"}},
    }
    web = {"voice.realtime_route.input": "audio"}
    cfg = build(app, web)
    assert (cfg.voice.provider, cfg.voice.route) == ("cloud", "o")
    text_in_web = {"voice.realtime_route.input": "text"}
    cfg = build(app, text_in_web)
    assert cfg.voice.provider == "local"
    assert not decide(cfg).realtime


@pytest.mark.parametrize(
    ("name", "provider", "route"),
    [
        ("cloud_voice", "cloud", "pollen"),
        ("gemini_switch", "cloud", "gemini"),
        ("local_voice", "local", ""),
    ],
)
def test_every_compat_fixture_yields_the_same_voice_choice(name, provider, route):
    cfg = fixture_cfg(name)
    assert "fallback_backend" not in VoiceConfig.model_fields
    assert (cfg.voice.provider, cfg.voice.route or "") == (provider, route)
    voice = decide(cfg)
    assert voice.provider == provider
    assert voice.realtime is (provider == "cloud")
    assert voice.turns == "robot"
    if name == "cloud_voice":
        assert voice.mode == "platform"
    if name == "gemini_switch":
        assert voice.mode == "direct"
    if name == "local_voice":
        assert voice.backend == "piper"


# ------------------------------------------------------------------ privacy


@pytest.mark.parametrize("opt_ins", [OPT_INS, {}])
def test_old_input_text_converts_to_local_and_names_the_key(opt_ins, caplog):
    app = {
        "privacy": opt_ins,
        "voice": {
            "enabled": True,
            "realtime_route": {"enabled": True, "route": "o", "input": "text"},
        },
    }
    with caplog.at_level(logging.INFO):
        cfg = build(app)
    assert cfg.voice.provider == "local"
    voice = decide(cfg)
    assert (voice.provider, voice.realtime) == ("local", False)
    assert cfg.privacy == RoboEmotConfig.model_validate({"privacy": opt_ins}).privacy
    messages = [r.getMessage() for r in caplog.records]
    lines = [m for m in messages if "voice.realtime_route.input" in m]
    assert lines, "no log line names voice.realtime_route.input"
    assert any("voice.provider" in line for line in lines), "the line says how to turn it on again"


def test_old_turns_server_runs_robot_turns_and_the_opt_ins_stay():
    app = {
        "privacy": OPT_INS,
        "voice": {
            "enabled": True,
            "realtime_route": {
                "enabled": True,
                "route": "o",
                "input": "audio",
                "turns": "server",
            },
        },
    }
    cfg = build(app)
    voice = decide(cfg)
    assert (voice.provider, voice.realtime, voice.turns) == ("cloud", True, "robot")
    assert cfg.privacy.realtime_audio and cfg.privacy.realtime_audio_unaddressed
    plain = build({"voice": {"enabled": True}})
    assert plain.privacy == RoboEmotConfig().privacy


@pytest.mark.parametrize("opt_in_layer", ["none", "app", "web"])
def test_an_old_input_that_is_not_set_was_text_and_becomes_local(opt_in_layer):
    """Whatever layer holds the audio opt-in, the web settings file included, a robot that sent
    text never starts to send audio."""
    app = {"voice": {"enabled": True, "realtime_route": {"enabled": True, "route": "o"}}}
    if opt_in_layer == "app":
        app["privacy"] = {"realtime_audio": True}
    web = {"privacy.realtime_audio": True} if opt_in_layer == "web" else None
    cfg = build(app, web)
    assert cfg.privacy.realtime_audio is (opt_in_layer != "none")
    assert (cfg.voice.provider, decide(cfg).realtime) == ("local", False)


OLD_CLOUD = {"enabled": True, "route": "o", "input": "audio"}
OLD_CLOUD_WEB = {f"voice.realtime_route.{leaf}": value for leaf, value in OLD_CLOUD.items()}


def started() -> tuple[ConfigStack, SettingsEditor]:
    """A start from the files as they are now, with its settings editor."""
    from roboemot.manifest import load_manifest

    stack = ConfigStack.from_files(
        app=paths.app_config_path(), preset="default", preset_dirs=PRESET_DIRS
    )
    manifest = load_manifest(MANIFEST, allow_unmeasured_dynamics=True)
    admin = restore_settings(stack, manifest, lambda: [])
    assert admin is not None
    return stack, admin.settings


def web_file() -> dict:
    return json.loads(paths.settings_overrides_path().read_text())["overrides"]


def test_the_first_start_saves_the_web_settings_file_converted():
    app = {"privacy": OPT_INS, "voice": {"enabled": True}}
    first = build(app, OLD_CLOUD_WEB)
    assert web_file() == {"voice.provider": "cloud", "voice.route": "o"}
    again, _ = started()
    assert decide(first) == decide(again.effective())


@pytest.mark.parametrize("old", [{"input": "text"}, {"enabled": False}])
def test_a_later_write_of_app_yaml_never_turns_the_audio_back_on(old):
    """The web file's old key kept the robot local; a safety edit saves the app layer, whose old
    keys alone give cloud with audio."""
    app = {"privacy": OPT_INS, "voice": {"enabled": True, "realtime_route": OLD_CLOUD}}
    cfg = build(app, {f"voice.realtime_route.{leaf}": value for leaf, value in old.items()})
    assert cfg.voice.provider == "local"
    stack, _ = started()
    stack._persist_app()
    assert yaml.safe_load(paths.app_config_path().read_text())["voice"]["provider"] == "cloud"
    again, _ = started()
    assert (again.effective().voice.provider, decide(again.effective()).realtime) == (
        "local",
        False,
    )


def test_a_reset_of_the_provider_holds_after_a_restart():
    build({"privacy": OPT_INS, "voice": {"enabled": True}}, OLD_CLOUD_WEB)
    stack, editor = started()
    editor.reset("voice.provider")
    assert stack.effective().voice.provider == "local"
    again, _ = started()
    assert again.effective().voice.provider == "local"


def test_a_change_of_the_route_alone_holds_after_a_restart():
    app = {"privacy": OPT_INS, "voice": {"enabled": True}}
    build(app, OLD_CLOUD_WEB)
    path = paths.app_config_path()
    config = yaml.safe_load(path.read_text())
    config["llm_routes"].append({**ROUTES[0], "name": "y", "base_url": "https://y.example"})
    path.write_text(yaml.safe_dump(config))
    _, editor = started()
    editor.change("voice.route", "y")
    again, _ = started()
    voice = decide(again.effective())
    assert (voice.provider, voice.route) == ("cloud", "y")


def test_a_change_of_the_route_over_old_keys_in_app_yaml_holds_after_a_restart():
    """The web file then holds a route and no provider: ``app.yaml`` still gives the provider."""
    app = {"privacy": OPT_INS, "voice": {"enabled": True, "realtime_route": OLD_CLOUD}}
    build(app, {})
    path = paths.app_config_path()
    config = yaml.safe_load(path.read_text())
    config["llm_routes"].append({**ROUTES[0], "name": "y", "base_url": "https://y.example"})
    path.write_text(yaml.safe_dump(config))
    _, editor = started()
    editor.change("voice.route", "y")
    again, _ = started()
    voice = decide(again.effective())
    assert (voice.provider, voice.route) == ("cloud", "y")


def test_the_old_platform_mode_on_another_route_becomes_local():
    """In direct mode the route's key and the audio would go to a session provider's endpoint."""
    old = {**OLD_CLOUD, "mode": "platform"}
    cfg = build({"privacy": OPT_INS, "voice": {"enabled": True, "realtime_route": old}}, {})
    assert (cfg.voice.provider, decide(cfg).realtime) == ("local", False)


def test_an_invalid_saved_provider_does_not_hide_an_old_text_input():
    app = {"privacy": OPT_INS, "voice": {"enabled": True, "realtime_route": OLD_CLOUD}}
    cfg = build(app, {"voice.provider": "bogus", "voice.realtime_route.input": "text"})
    assert (cfg.voice.provider, decide(cfg).realtime) == ("local", False)


def test_the_old_keys_of_a_preset_are_converted_with_the_layers_around_it(tmp_path):
    defaults = tmp_path / "defaults.yaml"
    defaults.write_text(yaml.safe_dump({"voice": {"realtime_route": OLD_CLOUD}}))
    preset = {"voice": {"provider": None, "backend": "none", "realtime_route": {"input": "text"}}}
    (tmp_path / "old.yaml").write_text(yaml.safe_dump(preset))
    app = tmp_path / "app.yaml"
    app.write_text(yaml.safe_dump({"llm_routes": ROUTES, "privacy": OPT_INS}))
    stack = ConfigStack.from_files(defaults=defaults, app=app, preset="old", preset_dirs=[tmp_path])
    cfg = stack.effective()
    assert (cfg.voice.provider, cfg.voice.backend) == ("local", "piper")


def test_an_old_key_cannot_be_set_at_runtime():
    """What the guardrails judged through the old keys (server turns, the stream gate) is fixed
    by the provider now: nothing can set it, the admin included."""
    stack = ConfigStack(app={"llm_routes": ROUTES, "voice": {"provider": "cloud", "route": "o"}})
    for leaf, value in (("turns", "server"), ("audio_gate", "server_gates")):
        with pytest.raises((ConfigError, KeyError, ValueError)):
            stack.set(f"voice.realtime_route.{leaf}", value, source="test", admin=True)
    voice = decide(stack.effective())
    assert (voice.turns, voice.audio_gate) == ("robot", "addressed")


def test_converting_never_turns_on_an_opt_in():
    app = {
        "voice": {"enabled": True, "realtime_route": {"enabled": True, "route": "o"}},
    }
    cfg = build(app)
    assert cfg.privacy == RoboEmotConfig().privacy


# ------------------------------------------------------------------ bad old values


def test_a_malformed_old_value_is_converted_or_dropped_and_logged_by_key_only(caplog):
    app = {
        "voice": {
            "enabled": True,
            "realtime_route": {"enabled": True, "route": "o", "mode": MARKER, "turns": MARKER},
        }
    }
    with caplog.at_level(logging.DEBUG):
        cfg = build(app)
    assert cfg.voice.provider in ("local", "cloud")
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert MARKER not in text
    assert "voice.realtime_route.mode" in text or "voice.realtime_route.turns" in text


def test_an_unknown_old_backend_value_does_not_stop_the_start(caplog):
    app = {"voice": {"enabled": True, "backend": MARKER, "fallback_backend": MARKER}}
    with caplog.at_level(logging.DEBUG):
        cfg = build(app)
    assert cfg.voice.provider == "local"
    assert MARKER not in "\n".join(r.getMessage() for r in caplog.records)


# ------------------------------------------------------------------ the switch


def test_the_switch_offers_and_writes_the_same_values_as_before():
    keys = vs.profiles().keys
    assert {"voice.provider", "voice.route", "voice.backend"} <= set(keys)
    for old in ("voice.fallback_backend", *(f"voice.realtime_route.{k}" for k in OLD_RT)):
        assert old not in keys
    cfg = RoboEmotConfig.model_validate({"llm_routes": ROUTES})
    by_id = {c.id: c.values for c in vs.choices(cfg, None)}
    assert by_id[vs.LOCAL]["voice.provider"] == "local"
    assert not by_id[vs.LOCAL]["voice.route"]
    cloud = by_id[vs.ROUTE_CHOICE + "o"]
    assert (cloud["voice.provider"], cloud["voice.route"]) == ("cloud", "o")
