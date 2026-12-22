"""CDR-0022 (SPEC 4A, Installer; SPEC 11A): ``--cloud-voice`` writes ``voice.provider`` and
``voice.route`` into ``app.yaml`` instead of the old voice keys, and the installer's checks
understand the new keys. Run against the fake daemon and robot of ``test_install_wizard``."""

# ruff: noqa: F811
# The tests take fixtures imported from test_install_wizard as arguments of the same name.
from __future__ import annotations

import json

import pytest
import roboemot.install as inst
import yaml
from roboemot.config import ConfigStack
from roboemot.config.voice_provider import decide
from roboemot.install import WizardError
from roboemot.webui import voice_switch as vs
from roboemot.webui.robot_section import load_settings_plugin, platform_voice
from roboemot_reachymini.install import ReachyMiniWireless
from test_install_wizard import (  # noqa: F401  (fixtures)
    APP_YAML,
    DATA,
    GEMINI,
    HF_TOKEN,
    HOME,
    OLDER_PROFILE_KEYS,
    PLATFORM,
    RECORD,
    RID,
    ROOT,
    SETTINGS,
    cloud_install,
    daemon,
    fixture_file,
    flat,
    install,
    key_prompts,
    no_settle,
    offline,
    older_cloud_install,
    options,
    pc_zone,
    plain_terminal,
    quiet_ui,
    robot,
    saved_settings,
    snapshot,
    uninstall,
    voice_of,
)

OLD_KEYS = (
    "voice.realtime_route.enabled",
    "voice.realtime_route.route",
    "voice.realtime_route.mode",
    "voice.realtime_route.input",
    "voice.realtime_route.turns",
    "voice.realtime_route.audio_gate",
    "voice.backend",
    "voice.fallback_backend",
)
NEW_KEYS = ("voice.provider", "voice.route")
OTHER_NAME = "elsewhere-route"


def value_at(app: dict, dotted: str) -> object:
    return inst.config_value(app, tuple(dotted.split(".")))


def app_of(robot) -> dict:
    return yaml.safe_load(robot.app_yaml)


def recorded(robot) -> list[list[str]]:
    return json.loads(robot.files[RECORD])["app_config_keys"]


def older_app() -> dict:
    """``app.yaml`` as the installer before this change wrote it (the frozen fixture)."""
    return yaml.safe_load(fixture_file("cloud_voice", "app.yaml"))


def expected_app() -> dict:
    """``older_app`` with the old voice keys gone and the provider and its route instead."""
    app = older_app()
    voice = app["voice"]
    for key in ("enabled", "route", "mode", "input"):
        del voice["realtime_route"][key]
    del voice["backend"], voice["fallback_backend"]
    voice["provider"], voice["route"] = "cloud", "pollen"
    return app


def fresh_cloud_install(monkeypatch, robot) -> dict:
    key_prompts(monkeypatch, HF_TOKEN)
    cloud_install()
    return app_of(robot)


def test_a_cloud_voice_install_writes_the_provider_and_none_of_the_old_keys(
    offline, robot, daemon, monkeypatch
):
    app = fresh_cloud_install(monkeypatch, robot)
    assert value_at(app, "voice.provider") == "cloud"
    assert value_at(app, "voice.route") == ReachyMiniWireless.cloud_voice.name
    assert [k for k in OLD_KEYS if value_at(app, k) is not None] == []


def test_the_rest_of_the_profile_is_written_as_before(offline, robot, daemon, monkeypatch):
    assert fresh_cloud_install(monkeypatch, robot) == expected_app()


def test_the_new_app_config_decides_the_same_voice_as_the_old_one(
    offline, robot, daemon, monkeypatch
):
    app = fresh_cloud_install(monkeypatch, robot)
    assert value_at(app, "voice.provider") == "cloud"
    new = decide(ConfigStack(app=app).effective())
    assert new == decide(ConfigStack(app=older_app()).effective())
    assert (new.mode, new.input) == ("platform", "audio")


def test_the_settings_switch_is_unchanged_over_the_new_app_config(
    offline, robot, daemon, monkeypatch
):
    app = fresh_cloud_install(monkeypatch, robot)
    assert value_at(app, "voice.realtime_route.mode") is None
    plugin = load_settings_plugin(RID)

    def switch(tree: dict) -> tuple[dict, str, dict]:
        cfg = ConfigStack(app=tree).effective()
        profile = platform_voice(plugin, cfg, "en")
        options = vs.choices(cfg, profile)
        changes = {c.id: c.values for c in options}
        return changes, vs.current(cfg, options, revealed=True), dict(profile.keys)

    changes, current, profile_keys = switch(app)
    assert (changes, current, profile_keys) == switch(older_app())
    assert current == PLATFORM
    assert profile_keys["voice.realtime_route.mode"] == "platform"
    assert profile_keys["voice.realtime_route.input"] == "audio"


def test_a_reinstall_removes_the_recorded_old_keys_and_keeps_a_hand_written_one(
    offline, robot, daemon, monkeypatch
):
    older_cloud_install(monkeypatch, robot)
    app = older_app()
    app["voice"]["realtime_route"]["turns"] = "robot"  # by hand: never a profile key
    app["voice"]["backend"] = "piper"  # by hand: this record does not list it
    robot.files[APP_YAML] = yaml.safe_dump(app)
    record = json.loads(robot.files[RECORD])
    record["app_config_keys"] = [k for k in OLDER_PROFILE_KEYS if k != ["voice", "backend"]]
    robot.files[RECORD] = json.dumps(record)
    cloud_install()
    after = app_of(robot)
    left = {k: value_at(after, k) for k in OLD_KEYS if value_at(after, k) is not None}
    assert left == {"voice.realtime_route.turns": "robot", "voice.backend": "piper"}
    assert (after["voice"]["provider"], after["voice"]["route"]) == ("cloud", "pollen")
    assert ["voice", "backend"] not in recorded(robot)


def test_no_cloud_voice_removes_the_provider_and_the_route(offline, robot, daemon, monkeypatch):
    app = fresh_cloud_install(monkeypatch, robot)
    assert [value_at(app, k) for k in NEW_KEYS] == ["cloud", "pollen"]
    install(cloud_voice=False, piper=False)
    after = app_of(robot)
    assert [value_at(after, k) for k in NEW_KEYS] == [None, None]
    assert recorded(robot) == []


def test_no_cloud_voice_removes_the_converted_keys_of_an_older_install():
    """The app may have saved ``app.yaml`` with the provider in place of the recorded old keys."""
    from types import SimpleNamespace

    from roboemot.install import WebVoice, profile_app_config

    record = SimpleNamespace(app_config_keys=[["voice", "realtime_route", "route"]])
    _, owned, profile = profile_app_config(None, record, {}, set(), {}, WebVoice())
    assert {("voice", "provider"), ("voice", "route")} <= owned
    assert profile == frozenset()


def test_uninstall_removes_the_provider_and_the_route(offline, robot, daemon, monkeypatch):
    before = snapshot(robot, daemon)
    fresh_cloud_install(monkeypatch, robot)
    assert ["voice", "provider"] in recorded(robot) and ["voice", "route"] in recorded(robot)
    uninstall()
    assert snapshot(robot, daemon) == before
    assert APP_YAML not in robot.files


def gemini_web_settings() -> str:
    """A Gemini Live choice saved with the old keys only, all of them: it reads as Gemini over
    a local ``app.yaml`` too."""
    saved = json.loads(fixture_file("gemini_switch", "webui_settings.json"))
    saved["overrides"] |= {
        "voice.realtime_route.enabled": True,
        "voice.realtime_route.input": "audio",
        "voice.backend": "none",
        "voice.fallback_backend": "none",
        "privacy.realtime_audio": True,
    }
    return json.dumps(saved)


def local_web_settings() -> str:
    """The local choice of the Settings switch as saved before ``voice.provider`` existed."""
    local = next(c for c in vs.choices(ConfigStack(app={}).effective(), None) if c.id == vs.LOCAL)
    old = {k: v for k, v in local.values.items() if k not in NEW_KEYS}
    rt = "voice.realtime_route"
    old |= {
        f"{rt}.enabled": False,
        f"{rt}.route": "",
        f"{rt}.mode": "direct",
        f"{rt}.input": "text",
        f"{rt}.turns": "robot",
        f"{rt}.audio_gate": "addressed",
        "voice.fallback_backend": "piper",
    }
    return json.dumps({"v": 1, "overrides": old})


def assert_no_provider_added(robot) -> None:
    app = app_of(robot)
    assert [value_at(app, k) for k in NEW_KEYS] == [None, None]


def assert_provider_written_once_nothing_is_saved(robot) -> None:
    """With the web choice gone, the next reinstall writes the new keys."""
    robot.files[SETTINGS] = json.dumps({"v": 1, "overrides": {}})
    cloud_install()
    app = app_of(robot)
    assert [value_at(app, k) for k in NEW_KEYS] == ["cloud", "pollen"]
    assert value_at(app, "voice.realtime_route.mode") is None


@pytest.mark.parametrize("older", ["cloud", "local"])
def test_a_reinstall_keeps_gemini_saved_with_the_old_keys(
    offline, robot, daemon, monkeypatch, older
):
    if older == "cloud":
        older_cloud_install(monkeypatch, robot)
        robot.files[SETTINGS] = fixture_file("gemini_switch", "webui_settings.json")
    else:
        key_prompts(monkeypatch, HF_TOKEN)
        install(piper=False)
        robot.files[SETTINGS] = gemini_web_settings()
    record, saved = recorded(robot), robot.files[SETTINGS]
    cloud_install()
    assert_no_provider_added(robot)
    assert robot.files[SETTINGS] == saved
    assert voice_of(robot).current == GEMINI
    if older == "cloud":
        assert app_of(robot) == older_app() and recorded(robot) == record
    assert_provider_written_once_nothing_is_saved(robot)


@pytest.mark.parametrize("cloud", [True, False])
def test_a_reinstall_keeps_a_local_voice_saved_with_the_old_keys(
    offline, robot, daemon, monkeypatch, cloud
):
    older_cloud_install(monkeypatch, robot)
    robot.files[SETTINGS] = local_web_settings()
    saved = robot.files[SETTINGS]
    monkeypatch.setattr(inst, "drop_local_voice", lambda *a, **k: None)
    if cloud:
        cloud_install()
    else:
        install(cloud_voice=False, piper=False)
    assert_no_provider_added(robot)
    assert robot.files[SETTINGS] == saved
    assert voice_of(robot).current == vs.LOCAL
    assert_provider_written_once_nothing_is_saved(robot)


@pytest.mark.parametrize(
    ("saved", "conflicts"),
    [
        ({"voice.provider": "local"}, ["voice.provider"]),
        ({"voice.route": OTHER_NAME}, ["voice.route"]),
        (
            {
                "voice.provider": "local",
                "voice.route": OTHER_NAME,
                "voice.facing.enabled": False,
                "voice.direction.enabled": False,
                "voice.realtime_route.enabled": False,
                "voice.realtime_route.route": OTHER_NAME,
            },
            [
                "voice.direction.enabled",
                "voice.facing.enabled",
                "voice.provider",
                "voice.route",
            ],
        ),
    ],
)
def test_saved_provider_and_route_conflict_with_cloud_voice(saved, conflicts):
    route = ReachyMiniWireless.cloud_voice
    agreeing = {"voice.provider": "cloud", "voice.route": route.name}
    assert inst.privacy_conflicts(agreeing, route, True) == []
    assert inst.privacy_conflicts(saved, route, True) == conflicts


def test_saved_cloud_provider_conflicts_without_cloud_voice():
    route = ReachyMiniWireless.cloud_voice
    old = {
        "privacy.realtime_audio": True,
        "privacy.realtime_audio_unaddressed": True,
        "voice.realtime_route.enabled": True,
        "voice.realtime_route.input": "audio",
    }
    assert inst.privacy_conflicts({"voice.provider": "local"}, route, False) == []
    assert inst.privacy_conflicts({"voice.provider": "cloud"}, route, False) == ["voice.provider"]
    found = inst.privacy_conflicts({**old, "voice.provider": "cloud"}, route, False)
    opt_ins = [k for k in old if k.startswith("privacy.")]
    assert found == sorted([*opt_ins, "voice.provider"])  # the old keys have no effect


@pytest.mark.parametrize(
    ("saved", "cloud", "key"),
    [
        ({"voice.provider": "local"}, True, "voice.provider"),
        ({"voice.route": OTHER_NAME}, True, "voice.route"),
        ({"voice.provider": "cloud"}, False, "voice.provider"),
    ],
)
def test_an_unjudged_robot_stops_on_a_saved_provider_or_route_naming_only_the_key(
    offline, robot, daemon, monkeypatch, saved, cloud, key
):
    key_prompts(monkeypatch, HF_TOKEN)
    saved_settings(robot, **saved)
    files = dict(robot.files)

    def broken(*args, **kwargs):
        raise RuntimeError("plugin data error")

    monkeypatch.setattr(vs, "choices", broken)
    with pytest.raises(WizardError, match="Web UI settings") as err:
        install(cloud_voice=cloud, piper=None if cloud else False)
    assert key in str(err.value) and "nothing was changed" in str(err.value)
    assert OTHER_NAME not in str(err.value)
    assert robot.files == files


def test_the_cloud_voice_dry_run_plans_the_provider_and_writes_nothing(
    offline, robot, daemon, capsys
):
    robot.dirs |= {f"{HOME}/.local", f"{HOME}/.local/share", DATA}
    files = dict(robot.files)
    inst.run_install(options(dry_run=True, cloud_voice=True, piper=None), quiet_ui(yes=True), ROOT)
    out = flat(capsys.readouterr().out)
    assert "voice.provider=cloud" in out and "voice.route=pollen" in out
    assert "voice.realtime_route.enabled" not in out and "voice.backend" not in out
    assert robot.files == files


def test_a_saved_text_only_choice_stops_a_cloud_voice_install(offline, robot, daemon, monkeypatch):
    """``voice.provider`` decides the input, so a saved ``input: text`` (no audio leaves the
    robot) would be lost without a word: the install stops before it changes anything."""
    older_cloud_install(monkeypatch, robot)
    saved_settings(robot, **{"voice.realtime_route.input": "text"})
    files = dict(robot.files)
    with pytest.raises(WizardError, match="Web UI settings contradict cloud voice") as err:
        cloud_install()
    assert "voice.realtime_route.input" in str(err.value)
    assert "nothing was changed" in str(err.value)
    assert robot.files == files


def test_a_saved_audio_input_agrees_with_cloud_voice():
    saved = {"voice.realtime_route.input": "audio"}
    assert inst.privacy_conflicts(saved, ReachyMiniWireless.cloud_voice, True) == []


def test_saved_old_keys_that_the_provider_overrides_are_named_as_ignored(
    offline, robot, daemon, monkeypatch, capsys
):
    key_prompts(monkeypatch, HF_TOKEN)
    saved_settings(
        robot, **{"voice.fallback_backend": "piper", "voice.realtime_route.mode": "platform"}
    )
    install(cloud_voice=True, piper=None, dry_run=True)
    out = flat(capsys.readouterr().out)
    assert f"! Web UI settings ignored {SETTINGS} sets voice.fallback_backend" in out
    assert "voice.realtime_route.mode" not in out  # the provider gives the same: nothing is lost
    assert "voice.fallback_backend, which win over app.yaml" not in out
