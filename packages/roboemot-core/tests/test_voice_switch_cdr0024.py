"""CDR-0024 (SPEC 8, 11A, 12): the Settings voice switch writes ``voice.provider`` and
``voice.route`` and none of the old keys that the provider decides; the current choice is what
``decide()`` says."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from roboemot import paths
from roboemot.config.schema import RoboEmotConfig
from roboemot.config.stack import get_path
from roboemot.config.voice_provider import decide
from roboemot.install import web_voice
from roboemot.manifest import load_manifest
from roboemot.webui import voice_switch as vs
from test_compat_fixtures import (
    COMPAT,
    MANIFEST,
    REPO,
    app_stack,
    platform_route,
    robot_data,
    start,
)
from test_webui import PIN
from test_webui_settings import serve

STATIC = Path(vs.__file__).with_name("static")
NODE = shutil.which("node")

LOCAL = vs.LOCAL
CUSTOM = vs.CUSTOM
PLATFORM = "route:pollen"
GEMINI = "route:gemini"
OTHER = "route:other"

RT = "voice.realtime_route"
OLD_KEYS = (
    f"{RT}.enabled",
    f"{RT}.route",
    f"{RT}.mode",
    f"{RT}.input",
    f"{RT}.turns",
    f"{RT}.audio_gate",
    "voice.fallback_backend",
)
TUNING = (
    f"{RT}.transcript_timeout_s",
    f"{RT}.skip_tool",
    f"{RT}.tone_tool",
    "voice.wake_word_policy",
    "voice.direction.enabled",
    "voice.facing.enabled",
)
OPT_INS = ("privacy.realtime_audio", "privacy.realtime_audio_unaddressed")
KEPT = ("voice.provider", "voice.route", "voice.enabled", "voice.backend", *TUNING, *OPT_INS)
PREVIOUS = (*KEPT, *OLD_KEYS)  # what a choice wrote before this change

GEMINI_ENTRY = {
    "name": "gemini",
    "kind": "realtime",
    "protocol": "gemini_live",
    "base_url": "wss://generativelanguage.googleapis.com/ws/x",
    "model": "gemini-3.8-live",
    "locality": "cloud",
    "api_key": "${secret:hf_token}",
}
OTHER_ENTRY = {
    "name": "other",
    "kind": "realtime",
    "base_url": "https://realtime.example.com/v1",
    "model": "m",
    "locality": "cloud",
    "api_key": "${secret:hf_token}",
}


def previous(choice_id: str) -> dict:
    """Every key and value the switch wrote for ``choice_id`` before this change."""
    defaults = RoboEmotConfig()
    values = {key: get_path(defaults, key) for key in PREVIOUS}
    values["voice.enabled"] = True
    if choice_id == LOCAL:
        values |= {
            "voice.provider": "local",
            f"{RT}.enabled": False,
            "voice.backend": "piper",
            "voice.fallback_backend": "piper",
        }
        return values
    name = choice_id.removeprefix(vs.ROUTE_CHOICE)
    values |= {
        "voice.provider": "cloud",
        "voice.route": name,
        f"{RT}.enabled": True,
        f"{RT}.route": name,
        f"{RT}.mode": "platform" if choice_id == PLATFORM else "direct",
        f"{RT}.input": "audio",
        f"{RT}.transcript_timeout_s": 10.0,
        f"{RT}.skip_tool": True,
        f"{RT}.tone_tool": True,
        "voice.backend": "none",
        "voice.fallback_backend": "none",
        "voice.wake_word_policy": "never",
        "voice.direction.enabled": True,
        "voice.facing.enabled": True,
        "privacy.realtime_audio": True,
        "privacy.realtime_audio_unaddressed": choice_id != GEMINI,
    }
    return values


def merge(tree: dict, dotted: str, value: object) -> None:
    *parents, leaf = dotted.split(".")
    for part in parents:
        tree = tree.setdefault(part, {})
    tree[leaf] = value


def old_robot(fixture: str, app_edits: dict | None = None, web: bool = False) -> None:
    """Fixture ``fixture`` (old keys only) with a second realtime route ``other``, the Gemini
    route when the fixture does not add it itself, and ``app_edits`` in ``app.yaml``."""
    robot_data(fixture)
    app = paths.app_config_path()  # the test's copy, never the frozen fixture
    config = yaml.safe_load(app.read_text())
    routes = [*config.get("llm_routes", []), OTHER_ENTRY]
    if fixture == "cloud_voice":
        routes.append(GEMINI_ENTRY)
    config["llm_routes"] = routes
    for key, value in (app_edits or {}).items():
        merge(config, key, value)
    if web:
        config["webui"] = {"bind": "127.0.0.1", "port": 0, "pin_max_attempts": 3}
    app.write_text(yaml.safe_dump(config))


def editor_of():
    """The editor of the robot's files as they are now, through the real start path."""
    admin, _, _ = start(app_stack())
    assert admin is not None
    return admin.settings


def choice_of(editor, choice_id: str) -> dict:
    return next(c for c in editor.voice_switch()["choices"] if c["id"] == choice_id)


def written(choice: dict) -> dict:
    return {c["path"]: c["value"] for c in choice["changes"]}


def assert_no_old_key(changes: dict) -> None:
    assert sorted(set(changes) & set(OLD_KEYS)) == []


def saved() -> dict:
    path = paths.settings_overrides_path()
    return json.loads(path.read_text())["overrides"]


# ------------------------------------------------------------------ the batch of a choice


@pytest.mark.parametrize("choice_id", [LOCAL, PLATFORM, GEMINI, OTHER])
def test_a_choice_writes_the_provider_keys_and_no_old_key(choice_id):
    old_robot("gemini_switch")
    choice = choice_of(editor_of(), choice_id)
    assert len(choice["changes"]) == len(KEPT)
    before = previous(choice_id)
    assert written(choice) == {key: before[key] for key in KEPT}


@pytest.mark.parametrize("fixture", ["cloud_voice", "gemini_switch"])
@pytest.mark.parametrize("choice_id", [LOCAL, PLATFORM, GEMINI, OTHER])
def test_a_switch_decides_the_same_voice_as_the_previous_full_key_set(fixture, choice_id):
    old_robot(fixture)
    editor = editor_of()
    choice = choice_of(editor, choice_id)
    assert_no_old_key(written(choice))
    editor.change_many(choice["changes"])
    new = decide(editor.stack.effective())

    old_robot(fixture)  # the same robot again, its saved settings as before the switch
    editor = editor_of()
    editor.change_many([{"path": k, "value": v} for k, v in previous(choice_id).items()])
    assert new == decide(editor.stack.effective())


# ------------------------------------------------------------------ a robot with old keys only


@pytest.mark.parametrize(
    ("fixture", "picks"),
    [
        ("cloud_voice", [GEMINI]),
        ("gemini_switch", [PLATFORM]),
        ("cloud_voice", [LOCAL, PLATFORM]),
        ("gemini_switch", [LOCAL, GEMINI]),
    ],
)
def test_a_switch_on_old_keys_saves_the_provider_and_route_and_survives_a_restart(fixture, picks):
    old_robot(fixture)
    editor = editor_of()
    before = saved()
    assert "voice.provider" not in before and "voice.route" not in before
    for choice_id in picks:
        editor.change_many(choice_of(editor, choice_id)["changes"])
        now = saved()
        want = previous(choice_id)
        assert now.get("voice.provider") == want["voice.provider"]
        assert now.get("voice.route") == want["voice.route"]
        # the switch writes no old key: what the file held stays as it was
        assert {k: now[k] for k in OLD_KEYS if k in now} == {
            k: before[k] for k in OLD_KEYS if k in before
        }
        live = decide(editor.stack.effective())
        editor = editor_of()  # restart
        assert decide(editor.stack.effective()) == live
        assert editor.voice_switch(revealed=True)["value"] == choice_id


@pytest.mark.parametrize("layer", ["app", "web"])
@pytest.mark.parametrize(("leaf", "value"), [("input", "text"), ("mode", "direct")])
def test_a_custom_platform_robot_gets_the_platform_route(layer, leaf, value):
    old_robot("cloud_voice", {f"{RT}.{leaf}": value} if layer == "app" else None)
    editor = editor_of()
    if layer == "web":
        editor.change(f"{RT}.{leaf}", value)
    assert editor.voice_switch(revealed=True)["value"] == CUSTOM
    choice = choice_of(editor, PLATFORM)
    assert editor.preview_many(choice["changes"])  # an empty diff: the page would save nothing
    editor.change_many(choice["changes"])
    assert saved().get("voice.provider") == "cloud"
    assert saved().get("voice.route") == platform_route()
    for restarted in (False, True):
        editor = editor_of() if restarted else editor
        voice = decide(editor.stack.effective())
        assert (voice.realtime, voice.route, voice.mode, voice.input) == (
            True,
            platform_route(),
            "platform",
            "audio",
        )
        assert editor.voice_switch(revealed=True)["value"] == PLATFORM


# ------------------------------------------------------------------ the confirmation

DRIVER = """
const fs = require("node:fs");
const vm = require("node:vm");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const page = { t: (key, params) => [key, ...Object.values(params || {})].join(" ") };
vm.createContext(page);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), page);
page.choice = input.choice;
page.diff = input.diff;
console.log(vm.runInContext(
  "voiceSwitchMessage(choice, diff, new Map(choice.changes.map((c) => [c.path, c.value])))", page));
"""


def confirmation(tmp_path: Path, choice: dict, diff: dict) -> str:
    """The page's own confirmation text for ``choice`` over the preview response ``diff``."""
    driver = tmp_path / "driver.cjs"
    driver.write_text(DRIVER)
    proc = subprocess.run(
        [NODE, str(driver), str(STATIC / "settings.js")],
        input=json.dumps({"choice": choice, "diff": diff}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


@pytest.mark.skipif(NODE is None, reason="Node is not installed")
@pytest.mark.parametrize(
    ("fixture", "app_edits", "choice_id"),
    [
        ("cloud_voice", {f"{RT}.input": "text"}, PLATFORM),
        ("gemini_switch", {f"{RT}.input": "text"}, GEMINI),
        ("cloud_voice", {}, GEMINI),
        ("gemini_switch", {}, PLATFORM),
        ("cloud_voice", {}, OTHER),
    ],
)
def test_the_confirmation_names_who_receives_the_audio(tmp_path, fixture, app_edits, choice_id):
    old_robot(fixture, app_edits, web=True)
    editor = editor_of()
    assert editor.stack.effective().privacy.realtime_audio  # on before the switch
    srv, client = serve(tmp_path, editor, editor.stack)
    try:
        data = client.request("GET", "/api/settings/voice").json
        choice = next(c for c in data["choices"] if c["id"] == choice_id)
        assert_no_old_key(written(choice))
        body = {"changes": choice["changes"], "pin": PIN}
        diff = client.request("POST", "/api/settings/batch/preview", body).json
    finally:
        srv.stop()
    assert diff["changes"]
    assert choice["audio_to"] in confirmation(tmp_path, choice, diff)


# ------------------------------------------------------------------ the current choice


@pytest.mark.parametrize(
    ("fixture", "app_edits", "shown", "revealed"),
    [
        ("cloud_voice", {}, PLATFORM, PLATFORM),
        ("gemini_switch", {}, GEMINI, GEMINI),
        ("local_voice", {}, LOCAL, LOCAL),
        ("cloud_voice", {f"{RT}.mode": "direct"}, CUSTOM, CUSTOM),
        ("cloud_voice", {f"{RT}.input": "text"}, CUSTOM, CUSTOM),
        ("gemini_switch", {f"{RT}.input": "text"}, CUSTOM, CUSTOM),
        ("cloud_voice", {"voice.backend": "piper"}, CUSTOM, CUSTOM),
        ("cloud_voice", {"voice.fallback_backend": "piper"}, CUSTOM, CUSTOM),
        ("cloud_voice", {"voice.enabled": False}, CUSTOM, CUSTOM),
        ("local_voice", {"voice.backend": "none"}, CUSTOM, CUSTOM),
        ("local_voice", {"voice.fallback_backend": "none"}, CUSTOM, CUSTOM),
        ("cloud_voice", {f"{RT}.turns": "server"}, PLATFORM, PLATFORM),
        ("cloud_voice", {f"{RT}.audio_gate": "server_gates"}, PLATFORM, PLATFORM),
        ("cloud_voice", {"privacy.realtime_audio": False}, PLATFORM, CUSTOM),
        ("local_voice", {"privacy.realtime_audio": True}, LOCAL, CUSTOM),
    ],
)
def test_a_robot_with_old_keys_shows_the_same_choice_as_before(
    fixture, app_edits, shown, revealed
):
    robot_data(fixture)
    app = paths.app_config_path()
    config = yaml.safe_load(app.read_text())
    for key, value in app_edits.items():
        merge(config, key, value)
    app.write_text(yaml.safe_dump(config))
    editor = editor_of()
    switch = editor.voice_switch()
    for choice in switch["choices"]:
        assert_no_old_key(written(choice))
    assert switch["value"] == shown
    assert editor.voice_switch(revealed=True)["value"] == revealed


@pytest.mark.parametrize("fixture", ["cloud_voice", "local_voice"])
def test_without_the_pin_the_new_switch_does_not_depend_on_the_opt_ins(fixture):
    answers = []
    for on in (True, False):
        old_robot(fixture, {key: on for key in OPT_INS})
        answers.append(editor_of().voice_switch())
    for choice in answers[0]["choices"]:
        assert_no_old_key(written(choice))
    assert answers[0] == answers[1]


# ------------------------------------------------------------------ the installer's switch back


@pytest.mark.parametrize("choice_id", [LOCAL, GEMINI])
def test_a_switch_back_removes_the_old_keys_of_an_earlier_switch_and_the_new_ones(choice_id):
    app = yaml.safe_load((COMPAT / "cloud_voice" / "app.yaml").read_text())
    app["llm_routes"].append(GEMINI_ENTRY)
    robot_id = load_manifest(MANIFEST, allow_unmeasured_dynamics=True).robot.id
    cfg = RoboEmotConfig.model_validate({"llm_routes": app["llm_routes"]})
    for choice in vs.choices(cfg, None):
        assert_no_old_key(choice.values)
    settings = {"v": 1, "overrides": previous(choice_id)}
    found = web_voice.robot_voice(REPO, robot_id, app, settings)
    assert found is not None
    assert set(found.switch_back) == set(PREVIOUS)
    assert web_voice.without(settings, found.switch_back)["overrides"] == {}
