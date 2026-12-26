"""CDR-0044, voice service step 9d: ``voice.provider: voice_service`` is selectable. The schema
takes it, the pair rules (provider and route of one protocol) refuse a wrong pair on a save and let
a wrong pair at load through as ``no_route``, ``take_old_settings`` keeps it, the route choices and
the voice switch know a ``voice_service`` route, the clip recorder stays out of it, and the help
texts and docs no longer say "not selectable yet"."""

from __future__ import annotations

import copy
import json
import logging
import re
import types
from pathlib import Path

import pytest
from roboemot.config.catalogue import REFERENCES
from roboemot.config.schema import RoboEmotConfig, VoiceConfig
from roboemot.config.stack import ConfigStack
from roboemot.config.voice_provider import decide, take_old_settings
from roboemot.realtime.route import RealtimeRoute
from roboemot.realtime.session import DirectSession
from roboemot.webui import voice_switch as vs
from roboemot.webui.settings import SettingsEditor

SERVICE = {
    "name": "vs",
    "kind": "realtime",
    "protocol": "voice_service",
    "base_url": "http://127.0.0.1:8080",
    "model": "m",
    "api_key": "none",
    "locality": "local",
}
OPENAI = {"name": "rt", "kind": "realtime", "base_url": "https://o.example", "model": "m"}
GEMINI = {
    "name": "g",
    "kind": "realtime",
    "protocol": "gemini_live",
    "base_url": "wss://g.example/ws",
    "model": "m",
}
OPT_INS = {"realtime_audio": True, "realtime_audio_unaddressed": True}
REPO = Path(__file__).resolve().parents[3]


def tree(provider: str = "local", route: str = "", **more) -> dict:
    return {
        "llm_routes": copy.deepcopy([SERVICE, OPENAI, GEMINI]),
        "privacy": dict(OPT_INS),
        "voice": {"provider": provider, "route": route},
        **more,
    }


def stack(provider: str = "local", route: str = "") -> ConfigStack:
    return ConfigStack(app=tree(provider, route))


def blocked(cfg: RoboEmotConfig) -> str | None:
    fake = types.SimpleNamespace(provider=DirectSession(), _router=lambda: None)
    fake.settings = lambda c=None: RealtimeRoute.settings(fake, c)
    fake.route = lambda c=None: RealtimeRoute.route(fake, c)
    return RealtimeRoute.blocked(fake, cfg, extra=True)


def pair(st: ConfigStack) -> tuple[str, str]:
    voice = st.effective().voice
    return voice.provider, voice.route


# ------------------------------------------------------------------ the schema takes the provider


def test_the_schema_takes_voice_service_with_an_empty_route_or_a_service_route():
    assert VoiceConfig.model_validate({"provider": "voice_service"}).provider == "voice_service"
    cfg = stack("voice_service", "vs").effective()
    assert pair(stack("voice_service", "vs")) == ("voice_service", "vs")
    voice = decide(cfg)
    assert voice.provider == "voice_service" and voice.route == "vs"
    assert voice.turns == "server" and voice.audio_gate == "server_gates"
    assert stack("voice_service", "").effective().voice.provider == "voice_service"


def test_a_voice_service_provider_loaded_from_files_runs_the_service_route(tmp_path):
    app = tmp_path / "app.yaml"
    app.write_text(
        "privacy:\n  realtime_audio: true\n  realtime_audio_unaddressed: true\n"
        "voice:\n  provider: voice_service\n  route: vs\n"
        "llm_routes:\n  - name: vs\n    kind: realtime\n    protocol: voice_service\n"
        "    base_url: http://127.0.0.1:8080\n    model: m\n    api_key: none\n"
        "    locality: local\n"
    )
    cfg = ConfigStack.from_files(app=app).effective()
    voice = decide(cfg)
    assert voice.provider == "voice_service" and voice.route == "vs" and voice.entry is not None
    assert voice.realtime is True and voice.input == "audio"
    assert blocked(cfg) in (None, "unavailable")  # the stub has no router


# ------------------------------------------------------------------ the pair rules on a save


@pytest.mark.parametrize(
    ("provider", "route"),
    [("cloud", "vs"), ("voice_service", "rt"), ("voice_service", "g")],
    ids=["cloud_with_service_route", "service_with_openai", "service_with_gemini"],
)
def test_a_save_of_a_wrong_pair_one_key_at_a_time_is_refused(provider, route):
    # the provider first, then the route: the second save ends in the wrong pair
    st = stack("local", "")
    st.set("voice.provider", provider)
    with pytest.raises(Exception) as refused:  # noqa: PT011 - the stack's own error type
        st.set("voice.route", route)
    assert "route" in str(refused.value).lower()
    assert pair(st) == (provider, "")
    # the route first, then the provider (local takes any route)
    st = stack("local", "")
    st.set("voice.route", route)
    with pytest.raises(Exception):  # noqa: B017, PT011
        st.set("voice.provider", provider)
    assert pair(st) == ("local", route)


@pytest.mark.parametrize(
    ("provider", "route"),
    [("cloud", "vs"), ("voice_service", "rt"), ("voice_service", "g")],
)
def test_a_batch_that_ends_in_a_wrong_pair_is_refused_whole(provider, route):
    st = stack("local", "")
    with pytest.raises(Exception):  # noqa: B017, PT011
        st.set_many({"voice.provider": provider, "voice.route": route})
    assert pair(st) == ("local", "")


@pytest.mark.parametrize(
    ("provider", "route"),
    [("voice_service", "vs"), ("cloud", "rt"), ("cloud", "g"), ("local", "vs"), ("local", "rt")],
)
def test_a_batch_that_ends_in_a_right_pair_is_accepted_in_any_key_order(provider, route):
    st = stack("local", "")
    st.set_many({"voice.provider": provider, "voice.route": route})
    assert pair(st) == (provider, route)
    other = stack("local", "")
    other.set_many({"voice.route": route, "voice.provider": provider})
    assert pair(other) == (provider, route)


def test_an_empty_route_is_accepted_with_every_provider_and_local_takes_any_route():
    for provider in ("local", "cloud", "voice_service"):
        st = stack("local", "vs")
        st.set("voice.route", "")
        st.set("voice.provider", provider)
        assert pair(st) == (provider, "")
    for route in ("vs", "rt", "g"):
        st = stack("local", "")
        st.set("voice.route", route)
        assert pair(st) == ("local", route)


def test_both_orders_of_changing_the_two_keys_one_at_a_time_work_from_local():
    first = stack("local", "")
    first.set("voice.provider", "voice_service")
    first.set("voice.route", "vs")
    assert pair(first) == ("voice_service", "vs")
    second = stack("local", "")
    second.set("voice.route", "vs")
    second.set("voice.provider", "voice_service")
    assert pair(second) == ("voice_service", "vs")
    third = stack("local", "")
    third.set("voice.provider", "cloud")
    third.set("voice.route", "rt")
    assert pair(third) == ("cloud", "rt")


def test_the_web_editor_applies_the_same_pair_rules(tmp_path):
    st = stack("local", "")
    editor = SettingsEditor(st, store=tmp_path / "webui_settings.json")
    done = editor.change("voice.provider", "voice_service")
    assert done["restart_required"] is True
    assert editor.change("voice.route", "vs")["restart_required"] is True
    assert pair(st) == ("voice_service", "vs")
    with pytest.raises(Exception):  # noqa: B017, PT011
        editor.change("voice.route", "rt")
    assert pair(st) == ("voice_service", "vs")

    st2 = stack("cloud", "")
    editor2 = SettingsEditor(st2, store=tmp_path / "other.json")
    with pytest.raises(Exception):  # noqa: B017, PT011
        editor2.change("voice.route", "vs")
    assert pair(st2) == ("cloud", "")


def test_the_web_editor_batch_applies_the_pair_once_on_the_final_state(tmp_path):
    st = stack("local", "")
    editor = SettingsEditor(st, store=tmp_path / "webui_settings.json")
    editor.change_many(
        [
            {"path": "voice.route", "value": "vs"},
            {"path": "voice.provider", "value": "voice_service"},
        ]
    )
    assert pair(st) == ("voice_service", "vs")
    with pytest.raises(Exception):  # noqa: B017, PT011
        editor.change_many(
            [
                {"path": "voice.provider", "value": "cloud"},
                {"path": "voice.route", "value": "vs"},
            ]
        )
    assert pair(st) == ("voice_service", "vs")


# ------------------------------------------------------------------ a wrong pair at load


@pytest.mark.parametrize(
    ("provider", "route"),
    [("cloud", "vs"), ("voice_service", "rt"), ("voice_service", "g")],
)
def test_a_wrong_pair_found_at_load_does_not_stop_the_robot_and_blocks_no_route(provider, route):
    cfg = ConfigStack(app=tree(provider, route)).effective()  # does not raise
    voice = decide(cfg)
    assert voice.route == "" and voice.entry is None
    assert blocked(cfg) == "no_route"


def test_a_wrong_pair_found_at_load_is_logged_once(caplog):
    routes = [{**SERVICE, "name": "vs_cdr0044_once"}]
    app = {"llm_routes": routes, "voice": {"provider": "cloud", "route": "vs_cdr0044_once"}}
    with caplog.at_level(logging.WARNING):
        st = ConfigStack(app=app)
        cfg = st.effective()
        for _ in range(5):
            assert decide(cfg).route == ""
            st.effective()
    said = [r for r in caplog.records if r.levelno >= logging.WARNING]
    voice_lines = [r for r in said if "voice" in r.getMessage().lower()]
    assert len(voice_lines) == 1, [r.getMessage() for r in said]


# ------------------------------------------------------------------ old settings of the web file


def test_take_old_settings_keeps_a_saved_voice_service_provider():
    stored = {"voice.provider": "voice_service", "voice.route": "vs"}
    assert take_old_settings(stored) == {}
    assert stored == {"voice.provider": "voice_service", "voice.route": "vs"}
    gone = {"voice.provider": "nonsense"}
    take_old_settings(gone)
    assert "voice.provider" not in gone


def test_a_saved_provider_and_route_survive_a_restart_and_a_save_of_another_setting(tmp_path):
    store = tmp_path / "webui_settings.json"
    store.write_text(
        json.dumps({"v": 1, "overrides": {"voice.provider": "voice_service", "voice.route": "vs"}})
    )
    store.chmod(0o600)
    st = ConfigStack(app=tree("local", ""))
    editor = SettingsEditor(st, store=store)
    editor.restore()
    assert pair(st) == ("voice_service", "vs")
    editor.change("affect.update_hz", 33.0)
    overrides = json.loads(store.read_text())["overrides"]
    assert overrides["voice.provider"] == "voice_service" and overrides["voice.route"] == "vs"
    again = ConfigStack(app=tree("local", ""))
    SettingsEditor(again, store=store).restore()
    assert pair(again) == ("voice_service", "vs")


# ------------------------------------------------------------------ the choices and the switch


def test_the_route_choices_of_the_voice_route_setting_include_a_voice_service_route():
    cfg = stack().effective()
    names = REFERENCES["voice.route"][1](cfg)
    assert names == ["", "vs", "rt", "g"]


def test_the_voice_switch_offers_no_choice_for_a_service_route_and_shows_custom():
    cfg = stack("voice_service", "vs").effective()
    options = vs.choices(cfg, None)
    assert not [c for c in options if c.route == "vs"]
    assert vs.current(cfg, options, revealed=True) == vs.CUSTOM
    api = vs.voice_switch(cfg, None, None, None, revealed=True)
    assert api["value"] == "custom"
    assert not [c for c in api["choices"] if c["route"] == "vs"]


def test_a_switch_from_the_voice_service_to_another_choice_works(tmp_path):
    st = stack("voice_service", "vs")
    cfg = st.effective()
    api = vs.voice_switch(cfg, None, None, None, revealed=True)
    local = next(c for c in api["choices"] if c["id"] == vs.LOCAL)
    editor = SettingsEditor(st, store=tmp_path / "webui_settings.json")
    editor.change_many(local["changes"])
    assert pair(st) == ("local", "")
    assert vs.voice_switch(st.effective(), None, None, None, revealed=True)["value"] == vs.LOCAL


def test_a_switch_to_a_cloud_route_works_from_the_voice_service(tmp_path):
    st = stack("voice_service", "vs")
    api = vs.voice_switch(st.effective(), None, None, None, revealed=True)
    cloud = next(c for c in api["choices"] if c["route"] == "rt")
    SettingsEditor(st, store=tmp_path / "webui_settings.json").change_many(cloud["changes"])
    assert pair(st) == ("cloud", "rt")


# ------------------------------------------------------------------ the help texts and the docs

NOT_YET = re.compile(
    r"not\s+(yet\s+)?selectable|selectable[^.\n]{0,40}\byet\b|\byet\b\s+selectable", re.I
)
DOCS = ["docs/specs/2026-12-18-voice-service-design.md", "docs/specs/kickoff.md"]


def test_the_help_texts_of_provider_and_route_say_a_restart_is_needed():
    provider = VoiceConfig.model_fields["provider"].description or ""
    route = VoiceConfig.model_fields["route"].description or ""
    for text in (provider, route):
        assert "restart" in text.lower(), text
        assert not NOT_YET.search(text), text
    assert "voice_service" in provider


def test_no_help_text_of_the_voice_or_route_settings_says_not_selectable_yet():
    from roboemot.config.schema import LLMRoute

    for model in (VoiceConfig, LLMRoute):
        for name, info in model.model_fields.items():
            assert not NOT_YET.search(info.description or ""), f"{model.__name__}.{name}"


@pytest.mark.parametrize("doc", DOCS)
def test_the_docs_do_not_say_the_provider_is_not_selectable_yet(doc):
    path = REPO / doc
    assert path.exists()
    assert not NOT_YET.search(path.read_text(encoding="utf-8")), doc

