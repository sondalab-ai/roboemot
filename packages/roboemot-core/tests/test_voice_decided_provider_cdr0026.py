"""CDR-0026: with a provider set, ``decide()`` reads ``voice.provider``, ``voice.route``, the
``llm_routes`` entry and the platform ``voice_profile``, never the old keys; ``apply()`` stops
writing the old keys and no longer reports them as overridden.

Tests that build a ``RoboEmotConfig`` with ``model_validate`` skip ``apply()`` on purpose: the old
keys then hold their schema defaults (or other values) and ``decide()`` must not care.
"""

from __future__ import annotations

import ast
import copy
import inspect
from pathlib import Path

import pytest
import yaml
from roboemot.config import voice_provider as vp
from roboemot.config.schema import RoboEmotConfig
from roboemot.config.stack import ConfigStack, GuardrailError, deep_merge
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
OLD_RT = f"{vp.RT}."


def validated(voice: dict, routes: list | None = None, **extra) -> RoboEmotConfig:
    """A configuration as validated, with no ``apply()``: old keys are exactly as given."""
    return RoboEmotConfig.model_validate(
        {"voice": voice, "llm_routes": copy.deepcopy(routes or ROUTES), **extra}
    )


def values(d: vp.DecidedVoice) -> tuple:
    return (d.realtime, d.mode, d.input, d.turns, d.audio_gate, d.fallback)


# ------------------------------------------------------------------ decide, provider set


def test_cloud_provider_decides_from_provider_and_route_not_the_old_keys():
    cfg = validated({"provider": "cloud", "route": "o"})
    d = vp.decide(cfg)
    assert (d.provider, d.route) == ("cloud", "o")
    assert d.entry is not None and d.entry.name == "o"
    assert values(d) == (True, "direct", "audio", "robot", "addressed", "none")


def test_local_provider_decides_local_values():
    d = vp.decide(validated({"provider": "local"}))
    assert d.provider == "local" and d.route == ""
    assert values(d) == (False, "direct", "text", "robot", "addressed", "piper")


def test_cloud_values_hold_when_the_old_keys_say_something_else():
    odd = {
        "enabled": False,
        "route": "g",
        "mode": "platform",
        "input": "text",
        "turns": "server",
        "audio_gate": "server_gates",
    }
    cfg = validated(
        {"provider": "cloud", "route": "o", "realtime_route": odd, "fallback_backend": "piper"}
    )  # the old route names gemini_live with the platform mode: the decided voice is still valid
    d = vp.decide(cfg)
    assert d.route == "o" and d.entry.name == "o"
    assert values(d) == (True, "direct", "audio", "robot", "addressed", "none")


def test_local_values_hold_when_the_old_keys_say_cloud():
    rt = {"enabled": True, "route": "o", "input": "audio", "turns": "server"}
    d = vp.decide(
        validated({"provider": "local", "realtime_route": rt, "fallback_backend": "none"})
    )
    assert values(d) == (False, "direct", "text", "robot", "addressed", "piper")


def test_a_cloud_route_that_names_no_realtime_entry_is_not_decided_from_the_old_keys():
    rt = {"enabled": True, "route": "o"}
    d = vp.decide(validated({"provider": "cloud", "route": "chat", "realtime_route": rt}))
    assert d.provider == "cloud"
    assert d.route in ("", "chat") and (
        d.entry is None or d.entry.kind != "realtime" or not d.route
    )
    assert d.route != "o"


def test_the_platform_route_takes_its_keys_from_the_voice_profile():
    profiles = vp._platform_profiles()
    if not profiles:
        pytest.skip("no robot platform installed")
    name, origin, keys = profiles[0]
    route = {"name": name, "kind": "realtime", "base_url": origin + "/session", "model": "m"}
    d = vp.decide(validated({"provider": "cloud", "route": name}, routes=[route]))
    for field, key in (
        ("mode", "mode"),
        ("input", "input"),
        ("turns", "turns"),
        ("audio_gate", "audio_gate"),
    ):
        want = keys.get(f"{vp.RT}.{key}")
        if want is not None:
            assert getattr(d, field) == want, field


# ------------------------------------------------------------------ backend counts for local only


@pytest.mark.parametrize("backend", ["none", "kokoro"])
def test_silent_backends_mean_piper_for_the_local_provider(backend):
    d = vp.decide(validated({"provider": "local", "backend": backend}))
    assert d.backend == "piper" and d.piper is True


def test_local_provider_keeps_a_real_backend():
    app = {"provider": "local", "backend": "openai_speech", "openai_speech": {"route": "chat"}}
    d = vp.decide(validated(app))
    assert d.backend == "openai_speech" and d.fallback == "piper" and d.piper is True


@pytest.mark.parametrize("backend", ["piper", "openai_speech", "none"])
def test_cloud_provider_runs_no_local_voice_whatever_the_backend(backend):
    voice = {"provider": "cloud", "route": "o", "backend": backend, "fallback_backend": "piper"}
    if backend == "openai_speech":
        voice["openai_speech"] = {"route": "chat"}
    d = vp.decide(validated(voice))
    assert d.backend == "none" and d.fallback == "none" and d.piper is False


# ------------------------------------------------------------------ apply


def tree(app: dict) -> dict:
    base = RoboEmotConfig().model_dump(mode="python")
    return deep_merge(base, {**copy.deepcopy(app), "llm_routes": copy.deepcopy(ROUTES)})


def test_apply_leaves_the_old_keys_alone_and_reports_no_overridden_note():
    app = {
        "voice": {
            "provider": "cloud",
            "route": "o",
            "backend": "piper",
            "fallback_backend": "piper",
            "realtime_route": {"enabled": False, "route": "g", "mode": "platform"},
        }
    }
    t = tree(app)
    before = copy.deepcopy(t["voice"])
    notes = vp.apply(t)
    for key in ("backend", "fallback_backend"):
        assert t["voice"][key] == before[key], key
    for key in ("enabled", "route", "mode", "input", "turns", "audio_gate"):
        assert t["voice"]["realtime_route"][key] == before["realtime_route"][key], key
    assert notes and all(why == vp.NO_EFFECT for _, why in notes)


def test_apply_for_a_local_provider_leaves_the_old_keys_alone():
    t = tree({"voice": {"provider": "local", "backend": "kokoro"}})
    before = copy.deepcopy(t["voice"])
    notes = vp.apply(t)
    assert t["voice"]["backend"] == "kokoro"
    assert t["voice"]["realtime_route"] == before["realtime_route"]
    assert all(why == vp.NO_EFFECT for _, why in notes)


def test_apply_still_reports_by_name_a_set_old_key_that_has_no_effect():
    app = {"voice": {"provider": "local", "realtime_route": {"enabled": True, "mode": "platform"}}}
    notes = vp.apply(tree(app))
    keys = {key for key, _ in notes}
    assert "voice.realtime_route.enabled" in keys
    assert all(isinstance(why, str) and "platform" not in why for _, why in notes)


def test_the_stack_logs_a_set_old_key_with_no_effect_by_name(caplog):
    app = {"voice": {"provider": "local", "realtime_route": {"enabled": True}}}
    with caplog.at_level("WARNING"):
        ConfigStack(app={**app, "llm_routes": copy.deepcopy(ROUTES)}).effective()
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "voice.realtime_route.enabled" in text


# ------------------------------------------------------------------ no provider: derived


def build(app: dict) -> RoboEmotConfig:
    return ConfigStack(app={**copy.deepcopy(app), "llm_routes": copy.deepcopy(ROUTES)}).effective()


def test_without_a_provider_the_voice_is_the_one_the_old_keys_give():
    cloud = build(
        {
            "privacy": OPT_INS,
            "voice": {
                "backend": "none",
                "fallback_backend": "none",
                "realtime_route": {
                    "enabled": True,
                    "route": "g",
                    "input": "audio",
                    "turns": "robot",
                },
            },
        }
    )
    d = vp.decide(cloud)
    assert (d.provider, d.route, d.realtime, d.backend) == ("cloud", "g", True, "none")
    assert (d.mode, d.input, d.turns, d.fallback) == ("direct", "audio", "robot", "none")
    local = vp.decide(build({"voice": {"enabled": True}}))
    assert (local.provider, local.realtime, local.backend, local.piper) == (
        "local",
        False,
        "piper",
        True,
    )


def test_without_a_provider_a_custom_mix_keeps_its_values():
    rt = {"enabled": True, "route": "o", "input": "audio", "turns": "server"}
    rt["audio_gate"] = "server_gates"
    d = vp.decide(
        build(
            {
                "privacy": OPT_INS,
                "voice": {"backend": "none", "fallback_backend": "piper", "realtime_route": rt},
            }
        )
    )
    assert values(d) == (True, "direct", "audio", "server", "server_gates", "piper")


@pytest.mark.parametrize(
    ("name", "provider", "route", "mode", "backend"),
    [
        ("cloud_voice", "cloud", "pollen", "platform", "none"),
        ("local_voice", "local", "", "direct", "piper"),
    ],
)
def test_compat_fixtures_decide_as_before(name, provider, route, mode, backend):
    app = yaml.safe_load((COMPAT / name / "app.yaml").read_text())
    d = vp.decide(ConfigStack(app=app).effective())
    assert (d.provider, d.route, d.mode, d.backend) == (provider, route, mode, backend)
    assert d.realtime is (provider == "cloud")


# ------------------------------------------------------------------ the Settings switch


def test_each_switch_choice_decides_as_before():
    app = {"privacy": OPT_INS, "voice": {"enabled": True, "provider": "cloud", "route": "o"}}
    stack = ConfigStack(app={**app, "llm_routes": copy.deepcopy(ROUTES)})
    options = {c.id: c for c in vs.choices(stack.effective(), None)}
    expected = {
        vs.LOCAL: (False, "direct", "text", "robot", "addressed", "piper"),
        "route:g": (True, "direct", "audio", "robot", "addressed", "none"),
        "route:o": (True, "direct", "audio", "robot", "addressed", "none"),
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


def test_server_turns_still_need_the_unaddressed_opt_in():
    # Server turns come only from the old keys today, which a provider overrides: with a provider
    # set the decided turns are the robot's, so the unaddressed opt-in is never needed.
    cfg = validated(
        {"provider": "cloud", "route": "o", "realtime_route": {"turns": "server"}},
        privacy={"realtime_audio": True},
    )
    d = vp.decide(cfg)
    assert d.turns == "robot"
    assert blocked(cfg) == "unavailable"  # past every privacy check: only the router is missing


# ------------------------------------------------------------------ guard and schema


def test_decide_does_not_read_the_old_keys():
    src = inspect.getsource(vp.decide)
    attrs = {n.attr for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Attribute)}
    assert not attrs & {"realtime_route", "fallback_backend", "audio_gate", "enabled", "turns"}


OLD_FIELDS = {"enabled", "route", "mode", "input", "turns", "audio_gate"}
SRC = Path(vp.__file__).resolve().parents[1]


def old_key_reads(tree: ast.AST) -> list[int]:
    """Lines that read an old key: ``<x>.realtime_route.<old field>`` or ``<x>.fallback_backend``.
    A read through a local name (``rt = cfg.voice.realtime_route``) is not seen."""
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        if node.attr == "fallback_backend":
            lines.append(node.lineno)
        elif node.attr in OLD_FIELDS:
            parent = node.value
            if isinstance(parent, ast.Attribute) and parent.attr == "realtime_route":
                lines.append(node.lineno)
    return lines


def test_no_module_but_the_voice_provider_reads_the_old_keys():
    found = {}
    for path in sorted(SRC.rglob("*.py")):
        if path == Path(vp.__file__).resolve():
            continue
        lines = old_key_reads(ast.parse(path.read_text()))
        if lines:
            found[str(path.relative_to(SRC))] = lines
    assert found == {}


def test_the_guard_finds_a_read_of_an_old_key():
    code = "a = cfg.voice.realtime_route.input\nb = cfg.voice.fallback_backend\n"
    assert old_key_reads(ast.parse(code)) == [1, 2]
    assert old_key_reads(ast.parse("c = cfg.voice.realtime_route.voice\n")) == []


# ------------------------------------------------------------------ the derived flag (privacy)

TEXT_ONLY = {
    "privacy": OPT_INS,
    "voice": {
        "backend": "none",
        "fallback_backend": "none",
        "realtime_route": {"enabled": True, "route": "o", "input": "text"},
    },
}


def test_an_older_text_only_robot_keeps_sending_text_on_every_build_path():
    """An older robot that sends only text (no provider, ``input: text``) must never be read as
    a set cloud provider, which sends audio: the derived flag survives every path."""
    stack = ConfigStack(app={**copy.deepcopy(TEXT_ONLY), "llm_routes": copy.deepcopy(ROUTES)})
    for cfg in (stack.effective(), stack.preview({}), stack.effective()):
        assert cfg.voice.provider == "cloud" and cfg.voice.provider_derived
        assert vp.decide(cfg).input == "text"


def test_apply_twice_keeps_the_provider_derived():
    t = tree(TEXT_ONLY)
    vp.apply(t)
    vp.apply(t)
    cfg = RoboEmotConfig.model_validate(t)
    assert cfg.voice.provider_derived and vp.decide(cfg).input == "text"


def test_a_file_cannot_set_the_derived_flag():
    app = {"voice": {"provider": "cloud", "route": "o", vp.DERIVED_MARK: True}}
    t = tree(app)
    vp.apply(t)
    assert vp.DERIVED_MARK not in t["voice"]
    assert not RoboEmotConfig.model_validate(t).voice.provider_derived


SERVER_TURNS = {
    "privacy": OPT_INS,
    "voice": {
        "backend": "none",
        "fallback_backend": "none",
        "realtime_route": {
            "enabled": True,
            "route": "o",
            "input": "audio",
            "turns": "server",
            "audio_gate": "server_gates",
        },
    },
}


def server_turns_with_provider() -> ConfigStack:
    """``app.yaml`` sets the cloud provider beside an inert ``turns: server``: the admin
    approved robot turns, the decided ones."""
    app = copy.deepcopy(SERVER_TURNS)
    app["voice"] |= {"provider": "cloud", "route": "o"}
    stack = ConfigStack(app={**app, "llm_routes": copy.deepcopy(ROUTES)})
    assert vp.decide(stack.effective()).turns == "robot"
    return stack


def test_a_runtime_null_provider_that_wakes_server_turns_needs_the_admin():
    """A set provider makes the stored ``turns: server`` inert. A null provider from the web
    wakes it: the guardrail judges the decided voice, so the non-admin change is refused."""
    stack = server_turns_with_provider()
    with pytest.raises(GuardrailError):
        stack.set_many({"voice.provider": None}, source="web")
    assert vp.decide(stack.effective()).turns == "robot"
    stack.set_many({"voice.provider": None}, source="web", admin=True)
    assert vp.decide(stack.effective()).turns == "server"


def test_a_reset_to_what_the_admin_approved_needs_no_admin():
    """The provider set from the web over an approved ``turns: server``: clearing it goes back
    to the approved voice, which is no loosening."""
    stack = ConfigStack(app={**copy.deepcopy(SERVER_TURNS), "llm_routes": copy.deepcopy(ROUTES)})
    stack.set_many({"voice.provider": "cloud", "voice.route": "o"}, admin=True, source="web")
    stack.clear("voice.provider", source="web")
    assert vp.decide(stack.effective()).turns == "server"


def test_the_guardrail_sees_the_decided_voice_not_the_inert_keys():
    stack = server_turns_with_provider()
    leaves = vp.decided_leaves(stack.effective())
    assert leaves["voice.realtime_route.turns"] == "robot"
    assert leaves["voice.realtime_route.audio_gate"] == "addressed"
    assert stack.effective().voice.realtime_route.turns == "server"  # stored, inert


def test_the_schema_still_holds_every_old_key():
    cfg = RoboEmotConfig()
    for key in ("enabled", "route", "mode", "input", "turns", "audio_gate"):
        assert hasattr(cfg.voice.realtime_route, key), key
    assert hasattr(cfg.voice, "backend") and hasattr(cfg.voice, "fallback_backend")
