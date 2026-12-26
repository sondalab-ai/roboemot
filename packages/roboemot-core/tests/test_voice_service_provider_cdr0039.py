"""CDR-0039, the provider part: ``decide`` knows a third provider, ``voice_service`` (set by
``model_copy``: the schema still refuses it), and ``RealtimeRoute.blocked`` fails closed on the two
audio opt-ins for it. The "still" tests pin behaviour that must not change."""

from __future__ import annotations

import types

import pytest
from pydantic import ValidationError
from roboemot.config.schema import LLMRoute, RoboEmotConfig, VoiceConfig
from roboemot.config.voice_provider import decide
from roboemot.realtime.route import RealtimeRoute
from roboemot.realtime.session import DirectSession
from roboemot.webui import voice_switch as vs


def vroute(protocol: str = "voice_service", name: str = "vs") -> LLMRoute:
    urls = {
        "voice_service": "http://127.0.0.1:8080",
        "openai_realtime": "https://o.example",
        "gemini_live": "wss://g.example/ws",
    }
    return LLMRoute(
        name=name,
        base_url=urls[protocol],
        model="m",
        kind="realtime",
        protocol=protocol,  # type: ignore[arg-type]
        api_key="none",
        locality="local",
    )


def cfg_with(
    provider: str,
    *,
    routes: list[LLMRoute] | None = None,
    route: str = "vs",
    audio: bool = True,
    unaddressed: bool = True,
) -> RoboEmotConfig:
    """The configuration with ``voice.provider`` set past the schema (``model_copy`` does not
    validate), as the step that selects the service will."""
    base = RoboEmotConfig(
        llm_routes=[vroute()] if routes is None else routes,
        privacy={"realtime_audio": audio, "realtime_audio_unaddressed": unaddressed},
    )
    # past the pair rules of the schema (a wrong pair is built on purpose): model_copy
    voice = base.voice.model_copy(update={"provider": provider, "route": route})
    return base.model_copy(update={"voice": voice})


def blocked(cfg: RoboEmotConfig) -> str | None:
    fake = types.SimpleNamespace(provider=DirectSession(), _router=lambda: None)
    fake.settings = lambda c=None: RealtimeRoute.settings(fake, c)
    fake.route = lambda c=None: RealtimeRoute.route(fake, c)
    return RealtimeRoute.blocked(fake, cfg, extra=True)


# ------------------------------------------------------------------ decide


def test_the_voice_service_provider_decides_the_service_route():
    voice = decide(cfg_with("voice_service"))
    assert voice.entry is not None and voice.entry.name == "vs"
    assert voice.entry.protocol == "voice_service"
    assert voice.realtime is True
    assert voice.mode == "direct"
    assert voice.input == "audio"
    assert voice.turns == "server"
    assert voice.audio_gate == "server_gates"
    assert voice.backend == "none" and voice.fallback == "none"


@pytest.mark.parametrize(
    "routes",
    [
        [vroute("openai_realtime")],
        [vroute("gemini_live")],
        [],
    ],
    ids=["openai", "gemini", "none"],
)
def test_the_voice_service_provider_without_a_service_route_gives_no_route(routes):
    voice = decide(cfg_with("voice_service", routes=routes))
    assert voice.entry is None and voice.route == ""


def test_the_voice_service_provider_with_an_unknown_route_name_gives_no_route():
    voice = decide(cfg_with("voice_service", route="elsewhere"))
    assert voice.entry is None and voice.route == ""


def test_a_cloud_provider_still_gives_no_route_for_a_voice_service_route():
    voice = decide(cfg_with("cloud"))
    assert voice.entry is None and voice.route == ""
    assert blocked(cfg_with("cloud")) == "no_route"


def test_the_local_provider_still_gives_what_it_gave():
    voice = decide(cfg_with("local"))
    assert voice.realtime is False and voice.entry is None
    assert voice.turns == "robot" and voice.audio_gate == "addressed"
    assert voice.input == "text" and voice.fallback == "piper"


def test_the_schema_takes_the_voice_service_provider_since_cdr0044():
    assert VoiceConfig.model_validate({"provider": "voice_service"}).provider == "voice_service"
    cfg = RoboEmotConfig.model_validate({"voice": {"provider": "voice_service"}})
    assert cfg.voice.provider == "voice_service"
    with pytest.raises(ValidationError):
        VoiceConfig.model_validate({"provider": "elsewhere"})


def test_the_route_choices_still_leave_a_voice_service_route_out():
    cfg = RoboEmotConfig(llm_routes=[vroute()])
    assert [c.id for c in vs.choices(cfg, None)] == [vs.LOCAL]


# ------------------------------------------------------------------ blocked


def test_with_both_opt_ins_the_voice_service_route_is_not_blocked_for_them():
    assert blocked(cfg_with("voice_service")) in (None, "unavailable")  # the stub has no router


@pytest.mark.parametrize(
    ("audio", "unaddressed"),
    [(False, True), (True, False), (False, False)],
    ids=["no_audio", "no_unaddressed", "neither"],
)
def test_either_opt_in_off_blocks_the_voice_service_route(audio, unaddressed):
    cfg = cfg_with("voice_service", audio=audio, unaddressed=unaddressed)
    assert blocked(cfg) == "no_opt_in"
    # never robot turns in its place: the route stays blocked, whatever else is set
    assert decide(cfg).turns == "server"


def test_an_opt_in_turned_off_while_the_session_is_open_blocks_it():
    on = cfg_with("voice_service")
    assert blocked(on) in (None, "unavailable")
    for name in ("realtime_audio", "realtime_audio_unaddressed"):
        privacy = on.privacy.model_copy(update={name: False})
        assert blocked(on.model_copy(update={"privacy": privacy})) == "no_opt_in", name
