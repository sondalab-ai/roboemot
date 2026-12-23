"""The ``voice_service`` route protocol (CDR-0036): its URL rules, the refusal to make it the
robot's voice (``decide`` gives no route, the web UI switch and the installer do not offer it),
the session address, the refusals of the voice preview and the realtime check before anything is
sent, and the two new reason codes with their texts."""

from __future__ import annotations

import pytest
from roboemot import diag
from roboemot.config.schema import LLMRoute, RoboEmotConfig, active_realtime_route
from roboemot.config.voice_provider import decide
from roboemot.realtime import check, preview
from roboemot.realtime.session import Allocation, DirectSession, connect_target, session_url
from roboemot.webui import voice_switch as vs
from roboemot.webui.strings import STRINGS

KEY = "sk-SENTINELKEY0123456789"


def vroute(base_url: str = "http://127.0.0.1:8080", **kw: object) -> LLMRoute:
    values: dict[str, object] = {
        "name": "vs",
        "base_url": base_url,
        "model": "m",
        "kind": "realtime",
        "protocol": "voice_service",
        "api_key": "none",
        "locality": "local",
    }
    values.update(kw)
    return LLMRoute(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8080",
        "https://voice.example.com",
        "https://voice.example.com/some/prefix",
        "http://voice.local:9000/v2",
    ],
)
def test_a_realtime_http_route_with_a_host_is_accepted(url):
    assert vroute(url).protocol == "voice_service"


@pytest.mark.parametrize(
    ("url", "kw"),
    [
        ("http://127.0.0.1:8080", {"kind": "chat"}),
        ("ws://127.0.0.1:8080", {}),
        ("wss://voice.example.com", {}),
        ("ftp://voice.example.com", {}),
        ("http://", {}),
        ("https:///path", {}),
        ("http://127.0.0.1:8080/?a=1", {}),
        ("http://127.0.0.1:8080?a=1", {}),
        ("http://127.0.0.1:8080/#frag", {}),
        ("http://user:pw@127.0.0.1:8080", {}),
        ("http://user@127.0.0.1:8080", {}),
    ],
)
def test_other_routes_are_rejected(url, kw):
    assert vroute().protocol == "voice_service"  # the protocol exists; only this URL is bad
    with pytest.raises(ValueError):
        vroute(url, **kw)


def cfg_for(route: LLMRoute) -> RoboEmotConfig:
    return RoboEmotConfig(llm_routes=[route], voice={"provider": "cloud", "route": route.name})


def test_decide_gives_no_route_for_a_voice_service_route():
    cfg = cfg_for(vroute())  # the configuration still loads: the robot starts
    voice = decide(cfg)
    assert voice.route == "" and voice.entry is None
    assert active_realtime_route(cfg) is None


def test_the_voice_switch_and_the_installer_do_not_offer_the_route():
    cfg = RoboEmotConfig(llm_routes=[vroute()])
    assert [c.id for c in vs.choices(cfg, None)] == [vs.LOCAL]
    api = vs.voice_switch(cfg, None, None, None, revealed=True)
    assert not [c for c in api["choices"] if c["route"] == "vs" and c["available"]]


def test_the_session_address_is_base_url_plus_v1_live():
    assert session_url(vroute("http://127.0.0.1:8080")) == "ws://127.0.0.1:8080/v1/live"
    assert session_url(vroute("http://127.0.0.1:8080/")) == "ws://127.0.0.1:8080/v1/live"
    assert session_url(vroute("https://voice.example.com")) == "wss://voice.example.com/v1/live"
    assert session_url(vroute("https://voice.example.com/p")) == "wss://voice.example.com/p/v1/live"


def test_the_key_goes_to_the_routes_own_origin_only():
    route = vroute("https://voice.example.com", api_key="${secret:vs_key}", locality="auto")
    own = connect_target(route, Allocation(session_url(route)))
    assert own.send_key and own.origin == "wss://voice.example.com:443"
    from roboemot.realtime.session import UrlRefused

    with pytest.raises(UrlRefused) as refused:
        connect_target(route, Allocation("wss://sessions.example.com/ws", (".example.com",)),
                       (".example.com",))  # fmt: skip
    assert refused.value.reason == "key_host"


class Router:
    offline = False

    def key_problem(self, route):
        return None

    def used(self, name):
        return 0

    def auth_headers(self, route):
        return {"Authorization": f"Bearer {KEY}"}


def _no_client(*_a, **_k):
    raise AssertionError("a client was built for a voice_service route")


def test_the_voice_preview_refuses_the_route_before_anything_is_sent():
    cfg = RoboEmotConfig()
    with pytest.raises(Exception) as refused:  # noqa: PT011 - the type is the implementer's
        preview.preview_voice(
            vroute(), "v", cfg, router=Router(), provider=DirectSession(),
            client_factory=_no_client, extra=lambda: True,
        )  # fmt: skip
    assert not isinstance(refused.value, AssertionError) and str(refused.value)
    assert KEY not in str(refused.value)


def test_check_realtime_route_refuses_the_route_before_anything_is_sent():
    cfg = RoboEmotConfig()
    try:
        report = check.check_realtime_route(
            vroute(), cfg, router=Router(), provider=DirectSession(),
            client_factory=_no_client, extra=lambda: True,
        )  # fmt: skip
    except AssertionError:
        raise
    except Exception as exc:
        assert str(exc) and KEY not in str(exc)
    else:
        assert report.error and not report.checks


@pytest.mark.parametrize("code", ["service_too_old", "pseudonyms"])
def test_the_reason_codes_exist_in_every_list_and_text(code):
    assert code in diag.ROUTE_REASONS
    for lang in ("en", "it"):
        assert STRINGS[lang].get(f"live_code_{code}")
        assert STRINGS[lang].get(f"voice_preview_err_{code}")
    assert STRINGS["en"][f"live_code_{code}"] != STRINGS["it"][f"live_code_{code}"]
