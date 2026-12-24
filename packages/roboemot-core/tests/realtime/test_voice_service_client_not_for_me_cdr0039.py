"""CDR-0039, the client part: a ``voice_service`` session hands out the ``not_for_me`` event (the
codec's wordless ``Unknown``) and, since CDR-0040, ``FORGOTTEN`` too; every other ``Unknown`` is
dropped, and the other protocols drop every ``Unknown``."""

from __future__ import annotations

from realtime_helpers import UPDATE, settings
from roboemot.config.schema import LLMRoute
from roboemot.realtime import protocol
from roboemot.realtime.client import RealtimeClient
from roboemot.realtime.session import DirectSession
from roboemot.realtime.voice_service_wire import FORGOTTEN, NOT_FOR_ME
from test_voice_service_client_cdr0036 import StandIn, make_client, standin  # noqa: F401


def unknown_types(events: list) -> list[str]:
    return [e.type for e in events if isinstance(e, protocol.Unknown)]


def test_a_voice_service_session_hands_out_not_for_me_and_forgotten_only(standin):  # noqa: F811
    srv: StandIn = standin()
    events: list = []
    c = make_client(srv, events=events)
    try:
        assert c.connect(UPDATE)
        c._handle(protocol.Unknown(FORGOTTEN))
        c._handle(protocol.Unknown(NOT_FOR_ME))
        c._handle(protocol.Unknown("voice_service.something_else"))
        c._handle(protocol.Unknown("response.weird"))
    finally:
        c.close()
    # CDR-0040: FORGOTTEN is handed out too, in the order it came
    assert unknown_types(events) == [FORGOTTEN, NOT_FOR_ME]


def test_the_other_protocols_drop_every_unknown_event():
    routes = [
        LLMRoute(name="o", base_url="https://o.example", model="m", kind="realtime"),
        LLMRoute(
            name="g",
            base_url="wss://g.example/ws",
            model="m",
            kind="realtime",
            protocol="gemini_live",
        ),
    ]
    for route in routes:
        events: list = []
        c = RealtimeClient(
            route, settings(), DirectSession(), auth_headers=dict, on_event=events.append
        )
        c._handle(protocol.Unknown(NOT_FOR_ME))
        c._handle(protocol.Unknown(FORGOTTEN))
        c._handle(protocol.Unknown("x"))
        assert unknown_types(events) == [], route.protocol
