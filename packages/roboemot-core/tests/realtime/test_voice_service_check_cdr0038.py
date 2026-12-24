"""The realtime check of a ``voice_service`` route (CDR-0038): it connects to ``/v1/live``, reads
``ready`` and closes, sends only ``hello``, charges nothing, reports the service facts and the
certificate's SHA-256, and fails with the client's reason (``service_too_old``, ``pseudonyms``,
``connect_failed``, ``certificate_refused``)."""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import hashlib
import json
import logging
import ssl
import threading
import time
from pathlib import Path

import pytest
import selfsigned
from roboemot import redact
from roboemot.config.schema import LLMRoute, RoboEmotConfig
from roboemot.llm.conformance import (
    RouteBudgetExhausted,
    RouteKeyUnavailable,
    RouteKindUnsupported,
)
from roboemot.realtime import check
from roboemot.realtime.route import session_update
from roboemot.realtime.session import DirectSession
from roboemot.webui.strings import STRINGS
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

UTC = datetime.UTC
SIX = ["character", "situation", "say", "text", "forget", "not_for_me"]
QUIET = logging.getLogger("tests.realtime.check_standin")
QUIET.setLevel(logging.CRITICAL + 1)
QUIET.propagate = False

# the report's fields before this step
OLD_FIELDS = {
    "route", "model", "endpoint", "checked_at", "kind", "mode", "allocator_host",
    "connect_host", "header_to_connect_host", "platform_id_sent", "update_seen",
    "first_audio_ms", "item_delete", "charged", "failure", "server_error_code",
    "server_error_about", "checks", "error", "protocol", "setup_ms", "close_code",
    "tools_sent", "language_codes_sent", "usage_reported",
}  # fmt: skip


def new_fields() -> list[str]:
    return [f.name for f in dataclasses.fields(check.RealtimeReport) if f.name not in OLD_FIELDS]


def new_values(report: check.RealtimeReport) -> dict[str, object]:
    return {n: getattr(report, n) for n in new_fields()}


def make_cert() -> tuple[str, str]:
    return selfsigned.make_cert(
        dns=("localhost",),
        ips=("127.0.0.1", "::1"),
        not_before=datetime.datetime(2020, 1, 1, tzinfo=UTC),
        not_after=datetime.datetime(2100, 1, 1, tzinfo=UTC),
    )


def fingerprint_of(pem: str) -> str:
    digest = hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem)).hexdigest().upper()
    return ":".join(digest[i : i + 2] for i in range(0, len(digest), 2))


class StandIn:
    """``/v1/live`` stand-in (TLS when given a certificate); records every client message."""

    def __init__(self, *, features=None, llm_local=True, tls=None, folder=None) -> None:
        self.features = SIX if features is None else features
        self.llm_local = llm_local
        self.received: list[object] = []
        self.paths: list[str] = []
        self.connections = 0
        self.ctx = None
        if tls is not None:
            cert_file, key_file = folder / "s-cert.pem", folder / "s-key.pem"
            cert_file.write_text(tls[0])
            key_file.write_text(tls[1])
            self.ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            self.ctx.load_cert_chain(str(cert_file), str(key_file))
        self.port = 0
        self._loop = None
        self._stop = None
        self._up = threading.Event()
        self._thread = threading.Thread(target=lambda: asyncio.run(self._serve()), daemon=True)

    def __enter__(self) -> StandIn:
        self._thread.start()
        assert self._up.wait(5)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._loop is not None and self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(5)

    def url(self) -> str:
        return f"{'https' if self.ctx else 'http'}://127.0.0.1:{self.port}"

    def _process_request(self, conn, request):
        self.paths.append(request.path)
        return None

    async def _serve(self) -> None:
        self._loop, self._stop = asyncio.get_running_loop(), asyncio.Event()
        async with serve(
            self._handler, "127.0.0.1", 0, ssl=self.ctx, process_request=self._process_request,
            compression=None, close_timeout=0.5, logger=QUIET,
        ) as server:  # fmt: skip
            self.port = server.sockets[0].getsockname()[1]
            self._up.set()
            await self._stop.wait()

    async def _handler(self, ws: ServerConnection) -> None:
        self.connections += 1
        try:
            first = await ws.recv()
            self.received.append(json.loads(first) if isinstance(first, str) else first)
            ready = {"type": "ready", "play_rate": 24000, "voice": "v1", "version": "1.19.0"}
            ready |= {"features": self.features, "llm_local": self.llm_local}
            await ws.send(json.dumps(ready))
            while True:
                frame = await ws.recv()
                self.received.append(json.loads(frame) if isinstance(frame, str) else frame)
        except ConnectionClosed:
            pass


@pytest.fixture()
def standin(tmp_path):
    made: list[StandIn] = []

    def make(**kw) -> StandIn:
        srv = StandIn(folder=tmp_path, **kw).__enter__()
        made.append(srv)
        return srv

    yield make
    for srv in made:
        srv.__exit__(None, None, None)


def vroute(base_url: str, certificate: str = "", **kw: object) -> LLMRoute:
    values: dict[str, object] = {
        "name": "vs", "base_url": base_url, "model": "m", "kind": "realtime",
        "protocol": "voice_service", "locality": "local", "api_key": "none",
        "certificate": certificate,
    }  # fmt: skip
    values.update(kw)
    return LLMRoute(**values)  # type: ignore[arg-type]


class Router:
    def __init__(self, *, problem=None, used=0) -> None:
        self.problem, self._used, self.charges = problem, used, []

    def key_problem(self, route):
        return self.problem

    def used(self, name):
        return self._used

    def charge(self, name, tokens):
        self.charges.append(tokens)

    def auth_headers(self, route):
        return {}


def no_client(*_a, **_k):
    raise AssertionError("a client was built")


def run(route, cfg=None, router=None, provider=None, **kw):
    return check.check_realtime_route(
        route, cfg or RoboEmotConfig(llm_routes=[route]), router=router or Router(),
        provider=provider, **kw,
    )  # fmt: skip


# ------------------------------------------------------------------ success


def test_the_check_connects_reads_ready_and_sends_only_hello(standin):
    srv = standin()
    router = Router()
    report = run(vroute(srv.url()), router=router, provider=None)
    assert report.error == "" and report.ok
    assert [c.code for c in report.checks] == ["connected"]
    assert report.setup_ms is not None and report.setup_ms >= 0
    assert report.charged == 0 and router.charges == []
    time.sleep(0.2)
    assert srv.paths == ["/v1/live"]
    assert len(srv.received) == 1
    hello = srv.received[0]
    assert isinstance(hello, dict) and hello["type"] == "hello"
    assert isinstance(hello.get("language"), str) and hello["language"]
    assert report.first_audio_ms is None and report.item_delete == "not_run"
    assert report.mode == "direct"


def test_any_provider_gives_the_same_direct_check(standin):
    class Boom:
        async def allocate(self, request):
            raise AssertionError("an allocator was asked")

    srv = standin()
    report = run(vroute(srv.url()), provider=Boom())
    assert report.ok and report.mode == "direct" and report.error == ""
    assert srv.connections == 1


def test_the_report_carries_the_service_facts(standin):
    srv = standin()
    report = run(vroute(srv.url()))
    values = new_values(report)
    assert new_fields()
    assert "1.19.0" in values.values() and "v1" in values.values()
    assert any(isinstance(v, list | tuple) and list(v) == SIX for v in values.values())
    assert any(v is True for v in values.values())  # llm_local
    assert any(v is None for v in values.values())  # no certificate: no SHA-256
    assert json.loads(json.dumps(report.to_dict()))["ok"] is True


def test_the_certificate_hash_is_in_the_report_and_no_certificate_text(standin, tmp_path):
    cert, key = make_cert()
    srv = standin(tls=(cert, key))
    report = run(vroute(srv.url(), cert))
    assert report.ok and report.error == ""
    assert fingerprint_of(cert) in new_values(report).values()
    shown = json.dumps(report.to_dict()) + repr(report)
    body = [ln for ln in cert.splitlines() if len(ln) >= 40 and not ln.startswith("-----")]
    assert "BEGIN CERTIFICATE" not in shown and not any(ln in shown for ln in body)
    assert "PRIVATE KEY" not in shown


def test_another_certificate_in_the_server_is_refused(standin):
    stored, _ = make_cert()
    served, served_key = make_cert()
    srv = standin(tls=(served, served_key))
    report = run(vroute(srv.url(), stored))
    assert not report.ok and report.failure == "certificate_refused"
    assert [c.code for c in report.checks] == ["session_failed"]
    assert fingerprint_of(stored) in new_values(report).values()
    time.sleep(0.2)
    assert srv.connections == 0 and srv.received == []


# ------------------------------------------------------------------ failures


def test_a_service_without_a_feature_is_too_old_and_keeps_its_facts(standin):
    srv = standin(features=[f for f in SIX if f != "forget"])
    report = run(vroute(srv.url()))
    assert not report.ok and report.failure == "service_too_old"
    assert [c.code for c in report.checks] == ["session_failed"]
    values = new_values(report)
    assert "1.19.0" in values.values() and "v1" in values.values()
    assert any(v is True for v in values.values())
    time.sleep(0.2)
    assert [m["type"] for m in srv.received] == ["hello"]  # type: ignore[index]


def test_a_service_that_is_not_local_fails_with_pseudonyms_on(standin):
    srv = standin(llm_local=False)
    route = vroute(srv.url())
    cfg = RoboEmotConfig(llm_routes=[route], privacy={"pseudonyms_to_cloud": True})
    report = run(route, cfg)
    assert not report.ok and report.failure == "pseudonyms"
    assert [c.code for c in report.checks] == ["session_failed"]
    values = new_values(report)
    assert "1.19.0" in values.values() and "v1" in values.values()
    assert any(isinstance(v, list | tuple) and list(v) == SIX for v in values.values())


def test_no_server_is_connect_failed_with_the_certificate_hash():
    cert, _ = make_cert()
    route = vroute("https://127.0.0.1:9", cert)
    report = run(route)
    assert not report.ok and report.failure == "connect_failed"
    assert [c.code for c in report.checks] == ["session_failed"]
    assert fingerprint_of(cert) in new_values(report).values()
    assert report.setup_ms is None


# ------------------------------------------------------------------ refusals


def test_the_refusals_before_anything_is_sent_are_unchanged(standin):
    srv = standin()
    chat = LLMRoute(name="c", base_url="http://127.0.0.1:9/v1", model="m", api_key="none")
    with pytest.raises(RouteKindUnsupported):
        run(chat, RoboEmotConfig(llm_routes=[chat]))
    route = vroute(srv.url())
    with pytest.raises(RouteKeyUnavailable):
        run(route, router=Router(problem="unreadable"), client_factory=no_client)
    with pytest.raises(RouteBudgetExhausted):
        run(route, router=Router(used=route.daily_token_budget), client_factory=no_client)
    report = run(route, extra=lambda: False, client_factory=None)
    assert report.error == "no_extra" and report.checks == []
    assert srv.connections == 0 and srv.received == []


# ------------------------------------------------------------------ other protocols and fields


def test_other_protocols_have_every_new_field_none():
    assert new_fields()
    route = LLMRoute(
        name="rt", base_url="http://127.0.0.1:9", model="m", kind="realtime",
        locality="local", api_key="none",
    )  # fmt: skip

    class Client:
        reason = "boom"

        def __init__(self, *a, **k):
            pass

        def connect(self, *a, **k):
            return False

        def snapshot(self):
            return {}

        def close(self):
            pass

    report = run(route, provider=DirectSession(), client_factory=Client, extra=lambda: True)
    assert report.failure == "boom" and report.error == ""
    assert all(v is None for v in new_values(report).values())
    # a report stored before this step still loads
    old = {k: v for k, v in dataclasses.asdict(report).items() if k in OLD_FIELDS}
    old["checks"] = []
    loaded = check.RealtimeReport(**old)
    assert all(v is None for v in new_values(loaded).values())


def test_no_new_field_name_has_a_secret_word():
    assert new_fields()
    for name in new_fields():
        assert not any(w in name for w in redact.SECRET_WORDS), name
        assert "session" not in name and "conversation" not in name


# ------------------------------------------------------------------ session_update


def test_session_update_of_a_voice_service_route_always_has_the_language():
    cfg = RoboEmotConfig()
    route = vroute("http://127.0.0.1:8080")
    update = session_update(cfg, "x", route=route)
    transcription = update["session"]["audio"]["input"]["transcription"]
    assert transcription["language"] == cfg.conversation.language
    cfg2 = RoboEmotConfig(voice={"realtime_route": {"transcription_language": "fr"}})
    update2 = session_update(cfg2, "x", route=route)
    assert update2["session"]["audio"]["input"]["transcription"]["language"] == "fr"
    other = LLMRoute(
        name="rt", base_url="http://127.0.0.1:9", model="m", kind="realtime",
        locality="local", api_key="none",
    )  # fmt: skip
    assert json.dumps(session_update(cfg, "x", route=other), sort_keys=True) == json.dumps(
        session_update(cfg, "x"), sort_keys=True
    )


# ------------------------------------------------------------------ CLI, strings, gitignore


def app_file(tmp_path, base_url: str) -> str:
    import yaml

    route = {
        "name": "vs", "base_url": base_url, "model": "m", "kind": "realtime",
        "protocol": "voice_service", "locality": "local", "api_key": "none",
    }  # fmt: skip
    path = tmp_path / "app.yaml"
    path.write_text(yaml.safe_dump({"llm_routes": [route]}))
    return str(path)


def test_the_cli_prints_the_service_facts_and_hides_the_meaningless_lines(
    standin, tmp_path, capsys
):
    from roboemot import cli

    srv = standin()
    app = app_file(tmp_path, srv.url())
    assert cli.main(["realtime", "check", "vs", "--app", app]) == 0
    out = capsys.readouterr().out
    assert "1.19.0" in out and "v1" in out
    assert "first_audio_ms" not in out and "item_delete" not in out
    assert "route vs (m): ok" in out


def test_the_voice_service_check_error_text_is_gone_and_the_preview_text_stays():
    for lang in ("en", "it"):
        assert "route_error_voice_service" not in STRINGS[lang]
        assert STRINGS[lang].get("voice_preview_err_voice_service")


def test_the_reason_codes_stay_in_the_list():
    assert {"connected", "session_failed"} <= set(check.REASON_CODES)


def test_the_test_key_paths_are_ignored():
    root = next(p for p in Path(__file__).resolve().parents if (p / ".gitignore").exists())
    lines = {ln.strip() for ln in (root / ".gitignore").read_text().splitlines()}
    for name in ("voice-service-cert.pem", "voice-service-key.pem"):
        assert f"packages/roboemot-core/tests/fixtures/{name}" in lines
