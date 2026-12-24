"""``RealtimeClient`` on a ``voice_service`` route against a real TLS WebSocket server (CDR-0037):
the stored certificate is the only trust (host name checks on), every other certificate ends the
connect with ``certificate_refused`` before any HTTP request, other protocols keep
``connect_failed``, and the certificate text never leaves the client."""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import ipaddress
import json
import logging
import ssl
import threading
import time

import pytest
from realtime_helpers import KEY, UPDATE, bearer, route, settings, wait_until
from roboemot.config.schema import LLMRoute
from roboemot.realtime.client import RealtimeClient
from roboemot.realtime.session import DirectSession
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

UTC = datetime.timezone.utc
SIX = ["character", "situation", "say", "text", "forget", "not_for_me"]
QUIET = logging.getLogger("tests.realtime.tls_standin")
QUIET.setLevel(logging.CRITICAL + 1)
QUIET.propagate = False


def make_cert(
    *,
    dns: tuple[str, ...] = ("localhost",),
    ips: tuple[str, ...] = ("127.0.0.1", "::1"),
    not_before: datetime.datetime = datetime.datetime(2020, 1, 1, tzinfo=UTC),
    not_after: datetime.datetime = datetime.datetime(2100, 1, 1, tzinfo=UTC),
) -> tuple[str, str]:
    """(certificate PEM, key PEM): self-signed, not a CA, like ``voice_service/tls.py`` makes."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    secret = ec.generate_private_key(ec.SECP256R1())
    who = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "roboemot-extra on test")])
    names = [*map(x509.DNSName, dns), *(x509.IPAddress(ipaddress.ip_address(i)) for i in ips)]
    made = (
        x509.CertificateBuilder()
        .subject_name(who)
        .issuer_name(who)
        .public_key(secret.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .add_extension(x509.SubjectAlternativeName(names), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_encipherment=False,
                content_commitment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(secret, hashes.SHA256())
    )
    return (
        made.public_bytes(serialization.Encoding.PEM).decode("ascii"),
        secret.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode("ascii"),
    )


def fingerprint_of(pem: str) -> str:
    digest = hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem)).hexdigest().upper()
    return ":".join(digest[i : i + 2] for i in range(0, len(digest), 2))


def leaks(shown: str, pem: str) -> bool:
    lines = [ln for ln in pem.splitlines() if len(ln) >= 40 and not ln.startswith("-----")]
    return "BEGIN CERTIFICATE" in shown or any(ln in shown for ln in lines)


class TlsServer:
    """A voice-service stand-in over TLS with the given certificate: ``/v1/live`` only. It records
    every HTTP request (``requests``, taken after TLS) and every client message."""

    def __init__(self, cert_pem: str, key_pem: str, folder) -> None:
        self.cert_file, key_file = folder / "server-cert.pem", folder / "server-key.pem"
        self.cert_file.write_text(cert_pem)
        key_file.write_text(key_pem)
        self.ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.ctx.load_cert_chain(str(self.cert_file), str(key_file))
        self.requests: list[dict] = []
        self.received: list[object] = []
        self.connections = 0
        self.port = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._up = threading.Event()
        self._thread = threading.Thread(target=lambda: asyncio.run(self._serve()), daemon=True)

    def __enter__(self) -> TlsServer:
        self._thread.start()
        assert self._up.wait(5)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._loop is not None and self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(5)

    def url(self, host: str) -> str:
        return f"https://{host}:{self.port}"

    async def _serve(self) -> None:
        self._loop, self._stop = asyncio.get_running_loop(), asyncio.Event()
        async with serve(
            self._handler,
            "127.0.0.1",
            0,
            ssl=self.ctx,
            process_request=self._process_request,
            compression=None,
            close_timeout=0.5,
            logger=QUIET,
        ) as server:
            self.port = server.sockets[0].getsockname()[1]
            self._up.set()
            await self._stop.wait()

    def _process_request(self, conn, request):
        self.requests.append({"path": request.path, "headers": dict(request.headers.raw_items())})
        return None

    async def _handler(self, ws: ServerConnection) -> None:
        self.connections += 1
        try:
            first = await ws.recv()
            self.received.append(json.loads(first))
            await ws.send(
                json.dumps(
                    {
                        "type": "ready",
                        "play_rate": 24000,
                        "voice": "v1",
                        "version": "1.19.0",
                        "features": SIX,
                        "llm_local": True,
                    }
                )
            )
            await ws.wait_closed()
        except ConnectionClosed:
            pass


@pytest.fixture()
def serving(tmp_path):
    made: list[TlsServer] = []

    def make(cert_pem: str, key_pem: str) -> TlsServer:
        srv = TlsServer(cert_pem, key_pem, tmp_path).__enter__()
        made.append(srv)
        return srv

    yield make
    for srv in made:
        srv.__exit__(None, None, None)


def vroute(base_url: str, certificate: str = "", *, keyed: bool = False) -> LLMRoute:
    return LLMRoute(
        name="vs",
        base_url=base_url,
        model="m",
        kind="realtime",
        protocol="voice_service",
        locality="local",
        api_key="${secret:vs_key}" if keyed else "none",
        certificate=certificate,
    )


def client(r: LLMRoute, *, keyed: bool = False) -> RealtimeClient:
    return RealtimeClient(
        r, settings(), DirectSession(), on_event=lambda _e: None,
        auth_headers=bearer if keyed else dict,
    )  # fmt: skip


def assert_untouched(srv: TlsServer) -> None:
    time.sleep(0.2)  # a late request would show by now
    assert srv.requests == [] and srv.connections == 0 and srv.received == []


# --------------------------------------------------------------------------- trusted


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
def test_the_stored_certificate_connects_by_address_and_by_name(serving, host, caplog):
    caplog.set_level(logging.DEBUG)
    cert, key = make_cert()
    srv = serving(cert, key)
    c = client(vroute(srv.url(host), cert, keyed=True), keyed=True)
    try:
        assert c.connect(UPDATE) is True and c.reason is None
        snap = c.snapshot()
        shown = caplog.text + repr(c) + repr(c.route) + json.dumps(snap)
    finally:
        c.close()
    assert wait_until(lambda: len(srv.requests) == 1)
    assert srv.requests[0]["path"] == "/v1/live"
    assert srv.received and srv.received[0]["type"] == "hello"  # type: ignore[index]
    assert snap["tls"]["fingerprint"] == fingerprint_of(cert)
    assert not leaks(shown, cert) and KEY not in shown


def test_the_fingerprint_is_none_without_a_certificate_and_set_before_any_connect():
    cert, _key = make_cert()
    with_cert = client(vroute("https://127.0.0.1:9", cert))
    without = client(vroute("https://127.0.0.1:9"))
    try:
        fp = with_cert.snapshot()["tls"]["fingerprint"]
        assert fp == fingerprint_of(cert)
        assert fp == fp.upper() and fp.count(":") == 31 and len(fp) == 95
        assert without.snapshot()["tls"]["fingerprint"] is None
        assert not leaks(json.dumps(with_cert.snapshot()) + repr(with_cert), cert)
    finally:
        with_cert.close()
        without.close()


def test_an_empty_certificate_trusts_the_systems_certificates(serving, monkeypatch):
    cert, key = make_cert()
    srv = serving(cert, key)
    monkeypatch.setenv("SSL_CERT_FILE", str(srv.cert_file))
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    c = client(vroute(srv.url("127.0.0.1")))
    try:
        assert c.connect(UPDATE) is True
    finally:
        c.close()


# --------------------------------------------------------------------------- refused


def refused_case(srv: TlsServer, stored: str, host: str = "127.0.0.1", *, keyed=False):
    c = client(vroute(srv.url(host), stored, keyed=keyed), keyed=keyed)
    try:
        assert c.connect(UPDATE) is False
        reason, snap = c.reason, c.snapshot()
    finally:
        c.close()
    assert reason == "certificate_refused"
    assert snap["reason"] == "certificate_refused"
    assert snap["failures"].get("certificate_refused") == 1
    assert_untouched(srv)
    return snap


def test_another_certificate_with_the_same_names_is_refused(serving):
    stored, _ = make_cert()
    served, served_key = make_cert()  # same names, other key
    srv = serving(served, served_key)
    refused_case(srv, stored, keyed=True)


def test_the_right_certificate_on_an_address_it_does_not_name_is_refused(serving):
    cert, key = make_cert(dns=("voice.example.test",), ips=())
    srv = serving(cert, key)
    refused_case(srv, cert, host="127.0.0.1", keyed=True)


def test_an_expired_certificate_is_refused_even_when_stored(serving):
    cert, key = make_cert(
        not_before=datetime.datetime(2000, 1, 1, tzinfo=UTC),
        not_after=datetime.datetime(2001, 1, 1, tzinfo=UTC),
    )
    srv = serving(cert, key)
    refused_case(srv, cert, keyed=True)


def test_a_self_made_certificate_without_a_stored_one_is_refused(serving, caplog):
    caplog.set_level(logging.DEBUG)
    cert, key = make_cert()
    srv = serving(cert, key)
    snap = refused_case(srv, "", keyed=True)
    assert snap["tls"]["fingerprint"] is None
    assert KEY not in caplog.text and not leaks(caplog.text, cert)


def test_a_refusal_leaves_the_stored_certificate_out_of_every_report(serving, caplog):
    caplog.set_level(logging.DEBUG)
    stored, _ = make_cert()
    served, served_key = make_cert()
    srv = serving(served, served_key)
    c = client(vroute(srv.url("127.0.0.1"), stored))
    try:
        assert c.connect(UPDATE) is False
        shown = caplog.text + repr(c) + json.dumps(c.snapshot())
    finally:
        c.close()
    assert not leaks(shown, stored) and not leaks(shown, served)


def test_the_client_never_falls_back_to_unchecked_after_a_refusal(serving):
    stored, _ = make_cert()
    served, served_key = make_cert()
    srv = serving(served, served_key)
    c = client(vroute(srv.url("127.0.0.1"), stored))
    try:
        for _ in range(2):  # a second try is refused the same way
            assert c.connect(UPDATE, fallback=UPDATE, reopen=UPDATE) is False
            assert c.reason == "certificate_refused"
    finally:
        c.close()
    assert_untouched(srv)


# --------------------------------------------------------------------------- other protocols


def test_another_protocol_keeps_its_reason_on_a_certificate_failure(serving):
    cert, key = make_cert()
    srv = serving(cert, key)
    r = route(srv.url("127.0.0.1"), locality="local")  # openai_realtime
    c = RealtimeClient(r, settings(), DirectSession(), on_event=lambda _e: None, auth_headers=dict)
    try:
        assert c.connect(UPDATE) is False
        assert c.reason == "connect_failed"
    finally:
        c.close()
    assert_untouched(srv)
