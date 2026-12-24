"""The ``certificate`` field of a ``voice_service`` route (CDR-0037): its validation, the admin
approval of a change on a keyed route, the new ``certificate_refused`` reason with its texts, the
web UI that keeps and hides it, and the fixture certificates of the core tests.

The certificates here are made on the fly with ``cryptography`` (the same shape as
``voice_service/tls.py`` makes: self-signed, not a CA, names and addresses as alternative names)."""

from __future__ import annotations

import datetime
import ipaddress
import ssl
from pathlib import Path

import pytest
from roboemot import diag
from roboemot.config.schema import LLMRoute, RoboEmotConfig
from roboemot.config.stack import ConfigStack, secret_violations
from roboemot.webui.settings import SettingsEditor
from roboemot.webui.strings import STRINGS
from test_webui_settings import FILE

UTC = datetime.UTC
FIXTURES = Path(__file__).parent / "fixtures"


def make_cert(
    *,
    dns: tuple[str, ...] = ("localhost",),
    ips: tuple[str, ...] = ("127.0.0.1",),
    not_before: datetime.datetime = datetime.datetime(2020, 1, 1, tzinfo=UTC),
    not_after: datetime.datetime = datetime.datetime(2100, 1, 1, tzinfo=UTC),
) -> tuple[str, str]:
    """(certificate PEM, private key PEM) of a self-signed, non-CA certificate."""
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
    cert_pem = made.public_bytes(serialization.Encoding.PEM).decode("ascii")
    key_pem = secret.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode("ascii")
    return cert_pem, key_pem


def body_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if len(ln) >= 40 and not ln.startswith("-----")]


def leaks(shown: str, *texts: str) -> bool:
    return "BEGIN CERTIFICATE" in shown or any(
        ln in shown for text in texts for ln in body_lines(text)
    )


CERT, KEY = make_cert()
OTHER, _OTHER_KEY = make_cert()


def vroute(**kw: object) -> LLMRoute:
    values: dict[str, object] = {
        "name": "vs",
        "base_url": "https://voice.example.com",
        "model": "m",
        "kind": "realtime",
        "protocol": "voice_service",
        "api_key": "none",
        "locality": "cloud",
    }
    values.update(kw)
    return LLMRoute(**values)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- the field


def test_the_certificate_defaults_to_empty_and_a_good_one_is_accepted():
    assert vroute().certificate == ""
    assert vroute(certificate=CERT).certificate == CERT
    assert vroute(certificate=CERT.strip()).certificate.strip() == CERT.strip()


def test_a_certificate_with_names_and_addresses_in_one_pem_loads_in_ssl():
    # the fixture itself must be what ssl can load, or the tests below prove nothing
    ssl.create_default_context().load_verify_locations(cadata=CERT)


@pytest.mark.parametrize(
    "kw",
    [
        {"protocol": "openai_realtime"},
        {"protocol": "gemini_live", "base_url": "wss://gemini.example.com/ws"},
        {"kind": "chat", "protocol": "openai_realtime"},
        {"base_url": "http://voice.example.com"},
        {"base_url": "http://127.0.0.1:8080"},
    ],
)
def test_a_certificate_is_only_for_voice_service_over_https(kw):
    assert vroute(**kw).certificate == ""  # the same route without a certificate is fine
    with pytest.raises(ValueError) as exc:
        vroute(certificate=CERT, **kw)
    assert not leaks(str(exc.value), CERT)


def test_a_certificate_must_be_exactly_one_loadable_certificate():
    broken = (
        "-----BEGIN CERTIFICATE-----\nAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\n"
        "-----END CERTIFICATE-----\n"
    )
    bad = {
        "two": CERT + OTHER,
        "garbage": "this is not a certificate " * 4,
        "undecodable": broken,
        "key_only": KEY,
        "with_key": CERT + KEY,
        "key_first": KEY + CERT,
        "trailing_text": CERT + "and some more words that are not PEM at all\n",
        "no_end": CERT.split("-----END")[0],
    }
    for name, text in bad.items():
        with pytest.raises(ValueError) as exc:
            vroute(certificate=text)
        shown = str(exc.value)
        assert not leaks(shown, CERT, KEY, OTHER, text), name


def test_a_text_with_a_private_key_is_refused_and_never_echoed():
    with pytest.raises(ValueError) as exc:
        vroute(certificate=CERT + KEY)
    shown = str(exc.value)
    assert "PRIVATE KEY" not in shown and not leaks(shown, KEY, CERT)


def test_a_certificate_has_a_maximum_length():
    names = tuple(f"n{i:05d}.example.test" for i in range(6000))
    huge, _ = make_cert(dns=names)
    assert len(huge) > 100_000
    ssl.create_default_context().load_verify_locations(cadata=huge)  # a real certificate
    with pytest.raises(ValueError) as exc:
        vroute(certificate=huge)
    assert not leaks(str(exc.value), huge)


def test_no_repr_or_str_of_a_route_or_config_holds_the_certificate():
    route = vroute(certificate=CERT)
    cfg = RoboEmotConfig(llm_routes=[route])
    for shown in (repr(route), str(route), repr(cfg), str(cfg), repr([route])):
        assert not leaks(shown, CERT)


# --------------------------------------------------------------------------- the approval


def keyed(**kw: object) -> RoboEmotConfig:
    return RoboEmotConfig(llm_routes=[vroute(api_key="${secret:vs_key}", **kw)])


def test_the_same_certificate_needs_nothing_and_a_route_without_one_reads_as_before():
    assert secret_violations(keyed(certificate=CERT), keyed(certificate=CERT)) == []
    assert secret_violations(keyed(), keyed()) == []
    moved = RoboEmotConfig(
        llm_routes=[vroute(api_key="${secret:vs_key}", base_url="https://x.example.com")]
    )
    (violation,) = secret_violations(keyed(), moved)
    assert violation.approved == "https://voice.example.com ${secret:vs_key} realtime voice_service"
    assert violation.candidate == "https://x.example.com ${secret:vs_key} realtime voice_service"


@pytest.mark.parametrize(
    ("approved", "candidate"),
    [
        ("", CERT),  # added
        (CERT, ""),  # removed
        (CERT, OTHER),  # changed
    ],
)
def test_a_certificate_change_on_a_keyed_route_needs_the_admin(approved, candidate):
    (violation,) = secret_violations(
        keyed(certificate=approved), keyed(certificate=candidate)
    )
    assert violation.kind == "admin" and violation.check == "secret"
    assert violation.path == "llm_routes.vs.api_key"
    assert violation.approved != violation.candidate
    assert not leaks(str(violation), CERT, OTHER)


def test_each_certificate_has_its_own_approval_key():
    (added_a,) = secret_violations(keyed(), keyed(certificate=CERT))
    (added_b,) = secret_violations(keyed(), keyed(certificate=OTHER))
    assert added_a.candidate != added_b.candidate
    (removed,) = secret_violations(keyed(certificate=CERT), keyed())
    assert removed.candidate == "https://voice.example.com ${secret:vs_key} realtime voice_service"
    assert removed.approved != removed.candidate


def test_a_route_without_a_key_needs_no_approval_for_its_certificate():
    plain = RoboEmotConfig(llm_routes=[vroute()])
    with_cert = RoboEmotConfig(llm_routes=[vroute(certificate=CERT)])
    assert secret_violations(plain, with_cert) == []
    assert secret_violations(with_cert, plain) == []


# --------------------------------------------------------------------------- reasons and texts


def test_certificate_refused_is_in_the_reason_list_and_both_languages():
    assert "certificate_refused" in diag.ROUTE_REASONS
    en, it = STRINGS["en"], STRINGS["it"]
    assert en.get("live_code_certificate_refused") and it.get("live_code_certificate_refused")
    assert en["live_code_certificate_refused"] != it["live_code_certificate_refused"]
    assert "certificate" in en["live_code_certificate_refused"].lower()
    assert "certificat" in it["live_code_certificate_refused"].lower()


# --------------------------------------------------------------------------- web UI


def make_stack(tmp_path):
    route = {
        "name": "vs",
        "base_url": "https://voice.example.com",
        "model": "m",
        "kind": "realtime",
        "protocol": "voice_service",
        "locality": "cloud",
        "certificate": CERT,
    }
    return ConfigStack(
        app={"webui": {"bind": "127.0.0.1", "port": 0}, "llm_routes": [route]},
        audit_path=tmp_path / "audit.jsonl",
    )


def stored(stack) -> LLMRoute:
    return next(r for r in stack.effective().llm_routes if r.name == "vs")


def test_a_web_ui_edit_of_another_field_keeps_the_certificate(tmp_path):
    stack = make_stack(tmp_path)
    editor = SettingsEditor(stack, store=tmp_path / FILE)
    assert stored(stack).certificate.strip() == CERT.strip()
    assert editor.change("llm_routes.vs.model", "m2")["changed"]
    route = stored(stack)
    assert route.model == "m2" and route.certificate.strip() == CERT.strip()
    assert editor.change("llm_routes.vs.voice", "v9")["changed"]
    assert stored(stack).certificate.strip() == CERT.strip()


def test_no_settings_list_shows_the_certificate_text(tmp_path):
    import json

    stack = make_stack(tmp_path)
    editor = SettingsEditor(stack, store=tmp_path / FILE)
    for rows in (editor._catalogue(), editor._catalogue(reveal_private=True), editor.fields()):
        assert not leaks(json.dumps(rows, default=str), CERT)
    editor.change("llm_routes.vs.model", "m2")
    assert not leaks(json.dumps(editor.fields(), default=str), CERT)


# --------------------------------------------------------------------------- fixtures


def test_the_fixture_certificates_are_valid_until_2100_and_the_keys_are_explained():
    from cryptography import x509

    assert FIXTURES.is_dir()
    pems = sorted(FIXTURES.glob("*.pem"))
    certs = [p for p in pems if "BEGIN CERTIFICATE" in p.read_text("ascii")]
    keys = [p for p in pems if "PRIVATE KEY" in p.read_text("ascii")]
    assert certs and keys
    for path in certs:
        text = path.read_text("ascii")
        loaded = x509.load_pem_x509_certificate(text.encode("ascii"))
        assert loaded.not_valid_after_utc.year >= 2100, path.name
        ssl.create_default_context().load_verify_locations(cadata=text)
    notes = [p for p in FIXTURES.glob("*.txt") if p.stat().st_size > 0]
    assert notes, "a short text file says how the fixtures were made"
    assert all(p.stat().st_size < 4000 for p in notes)
