"""Makes the fixture certificate and key of the core tests (CDR-0037): self-signed, not a CA,
``localhost``, ``127.0.0.1`` and ``::1`` as subject alternative names, valid from 2020 to 2100,
the same shape and file extension as ``voice_service/tls.py`` makes. The key protects nothing.

Run ``python packages/roboemot-core/tests/fixtures/make_certificates.py`` to make them again;
``tests/conftest.py`` makes them when they are missing. Uses ``cryptography`` only (no
``openssl`` program)."""

from __future__ import annotations

import datetime
import ipaddress
import os
import sys
from pathlib import Path

CERT_FILE = "voice-service-cert.pem"
KEY_FILE = "voice-service-key.pem"
UTC = datetime.timezone.utc
NOT_BEFORE = datetime.datetime(2020, 1, 1, tzinfo=UTC)
NOT_AFTER = datetime.datetime(2100, 12, 31, tzinfo=UTC)
NAMES = ("localhost",)
ADDRESSES = ("127.0.0.1", "::1")


def make() -> tuple[str, str]:
    """(certificate PEM, key PEM) of a new pair."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    secret = ec.generate_private_key(ec.SECP256R1())
    who = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "roboemot-extra test fixture")])
    names = [
        *map(x509.DNSName, NAMES),
        *(x509.IPAddress(ipaddress.ip_address(a)) for a in ADDRESSES),
    ]
    made = (
        x509.CertificateBuilder()
        .subject_name(who)
        .issuer_name(who)
        .public_key(secret.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(NOT_BEFORE)
        .not_valid_after(NOT_AFTER)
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


def ensure(folder: Path, *, again: bool = False) -> bool:
    """Write the pair into ``folder`` when either file is missing (or ``again``); True when
    written. Each file is written beside its place and then moved there."""
    cert, key = folder / CERT_FILE, folder / KEY_FILE
    if not again and cert.is_file() and key.is_file():
        return False
    cert_pem, key_pem = make()
    for path, text in ((key, key_pem), (cert, cert_pem)):
        part = path.with_name(f".{path.name}.{os.getpid()}.part")
        part.write_text(text, encoding="ascii")
        os.replace(part, path)
    return True


if __name__ == "__main__":
    ensure(Path(__file__).parent, again="--again" in sys.argv[1:])
