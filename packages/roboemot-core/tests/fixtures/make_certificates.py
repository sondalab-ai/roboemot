"""Makes the fixture certificate and key of the core tests (CDR-0037): self-signed, not a CA,
``localhost``, ``127.0.0.1`` and ``::1`` as subject alternative names, valid from 2020 to 2100,
the same shape and file extension as ``voice_service/tls.py`` makes. The key protects nothing.

Run ``python packages/roboemot-core/tests/fixtures/make_certificates.py`` to make them again;
``tests/conftest.py`` makes them when they are missing. Uses the standard library only through
``tests/selfsigned.py`` (no ``cryptography``, no ``openssl`` program)."""

from __future__ import annotations

import datetime
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # tests/: selfsigned

import selfsigned  # noqa: E402

CERT_FILE = "voice-service-cert.pem"
KEY_FILE = "voice-service-key.pem"
UTC = datetime.UTC
NOT_BEFORE = datetime.datetime(2020, 1, 1, tzinfo=UTC)
NOT_AFTER = datetime.datetime(2100, 12, 31, tzinfo=UTC)
NAMES = ("localhost",)
ADDRESSES = ("127.0.0.1", "::1")


def make() -> tuple[str, str]:
    """(certificate PEM, key PEM) of a new pair."""
    return selfsigned.make_cert(
        dns=NAMES,
        ips=ADDRESSES,
        not_before=NOT_BEFORE,
        not_after=NOT_AFTER,
        common_name="roboemot-extra test fixture",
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
