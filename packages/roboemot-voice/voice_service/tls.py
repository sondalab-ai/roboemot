"""HTTPS with a certificate made on this computer, signed by itself.

Browsers warn about it once, because nobody vouches for it. It still encrypts, and it is what lets a page on
another device use the microphone. Made once and kept, so a browser that trusts it keeps trusting it. It is made
again when this computer gets a new address or the certificate nears its end."""

import datetime
import hashlib
import ipaddress
import logging
import os
import socket
import ssl
from pathlib import Path

log = logging.getLogger(__name__)

DAYS = 825  # the longest that Apple devices accept
RENEW_DAYS = 30
WILDCARD = ("0.0.0.0", "::", "")


def _lan() -> list[str]:
    """This computer's addresses. Connecting a UDP socket sends nothing."""
    found = set()
    try:
        found |= {info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None)}
    except OSError:
        pass
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            found.add(s.getsockname()[0])
        except OSError:
            pass
    return sorted(found)


def wanted(host: str) -> tuple[set[str], set]:
    """(names, addresses) the certificate must cover, to be opened by any of them."""
    name = socket.gethostname().lower()
    names = {"localhost", name, f"{name}.local"}
    addresses = {ipaddress.ip_address("127.0.0.1"), ipaddress.ip_address("::1")}
    # Only IPv4 from the network: IPv6 addresses are often temporary, and would make a new certificate every day.
    for text, found in [*((text, True) for text in _lan()), (host, False)]:
        try:
            address = ipaddress.ip_address(text.split("%")[0])
        except ValueError:
            if text not in WILDCARD:
                names.add(text.lower())
            continue
        if not (address.is_unspecified or address.is_link_local or (found and address.version == 6)):
            addresses.add(address)
    return names, addresses


def _fits(cert: Path, names: set[str], addresses: set) -> bool:
    from cryptography import x509
    try:
        c = x509.load_pem_x509_certificate(cert.read_bytes())
        covered = c.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except (OSError, ValueError, x509.ExtensionNotFound):
        return False
    soon = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=RENEW_DAYS)
    return (c.not_valid_after_utc > soon and names <= set(covered.get_values_for_type(x509.DNSName))
            and addresses <= set(covered.get_values_for_type(x509.IPAddress)))


def _make(cert: Path, key: Path, names: set[str], addresses: set):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    secret = ec.generate_private_key(ec.SECP256R1())
    who = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"roboemot-extra on {socket.gethostname()}"[:64])])
    now = datetime.datetime.now(datetime.timezone.utc)
    made = (x509.CertificateBuilder().subject_name(who).issuer_name(who).public_key(secret.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5)).not_valid_after(now + datetime.timedelta(days=DAYS))
            .add_extension(x509.SubjectAlternativeName([*map(x509.DNSName, sorted(names)),
                                                        *map(x509.IPAddress, sorted(addresses, key=str))]), critical=False)
            # Not a certificate authority: Firefox refuses one that serves a site itself.
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, key_encipherment=False, content_commitment=False,
                                         data_encipherment=False, key_agreement=False, key_cert_sign=False,
                                         crl_sign=False, encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .sign(secret, hashes.SHA256()))
    cert.parent.mkdir(parents=True, exist_ok=True)
    # Written next to its place and then moved there, so a half-written pair is never used.
    part = key.with_suffix(".part")
    part.unlink(missing_ok=True)
    with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
        out.write(secret.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                       serialization.NoEncryption()))
    os.replace(part, key)
    cert.with_suffix(".part").write_bytes(made.public_bytes(serialization.Encoding.PEM))
    os.replace(cert.with_suffix(".part"), cert)


def fingerprint(cert: str | Path) -> str:
    """SHA-256 of the certificate, as browsers show it."""
    digest = hashlib.sha256(ssl.PEM_cert_to_DER_cert(Path(cert).read_text("ascii"))).hexdigest().upper()
    return ":".join(digest[i:i + 2] for i in range(0, len(digest), 2))


def ensure(folder: str | Path, host: str) -> tuple[str, str]:
    """(certificate, key) files, made or renewed when needed."""
    cert, key = Path(folder) / "cert.pem", Path(folder) / "key.pem"
    names, addresses = wanted(host)
    if not (key.exists() and _fits(cert, names, addresses)):
        _make(cert, key, names, addresses)
        log.info("made a new self-signed certificate for %s", ", ".join([*sorted(names), *map(str, sorted(addresses, key=str))]))
    return str(cert), str(key)
