"""Self-signed test certificates made with the standard library only (CDR-0037).

The core tests have neither ``cryptography`` nor the ``openssl`` program. This module makes the
same shape as ``voice_service/tls.py`` makes (self-signed, not a CA, names and addresses as
subject alternative names, digital signature and server authentication only), with an RSA-2048
key instead of EC P-256, signed with SHA-256 (PKCS #1 v1.5). The keys protect nothing: they are
test data only."""

from __future__ import annotations

import datetime
import hashlib
import ipaddress
import secrets
import ssl
import textwrap
from base64 import b64encode

UTC = datetime.UTC
E = 65537
SMALL_PRIMES = [p for p in range(3, 2000) if all(p % d for d in range(2, int(p**0.5) + 1))]
SHA256_RSA = "1.2.840.113549.1.1.11"
RSA = "1.2.840.113549.1.1.1"
SHA256_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")


# --------------------------------------------------------------------------- DER


def _length(n: int) -> bytes:
    if n < 0x80:
        return bytes([n])
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(raw)]) + raw


def _tlv(tag: int, body: bytes) -> bytes:
    return bytes([tag]) + _length(len(body)) + body


def _seq(*parts: bytes) -> bytes:
    return _tlv(0x30, b"".join(parts))


def _int(n: int) -> bytes:
    return _tlv(0x02, n.to_bytes(n.bit_length() // 8 + 1, "big"))


def _oid(dotted: str) -> bytes:
    first, second, *rest = map(int, dotted.split("."))
    out = bytearray([40 * first + second])
    for v in rest:
        chunk = [v & 0x7F]
        v >>= 7
        while v:
            chunk.append(0x80 | (v & 0x7F))
            v >>= 7
        out.extend(reversed(chunk))
    return _tlv(0x06, bytes(out))


def _bits(raw: bytes) -> bytes:
    return _tlv(0x03, b"\x00" + raw)


def _octets(raw: bytes) -> bytes:
    return _tlv(0x04, raw)


def _time(when: datetime.datetime) -> bytes:
    when = when.astimezone(UTC)
    if 1950 <= when.year < 2050:  # RFC 5280: UTCTime until 2049, then GeneralizedTime
        return _tlv(0x17, when.strftime("%y%m%d%H%M%SZ").encode("ascii"))
    return _tlv(0x18, when.strftime("%Y%m%d%H%M%SZ").encode("ascii"))


def _name(common_name: str) -> bytes:
    cn = _seq(_oid("2.5.4.3"), _tlv(0x0C, common_name.encode("utf-8")))
    return _seq(_tlv(0x31, cn))


def _extension(oid: str, value: bytes, *, critical: bool = False) -> bytes:
    return _seq(_oid(oid), *([b"\x01\x01\xff"] if critical else []), _octets(value))


def _pem(label: str, der: bytes) -> str:
    body = "\n".join(textwrap.wrap(b64encode(der).decode("ascii"), 64))
    return f"-----BEGIN {label}-----\n{body}\n-----END {label}-----\n"


# --------------------------------------------------------------------------- RSA


def _probably_prime(n: int, rounds: int = 24) -> bool:
    for p in SMALL_PRIMES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for _ in range(rounds):
        x = pow(secrets.randbelow(n - 3) + 2, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _prime(bits: int) -> int:
    while True:
        n = secrets.randbits(bits) | (3 << (bits - 2)) | 1  # top two bits: p * q has 2 * bits
        if (n - 1) % E and _probably_prime(n):
            return n


def _rsa_key(bits: int = 2048) -> tuple[int, int, int, int]:
    """(n, d, p, q) of a new key with the public exponent ``E``."""
    while True:
        p, q = _prime(bits // 2), _prime(bits // 2)
        if p != q:
            n = p * q
            return n, pow(E, -1, (p - 1) * (q - 1)), p, q


def _sign(message: bytes, n: int, d: int) -> bytes:
    size = (n.bit_length() + 7) // 8
    t = SHA256_DIGEST_INFO + hashlib.sha256(message).digest()
    padded = b"\x00\x01" + b"\xff" * (size - len(t) - 3) + b"\x00" + t
    return pow(int.from_bytes(padded, "big"), d, n).to_bytes(size, "big")


# --------------------------------------------------------------------------- the certificate


def make_cert(
    *,
    dns: tuple[str, ...] = ("localhost",),
    ips: tuple[str, ...] = ("127.0.0.1", "::1"),
    not_before: datetime.datetime = datetime.datetime(2020, 1, 1, tzinfo=UTC),
    not_after: datetime.datetime = datetime.datetime(2100, 1, 1, tzinfo=UTC),
    common_name: str = "roboemot-extra on test",
) -> tuple[str, str]:
    """(certificate PEM, PKCS #8 private key PEM) of a new self-signed, non-CA certificate."""
    n, d, p, q = _rsa_key()
    public = _seq(_int(n), _int(E))
    key_id = hashlib.sha1(public).digest()
    names = [_tlv(0x82, name.encode("ascii")) for name in dns]
    names += [_tlv(0x87, ipaddress.ip_address(ip).packed) for ip in ips]
    extensions = [
        _extension("2.5.29.17", _seq(*names)),  # subject alternative names
        _extension("2.5.29.19", _seq(), critical=True),  # basic constraints: not a CA
        _extension("2.5.29.15", _tlv(0x03, b"\x07\x80"), critical=True),  # digital signature
        _extension("2.5.29.37", _seq(_oid("1.3.6.1.5.5.7.3.1"))),  # server authentication
        _extension("2.5.29.14", _octets(key_id)),  # subject key identifier
        _extension("2.5.29.35", _seq(_tlv(0x80, key_id))),  # authority key identifier
    ]
    algorithm = _seq(_oid(SHA256_RSA), b"\x05\x00")
    who = _name(common_name)
    tbs = _seq(
        _tlv(0xA0, _int(2)),  # version 3
        _int(secrets.randbits(120) | 1 << 119),
        algorithm,
        who,
        _seq(_time(not_before), _time(not_after)),
        who,
        _seq(_seq(_oid(RSA), b"\x05\x00"), _bits(public)),
        _tlv(0xA3, _seq(*extensions)),
    )
    cert = _seq(tbs, algorithm, _bits(_sign(tbs, n, d)))
    private = _seq(
        *map(_int, (0, n, E, d, p, q, d % (p - 1), d % (q - 1), pow(q, -1, p)))
    )
    key = _seq(_int(0), _seq(_oid(RSA), b"\x05\x00"), _octets(private))
    return _pem("CERTIFICATE", cert), _pem("PRIVATE KEY", key)


# --------------------------------------------------------------------------- reading


def _read(der: bytes, at: int = 0) -> tuple[int, bytes, int]:
    """(tag, body, the offset after it) of the DER element at ``at``."""
    tag, first = der[at], der[at + 1]
    at += 2
    if first & 0x80:
        size = first & 0x7F
        length = int.from_bytes(der[at : at + size], "big")
        at += size
    else:
        length = first
    return tag, der[at : at + length], at + length


def _children(body: bytes) -> list[tuple[int, bytes]]:
    out, at = [], 0
    while at < len(body):
        tag, inner, at = _read(body, at)
        out.append((tag, inner))
    return out


def validity(pem: str) -> tuple[datetime.datetime, datetime.datetime]:
    """(not before, not after) of a PEM certificate."""
    _tag, cert, _end = _read(ssl.PEM_cert_to_DER_cert(pem))
    _tag, tbs = _children(cert)[0]
    fields = _children(tbs)
    if fields[0][0] == 0xA0:  # the version is there
        fields = fields[1:]
    dates = []
    for tag, raw in _children(fields[3][1]):
        text = raw.decode("ascii")
        shape = "%y%m%d%H%M%SZ" if tag == 0x17 else "%Y%m%d%H%M%SZ"
        dates.append(datetime.datetime.strptime(text, shape).replace(tzinfo=UTC))
    return dates[0], dates[1]
