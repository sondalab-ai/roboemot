Fixture certificate and key of the core tests (CDR-0037)

voice-service-cert.pem and voice-service-key.pem are a self-signed certificate (not a CA) and its
private key, made by make_certificates.py in this folder with the Python package cryptography (no
openssl program), the same shape and extension (.pem) as voice_service/tls.py makes: an EC P-256
key, localhost, 127.0.0.1 and ::1 as subject alternative names, valid from 2020-01-01 to
2100-12-31.

The key protects nothing: it is public test data, never used for a real service. A new pair:
python packages/roboemot-core/tests/fixtures/make_certificates.py --again
tests/conftest.py makes the pair when a file is missing.
