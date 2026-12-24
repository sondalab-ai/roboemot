import importlib.util
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True, scope="session")
def fixture_certificates():
    """The fixture certificate and key (``fixtures/README-certificates.txt``) are made by
    ``fixtures/make_certificates.py`` when a file of the pair is missing (with ``cryptography``
    installed; without it the tests that need the pair fail on their own import)."""
    if importlib.util.find_spec("cryptography") is None:
        return
    spec = importlib.util.spec_from_file_location(
        "make_certificates", FIXTURES / "make_certificates.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ensure(FIXTURES)


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    """Nothing in the core tests may write into the real home folder (SPEC 12 Data)."""
    monkeypatch.setenv("ROBOEMOT_DATA_DIR", str(tmp_path / "roboemot-data"))
    monkeypatch.delenv("ROBOEMOT_MODELS_DIR", raising=False)


@pytest.fixture(autouse=True)
def fast_web_ui(monkeypatch):
    """Cheap web UI test servers: a short stop poll (``shutdown`` waits one poll interval) and
    a small scrypt cost. Production values stay in ``roboemot.webui``."""
    from roboemot.webui import auth, server

    monkeypatch.setattr(server, "SERVE_POLL_S", 0.01)
    monkeypatch.setattr(auth, "SCRYPT_N", 2**4)
