"""CDR-0012: the reconnect version check moves into sdk.py; behavior stays as it was."""

from __future__ import annotations

import time
from importlib.metadata import PackageNotFoundError

import pytest
from roboemot_reachymini import ReachyMiniDriver
from roboemot_reachymini import sdk as sdk_module
from test_driver_reconnect_cdr0009 import DeadClient, SelfHealingClient, YawMini, ws_factory  # noqa: F401
from test_driver import FakeClient


def _not_installed(name):
    raise PackageNotFoundError(name)


def test_no_installed_sdk_swaps_at_once_without_waiting(monkeypatch, ws_factory):  # noqa: F811
    monkeypatch.setattr(sdk_module, "version", _not_installed)
    old = DeadClient()
    mini = YawMini(old)
    driver = ReachyMiniDriver(mini)
    start = time.monotonic()
    driver.reconnect(3.0)
    assert time.monotonic() - start < 1.5
    assert len(ws_factory) == 1 and mini.client is ws_factory[0]
    assert old.disconnected


def test_sdk_1_12_is_not_self_reconnecting(monkeypatch, ws_factory):  # noqa: F811
    monkeypatch.setattr(sdk_module, "version", lambda name: "1.12.0")
    client = SelfHealingClient(dead_reads=3)
    mini = YawMini(client)
    driver = ReachyMiniDriver(mini)
    driver.reconnect(2.0)
    assert len(ws_factory) == 1 and mini.client is ws_factory[0]
    assert client.disconnected


@pytest.mark.parametrize("installed", ["1.16.0", "1.17.0"])
def test_sdk_1_16_and_newer_keep_the_self_healing_client(monkeypatch, ws_factory, installed):  # noqa: F811
    monkeypatch.setattr(sdk_module, "version", lambda name: installed)
    client = SelfHealingClient(dead_reads=3)
    mini = YawMini(client)
    driver = ReachyMiniDriver(mini)
    mini.auto_body_yaw = True
    driver.reconnect(2.0)
    assert ws_factory == []
    assert mini.client is client and not client.disconnected
    assert not mini.auto_body_yaw


def test_existing_sdk_helpers_unchanged():
    sdk_module.require_sdk("1.12.0")
    sdk_module.require_sdk("1.16.2")
    with pytest.raises(RuntimeError, match="older than 1.12"):
        sdk_module.require_sdk("1.11.9")
    with pytest.raises(RuntimeError, match="not installed"):
        sdk_module.require_sdk(None)
    assert sdk_module.newer_than_tested(None) is False
    assert sdk_module.newer_than_tested("1.16.9") is False
    assert sdk_module.newer_than_tested("1.17.0") is True


def test_installed_version_returns_none_when_missing(monkeypatch):
    monkeypatch.setattr(sdk_module, "version", _not_installed)
    assert sdk_module.installed_version() is None
    monkeypatch.setattr(sdk_module, "version", lambda name: "1.16.0")
    assert sdk_module.installed_version() == "1.16.0"


def test_unused_import_guard():
    assert FakeClient is not None
