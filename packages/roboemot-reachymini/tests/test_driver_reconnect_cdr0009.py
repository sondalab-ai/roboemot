"""CDR-0009: on SDK 1.16+ the driver keeps the SDK's own self-reconnecting websocket client."""

from __future__ import annotations

import sys
import time
import types

import pytest
from roboemot_reachymini import ReachyMiniDriver
from roboemot_reachymini import sdk as sdk_module
from test_driver import FakeClient, FakeMini


class SelfHealingClient(FakeClient):
    """Dead for the first ``dead_reads`` reads of ``_is_alive``, then alive (SDK 1.16 reconnect)."""

    def __init__(self, dead_reads: int) -> None:
        super().__init__()
        self._dead_reads = dead_reads

    @property
    def _is_alive(self) -> bool:
        if self._dead_reads > 0:
            self._dead_reads -= 1
            return False
        return True

    @_is_alive.setter
    def _is_alive(self, value: bool) -> None:  # FakeClient.__init__ assigns it
        pass


class DeadClient(FakeClient):
    @property
    def _is_alive(self) -> bool:
        return False

    @_is_alive.setter
    def _is_alive(self, value: bool) -> None:
        pass


class YawMini(FakeMini):
    def __init__(self, client: FakeClient) -> None:
        super().__init__()
        self.client = client
        self.yaw_calls: list[bool] = []

    def set_automatic_body_yaw(self, enabled: bool) -> None:
        self.yaw_calls.append(enabled)
        super().set_automatic_body_yaw(enabled)


@pytest.fixture
def ws_factory(monkeypatch):
    """A fake ``reachy_mini.io.ws_client`` whose WSClient records each construction."""
    made: list[FakeClient] = []

    def factory(host, port):
        made.append(FakeClient(host, port))
        return made[-1]

    module = types.ModuleType("reachy_mini.io.ws_client")
    module.WSClient = factory  # type: ignore[attr-defined]
    for name in ("reachy_mini", "reachy_mini.io"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "reachy_mini.io.ws_client", module)
    return made


def test_sdk_1_16_keeps_the_client_and_turns_body_yaw_off(monkeypatch, ws_factory):
    monkeypatch.setattr(sdk_module, "version", lambda name: "1.16.0")
    client = SelfHealingClient(dead_reads=3)
    mini = YawMini(client)
    driver = ReachyMiniDriver(mini)
    mini.yaw_calls.clear()
    mini.auto_body_yaw = True  # the restarted daemon is back to its default
    driver.reconnect(2.0)
    assert ws_factory == []
    assert mini.client is client and not client.disconnected
    assert mini.yaw_calls == [False] and not mini.auto_body_yaw


def test_sdk_1_16_swaps_the_client_when_it_stays_silent(monkeypatch, ws_factory):
    """A daemon backend restart leaves the SDK socket open but silent, so the SDK never
    reconnects (1.16 ``WSServer.stop`` clears its clients without closing them)."""
    monkeypatch.setattr(sdk_module, "version", lambda name: "1.16.0")
    old = DeadClient()
    mini = YawMini(old)
    driver = ReachyMiniDriver(mini)
    mini.yaw_calls.clear()
    mini.auto_body_yaw = True
    start = time.monotonic()
    driver.reconnect(0.3)
    elapsed = time.monotonic() - start
    assert 0.25 <= elapsed < 5.0
    assert len(ws_factory) == 1 and mini.client is ws_factory[0]
    assert old.disconnected
    assert mini.yaw_calls == [False] and not mini.auto_body_yaw


def test_sdk_1_16_failed_swap_keeps_the_old_client(monkeypatch):
    monkeypatch.setattr(sdk_module, "version", lambda name: "1.16.0")
    made: list[FakeClient] = []

    def factory(host, port):
        made.append(FakeClient(host, port))
        made[-1].fail_connect = True
        return made[-1]

    module = types.ModuleType("reachy_mini.io.ws_client")
    module.WSClient = factory  # type: ignore[attr-defined]
    for name in ("reachy_mini", "reachy_mini.io"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "reachy_mini.io.ws_client", module)
    old = DeadClient()
    mini = YawMini(old)
    driver = ReachyMiniDriver(mini)
    mini.yaw_calls.clear()
    with pytest.raises(TimeoutError):
        driver.reconnect(0.1)
    assert mini.client is old and not old.disconnected
    assert len(made) == 1 and made[0].disconnected
    assert mini.yaw_calls == []


def test_older_sdk_still_swaps_the_client(monkeypatch, ws_factory):
    monkeypatch.setattr(sdk_module, "version", lambda name: "1.15.2")
    mini = YawMini(FakeClient())
    old = mini.client
    driver = ReachyMiniDriver(mini)
    mini.auto_body_yaw = True
    driver.reconnect(0.5)
    assert len(ws_factory) == 1 and mini.client is ws_factory[0]
    assert old.disconnected and not mini.auto_body_yaw


def test_tested_sdk_is_1_16():
    assert sdk_module.TESTED_SDK == "1.16"
    assert sdk_module.newer_than_tested("1.16.0") is False
    assert sdk_module.newer_than_tested("1.17.0") is True


def test_state_getters_are_unchanged():
    mini = FakeMini()
    driver = ReachyMiniDriver(mini)
    state = driver.read_state()
    assert state["body_yaw"] == pytest.approx(0.1)
    first = driver.state_seq()
    mini.client._last_head_pose, mini.client._last_joint_positions = object(), object()
    assert driver.state_seq() == first + 1
    assert driver.motors_enabled() is None
    assert driver.robot_name() is None
