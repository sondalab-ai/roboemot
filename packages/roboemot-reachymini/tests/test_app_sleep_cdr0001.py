"""CDR-0001: after a requested stop the app puts the robot to sleep itself.

The daemon is faked below ``httpx.HTTPTransport``, so any ``DaemonClient`` the app builds talks to
it and nothing reaches the network."""

from __future__ import annotations

import logging
import threading

import httpx
import pytest
from roboemot.motion import MotionLoop
from roboemot.runtime import assembly
from roboemot.world import WorldPlugin
from roboemot_reachymini import app as app_module
from roboemot_reachymini import daemon as daemon_module
from roboemot_reachymini import settings as settings_module
from test_app_perception import data, fake_mini, new_app, wait_for  # noqa: F401  (data: fixture)

SLEEP = ("POST", "/api/move/play/goto_sleep")
MOTORS = ("GET", "/api/motors/status")
RESTART = ("POST", "/api/apps/restart-current-app")
RUN_TIMEOUT_S = 60.0  # start and stop of a whole run; only a hang reaches it


class FakeDaemon:
    """The daemon's REST API on port 8000. After a sleep request the motors report enabled for
    ``polls_to_off`` more status reads, then disabled (``None``: they never turn off)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.mode = "enabled"
        self.polls_to_off: int | None = 2
        self.sleep_failure: str | None = None
        self.unreachable = False
        self.on_sleep = lambda: None
        self.on_restart = lambda: None
        self._left: int | None = None

    def count(self, call: tuple[str, str]) -> int:
        return self.calls.count(call)

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.port != daemon_module.DEFAULT_PORT:
            raise httpx.ConnectError("no network in tests", request=request)
        call = (request.method, request.url.path)
        self.calls.append(call)
        if self.unreachable:
            raise httpx.ConnectError("connection refused", request=request)
        if call == SLEEP:
            self.on_sleep()
            if self.sleep_failure == "unreachable":
                raise httpx.ConnectError("connection refused", request=request)
            if self.sleep_failure == "timeout":
                raise httpx.ReadTimeout("timed out", request=request)
            if self.sleep_failure == "http_error":
                return httpx.Response(500, json={"detail": "backend not running"})
            self._left = self.polls_to_off
            return httpx.Response(200, json={"uuid": "00000000-0000-0000-0000-000000000000"})
        if call == MOTORS:
            if self._left is not None:
                if self._left == 0:
                    self.mode = "disabled"
                else:
                    self._left -= 1
            return httpx.Response(200, json={"mode": self.mode})
        if call == RESTART:
            self.on_restart()
            raise httpx.RemoteProtocolError("server disconnected", request=request)
        return httpx.Response(200, json={})


@pytest.fixture
def robot_daemon(monkeypatch):
    fake = FakeDaemon()
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda _self, request: fake.handle(request)
    )
    return fake


def start(mini=None, stop: threading.Event | None = None):
    app, errors = new_app(), []
    stop = stop or threading.Event()
    mini = mini or fake_mini()

    def target():
        try:
            app.run(mini, stop)
        except Exception as exc:  # surfaced by the test
            errors.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return app, stop, thread, errors


def run_stopped(mini=None) -> list[Exception]:
    """One whole run with the stop already requested; the errors ``run`` raised."""
    stop = threading.Event()
    stop.set()
    _, _, thread, errors = start(mini, stop)
    thread.join(timeout=RUN_TIMEOUT_S)
    assert not thread.is_alive(), "run did not return"
    return errors


def sleep_logs(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name.startswith("roboemot_reachymini") and "sleep" in r.getMessage().lower()
    ]


def test_a_requested_stop_sleeps_the_robot_once_after_the_runtime_stopped(
    data,  # noqa: F811
    robot_daemon,
    monkeypatch,
):
    loops, returned, at_sleep = [], threading.Event(), []
    real_start, real_run = MotionLoop.start, app_module.Runtime.run

    def tracking_start(self):
        real_start(self)
        loops.append(self)

    def tracking_run(self, stop_event):
        real_run(self, stop_event)
        returned.set()

    monkeypatch.setattr(MotionLoop, "start", tracking_start)
    monkeypatch.setattr(app_module.Runtime, "run", tracking_run)
    robot_daemon.on_sleep = lambda: at_sleep.append(
        (returned.is_set(), any(loop._thread.is_alive() for loop in loops))
    )

    _, stop, thread, errors = start()
    try:
        assert wait_for(lambda: bool(loops))
        assert robot_daemon.count(SLEEP) == 0  # not before the stop is requested
    finally:
        stop.set()
        thread.join(timeout=daemon_module.STOP_TIMEOUT_S)
    assert not errors and not thread.is_alive()
    assert robot_daemon.count(SLEEP) == 1
    assert at_sleep == [(True, False)]  # runtime returned, no motion loop still writing
    assert robot_daemon.mode == "disabled"  # run returned only once the motors were off


def test_no_sleep_request_when_the_motors_are_already_off(data, robot_daemon):  # noqa: F811
    robot_daemon.mode = "disabled"
    assert not run_stopped()
    assert robot_daemon.count(SLEEP) == 0

    robot_daemon.mode = "enabled"  # the control: with the motors on the same stop sleeps
    assert not run_stopped()
    assert robot_daemon.count(SLEEP) == 1


@pytest.mark.parametrize("failure", ["unreachable", "timeout", "http_error"])
def test_a_failed_sleep_request_is_logged_and_run_returns(
    data,  # noqa: F811
    robot_daemon,
    caplog,
    failure,
):
    caplog.set_level(logging.INFO)
    robot_daemon.sleep_failure = failure
    assert not run_stopped()
    assert robot_daemon.count(SLEEP) == 1
    assert sleep_logs(caplog)


def test_an_unreachable_daemon_does_not_make_run_raise(data, robot_daemon):  # noqa: F811
    robot_daemon.unreachable = True
    assert not run_stopped()
    assert robot_daemon.calls  # the app did try the daemon
    assert robot_daemon.count(SLEEP) <= 1


def test_run_returns_within_the_stop_timeout_when_the_motors_never_turn_off(
    data,  # noqa: F811
    robot_daemon,
):
    robot_daemon.polls_to_off = None
    app, stop, thread, errors = start()
    try:
        assert wait_for(lambda: app.diagnostics is not None)
    finally:
        stop.set()
        thread.join(timeout=daemon_module.STOP_TIMEOUT_S)  # the daemon kills the app after this
    assert not thread.is_alive()
    assert not errors
    assert robot_daemon.count(SLEEP) == 1
    assert robot_daemon.mode == "enabled"


def test_a_runtime_error_propagates_without_a_sleep_request(
    data,  # noqa: F811
    robot_daemon,
    monkeypatch,
):
    class Boom:
        name = "boom"

        def start(self, sink):
            raise RuntimeError("no sensor")

        def stop(self):
            pass

    assert not run_stopped()  # the control: a requested stop sleeps
    assert robot_daemon.count(SLEEP) == 1

    robot_daemon.calls.clear()
    robot_daemon.mode, robot_daemon._left = "enabled", None
    monkeypatch.setattr(assembly, "load_world_plugin", lambda *a, **k: WorldPlugin(None, [Boom()]))
    with pytest.raises(RuntimeError, match="no sensor"):
        new_app().run(fake_mini(), threading.Event())
    assert robot_daemon.count(SLEEP) == 0


def test_the_app_sleeps_the_robot_but_never_wakes_it(data, robot_daemon):  # noqa: F811
    mini = fake_mini()
    assert not run_stopped(mini)
    assert robot_daemon.count(SLEEP) == 1
    assert not run_stopped(mini)  # starting again with the robot asleep wakes nothing
    assert robot_daemon.count(SLEEP) == 1
    assert not [p for _, p in robot_daemon.calls if "wake_up" in p or "set_mode" in p]
    mini.wake_up.assert_not_called()


# Keep last: it asks for a restart, after which this process counts as being restarted.
def test_a_restart_from_the_web_ui_does_not_sleep_the_robot(data, robot_daemon):  # noqa: F811
    assert not run_stopped()  # the control: a plain stop sleeps
    assert robot_daemon.count(SLEEP) == 1

    robot_daemon.calls.clear()
    robot_daemon.mode, robot_daemon._left = "enabled", None
    app, stop, thread, errors = start()
    finished = threading.Event()

    def stopped_by_the_daemon():
        stop.set()  # SIGINT arrives while the restart request is still unanswered
        finished.wait(timeout=RUN_TIMEOUT_S)

    robot_daemon.on_restart = stopped_by_the_daemon
    request = threading.Thread(target=settings_module.plugin.restart, daemon=True)
    try:
        assert wait_for(lambda: app.diagnostics is not None)
        request.start()  # what the web UI's Restart action calls
        thread.join(timeout=daemon_module.STOP_TIMEOUT_S)
    finally:
        stop.set()
        thread.join(timeout=RUN_TIMEOUT_S)
        finished.set()
    request.join(timeout=10)
    assert not errors and not thread.is_alive() and not request.is_alive()
    assert robot_daemon.count(RESTART) == 1
    assert robot_daemon.count(SLEEP) == 0
