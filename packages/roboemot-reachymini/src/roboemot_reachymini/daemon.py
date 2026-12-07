"""The Reachy Mini daemon's REST API, the one HTTP client RoboEmot has for it (SPEC 4A, 11A, 12A).

Facts from the daemon (routes verified against reachy_mini 1.12.0): FastAPI on port 8000, routes
under ``/api`` except ``/wifi/status``, which exists only on the Wireless daemon. The daemon runs
RoboEmot as its current app: ``stop-current-app`` sends SIGINT and kills the process after
``STOP_TIMEOUT_S``; ``restart-current-app`` does that and starts the app again. Diagnostics, the
web UI's Restart action, the sleep after a stop and the installer all go through ``DaemonClient``; nothing else in this
package opens a connection to the daemon.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx
from roboemot.diagnostics import Target

log = logging.getLogger(__name__)

APP_NAME = "roboemot"
DEFAULT_PORT = 8000
STOP_TIMEOUT_S = 20  # the daemon's stop_current_app default: SIGINT, then kill
RESTART_MARGIN_S = 10.0  # for the daemon to start the app again after the stop
RESTART_TIMEOUT_S = STOP_TIMEOUT_S + RESTART_MARGIN_S
STOP_REQUEST_TIMEOUT_S = RESTART_TIMEOUT_S  # stop answers after the exit (<= STOP_TIMEOUT_S) + 1 s
REQUEST_TIMEOUT_S = 2.0
INSTALL_TIMEOUT_S = 5.0
APP_START_TIMEOUT_S = 60.0
API_PREFIX = "/api"
WIFI_STATUS_PATH = "/wifi/status"
RUNNING = "running"
MOTORS_ENABLED, MOTORS_DISABLED = "enabled", "disabled"
SLEEP_POLL_S = 0.25  # between two motor status reads while the robot goes to sleep
MIN_TIMEOUT_S = 0.3  # floor of a request's timeout when the time to sleep is nearly spent
STATE_QUERY = {
    "with_head_joints": "true",
    "with_passive_joints": "true",
    "with_doa": "true",
    "with_imu": "true",
}


class DaemonError(Exception):
    """A daemon call failed: unreachable, an HTTP error status or an undecodable answer. The
    message names the call and carries the daemon's ``detail`` when there is one."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status

    @property
    def never_connected(self) -> bool:
        """Whether the connection to the daemon was never made, so it did not get the request."""
        return isinstance(self.__cause__, httpx.ConnectError)


class DaemonClient:
    """Calls to the daemon of ``target`` (``host=None``: this machine). ``transport`` replaces
    the HTTP transport (tests). Each call opens its own short-lived connection."""

    def __init__(
        self,
        target: Target | None = None,
        *,
        timeout_s: float = REQUEST_TIMEOUT_S,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        target = target or Target()
        self.base_url = f"http://{target.host or 'localhost'}:{target.port or DEFAULT_PORT}"
        self._timeout_s = timeout_s
        self._transport = transport

    def _send(
        self,
        method: str,
        path: str,
        *,
        prefix: str = API_PREFIX,
        params: dict[str, str] | None = None,
        body: Any = None,
        timeout_s: float | None = None,
        missing_ok: bool = False,
    ) -> Any:
        """One request; the decoded JSON (None for an empty body, or for 404 when ``missing_ok``).
        Failures raise ``DaemonError``."""
        call = f"{method} {path}"
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=self._timeout_s if timeout_s is None else timeout_s,
                transport=self._transport,
                trust_env=False,
            ) as http:
                resp = http.request(method, prefix + path, params=params, json=body)
        except httpx.HTTPError as exc:
            raise DaemonError(f"{call} -> {str(exc) or type(exc).__name__}") from exc
        if missing_ok and resp.status_code == httpx.codes.NOT_FOUND:
            return None
        if resp.is_error:
            raise DaemonError(
                f"{call} -> HTTP {resp.status_code}: {_detail(resp)}", resp.status_code
            )
        if not resp.content.strip():
            return None
        try:
            return resp.json()
        except ValueError as exc:
            raise DaemonError(f"{call} -> answer is not JSON") from exc

    def status(self) -> dict[str, Any]:
        """``GET /api/daemon/status``: name, version, backend state, errors."""
        return self._send("GET", "/daemon/status")

    def hardware_id(self) -> str | None:
        """``GET /api/daemon/hardware-id``: the robot's platform identifier (a hash of a
        hardware serial), or ``None`` (no robot attached, an older daemon without the route, or
        an answer of another shape). Never log the value (SPEC 12)."""
        answer = self._send("GET", "/daemon/hardware-id", missing_ok=True)
        value = answer.get("hardware_id") if isinstance(answer, dict) else None
        return value if isinstance(value, str) else None

    def motors(self) -> dict[str, Any]:
        """``GET /api/motors/status``: enabled, disabled, gravity compensation."""
        return self._send("GET", "/motors/status")

    def state(self) -> dict[str, Any]:
        """``GET /api/state/full`` with joints, direction of arrival and the IMU."""
        return self._send("GET", "/state/full", params=STATE_QUERY)

    def wifi(self) -> dict[str, Any] | None:
        """``GET /wifi/status``; ``None`` when the daemon has no Wi-Fi router (not a Wireless)."""
        return self._send("GET", WIFI_STATUS_PATH, prefix="", missing_ok=True)

    def current_app(self) -> dict[str, Any] | None:
        """``GET /api/apps/current-app-status``: the app the daemon runs, or ``None``."""
        return self._send("GET", "/apps/current-app-status")

    def app_running(self, name: str = APP_NAME) -> bool:
        """Whether ``name`` is the daemon's current app in state running. A daemon that does
        not answer, or answers something else, counts as no."""
        try:
            status = self.current_app()
        except DaemonError as exc:
            log.info("daemon not reachable (%s)", type(exc.__cause__ or exc).__name__)
            return False
        info = status.get("info") if isinstance(status, dict) else None
        current = info.get("name") if isinstance(info, dict) else None
        return current == name and status.get("state") == RUNNING

    def restart_current_app(self) -> None:
        """``POST /api/apps/restart-current-app``: the daemon stops the app (SIGINT, kill after
        ``STOP_TIMEOUT_S``, zero pose unless asleep), starts it again, then answers. Called from
        inside the app (the web UI Restart) the caller is the process being stopped, so a
        dropped connection is the normal outcome; called from a PC (``run --restart``) it
        answers once the new start is under way, and an error may come after the stop."""
        self._send("POST", "/apps/restart-current-app", timeout_s=RESTART_TIMEOUT_S)

    def installed_apps(self) -> list[str]:
        """Names of the apps the daemon lists as installed."""
        try:
            return [a["name"] for a in self._send("GET", "/apps/list-available/installed")]
        except (KeyError, TypeError) as exc:
            raise DaemonError("GET /apps/list-available/installed -> unexpected answer") from exc

    def stop_current_app(self) -> None:
        """``POST /api/apps/stop-current-app``. The daemon answers only after the app exited, so
        the request gets the stop sequence's time, not the short default."""
        self._send("POST", "/apps/stop-current-app", timeout_s=STOP_REQUEST_TIMEOUT_S)

    def app_lock_status(self) -> dict[str, Any] | None:
        """``GET /api/daemon/robot-app-lock-status``: who holds the robot's app slot
        (``state`` free, local_app or remote_session, plus ``holder_name``). ``None`` on a
        daemon that has no such endpoint."""
        return self._send("GET", "/daemon/robot-app-lock-status", missing_ok=True)

    def wake_up(self) -> None:
        """``POST /api/move/play/wake_up``."""
        self._send("POST", "/move/play/wake_up")

    def goto_sleep(self, timeout_s: float | None = None) -> None:
        """``POST /api/move/play/goto_sleep``. The daemon answers at once; it turns the motors
        off when the move is over."""
        self._send("POST", "/move/play/goto_sleep", timeout_s=timeout_s)

    def _motor_mode(self, timeout_s: float) -> str | None:
        """The ``mode`` of ``GET /api/motors/status``; ``None`` for an answer of another shape."""
        answer = self._send("GET", "/motors/status", timeout_s=timeout_s)
        return answer.get("mode") if isinstance(answer, dict) else None

    def sleep_until_motors_off(
        self,
        wait_s: float,
        poll_s: float = SLEEP_POLL_S,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> bool:
        """When the motors are enabled, ask for ``goto_sleep`` once and poll until they are off.
        False when they are still on after ``wait_s``; True otherwise, also when they were not
        enabled and nothing was asked. A failed status read while waiting is retried; a failed
        first read or sleep request raises ``DaemonError``."""
        deadline = clock() + wait_s

        def timeout_s() -> float:
            return max(MIN_TIMEOUT_S, min(self._timeout_s, deadline - clock()))

        if self._motor_mode(timeout_s()) != MOTORS_ENABLED:
            return True
        self.goto_sleep(timeout_s())
        while clock() < deadline:
            try:
                if self._motor_mode(timeout_s()) == MOTORS_DISABLED:
                    return True
            except DaemonError as exc:
                log.info("motor status while going to sleep: %s", exc)
            sleep(poll_s)
        return False

    def start_app(self, name: str) -> dict[str, Any]:
        """``POST /api/apps/start-app/<name>``."""
        return self._send("POST", f"/apps/start-app/{name}")

    def startup_app(self) -> str | None:
        """The app the daemon starts on wake-up."""
        try:
            return self._send("GET", "/apps/startup-app").get("startup_app")
        except AttributeError as exc:
            raise DaemonError("GET /apps/startup-app -> unexpected answer") from exc

    def set_startup_app(self, name: str | None) -> None:
        """``PUT /api/apps/startup-app``."""
        self._send("PUT", "/apps/startup-app", body={"startup_app": name})

    def wait_app(
        self,
        name: str,
        timeout_s: float = APP_START_TIMEOUT_S,
        poll_s: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> dict[str, Any]:
        """Poll until ``name`` is running, or return its last status (error, done, timeout)."""
        deadline = clock() + timeout_s
        status: dict[str, Any] | None = None
        while clock() < deadline:
            status = self.current_app()
            try:
                current, state = (None, None) if status is None else _name_and_state(status)
            except (KeyError, AttributeError, TypeError) as exc:
                raise DaemonError("GET /apps/current-app-status -> unexpected answer") from exc
            if current != name:
                raise DaemonError(f"{name} is no longer the current app (status: {status})")
            if state in (RUNNING, "error", "done"):
                return status
            sleep(poll_s)
        assert status is not None
        return status


def _name_and_state(status: dict[str, Any]) -> tuple[str, str]:
    """``(app name, state)`` of a current-app-status answer; raises on any other shape."""
    return status["info"]["name"], status["state"]


def _detail(resp: httpx.Response) -> str:
    """The daemon's ``detail`` field when the body is a JSON object with one, else the text."""
    text = resp.text
    if text.startswith("{"):
        try:
            return str(json.loads(text).get("detail", text))
        except (ValueError, AttributeError):
            return text
    return text


__all__ = ["APP_NAME", "DEFAULT_PORT", "STOP_TIMEOUT_S", "DaemonClient", "DaemonError"]
