"""Reachy Mini app wrapper (SPEC 4A, Packaging as a Reachy Mini app).

The daemon starts this as a subprocess and passes a connected ``ReachyMini``; this process is
the SDK bridge (the only owner of the SDK client and its media). It never wakes the
robot: the platform does. After a requested stop, once the runtime no longer writes motion, it
asks the daemon to put the robot to sleep (not on a restart from the web UI). The app is a thin
adapter: it loads the config and the manifest, looks
the robot platform up by the manifest ``robot.id`` (entry-point group ``roboemot.robots``), binds
the connected robot to a session and hands both to core's ``Runtime``, which builds and runs the
whole pipeline until ``stop_event`` is set. The app is also the runtime's host (``RuntimeHost``):
the seams tests override and the parts the runtime publishes live on it. The app config is
``app.yaml`` in the data folder (``roboemot.paths.app_config_path``), not package data, so a
reinstall keeps the owner's edits (SPEC 4A, Installer).
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import yaml
from roboemot import paths
from roboemot.config import ConfigStack
from roboemot.config.schema import RoboEmotConfig
from roboemot.manifest import load_manifest
from roboemot.robot_platform import load_robot_platform
from roboemot.runtime import Runtime, RuntimeHost

from .daemon import STOP_TIMEOUT_S, DaemonClient, DaemonError
from .settings import plugin

try:  # the SDK is optional so unit tests run without GStreamer
    from reachy_mini import ReachyMiniApp
except ImportError:  # pragma: no cover
    ReachyMiniApp = object  # type: ignore[misc,assignment]

log = logging.getLogger(__name__)

SLEEP_WAIT_S = 8.0  # goto_sleep takes about 4 s to turn the motors off (SPEC 4A)
EXIT_MARGIN_S = 1.5  # kept free before the daemon's kill for the process to exit
DATA = Path(__file__).resolve().parent / "data"
app_config_path = paths.app_config_path  # the app config: app.yaml in the data folder


def webui_port(path: Path) -> int:
    """``webui.port`` from the app config at ``path`` when it sets a positive one, else the
    default: the daemon shows ``custom_app_url``, which must follow an owner's port change.
    An unreadable file gives the default here; the app itself refuses it at ``run``."""
    try:
        port = ((yaml.safe_load(path.read_text()) or {}).get("webui") or {}).get("port")
    except (OSError, yaml.YAMLError, AttributeError):
        port = None
    if isinstance(port, int) and not isinstance(port, bool) and port > 0:
        return port
    return RoboEmotConfig().webui.port


class RoboEmotApp(RuntimeHost, ReachyMiniApp):  # type: ignore[misc,valid-type]
    # The enrollment and registry web UI (SPEC 4A, 6): the daemon reads this class attribute to
    # show the page; the port is webui.port, read from the app config when the app is imported.
    # The app serves the page itself (roboemot.webui), so the SDK must not start its own server
    # on that port.
    custom_app_url: str | None = f"http://0.0.0.0:{webui_port(app_config_path())}"
    dont_start_webserver: bool = True

    def run(self, reachy_mini: Any, stop_event: threading.Event) -> None:
        stack = ConfigStack.from_files(
            app=_optional(app_config_path()),
            preset="default",
            preset_dirs=[DATA / "presets"],
        )
        cfg = stack.effective()
        # Unmeasured dynamics only when the owner enabled it in the app config (SPEC 12).
        manifest = load_manifest(
            DATA / "reachy-mini-wireless.yaml",
            allow_unmeasured_dynamics=cfg.safety.allow_unmeasured_dynamics,
            safety=cfg.safety,
        )
        platform = load_robot_platform(manifest.robot.id)
        platform.require_runtime()
        session = platform.bind(reachy_mini)
        # when the stop was requested; the daemon's kill counts from it
        stopped_at: list[float] = []

        def watch() -> None:
            stop_event.wait()
            stopped_at.append(time.monotonic())

        threading.Thread(target=watch, name="stop-watch", daemon=True).start()
        runtime = Runtime(stack, manifest, platform, session, host=self)

        def sleep_robot() -> None:
            if stopped_at:
                left_s = stopped_at[0] + STOP_TIMEOUT_S - time.monotonic()
            else:  # the stop's time is unknown: assume the runtime spent its whole budget
                left_s = cfg.runtime.shutdown_margin_s
            _sleep_robot(min(SLEEP_WAIT_S, left_s - EXIT_MARGIN_S))

        try:
            runtime.run(stop_event)
        except KeyboardInterrupt:  # the daemon's SIGINT, when it is not turned into stop_event
            sleep_robot()
            raise
        if stop_event.is_set():
            sleep_robot()


def _sleep_robot(wait_s: float) -> None:
    """Put the robot to sleep after a requested stop, unless the app is being restarted from the
    web UI. The daemon is asked even with no time left to wait. Failures are only logged."""
    if plugin.restart_pending():
        log.info("restarting: the robot is not put to sleep")
        return
    try:
        if not DaemonClient().sleep_until_motors_off(wait_s):
            log.warning("sleep requested, but the motors are still on: exiting anyway")
    except DaemonError as exc:
        log.warning("could not put the robot to sleep: %s", exc)


def _optional(p: Path) -> Path | None:
    return p if p.exists() else None
