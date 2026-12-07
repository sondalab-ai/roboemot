"""Reachy Mini section of the web UI settings page (SPEC 4A, 11A, 12).

Registered in the ``roboemot.settings`` entry-point group under ``reachy-mini-wireless``. It
claims the config paths the manifest ``behaviour`` block fills (expression map, gesture map,
circadian motion), so they are edited as ordinary settings but listed under the robot, and adds
the manifest's hardware limits as read-only rows: pose limits, dynamics, yaw-delta constraints and
safety. Angles are radians inside ``Manifest.dofs`` and shown in degrees; translations in mm.
With a stack it also shows what the realtime session provider (``realtime.py``) uses, read from
the configuration: ``realtime_session.allocator_host`` (the route's host in platform mode, else
empty) and ``realtime_session.sends_platform_id`` (whether the platform identifier goes with each
session request). The rows are leaves below ``realtime_session``: a text field named after a
redacted word (``session``) would show as a secret.

It also implements ``Restartable``: RoboEmot is restarted by the daemon
(``DaemonClient.restart_current_app``: SIGINT to the app, kill after ``STOP_TIMEOUT_S``, then
start again), and the action is offered only while the daemon shows RoboEmot running.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from typing import Any

import httpx
from roboemot.cloud_voice import ROUTES_KEY, cloud_voice_config
from roboemot.config.catalogue import FieldDescriptor, descriptor
from roboemot.config.schema import RoboEmotConfig
from roboemot.manifest import Manifest
from roboemot.realtime.session import route_origin
from roboemot.webui.robot_section import PATH_ROOT, RobotSection, RoutePreset, VoiceProfile
from roboemot.webui.settings import StackPort
from roboemot.webui.strings import DEFAULT_LANGUAGE, language_for

from .cloud_voice import CLOUD_VOICE
from .daemon import RESTART_TIMEOUT_S, STOP_TIMEOUT_S, DaemonClient, DaemonError

log = logging.getLogger(__name__)

TITLE = "Reachy Mini"
CLAIMS = ("expression_map", "gesture_map", "circadian_motion")
MM_PER_M = 1000.0
SOURCE = "manifest"
CONFIG_SOURCE = "config"
PLATFORM_MODE = "platform"
WATCHDOG_CEILING = "safety.watchdog_ms"
AVAILABLE_TTL_S = 3.0  # how long a status answer is reused; listings call it on every request
RESTART_EFFECTS = (
    ("zero_pose", {}),
    ("remote_session_drop", {}),
    ("kill_on_timeout", {"timeout_s": STOP_TIMEOUT_S}),
)
# The rows' descriptions in each page language (``conversation.language``, SPEC 11A, 12): the
# page shows one language only, so the plugin words its own rows.
TEXTS: dict[str, dict[str, str]] = {
    "en": {
        "min": "Hardware minimum of {name}; a ceiling no setting can exceed.",
        "max": "Hardware maximum of {name}; a ceiling no setting can exceed.",
        "dynamics": "Measured {key} of {group}; empty until measured on the robot.",
        "constraint": "Largest allowed yaw difference between {a} and {b}.",
        "allocator_host": "Host of the realtime route's session allocator (platform mode).",
        "sends_platform_id": (
            "Whether the robot's platform identifier goes with each session request "
            "(privacy.realtime_platform_id, platform mode)."
        ),
        "estop": "Hardware emergency-stop input.",
        "soft_stop": "What a soft stop does.",
        "hard_stop": "What a hard stop does.",
        "watchdog": "Ceiling for {ceiling}: the config value can only be lower.",
        "voice_label": CLOUD_VOICE.provider,
    },
    "it": {
        "min": "Minimo hardware di {name}; un limite che nessuna impostazione può superare.",
        "max": "Massimo hardware di {name}; un limite che nessuna impostazione può superare.",
        "dynamics": "{key} misurato di {group}; vuoto finché non è misurato sul robot.",
        "constraint": "Massima differenza di imbardata ammessa tra {a} e {b}.",
        "allocator_host": (
            "Host dell'allocatore di sessioni della route realtime (modalità platform)."
        ),
        "sends_platform_id": (
            "Se l'identificativo di piattaforma del robot accompagna ogni richiesta di sessione "
            "(privacy.realtime_platform_id, modalità platform)."
        ),
        "estop": "Ingresso hardware di arresto d'emergenza.",
        "soft_stop": "Cosa fa un arresto morbido.",
        "hard_stop": "Cosa fa un arresto brusco.",
        "watchdog": "Limite per {ceiling}: il valore in configurazione può solo essere più basso.",
        "voice_label": "Server di Pollen (Hugging Face)",
    },
}


def texts(language: str) -> dict[str, str]:
    """The row descriptions for a ``conversation.language`` value (``it``, ``it-IT``...);
    English when the plugin has no wording for it. The language is the page's (core's
    ``language_for``), so the rows always match the rest of the page."""
    return TEXTS.get(language_for(language), TEXTS[DEFAULT_LANGUAGE])


def _row(path: str, kind: str, value: Any, description: str, **fields: Any) -> FieldDescriptor:
    """A read-only manifest row: ``source`` manifest, ``default`` equal to the value."""
    return descriptor(
        path, kind, value, default=value, source=SOURCE, description=description, **fields
    )


def _to_mm(metres: float) -> float:
    """Metres to millimetres, for the translation limits."""
    return metres * MM_PER_M


class ReachySettings:
    """The ``roboemot.settings`` plugin of the Reachy Mini. ``daemon`` is the client for the
    daemon (this machine unless it says otherwise; tests pass one with a mock transport)."""

    def __init__(
        self,
        daemon: DaemonClient | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._daemon = daemon or DaemonClient()
        self._clock = clock
        self._lock = threading.Lock()
        self._seen: tuple[float, bool] | None = None
        self._restart_until: float | None = None

    def restart_available(self) -> bool:
        """Whether the daemon reports RoboEmot as the running app. In the simulator or a dev run
        the daemon did not start it, so the daemon could not restart it either. A daemon that
        does not answer counts as not available. The answer is reused for ``AVAILABLE_TTL_S``."""
        with self._lock:
            now = self._clock()
            if self._seen is not None and now - self._seen[0] < AVAILABLE_TTL_S:
                return self._seen[1]
            up = self._daemon.app_running()
            self._seen = (self._clock(), up)
            return up

    def restart_effects(self) -> tuple[tuple[str, dict[str, float]], ...]:
        """What the daemon's restart does to the robot and the session."""
        return RESTART_EFFECTS

    def stop_timeout_s(self) -> float:
        """The daemon's grace between SIGINT and kill, which bounds the stop sequence."""
        return STOP_TIMEOUT_S

    def restart(self) -> None:
        """Ask the daemon to restart the app. The daemon stops this very process (SIGINT) before
        it answers, so a dropped connection is the normal outcome and nothing is read from it."""
        self._restart_until = self._clock() + RESTART_TIMEOUT_S
        try:
            self._daemon.restart_current_app()
        except DaemonError as exc:
            if exc.status is not None or isinstance(exc.__cause__, httpx.ConnectError):
                self._restart_until = None  # refused or never received: no restart is coming
            cause = type(exc.__cause__ or exc).__name__
            log.info(
                "restart request ended (%s%s)",
                cause,
                "" if exc.status is None else f", HTTP {exc.status}",
            )

    def restart_pending(self) -> bool:
        """Whether a stop now is part of a restart asked through :meth:`restart`: the request
        was not refused and is younger than ``RESTART_TIMEOUT_S``, so one that never happened
        does not mark a later stop."""
        until = self._restart_until
        return until is not None and self._clock() < until

    def voice_profile(self, cfg: RoboEmotConfig, language: str) -> VoiceProfile:
        """The cloud-voice choice of the Settings voice switch: the keys the installer's
        ``--cloud-voice`` writes (``cloud_voice_config`` of ``CLOUD_VOICE``, one source for both),
        without the route entry, which the robot already has once the choice is offered. The
        label is in ``language``, the page's."""
        keys = {
            ".".join(path): value
            for path, value in cloud_voice_config(CLOUD_VOICE).items()
            if path[0] != ROUTES_KEY
        }
        label = texts(language)["voice_label"]
        return VoiceProfile(CLOUD_VOICE.name, label, keys, CLOUD_VOICE.base_url)

    def route_presets(self, language: str) -> list[RoutePreset]:
        """The cloud-voice route as a preset of the Models tab's add card: the installer's
        ``llm_routes`` entry (``CLOUD_VOICE.entry()``) without its key, which the owner stores
        under ``CLOUD_VOICE.secret``. Core hides it while a route of that name exists, so the
        route the installer wrote stays the one in use. Labelled in ``language``."""
        fields = {k: v for k, v in CLOUD_VOICE.entry().items() if k != "api_key"}
        label = texts(language)["voice_label"]
        return [RoutePreset(CLOUD_VOICE.name, label, fields, CLOUD_VOICE.secret)]

    def section(self, stack: StackPort, manifest: Manifest) -> RobotSection:
        """The title, the claimed behaviour paths and the read-only hardware rows of
        ``manifest``, plus the realtime session rows read from ``stack`` when there is one."""
        base = f"{PATH_ROOT}.{manifest.robot.id}"
        cfg = stack.effective() if stack is not None else None
        words = texts(cfg.conversation.language if cfg is not None else DEFAULT_LANGUAGE)
        rows = [
            *self._limits(base, manifest, words),
            *self._dynamics(base, manifest, words),
            *self._constraints(base, manifest, words),
            *self._safety(base, manifest, words),
        ]
        if cfg is not None:
            rows += self._realtime_session(base, cfg, words)
        return RobotSection(TITLE, rows, CLAIMS)

    @staticmethod
    def _limits(base: str, manifest: Manifest, words: dict[str, str]) -> list[FieldDescriptor]:
        """Min and max of every dof: angles from radians to degrees, translations to mm."""
        rows = []
        for name, dof in manifest.dofs.items():
            if dof.kind == "angle":
                unit, scale = "deg", math.degrees
            else:
                unit, scale = "mm", _to_mm
            for edge, value in (("min", dof.min), ("max", dof.max)):
                rows.append(
                    _row(
                        f"{base}.limits.{name}.{edge}_{unit}",
                        "number",
                        round(scale(value), 6),
                        words[edge].format(name=name),
                        unit=unit,
                    )
                )
        return rows

    @staticmethod
    def _dynamics(base: str, manifest: Manifest, words: dict[str, str]) -> list[FieldDescriptor]:
        """Velocity and acceleration caps per pose group, as in the manifest (null: not measured,
        the limiter then uses its conservative fallbacks)."""
        units = {
            "max_vel_dps": "deg/s",
            "max_acc_dps2": "deg/s2",
            "max_lin_vel_mps": "m/s",
            "max_lin_acc_mps2": "m/s2",
        }
        rows = []
        for group, dyn in manifest.model.dynamics.items():
            pose = manifest.model.pose_groups.get(group)
            pose_type = pose.type if pose else None
            for key, unit in units.items():
                value = getattr(dyn, key)
                if key.startswith("max_lin") and pose_type != "pose6d":
                    continue
                rows.append(
                    _row(
                        f"{base}.dynamics.{group}.{key}",
                        "number",
                        value,
                        words["dynamics"].format(key=key, group=group),
                        nullable=True,
                        unit=unit,
                    )
                )
        return rows

    @staticmethod
    def _constraints(base: str, manifest: Manifest, words: dict[str, str]) -> list[FieldDescriptor]:
        """Yaw-delta limits between two dofs, in degrees."""
        rows = []
        for c in manifest.constraints:
            name = f"{c.a}_{c.b}".replace(".", "_")
            rows.append(
                _row(
                    f"{base}.constraints.{name}.max_deg",
                    "number",
                    c.max_deg,
                    words["constraint"].format(a=c.a, b=c.b),
                    unit="deg",
                )
            )
        return rows

    @staticmethod
    def _realtime_session(
        base: str, cfg: RoboEmotConfig, words: dict[str, str]
    ) -> list[FieldDescriptor]:
        """The allocator host and whether the identifier is sent, in platform mode (SPEC 12,
        Data); with the route off or in direct mode the provider is not used: no host, nothing
        sent."""
        rt = cfg.voice.realtime_route
        platform = rt.enabled and rt.mode == PLATFORM_MODE
        route = next((r for r in cfg.llm_routes if r.name == rt.route), None) if platform else None
        origin = route_origin(route) if route is not None else None
        prefix = f"{base}.realtime_session"
        return [
            descriptor(
                f"{prefix}.allocator_host",
                "text",
                origin[1] if origin else None,
                nullable=True,
                source=CONFIG_SOURCE,
                description=words["allocator_host"],
            ),
            descriptor(
                f"{prefix}.sends_platform_id",
                "bool",
                platform and cfg.privacy.realtime_platform_id,
                source=CONFIG_SOURCE,
                description=words["sends_platform_id"],
            ),
        ]

    @staticmethod
    def _safety(base: str, manifest: Manifest, words: dict[str, str]) -> list[FieldDescriptor]:
        """Stop behaviour and the watchdog ceiling declared by the manifest."""
        s = manifest.model.safety
        estop = "none" if s.estop == "none" else "configured"
        return [
            _row(f"{base}.safety.estop", "text", estop, words["estop"]),
            _row(f"{base}.safety.soft_stop", "text", s.soft_stop, words["soft_stop"]),
            _row(f"{base}.safety.hard_stop", "text", s.hard_stop, words["hard_stop"]),
            _row(
                f"{base}.safety.watchdog_ms",
                "number",
                s.watchdog_ms,
                words["watchdog"].format(ceiling=WATCHDOG_CEILING),
                unit="ms",
            ),
        ]


plugin = ReachySettings()
