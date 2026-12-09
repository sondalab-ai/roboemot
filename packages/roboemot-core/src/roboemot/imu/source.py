"""The IMU source protocol and its entry-point loader (SPEC 4A, 10, 12).

A robot package registers one factory in the ``roboemot.imu`` entry-point group, keyed by the
manifest ``robot.id`` (same pattern as ``roboemot.world``). The factory takes the manifest and the
run's ``RobotSession`` and returns an ``ImuSource``, or None when the robot has no IMU. Core never
names a robot: without a registered source, or with a null IMU (a robot variant without one, a
simulation), the detector stays off.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from importlib.metadata import entry_points
from typing import Any, Protocol

from ..manifest import Manifest
from .detector import HeadMotion, ImuSample

log = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "roboemot.imu"


class ImuSource(Protocol):
    """Where the detector reads the IMU."""

    def read(self) -> ImuSample | None:
        """The newest sample, or None when there is none (no IMU, or no reading yet)."""
        ...

    def head_motion(
        self, pose: Mapping[str, float], velocity: Mapping[str, float]
    ) -> HeadMotion | None:
        """The head motion of ``pose`` (rad, by dof name) moving at ``velocity`` (rad/s), in the
        IMU's frame: what the detector subtracts so RoboEmot's own moves are not a tilt or a
        lift. None when the IMU does not move with the head."""
        ...


ImuFactory = Callable[[Manifest, Any], ImuSource | None]


def load_imu_source(manifest: Manifest, session: Any) -> ImuSource | None:
    """The source registered for ``manifest.robot.id``, built with the run's session, or None
    (no entry point, a null IMU, or a broken factory, logged by type and message)."""
    robot_id = manifest.robot.id
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        if ep.name == robot_id:
            try:
                return ep.load()(manifest, session)  # type: ignore[no-any-return]
            except Exception as exc:
                log.warning("imu source %s: %s: %s", robot_id, type(exc).__name__, exc)
                return None
    log.info("no imu source installed for %s", robot_id)
    return None
