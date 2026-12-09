"""IMU: tilt and picked-up detection (SPEC 10, 12).

``ImuSource`` is the robot-agnostic protocol a robot package implements and registers in the
``roboemot.imu`` entry-point group keyed by ``robot.id`` (``load_imu_source``). ``ImuDetector``
turns samples into rest, level, tilt and picked-up state and edges; ``ImuMonitor`` runs it on its
own thread, holds the pose at ``Priority.SAFETY`` while the robot is tilted and publishes
``imu.tilt`` and ``imu.picked_up`` on the bus. Without a source (no IMU) nothing runs.
"""

from .detector import (
    HOLD_SOURCE,
    PICKED_UP,
    STANDARD_GRAVITY,
    TILT,
    HeadMotion,
    ImuDetector,
    ImuEvent,
    ImuSample,
    tilt_deg,
)
from .monitor import ImuMonitor
from .source import ENTRY_POINT_GROUP, ImuSource, load_imu_source

__all__ = [
    "ENTRY_POINT_GROUP",
    "HOLD_SOURCE",
    "PICKED_UP",
    "STANDARD_GRAVITY",
    "TILT",
    "HeadMotion",
    "ImuDetector",
    "ImuEvent",
    "ImuMonitor",
    "ImuSample",
    "ImuSource",
    "load_imu_source",
    "tilt_deg",
]
