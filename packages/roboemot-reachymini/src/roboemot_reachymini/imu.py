"""Entry point ``roboemot.imu``: the Reachy Mini IMU for tilt and picked-up detection (SPEC 4A, 10).

``mini.imu`` (reachy_mini 1.12) is a dict with ``accelerometer`` (m/s^2), ``gyroscope`` (rad/s),
``quaternion`` (``(w, x, y, z)``) and ``temperature``; it is ``None`` on the Lite and in the
simulation, and then ``read`` returns None and the core detector raises nothing. A manifest
without an ``imu`` sensor gets no source at all.

The IMU is taken to move with the head: ``head_motion`` turns the head's roll, pitch and yaw (the
SDK's ``xyz`` Euler angles in the base frame, a positive pitch pointing the nose down) and their
rates into the orientation and body-frame angular velocity the detector subtracts. The sensor's
mounting and frame are not yet checked on the hardware.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from roboemot.imu import HeadMotion, ImuSample
from roboemot.manifest import Manifest

from .gaze import FRAME, GAZE

SENSOR = "imu"  # the manifest's sensors key
HEAD_ROLL = FRAME.roll_dofs[0]
HEAD_PITCH = GAZE.head_pitch
HEAD_YAW = GAZE.head_yaw


def _triple(values: Any) -> tuple[float, float, float]:
    x, y, z = (float(v) for v in values)
    return (x, y, z)


def _quad(values: Sequence[Any]) -> tuple[float, float, float, float]:
    w, x, y, z = (float(v) for v in values)
    return (w, x, y, z)


def head_quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """``(w, x, y, z)`` of ``Rz(yaw) Ry(pitch) Rx(roll)``."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        cy * cp * cr + sy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
    )


def head_rates(
    roll: float, pitch: float, droll: float, dpitch: float, dyaw: float
) -> tuple[float, float, float]:
    """The head-frame angular velocity (rad/s) of these Euler angle rates."""
    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    return (
        droll - dyaw * sp,
        dpitch * cr + dyaw * sr * cp,
        -dpitch * sr + dyaw * cr * cp,
    )


class ReachyImuSource:
    """``ImuSource`` over the connected ``ReachyMini``'s ``imu`` property."""

    def __init__(self, client: Any, clock: Callable[[], float] = time.monotonic) -> None:
        self._client = client
        self._clock = clock

    def read(self) -> ImuSample | None:
        """The newest reading, or None (no IMU on this robot, or no reading yet)."""
        reading = self._client.imu
        if not isinstance(reading, Mapping):
            return None
        accel, gyro = reading.get("accelerometer"), reading.get("gyroscope")
        if accel is None or gyro is None:
            return None
        quat = reading.get("quaternion")
        return ImuSample(
            stamp=float(self._clock()),
            accel=_triple(accel),
            gyro=_triple(gyro),
            quat=_quad(quat) if quat is not None else None,
        )

    def head_motion(
        self, pose: Mapping[str, float], velocity: Mapping[str, float]
    ) -> HeadMotion | None:
        """The head's orientation in the base frame and its head-frame angular velocity."""
        roll, pitch, yaw = (pose.get(n, 0.0) for n in (HEAD_ROLL, HEAD_PITCH, HEAD_YAW))
        droll, dpitch, dyaw = (velocity.get(n, 0.0) for n in (HEAD_ROLL, HEAD_PITCH, HEAD_YAW))
        return HeadMotion(
            quat=head_quaternion(roll, pitch, yaw),
            gyro=head_rates(roll, pitch, droll, dpitch, dyaw),
        )


def source(manifest: Manifest, session: Any) -> ReachyImuSource | None:
    """Entry point ``roboemot.imu``: the source over ``session.client`` (the connected
    ``ReachyMini``), or None when the manifest declares no IMU."""
    if SENSOR not in manifest.model.sensors:
        return None
    return ReachyImuSource(session.client)


__all__ = ["ReachyImuSource", "head_quaternion", "head_rates", "source"]
