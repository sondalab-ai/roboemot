"""Tilt and picked-up detection from IMU samples (SPEC 10, 12). Robot-agnostic, no clock.

Units: accelerometer m/s^2, gyroscope rad/s, quaternion ``(w, x, y, z)`` of the sensor frame in
the world frame (z up). Every threshold is an ``imu`` setting (``ImuConfig``).

- Rest: the gyroscope magnitude, less the head motion RoboEmot commands itself, at or under
  ``rest_gyro_rad_s`` is at rest; over ``moving_gyro_rad_s`` it is moving; in between the state
  stays (hysteresis over the sensor noise).
- Level: the tilt of the robot's base from vertical, from the quaternion when the sample has one
  and from the gravity vector (the accelerometer) otherwise, after the commanded head orientation
  is taken out. Within ``level_tolerance_deg`` it is level; leaving it raises ``imu.tilt`` once
  (an edge), and ``hold`` gives a ``Priority.SAFETY`` command until the base is level again.
- Picked up: a lift signature (the accelerometer magnitude away from 1 g by more than
  ``pickup_accel_g`` together with residual gyroscope motion over ``moving_gyro_rad_s``) lasting
  ``pickup_hold_s`` raises ``imu.picked_up`` once; it clears after ``putdown_rest_s`` at rest near
  1 g. The pick-up defaults are unmeasured.

With no sample (``update(None)``: a robot without an IMU, or no reading) nothing changes and no
event is raised.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from ..config.schema import ImuConfig
from ..motion import Command, Priority

STANDARD_GRAVITY = 9.80665  # m/s^2 per g
TILT = "imu.tilt"
PICKED_UP = "imu.picked_up"
HOLD_SOURCE = "imu.tilt"  # the arbiter source of the tilt hold
TIME_EPS = 1e-9  # stamps are sums of floats: a hold of exactly the setting counts
MIN_NORM = 1e-9  # a vector or quaternion shorter than this carries no direction

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]


@dataclass(frozen=True)
class ImuSample:
    """One IMU reading: ``stamp`` (s, the source's monotonic clock), ``accel`` (m/s^2), ``gyro``
    (rad/s) and ``quat`` (``(w, x, y, z)``, None when the sensor gives no orientation)."""

    stamp: float
    accel: Vec3
    gyro: Vec3
    quat: Quat | None = None


@dataclass(frozen=True)
class HeadMotion:
    """The head motion RoboEmot commands itself, in the IMU's frame: its orientation relative to
    the robot's base (``(w, x, y, z)``, None: not known) and its angular velocity (rad/s)."""

    quat: Quat | None = None
    gyro: Vec3 = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class ImuEvent:
    """A detector edge: ``kind`` is ``TILT`` or ``PICKED_UP``; ``stamp`` the sample's."""

    kind: str
    stamp: float


def _norm(v: tuple[float, ...]) -> float:
    return math.sqrt(sum(c * c for c in v))


def _qmul(a: Quat, b: Quat) -> Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _qconj(q: Quat) -> Quat:
    return (q[0], -q[1], -q[2], -q[3])


def _qunit(q: Quat) -> Quat | None:
    n = _norm(q)
    if not math.isfinite(n) or n < MIN_NORM:
        return None
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def _rotate(q: Quat, v: Vec3) -> Vec3:
    """``v`` rotated by the unit quaternion ``q``."""
    _, x, y, z = _qmul(_qmul(q, (0.0, *v)), _qconj(q))
    return (x, y, z)


def _angle_from_up(z: float, norm: float) -> float:
    """Degrees between a vector with this z component and norm and the vertical."""
    return math.degrees(math.acos(min(1.0, max(-1.0, z / norm))))


def tilt_deg(sample: ImuSample, commanded: HeadMotion | None = None) -> float | None:
    """The tilt of the robot's base from vertical (deg), or None without a usable reading."""
    head = _qunit(commanded.quat) if commanded is not None and commanded.quat else None
    if sample.quat is not None:
        q = _qunit(sample.quat)
        if q is None:
            return None
        if head is not None:  # sensor in world = base in world * head in base
            q = _qmul(q, _qconj(head))
        # z of the base's up axis in the world frame
        return _angle_from_up(1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]), 1.0)
    up = sample.accel  # at rest the accelerometer reads the reaction to gravity: up
    if head is not None:
        up = _rotate(head, up)
    n = _norm(up)
    if not math.isfinite(n) or n < MIN_NORM:
        return None
    return _angle_from_up(up[2], n)


class ImuDetector:
    """Rest, level, tilt and picked-up state from a stream of samples; see the module docstring.

    Not thread-safe: one caller feeds it (the IMU monitor's thread)."""

    def __init__(self, cfg: ImuConfig) -> None:
        self.cfg = cfg
        self.at_rest = True
        self.level = True
        self.tilted = False
        self.picked_up = False
        self._lift_since: float | None = None
        self._down_since: float | None = None

    def apply_config(self, cfg: ImuConfig) -> None:
        """Hot reload (SPEC 11A): new thresholds from the next sample on."""
        self.cfg = cfg

    def update(
        self, sample: ImuSample | None, commanded: HeadMotion | None = None
    ) -> list[ImuEvent]:
        """Take one sample (None: no reading, nothing changes) and return the edges it raised."""
        if sample is None:
            return []
        cfg = self.cfg
        events: list[ImuEvent] = []
        gyro = sample.gyro
        if commanded is not None:
            gyro = (
                gyro[0] - commanded.gyro[0],
                gyro[1] - commanded.gyro[1],
                gyro[2] - commanded.gyro[2],
            )
        spin = _norm(gyro)
        if math.isfinite(spin):
            if spin > cfg.moving_gyro_rad_s:
                self.at_rest = False
            elif spin <= cfg.rest_gyro_rad_s:
                self.at_rest = True
        tilt = tilt_deg(sample, commanded)
        if tilt is not None:
            self.level = tilt <= cfg.level_tolerance_deg
            if not self.level and not self.tilted:
                self.tilted = True
                events.append(ImuEvent(TILT, sample.stamp))
            elif self.level:
                self.tilted = False
        g = _norm(sample.accel) / STANDARD_GRAVITY
        if math.isfinite(g) and math.isfinite(spin):
            off_one_g = abs(g - 1.0) > cfg.pickup_accel_g
            if self._picked(sample.stamp, off_one_g, spin):
                events.append(ImuEvent(PICKED_UP, sample.stamp))
        return events

    def _picked(self, stamp: float, off_one_g: bool, spin: float) -> bool:
        """Advance the pick-up state; True on the edge that raises ``imu.picked_up``."""
        cfg = self.cfg
        if not self.picked_up:
            if not (off_one_g and spin > cfg.moving_gyro_rad_s):
                self._lift_since = None
                return False
            if self._lift_since is None:
                self._lift_since = stamp
            if stamp - self._lift_since + TIME_EPS < cfg.pickup_hold_s:
                return False
            self.picked_up = True
            self._lift_since = None
            self._down_since = None
            return True
        if not self.at_rest or off_one_g:
            self._down_since = None
            return False
        if self._down_since is None:
            self._down_since = stamp
        if stamp - self._down_since + TIME_EPS >= cfg.putdown_rest_s:
            self.picked_up = False
            self._down_since = None
        return False

    def hold(self, pose: Mapping[str, float], now: float) -> Command | None:
        """While tilted, the ``Priority.SAFETY`` command that holds ``pose``; None when level."""
        if not self.tilted:
            return None
        return Command(HOLD_SOURCE, Priority.SAFETY, dict(pose), now)
