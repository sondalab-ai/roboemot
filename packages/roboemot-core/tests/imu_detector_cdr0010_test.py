"""CDR-0010: tilt and picked-up detection from IMU samples (simulated time, no clock).

API under test (``roboemot.imu``): ``ImuSample(stamp, accel, gyro, quat)``
(m/s^2, rad/s, (w, x, y, z); ``quat`` may be None), ``HeadMotion(quat, gyro)``
(the head motion RoboEmot commands itself),
``ImuEvent(kind, stamp)`` with kinds ``TILT`` = "imu.tilt" and ``PICKED_UP`` = "imu.picked_up",
``ImuDetector(cfg).update(sample, commanded=None) -> list[ImuEvent]`` with ``at_rest``, ``level``,
``tilted``, ``picked_up`` and ``hold(pose, now) -> Command | None``, ``load_imu_source``.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from roboemot.affect.appraisal import AppraisalAdapter
from roboemot.bus import TOPICS, Bus
from roboemot.config.schema import (
    APPRAISAL_EVENTS,
    REFLEX_TRIGGER_PRIMITIVES,
    REFLEX_TRIGGERS,
    AppraisalConfig,
    ImuConfig,
)
from roboemot.imu import (
    PICKED_UP,
    TILT,
    HeadMotion,
    ImuDetector,
    ImuEvent,
    ImuSample,
    load_imu_source,
)
from roboemot.manifest import load_manifest
from roboemot.motion import Command, MotionCore, Priority
from test_reflex import Rig, cfg_with, rule

ROOT = Path(__file__).resolve().parents[3]
REACHY = ROOT / "configs" / "manifests" / "reachy-mini-wireless.yaml"
DESK = ROOT / "configs" / "manifests" / "desk-head-v1.yaml"
G = 9.80665
DT = 0.05


def rot(axis: str, deg: float) -> tuple[float, float, float, float]:
    half = math.radians(deg) / 2
    s = math.sin(half)
    xyz = {"x": (s, 0.0, 0.0), "y": (0.0, s, 0.0), "z": (0.0, 0.0, s)}[axis]
    return (math.cos(half), *xyz)


def sample(t, *, tilt=0.0, accel_g=1.0, gyro=(0.0, 0.0, 0.0), quat="auto"):
    q = rot("x", tilt) if quat == "auto" else quat
    return ImuSample(
        stamp=t,
        accel=(
            0.0,
            G * accel_g * math.sin(math.radians(tilt)),
            G * accel_g * math.cos(math.radians(tilt)),
        ),
        gyro=gyro,
        quat=q,
    )


class Feed:
    """Feeds one sample shape for a while at 20 Hz and collects the events."""

    def __init__(self, cfg: ImuConfig | None = None) -> None:
        self.det = ImuDetector(cfg or ImuConfig())
        self.t = 0.0
        self.events: list[ImuEvent] = []

    def run(self, seconds, commanded=None, **kw):
        for _ in range(round(seconds / DT)):
            self.events += self.det.update(sample(self.t, **kw), commanded)
            self.t += DT

    def kinds(self):
        return [e.kind for e in self.events]


# ---- rest and moving


def test_a_gyro_magnitude_under_the_rest_threshold_is_at_rest_and_above_it_moving():
    f = Feed()
    f.run(0.5, gyro=(0.003, 0.004, 0.0))  # 0.005 rad/s: the noise of a robot at rest
    assert f.det.at_rest is True
    f.run(0.5, gyro=(0.0, 0.4, 0.3))  # 0.5 rad/s
    assert f.det.at_rest is False
    f.run(0.5, gyro=(0.0, 0.0, 0.0))
    assert f.det.at_rest is True


# ---- level and tilt


def test_within_the_level_tolerance_is_level_and_beyond_it_a_tilt_event_is_raised_once():
    f = Feed()
    f.run(0.5, tilt=4.0)
    assert f.det.level is True and f.kinds() == []
    f.run(0.5, tilt=10.0)
    assert f.det.level is False and f.det.tilted is True
    assert f.kinds() == [TILT] == ["imu.tilt"]  # an edge, not every sample
    f.run(0.5, tilt=0.0)
    assert f.det.level is True and f.det.tilted is False


def test_a_gravity_vector_alone_is_judged_like_a_quaternion():
    f = Feed()
    f.run(0.5, tilt=3.0, quat=None)
    assert f.det.level is True and f.kinds() == []
    f.run(0.5, tilt=12.0, quat=None)
    assert f.det.level is False and f.kinds() == [TILT]


def test_the_level_tolerance_is_a_setting():
    f = Feed(ImuConfig(level_tolerance_deg=15.0))
    f.run(0.5, tilt=10.0)
    assert f.det.level is True and f.kinds() == []
    f.run(0.5, tilt=20.0)
    assert f.kinds() == [TILT]


def test_a_turn_about_the_vertical_is_not_a_tilt():
    f = Feed()
    f.run(0.5, quat=rot("z", 90.0))
    assert f.det.level is True and f.kinds() == []


# ---- a tilt submits a SAFETY hold that wins


def test_a_tilt_hold_is_a_safety_command_that_wins_over_every_other_source():
    manifest = load_manifest(REACHY, allow_unmeasured_dynamics=True)
    core = MotionCore(
        manifest.dofs, manifest.constraints, crossfade_s=0.0, watchdog_s=1e9,
        watchdog_return_factor=0.5,
    )  # fmt: skip
    f = Feed()
    pose = {"head.yaw": -0.2}
    f.run(0.3, tilt=0.0)
    assert f.det.hold(pose, f.t) is None  # level: nothing submitted
    f.run(0.3, tilt=15.0)
    hold = f.det.hold(pose, f.t)
    assert hold is not None and hold.priority == Priority.SAFETY and hold.targets == pose
    for src, prio, value in (
        ("app", Priority.COMMANDED, 0.3),
        ("expr", Priority.EXPRESSION, 0.2),
        ("reflex.x", Priority.REFLEX, 0.1),
    ):
        core.feed(Command(src, prio, {"head.yaw": value}, f.t + 1.0))  # newer than the hold
    core.feed(Command("add", Priority.EXPRESSION, {"head.yaw": 0.05}, f.t + 1.0, additive=True))
    core.feed(hold)
    assert core.arbiter.step(f.t)["head.yaw"] == pytest.approx(-0.2)
    f.run(0.3, tilt=0.0)
    assert f.det.hold(pose, f.t) is None  # level again: released


# ---- commanded head motion is subtracted


def test_a_commanded_head_move_alone_raises_no_tilt():
    cmd = HeadMotion(quat=rot("y", 20.0), gyro=(0.0, 0.0, 0.0))
    f = Feed()
    f.run(0.5, commanded=cmd, quat=rot("y", 20.0))
    assert f.det.level is True and f.kinds() == []
    g = Feed()  # the same reading without the commanded motion is a tilt
    g.run(0.5, quat=rot("y", 20.0))
    assert g.kinds() == [TILT]


def test_a_commanded_head_move_alone_raises_no_picked_up():
    cmd = HeadMotion(quat=(1.0, 0.0, 0.0, 0.0), gyro=(0.5, 0.0, 0.0))
    f = Feed(ImuConfig(pickup_hold_s=0.5))
    f.run(2.0, commanded=cmd, accel_g=1.3, gyro=(0.5, 0.0, 0.0))
    assert f.det.picked_up is False and f.kinds() == []
    g = Feed(ImuConfig(pickup_hold_s=0.5))  # the same reading, not commanded: a lift
    g.run(2.0, accel_g=1.3, gyro=(0.5, 0.0, 0.0))
    assert g.kinds() == [PICKED_UP]


# ---- picked up


def test_a_sustained_lift_raises_picked_up_after_the_hold_and_it_clears_when_set_down():
    f = Feed(ImuConfig(pickup_accel_g=0.15, pickup_hold_s=0.5, putdown_rest_s=1.0))
    f.run(0.3, accel_g=1.3, gyro=(0.4, 0.0, 0.0))
    assert f.kinds() == [] and f.det.picked_up is False  # not held long enough yet
    f.run(0.4, accel_g=1.3, gyro=(0.4, 0.0, 0.0))
    assert f.kinds() == [PICKED_UP] == ["imu.picked_up"] and f.det.picked_up is True
    f.run(1.0, accel_g=1.3, gyro=(0.4, 0.0, 0.0))
    assert f.kinds() == [PICKED_UP]  # once
    f.run(0.5, accel_g=1.0, gyro=(0.0, 0.0, 0.0))  # set down, at rest, not long enough
    assert f.det.picked_up is True
    f.run(1.0, accel_g=1.0, gyro=(0.0, 0.0, 0.0))
    assert f.det.picked_up is False


def test_a_short_lift_or_a_lift_signature_of_one_kind_is_not_a_pick_up():
    f = Feed(ImuConfig(pickup_accel_g=0.15, pickup_hold_s=0.5))
    f.run(0.3, accel_g=1.3, gyro=(0.4, 0.0, 0.0))
    f.run(0.1, accel_g=1.0)  # the hold starts again
    f.run(0.3, accel_g=1.3, gyro=(0.4, 0.0, 0.0))
    f.run(2.0, accel_g=1.3)  # acceleration without gyro motion (a lift of the table)
    f.run(2.0, accel_g=1.0, gyro=(0.5, 0.0, 0.0))  # gyro motion with 1 g (a turn)
    assert f.kinds() == [] and f.det.picked_up is False


# ---- the event reaches appraisal and the reflex engine


def test_picked_up_and_tilt_are_bus_topics_and_picked_up_is_an_appraisal_event():
    assert {"imu.picked_up", "imu.tilt"} <= set(TOPICS)
    assert "imu.picked_up" in APPRAISAL_EVENTS
    bus, seen = Bus(), []
    AppraisalAdapter(bus, AppraisalConfig(), lambda name, now, payload: seen.append(name))
    bus.publish("imu.picked_up", ImuEvent(PICKED_UP, 1.0), 1.0)
    assert seen == ["imu.picked_up"]


def test_picked_up_is_a_reflex_trigger():
    assert "picked_up" in REFLEX_TRIGGERS
    assert "startle" in REFLEX_TRIGGER_PRIMITIVES["picked_up"]
    rig = Rig(
        cfg_with(
            rule(name="p", trigger="picked_up", primitive="startle", threshold=1.0, cooldown_s=0)
        )
    )
    rig.tick(3)
    assert rig.stats("p")["fired"] == 0
    rig.bus.publish("imu.picked_up", ImuEvent(PICKED_UP, rig.t), rig.t)
    rig.tick()
    assert rig.stats("p")["fired"] == 1
    assert "reflex.p" in rig.reflex_sources()


# ---- a null IMU


def test_with_no_imu_nothing_runs_and_nothing_is_raised():
    manifest = load_manifest(DESK, allow_unmeasured_dynamics=True)
    assert load_imu_source(manifest, object()) is None  # no entry point for this robot.id
    det = ImuDetector(ImuConfig())
    for _ in range(40):
        assert det.update(None) == []
    assert det.picked_up is False and det.tilted is False
    assert det.hold({"head.yaw": 0.0}, 1.0) is None
