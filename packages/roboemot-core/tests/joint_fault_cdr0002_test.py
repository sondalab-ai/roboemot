"""CDR-0002: a joint that repeatedly fails to follow its targets while the motors are enabled is
reported (``MotionLoop.unresponsive_joints``, manifest dof names). Warning only: motion, yield,
hold, resume and motor behaviour stay as they are. Simulated time throughout, no clock."""

from __future__ import annotations

import bisect
import math
from pathlib import Path

import pytest
from roboemot.config import ConfigStack
from roboemot.drivers import MockPoseDriver
from roboemot.manifest import load_manifest
from roboemot.motion import Command, MotionLoop, Priority

REPO = Path(__file__).resolve().parents[3]
REACHY = REPO / "configs" / "manifests" / "reachy-mini-wireless.yaml"
CFG = ConfigStack().effective()
DT = 0.02
STEP_S = 8.0  # how long each commanded pose lasts: longer than the yield grace
TIMEOUT_S = 600.0  # simulated time a dead joint has to be reported (or a repaired one cleared)
RIGHT = "antenna_right"


def pose(right: float, left: float, yaw: float) -> dict[str, float]:
    return {
        "antenna_right": math.radians(right),
        "antenna_left": math.radians(left),
        "head.yaw": math.radians(yaw),
    }


REST = pose(-10, 10, 0)  # the antennas' home
# the right antenna's targets move beyond the tolerance again and again, back home in between
REPEATED = [pose(40, 50, 20), pose(-10, 10, -20), pose(70, 40, 20), pose(-10, 10, -20)]
# targets alternately above and below the place where the right antenna stopped
ALTERNATING = [pose(40, 50, 20), pose(-60, 10, -20)]


class Servo(MockPoseDriver):
    """Simulated servos. ``stuck`` joints never move; while ``external`` the platform drops our
    targets and moves toward ``goal``; ``age_s`` is the age of the state cache; ``max_speed``
    limits the servo; ``broken`` makes every read and reconnect fail."""

    def setup(self) -> None:
        self.pose = dict(self.home)
        self.target = dict(self.home)
        self.stuck: set[str] = set()
        self.external = False
        self.goal: dict[str, float] = {}
        self.tau = 0.1
        self.max_speed: float | None = None
        self.age_s = 0.0
        self.broken = False
        self.clock = 0.0
        self.history: list[tuple[float, dict[str, float]]] = [(0.0, dict(self.pose))]

    def write_pose_targets(self, t, values):
        super().write_pose_targets(t, values)
        if not self.external:
            self.target.update(values)

    def _sample(self) -> int:
        cut = self.clock - self.age_s + 1e-9
        return max(0, bisect.bisect_right(self.history, cut, key=lambda h: h[0]) - 1)

    def read_state(self):
        if self.broken:
            raise OSError("link down")
        return dict(self.history[self._sample()][1])

    def state_seq(self):
        return self._sample()

    def reconnect(self, timeout_s):
        if self.broken:
            raise OSError("link down")

    def motors_enabled(self):
        return self.mode == "active"

    def advance(self, dt: float) -> None:
        for name, value in self.pose.items():
            if name in self.stuck:
                continue
            if self.external:
                d = self.goal.get(name, value) - value
                self.pose[name] += max(-2.0 * dt, min(2.0 * dt, d))
                self.target[name] = self.pose[name]
            elif self.mode == "active":
                step = (self.target[name] - value) * (1 - math.exp(-dt / self.tau))
                if self.max_speed is not None:
                    step = max(-self.max_speed * dt, min(self.max_speed * dt, step))
                self.pose[name] += step
        self.clock += dt
        self.history.append((self.clock, dict(self.pose)))


class Rig:
    def __init__(self, manifest=None) -> None:
        self.manifest = manifest or load_manifest(REACHY, allow_unmeasured_dynamics=True)
        self.t = 0.0
        self.driver = Servo(home={n: d.home for n, d in self.manifest.dofs.items()})
        self.driver.setup()
        self.loop = MotionLoop(
            self.manifest, self.driver, CFG, rate_hz=1 / DT, clock=lambda: self.t
        )
        self.loop.set_mode("active")

    def reported(self) -> set[str]:
        return set(self.loop.unresponsive_joints)

    def tick(self, target: dict[str, float] | None) -> None:
        if target is not None:
            self.loop.feed(Command("app", Priority.COMMANDED, dict(target), self.t))
        self.loop.cycle(self.t, DT)
        self.driver.advance(DT)
        self.t += DT

    def run(self, seconds, target=REST, *, expect: set[str] | None = None) -> None:
        """``seconds`` of ticks; with ``expect``, the report equals it after every one."""
        for _ in range(round(seconds / DT)):
            self.tick(target)
            if expect is not None:
                assert self.reported() == expect, f"at t={self.t:.2f}"

    def cycle(self, targets, seconds, *, expect: set[str] | None = None) -> None:
        for i in range(math.ceil(seconds / STEP_S)):
            self.run(STEP_S, targets[i % len(targets)], expect=expect)

    def cycle_until(self, targets, done) -> None:
        per_step = round(STEP_S / DT)
        for i in range(round(TIMEOUT_S / DT)):
            self.tick(targets[(i // per_step) % len(targets)])
            if done():
                return
        raise AssertionError(f"not reached; reported: {self.reported()}")

    def fail_right_antenna(self, targets=REPEATED) -> None:
        self.run(2.0, expect=set())
        self.driver.stuck = {RIGHT}
        self.cycle_until(targets, lambda: bool(self.reported()))
        assert self.reported() == {RIGHT}


# ---- detection


def test_a_still_joint_with_repeatedly_moving_targets_is_reported_and_only_it():
    rig = Rig()
    rig.fail_right_antenna(REPEATED)
    rig.cycle(REPEATED, 120.0, expect={RIGHT})  # the others followed, and yielded with it


def test_a_stopped_joint_with_targets_alternating_around_it_is_reported():
    rig = Rig()
    rig.fail_right_antenna(ALTERNATING)
    rig.cycle(ALTERNATING, 120.0, expect={RIGHT})


# ---- what does not warn


@pytest.mark.parametrize("offset_rad", [0.0, 0.6])
def test_one_short_push_or_hold_by_a_hand_raises_no_warning(offset_rad):
    rig = Rig()
    rig.cycle(REPEATED, 16.0, expect=set())
    rig.driver.pose[RIGHT] += offset_rad  # pushed (or not), then held
    rig.driver.stuck = {RIGHT}
    rig.run(2.0, REPEATED[0], expect=set())
    assert rig.loop.external_events >= 1  # the loop saw the hand
    rig.driver.stuck = set()
    rig.cycle(REPEATED, 120.0, expect=set())


def test_repeated_sleep_and_wake_moves_raise_no_warning():
    rig = Rig()
    asleep = {
        "head.pitch": 0.4,
        "head.yaw": -0.8,
        "body_yaw": 0.5,
        "antenna_right": math.radians(-170),
    }
    home = dict(rig.driver.home)
    rig.run(2.0, expect=set())
    for i in range(5):  # go to sleep (the motors go off), then wake
        rig.driver.external, rig.driver.goal = True, asleep
        rig.run(3.0, REPEATED[i % 4], expect=set())
        rig.driver.mode = "limp"
        rig.run(4.0, REPEATED[(i + 1) % 4], expect=set())
        rig.driver.mode, rig.driver.goal = "active", home
        rig.run(3.0, REPEATED[(i + 2) % 4], expect=set())
        rig.driver.external = False
        rig.cycle(REPEATED, 24.0, expect=set())
    assert rig.loop.external_events >= 5


def test_platform_moves_with_the_motors_on_raise_no_warning():
    rig = Rig()
    rig.run(2.0, expect=set())
    for i in range(6):
        rig.driver.external = True
        rig.driver.goal = {"head.yaw": -0.8 if i % 2 else 0.8, RIGHT: -1.5 if i % 2 else 1.5}
        rig.run(3.0, REPEATED[i % 4], expect=set())
        rig.driver.external = False
        rig.cycle(REPEATED, 24.0, expect=set())
    assert rig.loop.external_events >= 3


@pytest.mark.parametrize("case", ["slow_servo", "lazy_servo", "old_cache", "late_ticks"])
def test_normal_tracking_lag_raises_no_warning(case):
    rig = Rig()
    if case == "slow_servo":
        rig.driver.max_speed = 0.6
    if case == "lazy_servo":
        rig.driver.tau = 0.4
    if case in ("old_cache", "late_ticks"):
        rig.driver.age_s = 0.5
    targets = [*ALTERNATING, *REPEATED]
    for i in range(24):
        for n in range(1, round(4.0 / DT) + 1):
            rig.tick(targets[i % len(targets)])
            if case == "late_ticks" and n % 7 == 0:  # an overloaded CPU
                rig.driver.advance(0.21)
                rig.t += 0.21
            assert rig.reported() == set(), f"at t={rig.t:.2f}"


# ---- motors off, asleep, link down


def test_no_warning_while_the_motors_are_off():
    rig = Rig()
    rig.fail_right_antenna()
    rig.driver.mode = "limp"  # off, or asleep: the platform holds the motors off
    rig.run(1.0)
    assert rig.loop.motors_off and rig.loop.snapshot()["asleep"] is True
    rig.cycle(REPEATED, 24.0, expect=set())


def test_no_warning_while_the_robot_link_is_down():
    rig = Rig()
    rig.fail_right_antenna()
    rig.driver.broken = True
    rig.run(2.0)
    assert not rig.loop.link.online
    rig.cycle(REPEATED, 24.0, expect=set())


@pytest.mark.parametrize("state", ["motors_off", "link_down"])
def test_nothing_is_raised_from_the_time_the_motors_were_off_or_the_link_down(state):
    rig = Rig()
    rig.run(2.0, expect=set())
    if state == "motors_off":
        rig.driver.mode = "limp"
    else:
        rig.driver.broken = True
    rig.run(2.0)
    rig.driver.stuck = {RIGHT}
    rig.cycle(REPEATED, 200.0, expect=set())
    rig.driver.stuck, rig.driver.mode, rig.driver.broken = set(), "active", False
    rig.cycle(REPEATED, 120.0, expect=set())
    assert rig.loop.link.online and not rig.loop.motors_off


# ---- recovery


def test_the_warning_stays_while_targets_do_not_change_and_during_pauses():
    rig = Rig()
    rig.fail_right_antenna(ALTERNATING)
    rig.run(60.0, ALTERNATING[0], expect={RIGHT})  # constant target: yields, then holds
    assert rig.loop.unreachable_held
    rig.run(30.0, None, expect={RIGHT})  # a pause: nothing is commanded
    rig.run(10.0, ALTERNATING[0], expect={RIGHT})


def test_changed_targets_the_joint_does_not_follow_keep_the_warning():
    rig = Rig()
    rig.fail_right_antenna()
    # a target at the stop, and targets that change within the tolerance: no movement needed
    rig.cycle([REST, pose(-8, 12, 5), pose(-12, 8, -5)], 96.0, expect={RIGHT})
    rig.cycle(REPEATED, 96.0, expect={RIGHT})
    rig.cycle(ALTERNATING, 96.0, expect={RIGHT})


def test_the_warning_clears_only_after_the_joint_follows_changed_targets():
    rig = Rig()
    rig.fail_right_antenna()
    rig.run(40.0, ALTERNATING[0], expect={RIGHT})
    assert rig.loop.unreachable_held
    rig.driver.stuck = set()  # repaired, but nothing new is asked of it
    rig.run(30.0, ALTERNATING[0], expect={RIGHT})
    rig.cycle_until(ALTERNATING, lambda: not rig.reported())
    moved = abs(rig.driver.pose[RIGHT] - rig.driver.home[RIGHT])
    assert moved > CFG.motion.external.still_band_rad  # measurably, not only a new target
    rig.cycle(REPEATED, 96.0, expect=set())


# ---- warning only


def test_a_warning_changes_no_write_yield_hold_or_resume():
    """The decisions of the loop for these samples and targets are the ones it made before the
    warning existed: one yield, one resume, a hold on the repeat, a sticky hold at the next
    target, no write of a held joint, no motor mode change and no range limit."""
    rig = Rig()
    rig.run(2.0)
    rig.driver.stuck = {RIGHT}
    rig.run(40.0, REPEATED[0])
    assert (rig.loop.external_events, rig.loop.snapshot()["unreachable"]) == (2, 1)
    assert rig.loop.unreachable_held and not rig.loop.external
    rig.run(30.0, REPEATED[2])
    snap = rig.loop.snapshot()
    assert (rig.loop.external_events, snap["unreachable"]) == (3, 2)
    assert snap["unreachable_last"]["sticky"] is True
    n = len(rig.driver.writes)
    rig.run(10.0, REPEATED[2])
    later = [values for _, values in rig.driver.writes[n:]]
    assert later and all(RIGHT not in v and "antenna_left" not in v for v in later)
    assert all("head.yaw" in v for v in later)

    rig.cycle_until(REPEATED, lambda: bool(rig.reported()))
    n = len(rig.driver.writes)
    rig.cycle(REPEATED, 64.0)
    written = [v[RIGHT] for _, v in rig.driver.writes[n:] if RIGHT in v]
    assert written and max(written) == pytest.approx(math.radians(70), abs=1e-3)
    assert rig.driver.modes == ["active"]
    assert rig.reported() == {RIGHT}


@pytest.mark.parametrize("method", ["tick", "sample", "yielded", "reset"])
def test_a_bug_in_the_detector_changes_no_write_or_yield(method, monkeypatch):
    """The same samples and targets with a detector that raises: the same writes and yields."""

    def drive(broken: bool) -> Rig:
        rig = Rig()
        if broken:

            def fail(*_args, **_kwargs):
                raise RuntimeError("detector bug")

            monkeypatch.setattr(rig.loop.faults, method, fail)
        rig.loop.set_mode("active")  # resyncs: calls reset
        rig.run(2.0)
        rig.driver.stuck = {RIGHT}
        rig.cycle(ALTERNATING, 64.0)
        return rig

    healthy, broken = drive(False), drive(True)
    assert healthy.reported() == {RIGHT} and broken.reported() == set()
    assert broken.driver.writes == healthy.driver.writes
    assert broken.loop.external_events == healthy.loop.external_events > 0
    assert broken.loop.errors == healthy.loop.errors == 0
