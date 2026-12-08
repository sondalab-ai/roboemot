"""A joint that does not respond (SPEC 12A): its targets move and it stays still.

The motion loop owns one :class:`JointFaults` and feeds it the commands and samples it already
has. It only reports: nothing here changes what the loop writes, yields, holds or resumes.

**Detection**, per joint. An attempt fails when the joint has been commanded further than the
divergence tolerance (``motion.external.tolerance_*``) from where it stands, on either side, for
``lag_window_s + max_state_age_s`` in loop ticks while it was written, and it never left
``motion.joint_fault.still_*`` of that place. Divergence needs as long to be confirmed, plus
``confirm_s`` (``external.ExternalControl.judge``), so the attempt fails before the loop yields.
The next attempt counts only once the arbiter's target has moved by more than the tolerance. After
``attempts`` failed ones, spread over at least ``min_s``, the joint is reported. Any movement of the
joint starts the count again (it follows, or a hand or the platform moves it), and so do motors
off, a lost link and a yield caused by a joint that had not failed an attempt (a hand or a platform
move on the robot: what it did to the other joints is no evidence).

**Recovery.** A reported joint stays reported until it followed ``follow_moves`` changes of its
target: after the change, while written, it moved by more than ``follow_*`` toward the target and
came within the tolerance of its command. A failed attempt starts that count again.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from ..config.schema import MotionConfig
from ..manifest import Dof

log = logging.getLogger(__name__)


@dataclass
class _Joint:
    kind: str
    tolerance: float = 0.0
    still: float = 0.0
    follow: float = 0.0
    place: float | None = None  # where it stands: the last measured value it moved to
    away: int = 0  # ticks commanded away from there in this attempt
    failed: int = 0  # failed attempts since it last moved
    failed_since: float = 0.0
    failed_target: float | None = None  # the last failed target, until the target leaves it
    reported: bool = False
    asked: float | None = None  # reported: the target it was last seen to be given
    start: float | None = None  # where it stood when that target changed (None: nothing to follow)
    followed: int = 0

    def restart(self) -> None:
        """Forget the evidence; a warning stays."""
        self.away, self.failed, self.failed_target = 0, 0, None


class JointFaults:
    """Per-joint fault state for :class:`~roboemot.motion.loop.MotionLoop`, called under its lock.
    ``reported`` is replaced whole, so any thread may read it."""

    def __init__(self, dofs: dict[str, Dof], cfg: MotionConfig, rate_hz: float) -> None:
        self.rate_hz = rate_hz
        self.reported: tuple[str, ...] = ()
        self._joints = {n: _Joint(d.kind) for n, d in dofs.items()}
        self.configure(cfg)

    def configure(self, cfg: MotionConfig) -> None:
        """Hot reload (SPEC 11A): the thresholds change, the state stays."""
        ext, fault = cfg.external, cfg.joint_fault
        self.cfg = fault
        # the commands an old sample may still show, counted as ExternalControl does
        self._patience = max(1, math.ceil(ext.lag_window_s * self.rate_hz)) + math.ceil(
            ext.max_state_age_s * self.rate_hz
        )
        for j in self._joints.values():
            linear = j.kind == "translation"
            j.tolerance = ext.tolerance_m if linear else ext.tolerance_rad
            j.still = fault.still_m if linear else fault.still_rad
            j.follow = fault.follow_m if linear else fault.follow_rad

    def reset(self) -> None:
        """Not driving, or re-aligned to the measured pose: no earlier sample is evidence."""
        for j in self._joints.values():
            j.restart()
            j.place, j.start = None, None

    def yielded(self, joint: str) -> None:
        """The loop yields because ``joint`` diverged."""
        if self._joints[joint].failed == 0:  # not a joint that stays still: something moves it
            for j in self._joints.values():
                j.restart()

    def tick(
        self, commanded: dict[str, float], goal: dict[str, float], held: frozenset[str]
    ) -> None:
        """One writing tick: the commands, the arbiter's targets and the dofs not written."""
        for name, j in self._joints.items():
            if j.failed_target is not None and abs(goal[name] - j.failed_target) > j.tolerance:
                j.failed_target = None
            if name in held or j.place is None:
                j.away = 0
            elif j.failed_target is None and abs(commanded[name] - j.place) > j.tolerance:
                j.away += 1

    def sample(
        self,
        now: float,
        measured: dict[str, float],
        commanded: dict[str, float],
        goal: dict[str, float],
        held: frozenset[str],
        *,
        late: bool,
    ) -> None:
        """A new state sample, after :meth:`tick`. One read in a ``late`` tick may show a movement
        but no lack of it."""
        for name, j in self._joints.items():
            value = measured.get(name)
            if value is None:
                continue
            if j.place is None or abs(value - j.place) > j.still:
                j.restart()
                j.place = value
            elif not late and j.away >= self._patience:
                self._fail(name, j, now, goal[name])
            if j.reported:
                self._recover(name, j, value, commanded[name], goal[name], name in held)

    def _fail(self, name: str, j: _Joint, now: float, target: float) -> None:
        if j.failed == 0:
            j.failed_since = now
        j.failed += 1
        j.away, j.failed_target = 0, target
        j.start, j.followed = None, 0
        enough = j.failed >= self.cfg.attempts and now - j.failed_since >= self.cfg.min_s
        if enough and not j.reported:
            j.reported, j.asked = True, target
            self._update()
            log.warning("motion: %s is not responding (stopped at %.3f)", name, j.place)

    def _recover(
        self, name: str, j: _Joint, value: float, command: float, target: float, held: bool
    ) -> None:
        if j.asked is None or abs(target - j.asked) > max(j.tolerance, j.follow):
            j.asked, j.start = target, value
        if j.start is None:
            return
        if held:  # not written: a movement now is not ours
            j.start = value
            return
        moved = value - j.start
        toward = moved * (j.asked - j.start) > 0.0
        if not toward or abs(moved) <= j.follow or abs(value - command) > j.tolerance:
            return
        j.start = None
        j.followed += 1
        if j.followed >= self.cfg.follow_moves:
            j.reported, j.asked, j.followed = False, None, 0
            j.restart()
            self._update()
            log.info("motion: %s is responding again", name)

    def _update(self) -> None:
        self.reported = tuple(n for n, j in self._joints.items() if j.reported)
