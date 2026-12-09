"""Runs the IMU detector on the motion loop's tick and acts on its edges (SPEC 10, 12).

``on_tick`` is a ``MotionLoop.tick_hooks`` entry, like the reflex engine: it runs at every active
tick, under the loop's lock, and only touches ``core``. Each tick it reads one sample, asks the
source for the head motion of the robot's head state now (so a head move RoboEmot commands is not
a tilt or a lift), feeds the detector and:

- on a tilt edge, feeds the detector's ``Priority.SAFETY`` hold of the pose the loop commands at
  that moment (``liveness=False``: the hold never keeps the watchdog quiet); when the base is
  level again the hold is cleared;
- publishes each edge on the bus (``imu.tilt``, ``imu.picked_up``) for appraisal and reflexes.
  Their subscribers (the appraisal adapter, the reflex engine's inbox) never call the loop.

A source that raises is counted and logged once per error type; the tick goes on.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping

from ..bus import Bus
from ..config.schema import ImuConfig
from ..motion import MotionCore
from .detector import HOLD_SOURCE, ImuDetector, ImuEvent
from .source import ImuSource

log = logging.getLogger(__name__)

HeadState = Callable[[MotionCore], tuple[Mapping[str, float], Mapping[str, float]]]
"""The head's pose (rad) and velocity (rad/s) now, by dof name."""


def commanded_state(core: MotionCore) -> tuple[Mapping[str, float], Mapping[str, float]]:
    """The pose and velocity the loop commands (the limiter's), the default head state."""
    return dict(core.limiter.pos), dict(core.limiter.vel)


class ImuMonitor:
    """The detector on the motion loop's tick; see the module docstring."""

    def __init__(
        self,
        source: ImuSource,
        cfg: ImuConfig,
        bus: Bus | None = None,
        *,
        head_state: HeadState = commanded_state,
    ) -> None:
        self.source = source
        self.detector = ImuDetector(cfg)
        self.bus = bus
        self._head_state = head_state
        self.errors = 0
        self._last_error: str | None = None

    def apply_config(self, cfg: ImuConfig) -> None:
        """Hot reload (SPEC 11A)."""
        self.detector.apply_config(cfg)

    def on_tick(self, now: float, core: MotionCore) -> list[ImuEvent]:
        """One read, one detector step, the hold and the bus; returns the edges raised."""
        try:
            sample = self.source.read()
            commanded = None
            if sample is not None:
                pose, velocity = self._head_state(core)
                commanded = self.source.head_motion(pose, velocity)
        except Exception as exc:
            self._note_error(exc)
            return []
        was_tilted = self.detector.tilted
        events = self.detector.update(sample, commanded)
        if self.detector.tilted and not was_tilted:
            hold = self.detector.hold(dict(core.limiter.pos), now)
            if hold is not None:
                core.feed(hold, liveness=False)
            log.warning("imu: the robot is tilted; holding its pose until it is level")
        elif was_tilted and not self.detector.tilted:
            core.arbiter.clear(HOLD_SOURCE)
            log.info("imu: level again; hold released")
        if self.bus is not None:
            for event in events:
                self.bus.publish(event.kind, event, now)
        return events

    def _note_error(self, exc: Exception) -> None:
        self.errors += 1
        what = type(exc).__name__
        if what != self._last_error:
            log.warning("imu source: %s: %s", what, exc)
            self._last_error = what

    def snapshot(self) -> dict[str, object]:
        """Debug-report state: scalars only."""
        det = self.detector
        return {
            "at_rest": det.at_rest,
            "level": det.level,
            "tilted": det.tilted,
            "picked_up": det.picked_up,
            "errors": self.errors,
        }
