"""CDR-0015: pick-up hold default 0.15 s, pick-up values described as measured."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from roboemot.config.schema import ImuConfig
from roboemot.imu import PICKED_UP, ImuDetector, ImuSample

G = 9.80665
LIFT = ((0.0, 0.0, 1.5 * G), (0.5, 0.0, 0.0))  # 0.5 g off 1 g, 0.5 rad/s


def lift_events(cfg: ImuConfig, duration: float) -> list[float]:
    """Stamps of imu.picked_up events for a lift signature from t=0 to t=duration (20 ms steps)."""
    det = ImuDetector(cfg)
    stamps: list[float] = []
    steps = round(duration / 0.02)
    for i in range(steps + 1):
        t = i * 0.02
        for ev in det.update(ImuSample(t, LIFT[0], LIFT[1], None)):
            if ev.kind == PICKED_UP:
                stamps.append(ev.stamp)
    return stamps


def test_defaults() -> None:
    cfg = ImuConfig()
    assert cfg.pickup_hold_s == 0.15
    assert cfg.pickup_accel_g == 0.15
    assert cfg.putdown_rest_s == 2.0


def test_pickup_hold_range_unchanged() -> None:
    assert ImuConfig(pickup_hold_s=0.05).pickup_hold_s == 0.05
    assert ImuConfig(pickup_hold_s=10).pickup_hold_s == 10
    for bad in (0.04, 10.5):
        with pytest.raises(ValidationError):
            ImuConfig(pickup_hold_s=bad)


def test_default_detector_raises_after_default_hold() -> None:
    stamps = lift_events(ImuConfig(), 0.5)
    assert len(stamps) == 1
    assert stamps[0] == pytest.approx(0.15, abs=0.021)


def test_default_detector_ignores_shorter_signature() -> None:
    assert lift_events(ImuConfig(), 0.12) == []


def test_explicit_hold_half_second_still_needed() -> None:
    cfg = ImuConfig(pickup_hold_s=0.5)
    assert lift_events(cfg, 0.4) == []
    stamps = lift_events(cfg, 0.8)
    assert len(stamps) == 1
    assert stamps[0] == pytest.approx(0.5, abs=0.021)


@pytest.mark.parametrize("name", ["pickup_accel_g", "pickup_hold_s", "putdown_rest_s"])
def test_descriptions_not_unmeasured(name: str) -> None:
    desc = ImuConfig.model_fields[name].description or ""
    assert desc
    assert "unmeasured" not in desc.lower()
    assert "tune on the robot" not in desc.lower()
