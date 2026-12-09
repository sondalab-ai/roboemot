"""CDR-0010: every IMU threshold is a config field with a default, a unit and a range; an
out-of-range value is rejected; the rest and tilt defaults are the measured ones."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from roboemot.config.schema import ImuConfig, RoboEmotConfig

FIELDS = (
    "rest_gyro_rad_s",
    "moving_gyro_rad_s",
    "level_tolerance_deg",
    "pickup_accel_g",
    "pickup_hold_s",
    "putdown_rest_s",
)


def bound(info, *names):
    for meta in info.metadata:
        for name in names:
            if getattr(meta, name, None) is not None:
                return getattr(meta, name)
    return None


def test_the_measured_defaults_are_pollens_numbers():
    cfg = RoboEmotConfig().imu
    assert cfg.rest_gyro_rad_s == pytest.approx(0.007)
    assert cfg.moving_gyro_rad_s == pytest.approx(0.15)
    assert cfg.level_tolerance_deg == pytest.approx(5.0)


def test_every_threshold_is_a_field_with_a_default_a_unit_and_a_range():
    fields = ImuConfig.model_fields
    assert set(FIELDS) <= set(fields)
    for name, info in fields.items():
        assert not info.is_required(), name
        assert (info.json_schema_extra or {}).get("unit"), name
        assert info.description, name
        low, high = bound(info, "ge", "gt"), bound(info, "le", "lt")
        assert low is not None and high is not None, name
        assert low <= info.default <= high, name


@pytest.mark.parametrize("name", FIELDS)
def test_an_out_of_range_value_is_rejected(name):
    info = ImuConfig.model_fields[name]
    low, high = bound(info, "ge", "gt"), bound(info, "le", "lt")
    for bad in (high * 10 + 10, low - max(abs(low), 1.0)):
        with pytest.raises(ValidationError):
            RoboEmotConfig.model_validate({"imu": {name: bad}})
    ok = RoboEmotConfig.model_validate({"imu": {name: high}})
    assert getattr(ok.imu, name) == pytest.approx(high)
