"""CDR-0002: every new motion config field has a default, a unit and a range and applies on hot
reload; the SPEC describes the joint warning."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from joint_fault_cdr0002_test import Rig
from pydantic import BaseModel
from roboemot.config import ConfigStack
from roboemot.config.schema import MotionConfig
from roboemot.config.stack import ConfigError

SPEC = Path(__file__).resolve().parents[3] / "docs" / "specs" / "kickoff.md"

# the motion.* fields before this change
BEFORE = {
    "arbiter.loop_hz", "arbiter.crossfade_ms",
    "idle.breathing_period_s", "idle.breathing_amplitude",
    "app_tick_hz", "ramp_app_commands", "platform_move_grace_s",
    *(
        f"external.{name}"
        for name in (
            "tolerance_rad", "tolerance_m", "lag_window_s", "confirm_s", "late_tick_periods",
            "max_state_age_s", "solo_groups", "recent_events", "still_band_rad",
            "still_band_m", "repeat_margin_s", "same_target_rad", "same_target_m",
            "unreachable_repeats", "steady_offset_rad", "steady_offset_m", "steady_offset_s",
            "hold_back_off_rad", "hold_back_off_m", "sticky_expiry_s",
        )
    ),
}  # fmt: skip


def leaves(model: type[BaseModel], prefix: str = ""):
    for name, info in model.model_fields.items():
        kind = info.annotation
        if isinstance(kind, type) and issubclass(kind, BaseModel):
            yield from leaves(kind, f"{prefix}{name}.")
        else:
            yield prefix + name, info


def new_fields():
    return {path: info for path, info in leaves(MotionConfig) if path not in BEFORE}


def bound(info, *names):
    for meta in info.metadata:
        for name in names:
            if getattr(meta, name, None) is not None:
                return getattr(meta, name)
    return None


def test_each_new_field_has_a_default_a_unit_and_a_range():
    fields = new_fields()
    assert fields, "no new motion config field"
    for path, info in fields.items():
        assert not info.is_required(), path
        assert (info.json_schema_extra or {}).get("unit"), path
        assert bound(info, "ge", "gt") is not None, path
        assert bound(info, "le", "lt") is not None, path
        assert bound(info, "ge", "gt") <= info.default <= bound(info, "le", "lt"), path
        assert info.description, path


def test_each_new_field_is_accepted_on_hot_reload():
    fields = new_fields()
    assert fields, "no new motion config field"
    for path, info in fields.items():
        assert (info.json_schema_extra or {}).get("restart") is False, path
        default, low, high = info.default, bound(info, "ge", "gt"), bound(info, "le", "lt")
        if isinstance(default, int):
            value = default + 1 if default + 1 <= high else default - 1
        else:
            value = min(default * 1.1, high) if default < high else default * 0.9
        stack = ConfigStack()
        rig = Rig()
        rig.run(1.0)
        # the app layer with the admin PIN: a "conservative" field may move either way
        cfg = stack.set(f"motion.{path}", value, layer="app", admin=True)
        rig.loop.apply_config(cfg)
        rig.run(1.0, expect=set())
        current = cfg.motion
        for part in path.split("."):
            current = getattr(current, part)
        assert current == pytest.approx(value), path
        with pytest.raises(ConfigError):
            stack.set(f"motion.{path}", high * 10 + 10, layer="app", admin=True)
        assert low <= value <= high


def test_the_spec_describes_the_detection_the_recovery_and_what_does_not_warn():
    text = SPEC.read_text(encoding="utf-8")
    found = [m.start() for m in re.finditer(r"not\s+responding|not\s+respond", text, re.I)]
    assert found, "the SPEC does not mention a joint that is not responding"
    around = " ".join(text[max(0, i - 3000) : i + 3000] for i in found).lower()
    for pattern in (
        r"joint", r"target", r"follow", r"clear",  # detection and recovery
        r"hand", r"platform", r"lag", r"motors", r"asleep|sleep", r"link",  # no warning
    ):  # fmt: skip
        assert re.search(pattern, around), pattern
