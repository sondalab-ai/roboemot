"""CDR-0010: the ``roboemot.imu`` entry point of reachy-mini-wireless resolves to a source that reads
``mini.imu`` (a dict with ``accelerometer``, ``gyroscope`` and ``quaternion``; ``None`` on Lite and
in simulation) and returns core ``ImuSample`` values."""

from __future__ import annotations

import importlib
import tomllib
from pathlib import Path
from types import SimpleNamespace

from roboemot.imu import ImuSample
from roboemot.manifest import load_manifest
from roboemot.plugins import GROUPS, contract_violation
from roboemot_reachymini import app as app_module
from roboemot_reachymini.platform import ReachyMiniSession

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
MANIFEST = load_manifest(
    app_module.DATA / "reachy-mini-wireless.yaml", allow_unmeasured_dynamics=True
)
READING = {
    "accelerometer": [0.1, -0.2, 9.8],
    "gyroscope": [0.01, 0.02, -0.03],
    "quaternion": [0.9, 0.1, 0.2, 0.3],
    "temperature": 31.0,
}


def entry_target() -> str:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    return data["project"]["entry-points"]["roboemot.imu"]["reachy-mini-wireless"]


def factory():
    module, _, attr = entry_target().partition(":")
    return getattr(importlib.import_module(module), attr)


def session(imu) -> ReachyMiniSession:
    return ReachyMiniSession(SimpleNamespace(imu=imu))


def test_the_entry_point_is_registered_for_the_robot_id_and_meets_the_core_contract():
    assert entry_target().startswith("roboemot_reachymini.imu:")
    assert "roboemot.imu" in GROUPS
    assert contract_violation("roboemot.imu", factory()) is None


def test_the_source_returns_accelerometer_gyroscope_and_quaternion_samples():
    src = factory()(MANIFEST, session(dict(READING)))
    got = src.read()
    assert isinstance(got, ImuSample)
    assert tuple(got.accel) == (0.1, -0.2, 9.8)
    assert tuple(got.gyro) == (0.01, 0.02, -0.03)
    assert tuple(got.quat) == (0.9, 0.1, 0.2, 0.3)  # (w, x, y, z) as the SDK gives it
    assert isinstance(got.stamp, float)


def test_a_null_imu_gives_no_sample():
    src = factory()(MANIFEST, session(None))  # Lite and simulation
    assert src is None or src.read() is None
