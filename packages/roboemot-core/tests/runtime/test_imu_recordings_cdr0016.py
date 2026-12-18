"""CDR-0016: IMU recordings replayed through ImuDetector, and the scripts/imu tooling.

The recording format assumed here: one JSON object per line in a gzip file; a sample line has an
accelerometer triple, a gyroscope triple, an optional quaternion, the head pose (roll, pitch, yaw)
and a time stamp, plus a segment label (rest_awake, head_moves, ...). Key names are matched
through the alias tuples below; a line without an accelerometer is a header and is skipped.
"""

from __future__ import annotations

import gzip
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from roboemot.config.schema import ImuConfig
from roboemot.imu import HeadMotion, ImuSample
from roboemot.imu.detector import PICKED_UP, TILT, ImuDetector

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "tests" / "data" / "imu"
SCRIPTS = ROOT / "scripts" / "imu"
RECORDING = DATA / "imu-350.jsonl.gz"
SCRIPT_NAMES = (
    "imu_record.py",
    "imu_analyze.py",
    "imu_replay.py",
    "imu_detector_replay.py",
    "imu_signals.py",
    "imu_pulse.py",
)

SEGMENT_KEYS = ("segment", "label", "phase", "name", "seg")
STAMP_KEYS = ("stamp", "t", "time", "ts", "timestamp")
ACCEL_KEYS = ("accel", "accelerometer", "acc")
GYRO_KEYS = ("gyro", "gyroscope")
QUAT_KEYS = ("quat", "quaternion")
POSE_KEYS = ("pose", "head", "head_pose")
BAD_KEYS = ("audio", "pcm", "wav", "image", "frame", "jpeg", "jpg", "png", "camera", "video")


def _first(row: dict, keys: tuple[str, ...]):
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
    return None


def _triple(v) -> tuple[float, float, float]:
    if isinstance(v, dict):
        v = [v["x"], v["y"], v["z"]]
    x, y, z = (float(c) for c in v)
    return (x, y, z)


def _rpy(pose) -> tuple[float, float, float]:
    if isinstance(pose, dict):
        return (float(pose["roll"]), float(pose["pitch"]), float(pose["yaw"]))
    r, p, y = (float(c) for c in pose)
    return (r, p, y)


def _head_quaternion(roll, pitch, yaw):
    """(w, x, y, z) of Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        cy * cp * cr + sy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
    )


def _head_rates(roll, pitch, droll, dpitch, dyaw):
    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    return (
        droll - dyaw * sp,
        dpitch * cr + dyaw * sr * cp,
        -dpitch * sr + dyaw * cr * cp,
    )


def _rows(path: Path) -> list[dict]:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _segments(path: Path) -> dict[str, list[tuple[ImuSample, HeadMotion]]]:
    out: dict[str, list[tuple[ImuSample, HeadMotion]]] = {}
    prev: dict[str, tuple[float, tuple[float, float, float]]] = {}
    for row in _rows(path):
        accel = _first(row, ACCEL_KEYS)
        gyro = _first(row, GYRO_KEYS)
        pose = _first(row, POSE_KEYS)
        seg = _first(row, SEGMENT_KEYS)
        stamp = _first(row, STAMP_KEYS)
        if accel is None or gyro is None or pose is None or seg is None or stamp is None:
            continue
        stamp = float(stamp)
        quat = _first(row, QUAT_KEYS)
        sample = ImuSample(
            stamp=stamp,
            accel=_triple(accel),
            gyro=_triple(gyro),
            quat=tuple(float(c) for c in quat) if quat is not None else None,
        )
        roll, pitch, yaw = _rpy(pose)
        rates = (0.0, 0.0, 0.0)
        if seg in prev and stamp > prev[seg][0]:
            dt = stamp - prev[seg][0]
            p = prev[seg][1]
            rates = _head_rates(
                roll, pitch, (roll - p[0]) / dt, (pitch - p[1]) / dt, (yaw - p[2]) / dt
            )
        prev[seg] = (stamp, (roll, pitch, yaw))
        head = HeadMotion(quat=_head_quaternion(roll, pitch, yaw), gyro=rates)
        out.setdefault(str(seg), []).append((sample, head))
    return out


def _replay(name: str) -> list[str]:
    segs = _segments(RECORDING)
    assert name in segs, f"segment {name!r} not in {sorted(segs)}"
    det = ImuDetector(ImuConfig())
    kinds: list[str] = []
    for sample, head in segs[name]:
        kinds += [e.kind for e in det.update(sample, head)]
    return kinds


@pytest.mark.parametrize("name", ["rest_awake", "head_moves", "table_bump"])
def test_quiet_segments_raise_no_tilt_and_no_pickup(name):
    kinds = _replay(name)
    assert TILT not in kinds
    assert PICKED_UP not in kinds


@pytest.mark.parametrize("name", ["fast_lift", "held_walk"])
def test_lift_segments_raise_picked_up(name):
    assert PICKED_UP in _replay(name)


@pytest.mark.parametrize("name", ["tilt_10", "tilt_30"])
def test_tilt_segments_raise_tilt(name):
    assert TILT in _replay(name)


@pytest.mark.parametrize("fname", ["imu-350.jsonl.gz", "imu-365.jsonl.gz"])
def test_recordings_hold_numbers_only(fname):
    path = DATA / fname
    assert path.is_file()

    def check(v):
        if isinstance(v, dict):
            for k, c in v.items():
                assert not any(b in k.lower() for b in BAD_KEYS), k
                check(c)
        elif isinstance(v, list):
            for c in v:
                check(c)
        else:
            assert v is None or isinstance(v, (int, float, bool, str)), type(v)
            if isinstance(v, str):
                assert len(v) < 64, "long string: could be encoded audio or image data"

    rows = _rows(path)
    assert rows
    for row in rows:
        check(row)


def test_scripts_exist_and_find_root_from_their_file():
    for name in SCRIPT_NAMES:
        path = SCRIPTS / name
        assert path.is_file(), name
        text = path.read_text(encoding="utf-8")
        assert "__file__" in text, name
        assert "getcwd" not in text and "Path.cwd" not in text, name


def test_scripts_open_jsonl_gz():
    for name in ("imu_record.py", "imu_analyze.py", "imu_replay.py", "imu_detector_replay.py"):
        assert ".jsonl.gz" in (SCRIPTS / name).read_text(encoding="utf-8"), name


def _ruff() -> list[str]:
    exe = shutil.which("ruff")
    if exe:
        return [exe]
    exe = Path(sys.executable).parent / "ruff"
    if exe.exists():
        return [str(exe)]
    pytest.skip("ruff not installed")


def test_ruff_check_and_format_pass():
    cmd = _ruff()
    targets = [str(SCRIPTS), str(Path(__file__).resolve().with_name("test_imu_recordings.py"))]
    targets = [t for t in targets if Path(t).exists()]
    assert str(SCRIPTS) in targets, "scripts/imu missing"
    for args in (["check"], ["format", "--check"]):
        r = subprocess.run(
            [*cmd, *args, *targets], cwd=ROOT, capture_output=True, text=True, check=False
        )
        assert r.returncode == 0, r.stdout + r.stderr


def test_readme_describes_record_and_replay():
    path = SCRIPTS / "README.md"
    assert path.is_file()
    text = path.read_text(encoding="utf-8").lower()
    assert "imu_record.py" in text
    assert "record" in text
    assert "replay" in text
    assert "imu_detector_replay.py" in text
