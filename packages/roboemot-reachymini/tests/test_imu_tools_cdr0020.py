"""CDR-0020: the raw IMU tuning tools in scripts/imu/ and the replay of the imu-350 recording."""

import gzip
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts" / "imu"
GZ = ROOT / "tests" / "data" / "imu" / "imu-350.jsonl.gz"
ONE_FILE_SCRIPTS = [
    "imu_analyze.py",
    "imu_detector_replay.py",
    "imu_pulse.py",
    "imu_replay.py",
    "imu_signals.py",
]


def run(script: str, *args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPTS / script), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.fixture
def plain(tmp_path) -> Path:
    path = tmp_path / "imu-350.jsonl"
    path.write_bytes(gzip.decompress(GZ.read_bytes()))
    return path


@pytest.mark.parametrize("script", ONE_FILE_SCRIPTS)
def test_gz_and_plain_give_the_same_rows(script, plain, tmp_path):
    from_gz = run(script, str(GZ), cwd=tmp_path)
    from_plain = run(script, str(plain), cwd=tmp_path)
    assert from_plain.returncode == 0, from_plain.stderr
    assert from_gz.returncode == 0, from_gz.stderr
    assert from_gz.stdout.strip()
    assert from_gz.stdout == from_plain.stdout


@pytest.mark.parametrize("script", ["imu_replay.py", "imu_signals.py", "imu_detector_replay.py"])
def test_runs_from_any_directory_without_repo_root(script, tmp_path):
    other = tmp_path / "elsewhere"
    other.mkdir()
    result = run(script, str(GZ), cwd=other)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()


def test_detector_replay_prints_per_phase_summary_and_takes_overrides(tmp_path):
    result = run("imu_detector_replay.py", str(GZ), "pickup_hold_s=0.5", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "'pickup_hold_s': 0.5" in result.stdout
    lines = [ln for ln in result.stdout.splitlines() if "residual spin" in ln]
    assert lines
    for ln in lines:
        for part in ("at rest", "tilted", "events:", "picked_up at end:"):
            assert part in ln


def test_ruff_check_and_format_pass():
    probe = subprocess.run(
        [sys.executable, "-m", "ruff", "--version"], capture_output=True, text=True
    )
    if probe.returncode != 0:
        pytest.skip("ruff is not installed")
    for args in (["check"], ["format", "--check"]):
        result = subprocess.run(
            [sys.executable, "-m", "ruff", *args, str(SCRIPTS)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr


def test_readme_describes_record_and_replay():
    text = (SCRIPTS / "README.md").read_text()
    assert "imu_record.py" in text
    assert "ImuDetector" in text
    assert "imu_detector_replay.py" in text


def phase_events() -> dict[str, list[str]]:
    """Replay imu-350 with default ImuConfig: the kinds of event per phase."""
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "imu_detector_replay.py"), str(GZ)],
        cwd=ROOT.parent,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    out: dict[str, list[str]] = {}
    for ln in result.stdout.splitlines():
        m = re.match(r"(\S+)\s+residual spin.*\| events: (.*) \| picked_up at end", ln)
        if m:
            out[m.group(1)] = re.findall(r"(tilt|picked_up)@", m.group(2))
    return out


@pytest.mark.parametrize("phase", ["rest_awake", "head_moves", "table_bump"])
def test_imu350_no_event_at_rest_head_moves_and_bump(phase):
    assert phase_events()[phase] == []


@pytest.mark.parametrize("phase", ["fast_lift", "held_walk"])
def test_imu350_picked_up_event_when_lifted(phase):
    assert "picked_up" in phase_events()[phase]


@pytest.mark.parametrize("phase", ["tilt_10", "tilt_30"])
def test_imu350_tilt_event_when_tilted(phase):
    assert "tilt" in phase_events()[phase]
