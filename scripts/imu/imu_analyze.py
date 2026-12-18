"""Summarize an imu_record.py recording per phase (issue #350).

Per phase: gyro magnitude (rad/s), accelerometer magnitude (g) and its departure from 1 g,
tilt of gravity from the IMU z axis (deg), head pitch/roll from the daemon pose (deg), and the
longest run where |a - 1 g| > pickup_accel_g and gyro > moving_gyro_rad_s (the current pick-up
rule).
Usage: python3 imu_analyze.py FILE (.jsonl or .jsonl.gz)
"""

import math
import sys
from collections import defaultdict

from imu_io import read_rows

G = 9.80665
PICKUP_ACCEL_G = 0.15
MOVING_GYRO = 0.15


def pct(values: list[float], q: float) -> float:
    """Return the q-quantile (0..1) of values by nearest rank."""
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def main(path: str) -> None:
    """Group samples by phase and print one summary line per phase."""
    phases: dict[str, list[dict]] = defaultdict(list)
    for row in read_rows(path):
        if row.get("imu"):
            phases[row["phase"]].append(row)
    for name, rows in phases.items():
        gyro = [math.dist((0, 0, 0), r["imu"]["gyroscope"]) for r in rows]
        acc = [math.dist((0, 0, 0), r["imu"]["accelerometer"]) / G for r in rows]
        tilt = [
            math.degrees(math.acos(max(-1, min(1, r["imu"]["accelerometer"][2] / G / a))))
            for r, a in zip(rows, acc, strict=True)
        ]
        pitch = [math.degrees(r["head_pose"]["pitch"]) for r in rows if r.get("head_pose")]
        roll = [math.degrees(r["head_pose"]["roll"]) for r in rows if r.get("head_pose")]
        best, start = 0.0, None
        for r, a, g in zip(rows, acc, gyro, strict=True):
            if abs(a - 1) > PICKUP_ACCEL_G and g > MOVING_GYRO:
                start = r["t"] if start is None else start
                best = max(best, r["t"] - start)
            else:
                start = None
        print(
            f"{name:12s} n={len(rows):4d}"
            f" | gyro p50={pct(gyro, 0.5):.4f} p99={pct(gyro, 0.99):.3f}"
            f" max={max(gyro):.3f} rad/s | |a| {min(acc):.2f}..{max(acc):.2f} g,"
            f" max|a-1g|={max(abs(a - 1) for a in acc):.2f}"
            f" | imu tilt {min(tilt):.1f}..{max(tilt):.1f}"
            f" deg | head pitch {min(pitch, default=0):.1f}..{max(pitch, default=0):.1f}"
            f" roll {min(roll, default=0):.1f}..{max(roll, default=0):.1f} deg"
            f" | pick-up rule longest {best:.2f} s"
        )


if __name__ == "__main__":
    main(sys.argv[1])
