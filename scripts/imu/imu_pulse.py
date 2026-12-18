"""Count lift-shaped vertical pulses per phase (issue #365).

A lift accelerates up (smoothed world-vertical acceleration above +T) and then slows down
(below -T) within WINDOW_S; a put-down does the opposite. Prints, per threshold T (g), the
number of up-then-down pairs in each phase.
Usage: python3 imu_pulse.py FILE [FILE ...] (.jsonl or .jsonl.gz)
"""

import math
import sys
from collections import defaultdict

from imu_io import read_rows

G = 9.80665
SMOOTH_S = 0.3
WINDOW_S = 3.0
THRESHOLDS = (0.02, 0.03, 0.04, 0.05)


def rotate(q: tuple, v: tuple) -> tuple:
    """Rotate vector v by unit quaternion q = (w, x, y, z)."""
    w, x, y, z = q
    vx, vy, vz = v
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return (
        vx + w * tx + y * tz - z * ty,
        vy + w * ty + z * tx - x * tz,
        vz + w * tz + x * ty - y * tx,
    )


def pairs(ts: list[float], az: list[float], thr: float) -> int:
    """Count +thr crossings followed by a -thr crossing within WINDOW_S (non-overlapping)."""
    count, i = 0, 0
    while i < len(ts):
        if az[i] > thr:
            j = i
            while j < len(ts) and ts[j] - ts[i] <= WINDOW_S and az[j] > -thr:
                j += 1
            if j < len(ts) and ts[j] - ts[i] <= WINDOW_S:
                count += 1
                while j < len(ts) and az[j] < 0:
                    j += 1
                i = j
                continue
        i += 1
    return count


def main(paths: list[str]) -> None:
    """Print pulse-pair counts per phase and threshold."""
    print(f"{'phase':14s} " + " ".join(f"T={t:.2f}g" for t in THRESHOLDS))
    for path in paths:
        by: dict[str, list[dict]] = defaultdict(list)
        for r in read_rows(path):
            if r.get("imu"):
                by[r["phase"]].append(r)
        for phase, rows in by.items():
            ts, raw = [], []
            for r in rows:
                q = r["imu"]["quaternion"]
                n = math.sqrt(sum(c * c for c in q)) or 1.0
                unit = tuple(c / n for c in q)
                raw.append(rotate(unit, tuple(r["imu"]["accelerometer"]))[2] / G - 1)
                ts.append(r["t"])
            sm = []
            for i, t in enumerate(ts):
                win = [raw[j] for j in range(i, -1, -1) if t - ts[j] <= SMOOTH_S]
                sm.append(sum(win) / len(win))
            print(f"{phase:14s} " + " ".join(f"{pairs(ts, sm, t):7d}" for t in THRESHOLDS))


if __name__ == "__main__":
    main(sys.argv[1:])
