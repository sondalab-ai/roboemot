"""Compare candidate slow-lift signals per phase of an imu_record.py recording (issue #365).

Signals per phase:
- spin: residual gyro (head rates subtracted) p50 / p90 in rad/s; hand tremor raises it.
- az: vertical acceleration in the world frame minus 1 g (quaternion-rotated), p99 abs in g.
- vz: leaky integral of az (time constant TAU_S), peak abs in m/s.
- dz: leaky double integral (vertical displacement estimate), peak abs in cm.
- tremor: share of 1 s windows where the residual spin stays above TREMOR_RAD_S all window.
Usage: python3 imu_signals.py FILE (.jsonl or .jsonl.gz)
"""

import math
import sys
from collections import defaultdict

from imu_io import add_repo_paths, read_rows

G = 9.80665
TAU_S = 1.0
TREMOR_RAD_S = 0.03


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


def main(path: str) -> None:
    """Print one line of signal statistics per phase."""
    add_repo_paths()
    from roboemot_reachymini.imu import head_rates

    by: dict[str, list[dict]] = defaultdict(list)
    for r in read_rows(path):
        if r.get("imu") and r.get("head_pose"):
            by[r["phase"]].append(r)
    for phase, rows in by.items():
        spins, azs, vz, dz, vpk, dpk, prev = [], [], 0.0, 0.0, 0.0, 0.0, None
        for r in rows:
            p, imu = r["head_pose"], r["imu"]
            n = math.sqrt(sum(c * c for c in imu["quaternion"])) or 1.0
            q = tuple(c / n for c in imu["quaternion"])
            az = rotate(q, tuple(imu["accelerometer"]))[2] / G - 1.0
            if prev is not None:
                dt = max(r["t"] - prev["t"], 1e-3)
                pp = prev["head_pose"]
                rates = head_rates(
                    p["roll"],
                    p["pitch"],
                    (p["roll"] - pp["roll"]) / dt,
                    (p["pitch"] - pp["pitch"]) / dt,
                    (p["yaw"] - pp["yaw"]) / dt,
                )
                spins.append(math.dist(imu["gyroscope"], rates))
                k = math.exp(-dt / TAU_S)
                vz = vz * k + az * G * dt
                dz = dz * k + vz * dt
                vpk, dpk = max(vpk, abs(vz)), max(dpk, abs(dz))
            azs.append(abs(az))
            prev = r
        s, a = sorted(spins), sorted(azs)
        windows, held = 0, 0
        for i in range(0, len(rows) - 30, 15):
            windows += 1
            held += all(x > TREMOR_RAD_S for x in spins[i : i + 30])
        print(
            f"{phase:12s} spin p50={s[len(s) // 2]:.3f} p90={s[int(0.9 * len(s))]:.3f}"
            f" | az p99={a[int(0.99 * len(a))]:.3f} g | vz peak={vpk:.2f} m/s"
            f" | dz peak={100 * dpk:.1f} cm | tremor windows {held}/{windows}"
        )


if __name__ == "__main__":
    main(sys.argv[1])
