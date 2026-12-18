"""Replay an imu_record.py JSONL file through RoboEmot's landed ImuDetector (issue #350).

Per phase (fresh detector each): residual spin after the head motion is subtracted, the share
of samples at rest, tilt events and time tilted, picked_up events. Overrides of ImuConfig
fields can be passed as key=value after REPO_ROOT.
Usage: python3 imu_detector_replay.py FILE REPO_ROOT [field=value ...]
"""

import json
import math
import sys
from collections import defaultdict


def main(path: str, repo: str, overrides: list[str]) -> None:
    """Feed every phase's samples with measured head motion into a fresh detector."""
    sys.path[:0] = [f"{repo}/packages/roboemot-core/src", f"{repo}/packages/roboemot-reachymini/src"]
    from roboemot.config.schema import ImuConfig
    from roboemot.imu.detector import ImuDetector, ImuSample, tilt_deg
    from roboemot.imu.detector import HeadMotion
    from roboemot_reachymini.imu import head_quaternion, head_rates

    cfg = ImuConfig(**{k: float(v) for k, v in (o.split("=") for o in overrides)})
    rows_by: dict[str, list[dict]] = defaultdict(list)
    for line in open(path):
        row = json.loads(line)
        if row.get("imu") and row.get("head_pose"):
            rows_by[row["phase"]].append(row)
    print(f"config: {cfg.model_dump()}")
    for phase, rows in rows_by.items():
        det = ImuDetector(cfg)
        spins, rest, tilted_s, events, prev = [], 0, 0.0, [], None
        for row in rows:
            p, imu = row["head_pose"], row["imu"]
            if prev is None:
                rates = (0.0, 0.0, 0.0)
            else:
                dt = max(row["t"] - prev["t"], 1e-3)
                pp = prev["head_pose"]
                rates = head_rates(
                    p["roll"], p["pitch"], (p["roll"] - pp["roll"]) / dt,
                    (p["pitch"] - pp["pitch"]) / dt, (p["yaw"] - pp["yaw"]) / dt,
                )
            head = HeadMotion(quat=head_quaternion(p["roll"], p["pitch"], p["yaw"]), gyro=rates)
            sample = ImuSample(
                stamp=row["t"], accel=tuple(imu["accelerometer"]),
                gyro=tuple(imu["gyroscope"]), quat=tuple(imu["quaternion"]),
            )
            g = sample.gyro
            spins.append(math.dist(g, rates))
            for ev in det.update(sample, head):
                events.append(f"{str(next(iter(vars(ev).values()))).split('.')[-1]}@{ev.stamp:.1f}s")
            if det.tilted and prev is not None:
                tilted_s += row["t"] - prev["t"]
            rest += det.at_rest
            prev = row
        s = sorted(spins)
        print(
            f"{phase:12s} residual spin p50={s[len(s) // 2]:.3f} p90={s[int(.9 * len(s))]:.3f}"
            f" rad/s | at rest {100 * rest / len(rows):3.0f}% | tilted {tilted_s:4.1f}s"
            f" | events: {' '.join(events) or 'none'} | picked_up at end: {det.picked_up}"
        )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
