"""Replay an imu_record.py JSONL file through RoboEmot's landed tilt code (issue #350).

Prints per phase the tilt the detector computes after it subtracts the measured head pose,
once from the quaternion and once from the accelerometer, against level_tolerance_deg.
Usage: python3 imu_replay.py FILE REPO_ROOT
"""

import json
import sys
from collections import defaultdict


def main(path: str, repo: str) -> None:
    """Load the landed detector code from REPO_ROOT and print tilt ranges per phase."""
    sys.path[:0] = [f"{repo}/packages/roboemot-core/src", f"{repo}/packages/roboemot-reachymini/src"]
    from roboemot.imu.detector import HeadMotion, ImuSample, tilt_deg
    from roboemot_reachymini.imu import head_quaternion

    tilts: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for line in open(path):
        row = json.loads(line)
        imu, pose = row.get("imu"), row.get("head_pose")
        if not imu or not pose:
            continue
        head = HeadMotion(quat=head_quaternion(pose["roll"], pose["pitch"], pose["yaw"]))
        for name, quat in (("quat", tuple(imu["quaternion"])), ("accel", None)):
            sample = ImuSample(
                stamp=row["t"], accel=tuple(imu["accelerometer"]),
                gyro=tuple(imu["gyroscope"]), quat=quat,
            )
            for label, motion in ((f"{name}-raw", None), (f"{name}-minus-head", head)):
                t = tilt_deg(sample, motion)
                if t is not None:
                    tilts[row["phase"]][label].append(t)
    for phase, by in tilts.items():
        cells = " | ".join(f"{k} {min(v):.1f}..{max(v):.1f}" for k, v in by.items())
        print(f"{phase:12s} {cells} deg")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
