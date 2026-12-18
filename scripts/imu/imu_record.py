"""Record Reachy Mini IMU and head pose per phase, for issue #350 threshold tuning.

Run on the Mac: python3 imu_record.py [--host reachy-mini.local] [--seconds 20] [--out FILE]
Each phase waits for Enter, then polls GET /api/state/full for --seconds and writes one JSON
line per sample with the phase label, compressed when FILE ends in .gz. Nothing on the robot
changes: the script only reads.
"""

import argparse
import json
import time
import urllib.request

from imu_io import opener

PHASES = [
    ("rest_asleep", "Robot asleep (motors off) on the table. Do not touch it."),
    (
        "rest_awake",
        "Robot awake and still on the table (start RoboEmot or wake it). Do not touch it.",
    ),
    (
        "head_moves",
        "Robot awake and moving its head on its own (RoboEmot running). Do not touch it.",
    ),
    ("slow_lift", "Lift the robot SLOWLY about 20 cm, hold it still in the air, put it back."),
    ("fast_lift", "Pick the robot up QUICKLY, hold it, put it back."),
    ("held_walk", "Hold the robot in your hands and walk a few steps, then put it back."),
    (
        "tilt_10",
        "Tilt the robot's base about 10 degrees (a book under one side), hold, then level.",
    ),
    ("tilt_30", "Tilt the base about 30 degrees by hand, hold 3 s, then level."),
    (
        "table_bump",
        "Robot on the table: knock on the table near it a few times, do not touch the robot.",
    ),
]

SLOW_LIFT_PHASES = [
    ("slow_lift_1", "Lift SLOWLY about 10 cm, hold still 5 s in the air, put it back gently."),
    ("slow_lift_2", "Lift SLOWLY about 30 cm, hold still 5 s, put it back gently."),
    ("slow_lift_3", "Lift VERY slowly (about 3 s to go up) about 20 cm, hold 5 s, put it back."),
    ("slow_lift_4", "Lift slowly with the robot leaning back a little, hold 5 s, put it back."),
    ("slow_lift_5", "Lift slowly, hold, lower it halfway, lift again, then put it back."),
    ("not_slide", "Do NOT lift: slide the robot slowly across the table about 20 cm and back."),
    (
        "not_turn",
        "Do NOT lift: turn the robot slowly on the table by hand about 90 degrees and back.",
    ),
    ("not_head", "Do NOT touch: robot awake, RoboEmot running, head moving on its own."),
    ("not_push", "Do NOT lift: push the head gently with a finger a few times."),
]


def main() -> None:
    """Prompt each phase, poll the daemon state for the set time, and append JSON lines."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="reachy-mini.local")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--out", default=f"imu-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    ap.add_argument("--only", nargs="*", help="phase names to record (default: all)")
    ap.add_argument("--set", choices=["all", "slow"], default="all", help="phase list to record")
    args = ap.parse_args()
    phase_list = SLOW_LIFT_PHASES if args.set == "slow" else PHASES
    url = (
        f"http://{args.host}:8000/api/state/full"
        "?with_imu=true&with_target_head_pose=true&with_control_mode=true&with_head_pose=true"
    )
    phases = [p for p in phase_list if not args.only or p[0] in args.only]
    with opener(args.out)(args.out, "at") as out:
        for name, how in phases:
            prompt = f"\n[{name}] {how}\n  Enter = start, s = skip, q = quit: "
            reply = input(prompt).strip().lower()
            if reply == "q":
                break
            if reply == "s":
                continue
            n, errors, t0 = 0, 0, time.monotonic()
            while time.monotonic() - t0 < args.seconds:
                try:
                    with urllib.request.urlopen(url, timeout=2) as r:
                        state = json.load(r)
                except OSError:
                    errors += 1
                    continue
                row = {
                    "phase": name,
                    "t": time.monotonic() - t0,
                    "imu": state.get("imu"),
                    "head_pose": state.get("head_pose"),
                    "target_head_pose": state.get("target_head_pose"),
                    "control_mode": state.get("control_mode"),
                }
                out.write(json.dumps(row) + "\n")
                n += 1
            print(f"  recorded {n} samples ({n / args.seconds:.0f}/s), {errors} errors")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
