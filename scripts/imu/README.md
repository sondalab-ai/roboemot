# IMU tuning tools

Record the robot's IMU and head pose, then replay the recording through RoboEmot's own detector
(`ImuDetector`, `packages/roboemot-core/src/roboemot/imu/detector.py`) to check the `imu`
thresholds (`ImuConfig`) without the robot. Nothing here ships in the library.

The scripts run from any directory and use the RoboEmot sources of the checkout they are in. Use
the development environment (`CLAUDE.md`): the replay needs RoboEmot's dependencies. Recordings
are JSON lines, plain (`.jsonl`) or compressed (`.jsonl.gz`); every script takes both.

## 1. Record a session

The robot must be on, with its daemon reachable on port 8000. On your computer:

```bash
python scripts/imu/imu_record.py --host reachy-mini.local --seconds 20 --out session.jsonl.gz
```

For each phase (at rest, head moving, lifts, tilts, a table bump) the script says what to do with
the robot and waits: Enter starts it, `s` skips it, `q` quits. It then polls the daemon
(`GET /api/state/full`) for `--seconds` and writes one line per sample. It only reads: nothing on
the robot changes.

- `--set slow` records the slow-lift phases and their look-alikes (slide, turn, push) instead.
- `--only fast_lift tilt_10` records only these phases.
- Without `--out` the file is `imu-<date>-<time>.jsonl` in the current directory. An existing file
  is appended to, so use a new name for each session: a phase recorded twice in one file restarts
  its clock in the middle and gives wrong results.

## 2. Replay it through the detector

```bash
python scripts/imu/imu_detector_replay.py session.jsonl.gz
python scripts/imu/imu_detector_replay.py session.jsonl.gz pickup_hold_s=0.3 pickup_accel_g=0.2
```

The first command uses the default `ImuConfig`; `field=value` arguments override its fields. Each
phase gets a fresh `ImuDetector`, fed with the samples and the head motion (the recorded head
pose, and its rates from the difference between consecutive poses). One line per phase gives:

- `residual spin`: gyroscope magnitude after the head motion is subtracted (median and p90);
- `at rest` and `tilted`: share of the samples at rest, and seconds tilted;
- `events`: each `tilt` and `picked_up` event with its time in the phase;
- `picked_up at end`: the state after the last sample.

## Other views of a recording

| Script | Prints per phase |
| --- | --- |
| `imu_analyze.py FILE` | gyroscope, accelerometer, tilt and head pose ranges |
| `imu_replay.py FILE` | the detector's tilt, with and without the head pose subtracted |
| `imu_signals.py FILE` | candidate signals for a slow lift |
| `imu_pulse.py FILE [FILE ...]` | count of lift-shaped vertical pulses, per threshold |

`imu_io.py` is shared code, not a script.

## Recordings in the repo

`tests/data/imu/imu-350.jsonl.gz` (default phases) and `tests/data/imu/imu-365.jsonl.gz` (slow
lifts) come from the robot. `packages/roboemot-reachymini/tests/test_imu_tools_cdr0020.py` replays
the first one with the default `ImuConfig` and checks which phases raise an event.
