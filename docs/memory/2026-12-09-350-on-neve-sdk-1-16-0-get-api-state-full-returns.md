---
name: 2026-12-09-350-on-neve-sdk-1-16-0-get-api-state-full-returns
description: 2026-12-09 #350 on Neve (SDK 1.16.0): GET /api/state/full returns imu only with ?with_imu=true; asleep head droops 30 deg pitch and the head IMU reads 31 deg tilt, which the landed tilt code reduces to 0.4-1.3 deg after subtracting the measured head pose; rest gyro p50 0.004, p99 0.007 rad/s. Recorder scripts live in ~/imu-350/.
metadata:
  node_type: memory
  loadout_kind: memory
  scope: repo
  created: 2026-12-18
---
