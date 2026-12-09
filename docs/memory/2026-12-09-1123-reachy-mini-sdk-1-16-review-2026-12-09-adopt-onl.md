---
name: 2026-12-09-1123-reachy-mini-sdk-1-16-review-2026-12-09-adopt-onl
description: Reachy Mini SDK 1.16 review (2026-12-09): adopt only the SDK's own websocket reconnect (issue 342). Keep SDK head wobbler, speech tapper, daemon face tracking, recorded moves and goto_target unused: they move the head outside RoboEmot's arbiter and safety limiter (SPEC 4A, 12). Keep RoboEmot's YuNet: the SDK FaceDetector's yunet_2026may has weights identical to our 2023mar (Pollen HF model card). IMU picked-up/tilt is new work (issue 343), not a replacement.
metadata:
  node_type: memory
  loadout_kind: decision
  scope: repo
  created: 2026-12-09
  status: active
---

# Reachy Mini SDK 1.16 review (2026-12-09): adopt only the SDK's own websocket reconnect (issue 342). Keep SDK head wobbler, speech tapper, daemon face tracking, recorded moves and goto_target unused: they move the head outside RoboEmot's arbiter and safety limiter (SPEC 4A, 12). Keep RoboEmot's YuNet: the SDK FaceDetector's yunet_2026may has weights identical to our 2023mar (Pollen HF model card). IMU picked-up/tilt is new work (issue 343), not a replacement.

## Context

## Decision

## Alternatives considered

## Rationale
