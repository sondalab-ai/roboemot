---
name: reachy-mini-sdk-1-16-wsclient-reconnects-only-when-its-socke
description: reachy_mini SDK 1.16 WSClient reconnects only when its socket closes; a daemon backend restart (/daemon/stop + /daemon/start) leaves the socket open but silent (WSServer.stop clears clients without closing), so ReachyMiniDriver.reconnect waits for _is_alive then falls back to a WSClient swap (PR 348, 2026-12-09).
metadata:
  node_type: memory
  loadout_kind: memory
  scope: repo
  created: 2026-12-09
---
