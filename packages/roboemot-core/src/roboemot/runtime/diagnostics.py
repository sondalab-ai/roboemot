"""The runtime's debug report sources (SPEC 12A): one section per part, counts and states only."""

from __future__ import annotations

import os
import time

from roboemot import priority
from roboemot.config import ConfigStack
from roboemot.diagnostics import Diagnostics, FnSource, Target, platform_sources
from roboemot.diagnostics.system import local_sources
from roboemot.manifest import Manifest
from roboemot.vision.service import world_snapshot

from .assembly import Pipeline
from .host import RuntimeHost
from .reports import affect_report, register_report


def build_diagnostics(
    host: RuntimeHost, stack: ConfigStack, manifest: Manifest, p: Pipeline
) -> Diagnostics:
    """The registry of debug sources over the built parts, plus the robot's own sources
    registered under its ``robot.id``."""
    listener, bargein, affect = p.listener, p.bargein, p.runner.engine
    return Diagnostics().add(
        *local_sources(process_pid=os.getpid()),
        *platform_sources(manifest.robot.id, Target()),
        # lambdas, not bound methods: each part is looked up when its section is collected
        FnSource("roboemot.motion", lambda: p.loop.snapshot()),
        FnSource("roboemot.sleep", lambda: p.sleep.snapshot(time.monotonic())),
        FnSource("roboemot.network", lambda: p.network.snapshot()),
        FnSource(
            "roboemot.realtime_route",
            lambda: r.snapshot() if (r := host.realtime_route) is not None else {"state": "off"},
        ),
        FnSource(
            "roboemot.skill_packs",
            lambda: s.report() if (s := host.skill_packs) is not None else {"state": "off"},
        ),
        FnSource("roboemot.vision", lambda: p.perception.vision_snapshot()),
        FnSource("roboemot.world", lambda: world_snapshot(p.world.entries, time.monotonic())),
        FnSource("roboemot.attention", lambda: p.selector.snapshot()),
        FnSource(
            "roboemot.surroundings",
            lambda: s.state() if (s := host.surroundings) is not None else {"state": "off"},
        ),
        FnSource("roboemot.registry", lambda: p.perception.registry_snapshot()),
        FnSource("roboemot.register", lambda: register_report(p.tracker)),
        FnSource("roboemot.circadian", lambda: p.circ.snapshot()),
        FnSource("roboemot.alone", lambda: p.alone.snapshot(time.monotonic())),
        FnSource("roboemot.fist_stop", lambda: p.fist_stop.snapshot()),
        FnSource("roboemot.reflexes", lambda: p.reflexes.snapshot()),
        # the monitor's cached scalars: never reads the source or takes the loop's lock
        FnSource(
            "roboemot.imu",
            lambda: m.snapshot() if (m := p.imu) is not None else {"state": "off"},
        ),
        FnSource(
            "roboemot.voice",
            lambda: (
                {
                    **listener.snapshot(),
                    **({"conversation": c.snapshot()} if (c := host.conversation) else {}),
                    **({"bargein": bargein.snapshot()} if bargein is not None else {}),
                    **({"speech": o.snapshot()} if (o := host.speech_output) else {}),
                    **({"cues": q.snapshot()} if (q := host.cues) else {}),
                    **({"soothe": r.snapshot()} if (r := host.soothe_runner) else {}),
                    **({"media_player": m.snapshot()} if (m := host.media) else {}),
                    **({"expression": e.snapshot()} if (e := host.expressor) else {}),
                    **({"clips": v.snapshot()} if (v := host.clips) else {}),
                    "speaking": p.speaking.snapshot(),
                    "dance": p.dance.snapshot(),
                }
                if listener is not None
                else {"state": "off"}
            ),
        ),
        FnSource(
            "roboemot.app",
            lambda: {
                "manifest": manifest.robot.id,
                "language": stack.effective().conversation.language,
                "thread_priority": priority.snapshot(),
                **affect_report(affect, time.monotonic()),
            },
        ),
    )
