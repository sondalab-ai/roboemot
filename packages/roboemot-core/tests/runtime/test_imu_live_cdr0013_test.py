"""CDR-0013: the IMU monitor's state in the debug report and the Live tab."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import roboemot.webui as webui_pkg
from roboemot.config import ConfigStack
from roboemot.conversation import ConversationPhase
from roboemot.diagnostics import collect_section
from roboemot.runtime.diagnostics import build_diagnostics
from roboemot.runtime.live import LiveState
from roboemot.webui.strings import STRINGS

NOW = 500.0
LIVE_JS = Path(webui_pkg.__file__).parent / "static" / "live.js"


class FakeMonitor:
    """Counts reads: the report and the payload must use the cached scalars only."""

    def __init__(self, **state):
        self.state = {
            "at_rest": False, "level": False, "tilted": True, "picked_up": False, "errors": 3,
            **state,
        }  # fmt: skip
        self.errors = self.state["errors"]
        self.source = SimpleNamespace(read=self._forbidden)
        self.detector = SimpleNamespace(
            tilted=self.state["tilted"], picked_up=self.state["picked_up"]
        )
        self.reads = 0

    def _forbidden(self):
        raise AssertionError("the source must not be read")

    def snapshot(self):
        return dict(self.state)

    @property
    def tilted(self):
        return self.state["tilted"]

    @property
    def picked_up(self):
        return self.state["picked_up"]


def diag_pipeline(imu):
    return SimpleNamespace(
        listener=None,
        bargein=None,
        runner=SimpleNamespace(engine=None),
        imu=imu,
    )


def imu_section(imu):
    stack = ConfigStack()
    manifest = SimpleNamespace(robot=SimpleNamespace(id="test-robot"))
    sources = build_diagnostics(SimpleNamespace(), stack, manifest, diag_pipeline(imu)).sources
    (source,) = [s for s in sources if s.name == "roboemot.imu"]
    return collect_section(source)["data"]


def test_the_report_has_the_monitor_snapshot():
    monitor = FakeMonitor()
    assert imu_section(monitor) == monitor.snapshot()
    assert set(imu_section(monitor)) >= {"tilted", "picked_up", "errors"}


def test_the_report_says_off_without_an_imu():
    assert imu_section(None) == {"state": "off"}


def live_state(imu):
    from roboemot.runtime.live import LiveState as LS

    host = SimpleNamespace(
        circadian=SimpleNamespace(state="awake", reason=None),
        phase=ConversationPhase(),
        activity=None,
        realtime_route=None,
        voice_listener=None,
        dance=None,
        surroundings=None,
    )
    p = SimpleNamespace(
        runner=SimpleNamespace(
            engine=SimpleNamespace(
                state=lambda now: SimpleNamespace(
                    label="calm", valence=0.1, arousal=0.1, intensity=0.1
                )
            )
        ),
        circ=SimpleNamespace(snapshot=lambda: {"state": "awake", "sleepiness": 0.2}),
        sleep=SimpleNamespace(asleep=False, paused_parts=lambda: []),
        alone=SimpleNamespace(alone=False),
        network=SimpleNamespace(online=True),
        tracker=SimpleNamespace(active=None),
        selector=SimpleNamespace(target=None),
        perception=SimpleNamespace(registry=None),
        world=SimpleNamespace(entries=[]),
        reflexes=SimpleNamespace(last_fired=lambda now: None),
        loop=SimpleNamespace(motors_off=False, external=False, unreachable_held=False),
        imu=imu,
    )
    config = ConfigStack(app={"webui": {"live": {"enabled": True}}}).effective()
    return LS(host, p, config, clock=lambda: NOW, temperature=lambda: None, hardware=dict)


def test_the_live_payload_has_the_imu_block():
    monitor = FakeMonitor(tilted=True, picked_up=True, errors=4)
    s = live_state(monitor).state()
    assert s["imu"] == {"tilted": True, "picked_up": True, "errors": 4}


def test_the_live_payload_imu_is_none_without_an_imu():
    s = live_state(None).state()
    assert "imu" in s and s["imu"] is None


def test_live_payload_keeps_its_other_keys():
    s = live_state(FakeMonitor()).state()
    assert {
        "poll_ms", "mood", "modes", "conversation", "attention", "reflexes", "motion", "music",
        "dance", "system", "video", "audio_egress", "activity", "surroundings",
    } <= set(s)  # fmt: skip
    assert LiveState is not None


def test_the_live_tab_registers_an_imu_card():
    js = LIVE_JS.read_text(encoding="utf-8")
    assert re.search(r'\{\s*key:\s*"imu"\s*,\s*render:\s*\w+\s*\}', js)


def test_every_imu_string_exists_in_en_and_it():
    en = {k for k in STRINGS["en"] if k.startswith("live_imu")}
    it = {k for k in STRINGS["it"] if k.startswith("live_imu")}
    assert en and en == it
    js = LIVE_JS.read_text(encoding="utf-8")
    used = set(re.findall(r't\(\s*"(live_imu\w*)"', js))
    assert used and used <= en
