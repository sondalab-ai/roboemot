"""CDR-0002: the web UI's joint warning. ``GET /api/live/viewers`` (polled by every page) carries
``joint_warning``, the banner's text in the page language, only while a joint is reported; the
page shows it in ``#joint-fault-banner`` on every tab."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from joint_fault_cdr0002_test import ALTERNATING, REPEATED, Rig
from roboemot.config.stack import ConfigStack
from roboemot.conversation import ConversationPhase
from roboemot.diagnostics import Diagnostics
from roboemot.manifest import load_manifest
from roboemot.runtime.live import LiveState
from roboemot.webui import make_server
from test_webui import PIN, Client, FakeService

TESTS = Path(__file__).resolve().parent
STATIC = TESTS.parent / "src" / "roboemot" / "webui" / "static"
HEALTHY = {"video_viewers_active": False, "count": 0, "poll_ms": 3000}
RIGHT_EN = (
    "Right antenna is not responding. Turn the robot off, free the antenna, "
    "then turn the robot on."
)


@pytest.fixture
def serve(tmp_path):
    servers = []

    def make(language: str = "en", manifest=None):
        stack = ConfigStack(
            app={
                "data_dir": str(tmp_path / "data"),
                "webui": {"bind": "127.0.0.1", "port": 0},
                "conversation": {"language": language},
            },
            audit_path=tmp_path / "audit.jsonl",
        )
        rig = Rig(manifest)
        host = SimpleNamespace(
            circadian=None,
            phase=ConversationPhase(),
            activity=None,
            realtime_route=None,
            voice_listener=None,
            dance=None,
            surroundings=None,
            perception=SimpleNamespace(service=None, pipeline=None),
        )
        pipeline = SimpleNamespace(
            runner=SimpleNamespace(),
            sleep=SimpleNamespace(asleep=False, paused_parts=lambda: []),
            selector=SimpleNamespace(target=None),
            world=SimpleNamespace(entries=[], get=lambda _id: None),
            loop=rig.loop,
        )
        live = LiveState(host, pipeline, stack.effective(), clock=lambda: rig.t)
        stack.subscribe(live.apply_config)
        server = make_server(FakeService(), Diagnostics(), stack.effective, tmp_path, live=live)
        server.set_pin(PIN)
        server.start()
        servers.append(server)
        client = Client(server.port)
        client.login()

        def poll():
            reply = client.request("GET", "/api/live/viewers")
            assert reply.status == 200, reply.body
            return reply.json

        return SimpleNamespace(rig=rig, poll=poll, pipeline=pipeline)

    yield make
    for server in servers:
        server.stop()


def test_the_right_antenna_warning_in_english_and_gone_after_recovery(serve):
    web = serve("en")
    assert web.poll() == HEALTHY
    web.rig.fail_right_antenna()
    assert web.poll() == {**HEALTHY, "joint_warning": RIGHT_EN}
    web.rig.driver.stuck = set()
    web.rig.cycle_until(ALTERNATING, lambda: not web.rig.reported())
    assert web.poll() == HEALTHY


def test_the_right_antenna_warning_in_italian(serve):
    web = serve("it")
    web.rig.fail_right_antenna()
    text = web.poll()["joint_warning"]
    low = text.lower()
    assert "antenna destra" in low and "robot" in low, text
    assert "not responding" not in low and "right" not in low and "antenna_right" not in low
    assert "sinistra" not in low


def test_the_left_antenna_has_its_own_plain_name(serve):
    web = serve("en")
    web.rig.run(2.0)
    web.rig.driver.stuck = {"antenna_left"}
    mirrored = [
        {**t, "antenna_left": -t["antenna_right"], "antenna_right": -t["antenna_left"]}
        for t in REPEATED
    ]
    web.rig.cycle_until(mirrored, lambda: bool(web.rig.reported()))
    assert web.rig.reported() == {"antenna_left"}
    text = web.poll()["joint_warning"]
    assert text.startswith("Left antenna is not responding."), text
    assert "Right" not in text


def test_a_manifest_without_plain_names_loads_and_warns_with_the_joint_name(serve):
    limits = {"min_deg": -120, "max_deg": 120, "max_vel_dps": 200, "max_acc_dps2": 1000}
    manifest = load_manifest(
        {
            "robot": {"id": "test"},
            "joints": [
                {"name": "neck_tilt", "driver": "mock", "limits": limits},
                {"name": "elbow", "driver": "mock", "limits": limits},
            ],
        }
    )
    web = serve("en", manifest)
    web.rig.run(2.0, {"neck_tilt": 0.0, "elbow": 0.0})
    web.rig.driver.stuck = {"neck_tilt"}
    targets = [{"neck_tilt": v, "elbow": v / 2} for v in (0.8, 0.0, 1.2, -0.8)]
    web.rig.cycle_until(targets, lambda: bool(web.rig.reported()))
    assert web.rig.reported() == {"neck_tilt"}
    text = web.poll()["joint_warning"]
    assert "neck_tilt" in text and "not responding" in text, text
    assert "elbow" not in text and "antenna" not in text


@pytest.mark.parametrize("state", ["motors_off", "asleep", "link_down"])
def test_no_warning_is_served_with_the_motors_off_asleep_or_the_link_down(serve, state):
    web = serve("en")
    web.rig.fail_right_antenna()
    assert "joint_warning" in web.poll()
    if state == "motors_off":
        web.rig.driver.mode = "limp"
        web.rig.run(1.0)
    elif state == "asleep":
        web.pipeline.sleep.asleep = True
    else:
        web.rig.driver.broken = True
        web.rig.run(2.0)
        assert not web.rig.loop.link.online
    assert web.poll() == HEALTHY


def test_every_page_shows_one_banner_with_the_warning_and_hides_it_after_recovery():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert html.count('id="joint-fault-banner"') == 1
    assert html.index('id="joint-fault-banner"') < html.index('id="view"')  # outside the views
    node = shutil.which("node")
    webui_js = TESTS / "webui_js"
    if node is None or not (webui_js / "node_modules" / "jsdom").is_dir():
        pytest.skip("the page script needs node and jsdom (npm ci in tests/webui_js)")
    script = TESTS / "fixtures" / "joint_banner_cdr0002.mjs"
    done = subprocess.run(
        [node, "--test", str(script)], cwd=webui_js, capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stdout + done.stderr
