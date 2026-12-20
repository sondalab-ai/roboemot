"""CDR-0024 (SPEC 4A, Installer; SPEC 12): beside a saved ``voice.provider`` the saved old voice
keys have no effect, so the installer's privacy check does not count them."""

# ruff: noqa: F811
# The tests take fixtures imported from test_install_wizard as arguments of the same name.
from __future__ import annotations

import pytest
import roboemot.install as inst
from roboemot_reachymini.install import ReachyMiniWireless
from test_install_wizard import (  # noqa: F401  (fixtures)
    HF_TOKEN,
    SETTINGS,
    daemon,
    install,
    key_prompts,
    no_settle,
    offline,
    pc_zone,
    plain_terminal,
    robot,
    saved_settings,
)

RT = "voice.realtime_route"


@pytest.mark.parametrize(
    ("saved", "on", "conflicts"),
    [
        ({"voice.provider": "local", f"{RT}.enabled": True}, False, []),
        ({"voice.provider": "local", f"{RT}.input": "audio"}, False, []),
        (
            {
                "voice.provider": "cloud",
                "voice.route": "pollen",
                f"{RT}.enabled": False,
                f"{RT}.route": "elsewhere",
                f"{RT}.input": "text",
            },
            True,
            [],
        ),
    ],
)
def test_beside_a_saved_provider_the_old_keys_do_not_count(saved, on, conflicts):
    assert inst.privacy_conflicts(saved, ReachyMiniWireless.cloud_voice, on) == conflicts


def test_a_saved_local_provider_beside_an_old_route_switch_does_not_stop_the_install(
    offline, robot, daemon, monkeypatch
):
    key_prompts(monkeypatch, HF_TOKEN)
    saved_settings(robot, **{"voice.provider": "local", f"{RT}.enabled": True})
    saved = robot.files[SETTINGS]
    install(cloud_voice=False, piper=False)
    assert robot.files[SETTINGS] == saved
