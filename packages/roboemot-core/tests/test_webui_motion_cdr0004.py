"""CDR-0004 (SPEC 12): the web UI calls ``window.roboemotMotion`` when it is loaded.

The page scripts run in node on a small stand-in DOM (``fixtures/webui_motion_cdr0004``), so the
tests need ``node`` but no npm package.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

SCENARIOS = Path(__file__).parent / "fixtures" / "webui_motion_cdr0004" / "scenarios.mjs"
NODE = shutil.which("node")
TIMEOUT_S = 60

pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def scenario(*args: str) -> None:
    done = subprocess.run(
        [str(NODE), str(SCENARIOS), *args],
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_dialog_result_arrives_after_the_out_dissolve() -> None:
    scenario("dialogResultAfterDissolve")


def test_dialog_runs_once_while_pending_or_closing() -> None:
    scenario("dialogRunsOnce")


def test_dialog_cancel_event_is_always_prevented() -> None:
    scenario("dialogEscape")


def test_dialog_closes_at_once_on_unauthorized() -> None:
    scenario("dialogUnauthorized")


def test_toast_dissolves_in_and_out() -> None:
    scenario("toastDissolves")


def test_toast_is_replaced_and_cleared_at_once() -> None:
    scenario("toastReplacedAtOnce")


@pytest.mark.parametrize(
    "fold", ["nested", "toolsAdvanced", "toolsCatalogue", "livePrompts", "routeEdit"]
)
def test_fold_click_uses_the_disclosure_calls(fold: str) -> None:
    scenario("foldClicks", fold)


@pytest.mark.parametrize("fold", ["nested", "toolsCatalogue"])
def test_fold_restored_open_has_no_dissolve(fold: str) -> None:
    scenario("foldRestored", fold)


def test_settings_group_and_advanced_fold_dissolve_only_on_open() -> None:
    scenario("settingsFolds")


def test_theme_click_selects_the_segment() -> None:
    scenario("themeSwitch")


@pytest.mark.parametrize("absent", ["null", "undefined"])
def test_without_the_module_as_today_and_used_once_loaded(absent: str) -> None:
    scenario("lateModule", absent)
