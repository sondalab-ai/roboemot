"""CDR-0006: ``ReachySettings.restart`` learns from ``DaemonError`` that the connection to the
daemon was never made, so ``settings.py`` needs no HTTP library. What ``restart_pending`` answers
stays the same."""

from __future__ import annotations

import ast
import logging
from pathlib import Path

import httpx
import pytest
from roboemot_reachymini import settings as settings_module
from roboemot_reachymini.daemon import RESTART_TIMEOUT_S, DaemonClient
from roboemot_reachymini.settings import ReachySettings

START_S = 100.0


def restarted(reply: Exception | int) -> tuple[ReachySettings, list[float]]:
    """A plugin after ``restart()`` against a daemon that raises ``reply`` or answers with that
    status, and the fake clock's time, which the test may move."""
    now = [START_S]

    def handle(request: httpx.Request) -> httpx.Response:
        assert (request.method, request.url.path) == ("POST", "/api/apps/restart-current-app")
        if isinstance(reply, Exception):
            raise reply
        return httpx.Response(reply, json={"detail": "daemon detail"} if reply >= 400 else {})

    client = DaemonClient(transport=httpx.MockTransport(handle))
    plugin = ReachySettings(client, clock=lambda: now[0])
    plugin.restart()
    return plugin, now


def test_settings_py_imports_no_http_library():
    tree = ast.parse(Path(settings_module.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    assert "httpx" not in imported


def test_no_restart_is_pending_when_the_connection_was_never_made(caplog):
    with caplog.at_level(logging.INFO, logger="roboemot_reachymini.settings"):
        plugin, _ = restarted(httpx.ConnectError("connection refused"))
    assert plugin.restart_pending() is False
    assert "restart request ended (ConnectError)" in caplog.messages


@pytest.mark.parametrize("status", [400, 500])
def test_no_restart_is_pending_when_the_daemon_answers_with_an_error_status(status):
    plugin, _ = restarted(status)
    assert plugin.restart_pending() is False


@pytest.mark.parametrize(
    "reply",
    [
        httpx.ReadError("the app was stopped"),
        httpx.ReadTimeout("slow"),
        httpx.ConnectTimeout("slow to connect"),  # the condition stays limited to ConnectError
        200,
    ],
    ids=["read-error", "read-timeout", "connect-timeout", "success"],
)
def test_a_restart_stays_pending_until_the_restart_timeout(reply):
    plugin, now = restarted(reply)
    assert plugin.restart_pending() is True
    now[0] = START_S + RESTART_TIMEOUT_S - 0.1
    assert plugin.restart_pending() is True
    now[0] = START_S + RESTART_TIMEOUT_S
    assert plugin.restart_pending() is False
