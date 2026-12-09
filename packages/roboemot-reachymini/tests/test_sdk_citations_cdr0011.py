"""CDR-0011 pins: the docstring re-check changes no constant, behavior or protocol member."""

import pytest
from roboemot_reachymini import sdk


def test_the_sdk_constants_are_unchanged():
    assert sdk.TESTED_SDK == "1.16"
    assert sdk.MIN_SDK == "1.12"


@pytest.mark.parametrize(
    ("installed", "newer"),
    [(None, False), ("1.12.0", False), ("1.16.3", False), ("1.17.0", True), ("2.0", True)],
)
def test_newer_than_tested_is_unchanged(installed, newer):
    assert sdk.newer_than_tested(installed) is newer


@pytest.mark.parametrize("installed", ["1.12.0", "1.16.0", "2.0.0"])
def test_require_sdk_accepts_new_enough(installed):
    sdk.require_sdk(installed)


@pytest.mark.parametrize("installed", ["1.11.9", "0.9"])
def test_require_sdk_rejects_old(installed):
    with pytest.raises(RuntimeError, match="older than 1.12"):
        sdk.require_sdk(installed)


def test_require_sdk_rejects_missing():
    with pytest.raises(RuntimeError, match="not installed"):
        sdk.require_sdk(None)


def _declared(proto) -> set[str]:
    names = set(getattr(proto, "__annotations__", {}))
    names |= {n for n, v in vars(proto).items() if callable(v) or isinstance(v, property)}
    return names


def test_the_guarded_names_are_still_declared_on_the_protocols():
    client = _declared(sdk.ClientPort)
    assert {"_is_alive", "_last_status", "_last_head_pose", "_last_joint_positions"} <= client
    assert "get_status" in client
    assert "clear_player" in _declared(sdk.AudioPort)
    assert "K" in _declared(sdk.CameraPort)
