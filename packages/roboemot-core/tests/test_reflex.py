"""Reflex engine: rules, triggers, cooldown, priority, safety and latency (SPEC 10, 12, 13)."""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from roboemot.affect.appraisal import AppraisalAdapter
from roboemot.bus import Bus
from roboemot.config.schema import (
    AppraisalConfig,
    ReflexAudioConfig,
    ReflexConfig,
    ReflexMotionGateConfig,
    ReflexRule,
    RoboEmotConfig,
)
from roboemot.config.stack import violations
from roboemot.drivers import MockPoseDriver
from roboemot.manifest import load_manifest
from roboemot.motion import Command, MotionLoop, Priority
from roboemot.reflex import ReflexEngine, ReflexMap
from roboemot.vision.types import FacePercept
from roboemot.world import Observation

REACHY = Path(__file__).resolve().parents[3] / "configs" / "manifests" / "reachy-mini-wireless.yaml"
DT = 0.02
PITCH, YAW = "head.pitch", "head.yaw"
RMAP = ReflexMap(
    head_yaw=YAW,
    head_pitch=PITCH,
    body_yaw="body_yaw",
    startle_lift={"antenna_right": 1.0, "antenna_left": -1.0},
    pitch_away_sign=-1.0,
    voice_sources=("doa",),
)
QUIET, LOUD = 0.02, 0.4  # RMS: a ratio of 20 over the floor, past every default threshold


def cfg_with(*rules: dict, **top) -> ReflexConfig:
    return ReflexConfig(rules=list(rules), **top) if rules else ReflexConfig(**top)


def rule(**kw) -> dict:
    base = {
        "name": "r",
        "trigger": "loud_onset",
        "primitive": "startle",
        "threshold": 6.0,
        "amplitude_deg": 12,
        "cooldown_s": 3,
        "duration_ms": 400,
    }
    return base | kw


PROXIMITY = rule(name="w", trigger="proximity", primitive="withdraw", threshold=0.4, cooldown_s=0)


class Rig:
    """A motion loop on a mock driver with the engine hooked in, on a simulated clock.

    Like the app, it feeds an idle command every tick so the watchdog stays quiet.
    """

    def __init__(self, cfg: ReflexConfig, *, hold: dict[str, float] | None = None) -> None:
        manifest = load_manifest(REACHY, allow_unmeasured_dynamics=True)
        # fast dynamics: the limiter must not be what these tests measure
        manifest.dofs = {
            n: replace(d, max_vel=50.0, max_acc=5000.0) for n, d in manifest.dofs.items()
        }
        self.manifest = manifest
        self.driver = MockPoseDriver({n: d.home for n, d in manifest.dofs.items()})
        self.t = 0.0
        full = RoboEmotConfig()
        self.loop = MotionLoop(manifest, self.driver, full, rate_hz=50, clock=lambda: self.t)
        self.loop.set_mode("active")
        self.bus = Bus()
        self.engine = ReflexEngine(
            cfg,
            RMAP,
            manifest.dofs,
            manifest.constraints,
            margin_rad=math.radians(3),
            bus=self.bus,
        )
        self.engine.attach(self.bus)
        self.hearing = True  # the voice listener's speech detector (SPEC 10: a real voice)
        self.engine.vad = lambda: self.hearing
        self.loop.tick_hooks.append(self.engine.on_tick)
        self.hold = hold
        self.pitch: list[float] = []

    def tick(self, n: int = 1) -> None:
        for _ in range(n):
            self.loop.feed(Command("idle", Priority.IDLE, {PITCH: 0.0}, self.t))
            if self.hold:
                self.loop.feed(Command("hold", Priority.COMMANDED, dict(self.hold), self.t))
            out = self.loop.step_once(self.t, DT)
            self.pitch.append(out[PITCH])
            self.t += DT

    def run(self, seconds: float) -> None:
        self.tick(round(seconds / DT))

    def settle_audio(self, seconds: float = 1.0, level: float = QUIET) -> None:
        """Quiet audio for ``seconds`` (also advances the loop), so the floor is learned."""
        for _ in range(round(seconds / DT)):
            self.engine.offer_audio_level(level, self.t)
            self.tick()

    def reflex_sources(self) -> list[str]:
        return [c.source for c in self.loop.core.arbiter.active(self.t) if c.priority == 1]

    def stats(self, name: str = "r") -> dict:
        return self.engine.snapshot()["rules"][name]


def test_the_noise_floor_is_readable_for_the_live_tab():
    rig = Rig(cfg_with(rule()))
    assert rig.engine.noise_floor is None
    rig.settle_audio()
    assert rig.engine.noise_floor == QUIET


# --------------------------------------------------------------------------- config


def test_defaults_are_valid_and_inside_the_spec_ranges():
    cfg = ReflexConfig()
    assert {r.name for r in cfg.rules} == {
        "startle-loud",
        "withdraw-close",
        "turn-to-voice",
        "startle-lift",
    }
    assert all(100 <= r.duration_ms <= 800 for r in cfg.rules)
    assert RoboEmotConfig().reflexes == cfg


@pytest.mark.parametrize("ms", [99.0, 801.0, 0.0, 5000.0])
def test_duration_outside_100_to_800_ms_is_rejected(ms):
    with pytest.raises(ValidationError):
        ReflexRule(**rule(duration_ms=ms))


def test_100_and_800_ms_are_accepted():
    ReflexRule(**rule(duration_ms=100))
    ReflexRule(**rule(duration_ms=800))


@pytest.mark.parametrize(
    "bad",
    [
        {"trigger": "proximity", "primitive": "startle", "threshold": 0.4},
        {"trigger": "loud_onset", "primitive": "turn_toward"},
        {"trigger": "new_voice", "primitive": "withdraw", "threshold": 3},
        {"trigger": "proximity", "primitive": "withdraw", "threshold": 3.0},  # fraction > 1
        {"trigger": "loud_onset", "threshold": 1.0},  # onset ratio below 1.5
        {"name": "has space"},
        {"name": ""},
        {"unknown_key": 1},
    ],
)
def test_invalid_rules_are_rejected(bad):
    with pytest.raises(ValidationError):
        ReflexRule(**rule(**bad))


def test_a_turn_toward_rule_needs_no_minor_condition():
    """Owner decision 2026-10-23: the turn toward a voice is the same for everyone."""
    ReflexRule(**rule(trigger="new_voice", primitive="turn_toward", threshold=3))
    assert "suppress_with_minor" not in ReflexRule.model_fields


def test_duplicate_names_and_a_shape_without_a_hold_are_rejected():
    with pytest.raises(ValidationError, match="duplicate"):
        cfg_with(rule(), rule())
    with pytest.raises(ValidationError):
        ReflexConfig(attack_fraction=0.6, release_fraction=0.6)


def test_rules_load_from_yaml_shaped_data():
    cfg = RoboEmotConfig.model_validate(
        {"reflexes": {"rules": [rule(name="a"), rule(name="b", cooldown_s=9)]}}
    )
    assert [r.name for r in cfg.reflexes.rules] == ["a", "b"]


def test_runtime_overrides_may_tighten_never_loosen_a_reflex():
    approved = RoboEmotConfig.model_validate({"reflexes": {"rules": [rule()]}})

    def candidate(**kw):
        return RoboEmotConfig.model_validate({"reflexes": {"rules": [rule(**kw)]}})

    assert violations(approved, candidate(amplitude_deg=6, cooldown_s=9, duration_ms=200)) == []
    for loose in ({"amplitude_deg": 30}, {"cooldown_s": 1}, {"duration_ms": 700}):
        assert [v.path for v in violations(approved, candidate(**loose))], loose
    loosened_cap = RoboEmotConfig.model_validate({"reflexes": {"max_amplitude_deg": 90}})
    assert violations(RoboEmotConfig(), loosened_cap)


def test_removing_a_rule_is_refused_and_does_not_shift_the_next_one():
    two = RoboEmotConfig.model_validate(
        {"reflexes": {"rules": [rule(name="a", amplitude_deg=5), rule(name="b", amplitude_deg=40)]}}
    )
    one = RoboEmotConfig.model_validate({"reflexes": {"rules": [rule(name="b", amplitude_deg=40)]}})
    assert [v.path for v in violations(two, one)] == ["reflexes.rules.a"]


def test_a_withdraw_cannot_be_removed_or_switched_off_as_a_whole():
    approved = RoboEmotConfig()  # the defaults hold withdraw-close
    no_withdraw = cfg_rules(
        *(r.model_dump() for r in approved.reflexes.rules if "close" not in r.name)
    )
    assert "reflexes.rules.withdraw-close" in {v.path for v in violations(approved, no_withdraw)}
    killed = RoboEmotConfig.model_validate({"reflexes": {"enabled": False}})
    assert "reflexes.enabled" in {v.path for v in violations(approved, killed)}
    no_protection = cfg_rules(rule(name="a"))
    assert "reflexes.enabled" not in {
        v.path
        for v in violations(
            no_protection,
            RoboEmotConfig.model_validate(
                {"reflexes": {"enabled": False, "rules": [rule(name="a")]}}
            ),
        )
    }


WITHDRAW_BASE = dict(PROXIMITY, cooldown_s=4, duration_ms=500, amplitude_deg=15)
RULE_CHANGES = {
    "enabled": False,
    "threshold": [0.3, 0.6],
    "amplitude_deg": [5, 20],
    "cooldown_s": [1, 9],
    "duration_ms": [300, 700],
}
SHARED_CHANGES = {
    "max_amplitude_deg": [10, 90],
    "max_age_ms": [100, 400],
    "max_age_vision_ms": [100, 400],
    "command_ttl_ms": [50, 200],
    "attack_fraction": [0.1, 0.4],
    "release_fraction": [0.2, 0.5],
    "proximity_rearm_ratio": [0.5, 0.95],
    "enabled": False,
}


def values(x):
    return x if isinstance(x, list) else [x]


@pytest.mark.parametrize(
    ("field", "value"), [(f, v) for f, x in RULE_CHANGES.items() for v in values(x)]
)
def test_every_field_of_a_withdraw_rule_is_frozen_in_both_directions(field, value):
    approved = cfg_rules(WITHDRAW_BASE)
    assert flagged(approved, cfg_rules(WITHDRAW_BASE | {field: value})) == {field}


@pytest.mark.parametrize(
    ("field", "value"), [(f, v) for f, x in SHARED_CHANGES.items() for v in values(x)]
)
def test_every_shared_setting_a_withdraw_reads_is_frozen_in_both_directions(field, value):
    approved = RoboEmotConfig.model_validate({"reflexes": {"rules": [WITHDRAW_BASE]}})
    cand = RoboEmotConfig.model_validate({"reflexes": {"rules": [WITHDRAW_BASE], field: value}})
    assert {v.path for v in violations(approved, cand)} == {f"reflexes.{field}"}


def test_a_loud_withdraw_also_freezes_the_microphone_settings():
    loud = dict(WITHDRAW_BASE, trigger="loud_onset", threshold=6.0)
    approved = cfg_rules(loud)
    cand = RoboEmotConfig.model_validate(
        {"reflexes": {"rules": [loud], "audio": {"floor_half_life_s": 9}}}
    )
    assert "reflexes.audio" in {v.path for v in violations(approved, cand)}


@pytest.mark.parametrize("gate", [{"speed_dps": 20.0}, {"tail_ms": 900.0}])
def test_a_loud_withdraw_also_freezes_the_own_motion_gate_in_both_directions(gate):
    loud = dict(WITHDRAW_BASE, trigger="loud_onset", threshold=6.0)
    approved = cfg_rules(loud)
    cand = RoboEmotConfig.model_validate({"reflexes": {"rules": [loud], "motion_gate": gate}})
    assert "reflexes.motion_gate" in {v.path for v in violations(approved, cand)}
    quiet = cfg_rules(WITHDRAW_BASE)  # a close-face withdraw does not read it
    cand = RoboEmotConfig.model_validate(
        {"reflexes": {"rules": [WITHDRAW_BASE], "motion_gate": gate}}
    )
    assert "reflexes.motion_gate" not in {v.path for v in violations(quiet, cand)}


def test_a_new_reflex_setting_must_be_classified_as_shared_with_a_withdraw_or_not():
    from roboemot.config.schema import WITHDRAW_RULE_FIELDS, WITHDRAW_SHARED_FIELDS

    assert set(WITHDRAW_RULE_FIELDS) == set(ReflexRule.model_fields) - {"name"}
    not_read_by_a_withdraw = {
        "startle_lift_ratio", "latency_window", "audio", "rules", "onset_watch_ratio",
        "onset_window", "voice_vad_window_s", "motion_gate",
    }  # fmt: skip
    assert set(ReflexConfig.model_fields) == set(WITHDRAW_SHARED_FIELDS) | not_read_by_a_withdraw


def test_without_an_enabled_withdraw_the_shared_settings_keep_their_directions():
    approved = cfg_rules(rule(name="a"))
    cand = RoboEmotConfig.model_validate(
        {"reflexes": {"rules": [rule(name="a")], "proximity_rearm_ratio": 0.5, "enabled": False}}
    )
    assert violations(approved, cand) == []


# --------------------------------------------------------------------------- loud onset


def test_room_music_holds_the_startle():
    rig = Rig(cfg_with(rule()))
    rig.settle_audio()
    rig.engine.music_calm = lambda _stamp: True
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    assert rig.reflex_sources() == []
    assert rig.engine.snapshot()["rules"]["r"]["gate"]["suppressed"]["music"] == 1


def test_a_startle_fires_again_once_the_music_ends():
    rig = Rig(cfg_with(rule()))
    rig.settle_audio()
    rig.engine.music_calm = lambda _stamp: False
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    assert rig.reflex_sources() == ["reflex.r"]


def test_a_loud_onset_plays_a_startle_at_reflex_priority_and_meets_the_audio_budget():
    rig = Rig(cfg_with(rule()))
    rig.settle_audio()
    stamp = rig.t
    rig.engine.offer_audio_level(LOUD, stamp)
    rig.t += 0.013  # the stamp is a little older than the loop tick that picks it up
    rig.tick()
    assert rig.reflex_sources() == ["reflex.r"]
    rig.run(0.2)
    lat = rig.engine.snapshot()["latency"]["loud_onset"]
    assert lat["command_ms"]["count"] == 1
    assert lat["command_ms"]["p95"] <= 100.0  # SPEC 13: audio trigger to reflex motion
    assert lat["command_ms"]["p95"] == pytest.approx(13.0, abs=1.0)
    assert lat["motion_ms"]["max"] <= 100.0
    assert min(rig.pitch) < -math.radians(6)  # the head tipped back


def test_startle_lifts_the_antennas_and_never_tips_the_head_forward():
    rig = Rig(cfg_with(rule()))
    rig.settle_audio()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick(2)
    peak = {n: 0.0 for n in ("antenna_right", "antenna_left")}
    for _ in range(round(0.5 / DT)):
        out = rig.loop.step_once(rig.t, DT)
        rig.loop.feed(Command("idle", Priority.IDLE, {PITCH: 0.0}, rig.t))
        rig.t += DT
        for n in peak:
            peak[n] = max(peak[n], abs(out[n] - rig.manifest.dofs[n].home))
    assert max(rig.pitch) <= 1e-9
    assert all(v > 0 for v in peak.values())


def test_startle_lifts_each_startle_dof_by_its_sign_times_the_ratio():
    """Captured before the rename: 12 deg x ratio 2.0 = 0.41888 rad, right +, left -."""
    rig = Rig(cfg_with(rule()))
    rig.settle_audio()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick(2)
    offsets: dict[str, list[float]] = {"antenna_right": [], "antenna_left": []}
    for _ in range(round(0.5 / DT)):
        out = rig.loop.step_once(rig.t, DT)
        rig.loop.feed(Command("idle", Priority.IDLE, {PITCH: 0.0}, rig.t))
        rig.t += DT
        for n, seen in offsets.items():
            seen.append(out[n] - rig.manifest.dofs[n].home)
    assert max(offsets["antenna_right"]) == pytest.approx(0.4188790204779121)
    assert min(offsets["antenna_left"]) == pytest.approx(-0.4188790204779121)
    assert min(offsets["antenna_right"]) >= 0 > max(offsets["antenna_left"]) - 1e-3
    assert min(rig.pitch) == pytest.approx(-0.00023310183472777767)


def test_a_steady_loud_room_is_not_an_onset():
    rig = Rig(cfg_with(rule()))
    for _ in range(100):
        rig.engine.offer_audio_level(LOUD, rig.t)
        rig.tick()
    assert rig.stats()["fired"] == 0
    assert rig.reflex_sources() == []


def test_a_slow_rise_is_not_an_onset_but_a_jump_after_it_is():
    rig = Rig(cfg_with(rule(threshold=4.0)))
    level = QUIET
    for _ in range(150):
        level *= 1.02  # 2% a chunk: the floor follows
        rig.engine.offer_audio_level(level, rig.t)
        rig.tick()
    assert rig.stats()["fired"] == 0
    rig.engine.offer_audio_level(level * 10, rig.t)
    rig.tick()
    assert rig.stats()["fired"] == 1


def test_cooldown_blocks_a_second_firing_until_it_has_passed():
    rig = Rig(cfg_with(rule(cooldown_s=3)))
    rig.settle_audio()
    for gap in (1.0, 1.0, 2.5, 0.1):  # onsets at 0, 1 (blocked), 2 (blocked), 4.6 (fires)
        rig.engine.offer_audio_level(LOUD, rig.t)
        rig.tick()
        rig.settle_audio(gap)
    stats = rig.stats()
    assert stats["fired"] == 2 and stats["dropped_cooldown"] == 2


def test_last_fired_names_the_rule_and_its_age_on_the_loops_clock():
    rig = Rig(cfg_with(rule()))
    assert rig.engine.last_fired(rig.t) is None
    rig.settle_audio()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    fired_at = rig.t
    name, age = rig.engine.last_fired(fired_at)
    assert name == "r" and age < 0.1
    assert rig.engine.last_fired(fired_at + 7.0)[1] == pytest.approx(7.0 + age)
    assert rig.engine.last_fired(0.0)[1] == 0.0  # never negative


def test_a_trigger_older_than_max_age_is_dropped_not_played_late():
    rig = Rig(cfg_with(rule(), max_age_ms=150))
    rig.settle_audio()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.t += 0.5  # the loop was stalled (motors off, link down)
    rig.tick()
    assert rig.stats()["fired"] == 0 and rig.stats()["dropped_stale"] == 1
    assert rig.reflex_sources() == []


def test_the_reflex_ends_after_its_duration_and_idle_gets_the_head_back():
    rig = Rig(cfg_with(rule(duration_ms=300)))
    rig.settle_audio()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    assert rig.reflex_sources() == ["reflex.r"]
    rig.run(0.28)
    assert rig.reflex_sources() == ["reflex.r"]
    rig.run(0.06)
    assert rig.reflex_sources() == [] and rig.engine.active() == []
    rig.run(0.3)  # the cross-fade back
    winner = rig.loop.core.arbiter._winner[PITCH]
    assert winner == "idle"
    assert rig.pitch[-1] == pytest.approx(0.0, abs=1e-6)


def test_a_reflex_pre_empts_commanded_idle_and_expression_motion():
    rig = Rig(cfg_with(rule()), hold={PITCH: 0.3})
    rig.settle_audio()
    pre = rig.pitch[-1]
    assert pre == pytest.approx(0.3, abs=0.01)  # commanded wins over idle
    rig.loop.feed(Command("expression", Priority.EXPRESSION, {PITCH: 0.1}, rig.t, additive=True))
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.run(0.3)
    assert rig.loop.core.arbiter._winner[PITCH] == "reflex.r"
    assert min(rig.pitch[-15:]) < pre - math.radians(10)  # from where it was, no expression added


def test_a_failing_hook_does_not_stop_the_tick():
    rig = Rig(cfg_with(rule()))

    def boom(now, core):
        raise RuntimeError("bug")

    rig.loop.tick_hooks.insert(0, boom)
    rig.tick(3)
    assert len(rig.driver.writes) == 3 and rig.loop.errors == 3


def test_disabling_at_runtime_stops_a_running_reflex():
    rig = Rig(cfg_with(rule()))
    rig.settle_audio()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick(2)
    assert rig.reflex_sources()
    rig.engine.apply_config(cfg_with(rule(), enabled=False), 0.0)
    rig.tick()
    assert rig.reflex_sources() == []


def test_sound_loud_is_published_once_per_onset_and_reaches_appraisal():
    rig = Rig(cfg_with(rule()))
    seen = []
    AppraisalAdapter(rig.bus, AppraisalConfig(), lambda ev, now, payload: seen.append(ev))
    published = []
    rig.bus.subscribe("sound.loud", lambda m: published.append(m.payload))
    rig.settle_audio()
    for _ in range(5):  # one burst, several loud chunks
        rig.engine.offer_audio_level(LOUD, rig.t)
        rig.tick()
    assert len(published) == 1 and seen == ["sound.loud"]
    assert set(vars(published[0])) == {"ratio", "level"}  # scalars only


# --------------------------------------------------------------------------- proximity


def face(stamp: float, height: float, y1: float = 0.2) -> FacePercept:
    return FacePercept(
        track_id=1, stamp=stamp, box=(0.3, y1, 0.6, y1 + height), score=0.9, azimuth_rad=0.0,
        elevation_rad=0.0, owner_id=None, anonymous_id="a", new_track=False,
    )  # fmt: skip


def test_a_close_face_withdraws_with_the_vision_budget_and_re_arms_when_it_leaves():
    rig = Rig(cfg_with(PROXIMITY))
    rig.tick(3)
    for stamp, h in ((rig.t, 0.2), (rig.t + DT, 0.5), (rig.t + 2 * DT, 0.55)):  # near, still near
        rig.bus.publish("percept.face", face(stamp, h), stamp)
        rig.tick()
    assert rig.stats("w")["fired"] == 1  # an edge, not every frame
    rig.run(0.6)
    rig.bus.publish("percept.face", face(rig.t, 0.1), rig.t)  # it left
    rig.tick()
    rig.bus.publish("percept.face", face(rig.t, 0.5), rig.t)  # and came back
    rig.tick()
    assert rig.stats("w")["fired"] == 2
    lat = rig.engine.snapshot()["latency"]["proximity"]["command_ms"]
    assert lat["p95"] <= 250.0  # cm4 vision budget; npu is 100


def test_the_tallest_face_of_a_frame_counts():
    rig = Rig(cfg_with(PROXIMITY))
    rig.tick()
    rig.bus.publish("percept.face", face(rig.t, 0.1), rig.t)
    rig.bus.publish("percept.face", face(rig.t, 0.5, y1=0.1), rig.t)
    rig.tick()
    assert rig.stats("w")["fired"] == 1


def test_withdraw_never_moves_the_head_forward():
    # The head is tipped back at -0.5 rad: a withdraw starts from there and only tips it further.
    rig = Rig(cfg_with(PROXIMITY), hold={PITCH: -0.5})
    rig.run(0.5)
    start = rig.pitch[-1]
    assert start == pytest.approx(-0.5, abs=0.01)
    rig.bus.publish("percept.face", face(rig.t, 0.6), rig.t)
    n = len(rig.pitch)
    rig.run(0.8)
    during = rig.pitch[n:]
    assert rig.stats("w")["fired"] == 1
    assert max(during) <= start + 1e-6  # never forward of where it was
    assert min(during) < start - math.radians(2)  # and it did tip back


# --------------------------------------------------------------------------- new voice

VOICE = rule(
    name="v",
    trigger="new_voice",
    primitive="turn_toward",
    threshold=3.0,
    amplitude_deg=40,
    cooldown_s=0,
    duration_ms=800,
)


def peak_yaw(rig: Rig) -> float:
    """The largest head yaw written so far (the reflex hands the head back to idle at its end)."""
    return max(w[YAW] for _, w in rig.driver.writes)


def doa(rig: Rig, azimuth: float, head_yaw: float = 0.0) -> None:
    obs = Observation("unknown", rig.t, "doa", azimuth, 0.0, confidence=0.5)
    rig.bus.publish("percept.entity", obs, rig.t, joint_state={YAW: head_yaw})


def test_a_new_voice_turns_the_head_toward_it_within_the_amplitude_and_audio_budget():
    rig = Rig(cfg_with(VOICE))
    rig.tick(3)
    doa(rig, 0.4)
    rig.tick()
    rig.run(1.0)
    assert rig.stats("v")["fired"] == 1
    assert rig.engine.snapshot()["latency"]["new_voice"]["command_ms"]["max"] <= 100.0
    assert peak_yaw(rig) == pytest.approx(0.4, abs=0.01)
    assert all(abs(w["body_yaw"]) < 1e-9 for _, w in rig.driver.writes)  # yaw only


def test_the_turn_is_limited_to_the_amplitude_and_the_front_half_plane():
    rig = Rig(cfg_with(VOICE))
    rig.tick(3)
    doa(rig, 1.4)  # 80 degrees: past the 40 degree amplitude
    rig.run(1.2)
    assert peak_yaw(rig) == pytest.approx(math.radians(40), abs=0.01)
    # a bearing from the head's own turn (head at +60 deg, voice 50 deg left of it) is 110 deg in
    # the base frame: the target stays inside the front half-plane
    rig2 = Rig(cfg_with(replace_rule(VOICE, amplitude_deg=90)))
    rig2.tick(3)
    doa(rig2, math.radians(50), head_yaw=math.radians(60))
    rig2.run(1.5)
    assert 0.5 < peak_yaw(rig2) <= math.pi / 2 + 1e-9


def replace_rule(base: dict, **kw) -> dict:
    return base | kw


def test_the_turn_stays_inside_the_head_body_reach():
    rig = Rig(cfg_with(replace_rule(VOICE, amplitude_deg=90)))
    rig.engine.margin_rad = math.radians(60)  # 65 - 60 = 5 degrees of reach
    rig.tick(3)
    doa(rig, 1.2)
    rig.run(1.5)
    assert 0 < peak_yaw(rig) <= math.radians(5) + 1e-6


def test_a_continuing_voice_is_not_new_but_one_after_a_silence_is():
    rig = Rig(cfg_with(VOICE))
    rig.tick(3)
    for _ in range(10):  # speech for 0.2 s, one bearing every tick
        doa(rig, 0.3)
        rig.tick()
    rig.run(4.0)
    doa(rig, -0.3)
    rig.tick()
    assert rig.stats("v")["fired"] == 2


def test_other_observation_sources_do_not_trigger_the_voice_reflex():
    rig = Rig(cfg_with(VOICE))
    rig.tick()
    obs = Observation("person", rig.t, "camera", 0.3, 0.0)
    rig.bus.publish("percept.entity", obs, rig.t, joint_state={YAW: 0.0})
    rig.tick()
    assert rig.stats("v")["fired"] == 0


def test_a_reading_taken_over_the_radio_never_turns_the_head():
    """SPEC 8, Radio playback (2026-11-20): a bearing read while only the robot's own radio
    played (``listener_only``) is the voice-at-face check's alone; the reflex keeps today's
    behaviour, which read nothing then."""
    rig = Rig(cfg_with(VOICE))
    rig.tick(3)
    obs = Observation("unknown", rig.t, "doa", 0.4, 0.0, confidence=0.5, listener_only=True)
    rig.bus.publish("percept.entity", obs, rig.t, joint_state={YAW: 0.0})
    rig.run(1.0)
    assert rig.stats("v")["fired"] == 0


def test_the_global_amplitude_cap_limits_every_rule():
    rig = Rig(cfg_with(rule(amplitude_deg=40), max_amplitude_deg=5))
    rig.settle_audio()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.run(0.5)
    assert min(rig.pitch) >= -math.radians(5) - 1e-6


def test_a_runtime_added_or_renamed_rule_is_refused_whole():
    approved = RoboEmotConfig.model_validate({"reflexes": {"rules": [rule(name="a")]}})
    added = RoboEmotConfig.model_validate(
        {"reflexes": {"rules": [rule(name="a"), rule(name="b", amplitude_deg=40, cooldown_s=0)]}}
    )
    renamed = RoboEmotConfig.model_validate(
        {"reflexes": {"rules": [rule(name="c", amplitude_deg=40, cooldown_s=0, duration_ms=800)]}}
    )
    for candidate, name in ((added, "b"), (renamed, "c")):
        paths = {v.path for v in violations(approved, candidate)}
        assert f"reflexes.rules.{name}.amplitude_deg" in paths
        assert f"reflexes.rules.{name}.cooldown_s" in paths
        assert f"reflexes.rules.{name}.duration_ms" in paths
    assert violations(approved, approved) == []


def cfg_rules(*rules: dict) -> RoboEmotConfig:
    return RoboEmotConfig.model_validate({"reflexes": {"rules": list(rules)}})


def flagged(approved: RoboEmotConfig, candidate: RoboEmotConfig) -> set[str]:
    return {v.path.rsplit(".", 1)[-1] for v in violations(approved, candidate)}


def test_a_runtime_layer_cannot_change_what_a_rule_is():
    approved = cfg_rules(rule(name="a"))
    swapped = cfg_rules(rule(name="a", primitive="withdraw"))
    retriggered = cfg_rules(
        rule(name="a", trigger="proximity", primitive="withdraw", threshold=0.4)
    )
    assert "primitive" in flagged(approved, swapped)
    assert {"trigger", "primitive"} <= flagged(approved, retriggered)


def test_startle_lift_ratio_may_only_fall():
    approved = RoboEmotConfig.model_validate({"reflexes": {"startle_lift_ratio": 2.0}})
    assert not violations(
        approved, RoboEmotConfig.model_validate({"reflexes": {"startle_lift_ratio": 1}})
    )
    assert violations(
        approved, RoboEmotConfig.model_validate({"reflexes": {"startle_lift_ratio": 5}})
    )


def test_enabling_a_disabled_rule_or_disabling_a_withdraw_is_refused():
    off = cfg_rules(rule(name="a", enabled=False))
    on = cfg_rules(rule(name="a", enabled=True))
    assert "enabled" in flagged(off, on)
    assert "enabled" not in flagged(on, off)  # switching a startle off is fine
    w_on = cfg_rules(dict(PROXIMITY, enabled=True))
    w_off = cfg_rules(dict(PROXIMITY, enabled=False))
    assert "enabled" in flagged(w_on, w_off)
    assert "enabled" not in flagged(w_off, w_off)


def test_the_threshold_may_only_move_the_safe_way_per_trigger():
    loud = cfg_rules(rule(name="a", threshold=6.0))
    assert "threshold" in flagged(loud, cfg_rules(rule(name="a", threshold=3.0)))
    assert "threshold" not in flagged(loud, cfg_rules(rule(name="a", threshold=9.0)))
    voice = cfg_rules(dict(VOICE, name="a", threshold=3.0))
    assert "threshold" in flagged(voice, cfg_rules(dict(VOICE, name="a", threshold=1.0)))
    assert "threshold" not in flagged(voice, cfg_rules(dict(VOICE, name="a", threshold=8.0)))


def test_a_close_face_is_judged_against_the_vision_age_not_the_audio_age():
    for age, fires in ((0.2, True), (0.4, False)):
        rig = Rig(cfg_with(PROXIMITY))
        rig.t = 10.0
        rig.bus.publish("percept.face", face(rig.t - age, 0.6), rig.t - age)
        rig.tick()
        assert rig.stats("w")["fired"] == int(fires), age
        assert rig.stats("w")["dropped_stale"] == int(not fires)


# --------------------------------------------------------------------------- fix round (review)


def stall(rig: Rig, seconds: float) -> None:
    """The app stops feeding the loop (no idle, no hold): the watchdog takes over."""
    for _ in range(round(seconds / DT)):
        rig.loop.step_once(rig.t, DT)
        rig.t += DT


def test_a_loud_onset_during_the_watchdog_hold_neither_plays_nor_cancels_the_hold():
    rig = Rig(cfg_with(rule()))
    rig.settle_audio()
    stall(rig, 0.4)  # past safety.watchdog_ms (200)
    assert rig.loop.core.holding
    rig.engine.offer_audio_level(LOUD, rig.t)
    stall(rig, 0.3)
    assert rig.loop.core.holding
    assert rig.reflex_sources() == [] and rig.stats()["fired"] == 0


def test_a_running_reflex_does_not_keep_the_watchdog_quiet_when_the_app_stalls():
    rig = Rig(cfg_with(rule(duration_ms=800)))
    rig.settle_audio()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick(2)
    assert rig.reflex_sources() == ["reflex.r"]
    stall(rig, 0.3)  # the reflex is still inside its 800 ms; the app fed nothing for 300 ms
    assert rig.loop.core.holding
    assert rig.engine.active() == []


def test_a_withdraw_re_arms_when_the_face_leaves_the_frame_and_a_close_one_comes_back():
    rig = Rig(cfg_with(PROXIMITY | {"cooldown_s": 1}))
    rig.tick()
    rig.bus.publish("percept.face", face(rig.t, 0.6), rig.t)
    rig.tick()
    assert rig.stats("w")["fired"] == 1
    for _ in range(60):  # 1.2 s of processed frames with nobody in them
        rig.bus.publish("percept.face_frame", rig.t, rig.t)
        rig.tick()
    rig.bus.publish("percept.face", face(rig.t, 0.6), rig.t)
    rig.tick()
    assert rig.stats("w")["fired"] == 2


def test_a_face_frame_at_the_same_stamp_does_not_cancel_a_face_in_it():
    rig = Rig(cfg_with(PROXIMITY))
    rig.tick()
    rig.bus.publish("percept.face_frame", rig.t, rig.t)
    rig.bus.publish("percept.face", face(rig.t, 0.6), rig.t)
    rig.tick()
    assert rig.stats("w")["fired"] == 1


def test_a_close_face_arriving_during_the_watchdog_hold_still_withdraws_once_the_hold_ends():
    """SPEC 10, 12: the hold drops the trigger; it must not consume the arm, or the face
    (still close) would not withdraw until it had left and come back."""
    rig = Rig(cfg_with(PROXIMITY))
    rig.tick()
    stall(rig, 0.4)
    assert rig.loop.core.holding
    rig.bus.publish("percept.face", face(rig.t, 0.6), rig.t)
    stall(rig, 0.1)
    assert rig.stats("w")["fired"] == 0 and rig.loop.core.holding
    rig.tick()  # the app is back
    rig.bus.publish("percept.face", face(rig.t, 0.6), rig.t)
    rig.tick(3)
    assert not rig.loop.core.holding
    assert rig.stats("w")["fired"] == 1


def test_a_close_face_dropped_as_stale_or_future_re_arms_the_rule():
    """SPEC 10: a close-face trigger older than ``max_age_vision_ms`` or stamped beyond
    ``max_future_ms`` is dropped and the rule is armed again, so the face (still close) fires on
    its next fresh frame."""
    cfg = cfg_with(PROXIMITY)
    rig = Rig(cfg)
    rig.tick()
    old = rig.t - cfg.max_age_vision_ms / 1000 - 0.5
    rig.bus.publish("percept.face", face(old, 0.6), old)
    rig.tick()
    assert rig.stats("w")["fired"] == 0 and rig.stats("w")["dropped_stale"] == 1
    rig.bus.publish("percept.face", face(rig.t, 0.6), rig.t)
    rig.tick()
    assert rig.stats("w")["fired"] == 1

    rig = Rig(cfg)
    rig.tick()
    future = rig.t + cfg.max_future_ms / 1000 + 0.5
    rig.bus.publish("percept.face", face(future, 0.6), future)
    rig.tick()
    assert rig.stats("w")["fired"] == 0 and rig.stats("w")["dropped_stale"] == 1
    assert rig.engine._face_armed["w"] is True  # the next face frame can fire it


def test_a_trigger_dropped_by_cooldown_keeps_the_arm_consumed_until_the_face_leaves():
    """SPEC 10: only a hold, a disabled engine or age give the arm back. A cooldown is an
    answer: the face must leave and return to fire again."""

    def leave_and_return(rig):
        for _ in range(3):
            rig.bus.publish("percept.face_frame", rig.t, rig.t)
            rig.tick()
        rig.bus.publish("percept.face", face(rig.t, 0.6), rig.t)
        rig.tick()

    def stay_close(rig, seconds):
        for _ in range(round(seconds / DT)):
            rig.bus.publish("percept.face", face(rig.t, 0.6), rig.t)
            rig.tick()

    rig = Rig(cfg_with(PROXIMITY | {"cooldown_s": 1}))
    rig.tick()
    rig.bus.publish("percept.face", face(rig.t, 0.6), rig.t)
    rig.tick()
    leave_and_return(rig)  # back inside the cooldown
    assert rig.stats("w")["fired"] == 1 and rig.stats("w")["dropped_cooldown"] == 1
    stay_close(rig, 1.5)  # the cooldown is over, the face has not left
    assert rig.stats("w")["fired"] == 1
    leave_and_return(rig)
    assert rig.stats("w")["fired"] == 2


def test_enabling_the_reflexes_with_a_face_already_close_withdraws_once():
    """SPEC 10: a disabled engine drops the close-face edge without consuming the arm, so the
    face still close when the reflexes are enabled again withdraws once, on its next frame."""
    rig = Rig(cfg_with(PROXIMITY, enabled=False))
    rig.tick()
    for _ in range(5):
        rig.bus.publish("percept.face", face(rig.t, 0.6), rig.t)
        rig.tick()
    assert rig.stats("w")["fired"] == 0
    rig.engine.apply_config(cfg_with(PROXIMITY), math.radians(3))
    for _ in range(5):
        rig.bus.publish("percept.face", face(rig.t, 0.6), rig.t)
        rig.tick()
    assert rig.stats("w")["fired"] == 1


NEUTRAL = {
    ReflexConfig: {
        "release_fraction", "proximity_rearm_ratio", "latency_window", "rules",
        "audio", "onset_watch_ratio", "onset_window", "motion_gate",
    },
    ReflexMotionGateConfig: set(),
    ReflexAudioConfig: {
        "poll_hz", "loud_event_ratio", "loud_event_refractory_s", "level_block_s", "level_window",
    },
    # trigger, primitive, threshold and enabled have per-trigger rules in reflex_violations
    ReflexRule: {"name", "trigger", "primitive", "threshold", "enabled"},
}  # fmt: skip


@pytest.mark.parametrize("model", list(NEUTRAL))
def test_every_reflex_field_has_a_safe_direction_or_is_listed_as_neutral(model):
    for name, info in model.model_fields.items():
        extra = info.json_schema_extra or {}
        assert extra.get("conservative") or name in NEUTRAL[model], f"{model.__name__}.{name}"


def with_top(path: str, value) -> RoboEmotConfig:
    head, _, tail = path.partition(".")
    reflexes = {"rules": [rule(name="a")]}
    reflexes |= {head: {tail: value}} if tail else {head: value}
    return RoboEmotConfig.model_validate({"reflexes": reflexes})


@pytest.mark.parametrize(
    ("path", "safe", "unsafe"),
    [
        ("audio.min_rms", 0.02, 0.005),
        ("audio.floor_half_life_s", 1.0, 5.0),
        ("audio.floor_fall_half_life_s", 8.0, 2.0),
        ("audio.rearm_fraction", 0.2, 0.5),
        ("audio.rearm_hold_s", 1.0, 0.2),
        ("voice_vad_window_s", 0.2, 0.5),
        ("motion_gate.speed_dps", 20.0, 60.0),
        ("motion_gate.tail_ms", 800.0, 200.0),
        ("command_ttl_ms", 50, 200),
        ("attack_fraction", 0.4, 0.1),
        ("max_future_ms", 10, 100),
        ("startle_lift_ratio", 1.0, 4.0),
        ("max_age_ms", 100, 300),
        ("enabled", False, True),
        ("audio.enabled", False, True),
    ],
)
def test_shared_reflex_settings_move_only_the_safe_way_without_a_withdraw(path, safe, unsafe):
    assert violations(with_top(path, unsafe), with_top(path, safe)) == []
    assert violations(with_top(path, safe), with_top(path, unsafe))


def test_a_withdraw_that_cannot_move_the_head_is_no_motion_not_a_hold():
    rig = Rig(cfg_with(PROXIMITY), hold={PITCH: -10.0})  # held at the back limit
    rig.run(0.5)
    rig.bus.publish("percept.face", face(rig.t, 0.6), rig.t)
    rig.tick()
    stats = rig.stats("w")
    assert stats["fired"] == 0 and stats["no_motion"] == 1
    assert rig.reflex_sources() == []


def test_a_trigger_stamped_in_the_future_is_dropped_and_a_tiny_skew_counts_as_zero_latency():
    rig = Rig(cfg_with(rule(), max_future_ms=50))
    rig.settle_audio()
    rig.engine.offer_audio_level(LOUD, rig.t + 5.0)
    rig.tick()
    assert rig.stats()["fired"] == 0 and rig.stats()["dropped_stale"] == 1
    rig.settle_audio()  # one chunk after a jump moves the floor like one chunk, no more
    rig.engine.offer_audio_level(LOUD, rig.t + 0.03)
    rig.tick()
    assert rig.stats()["fired"] == 1
    assert rig.engine.snapshot()["latency"]["loud_onset"]["command_ms"]["max"] == 0.0


@pytest.mark.parametrize("payload", [None, object(), "x", (1, 2), SimpleNamespace(box=(1,))])
def test_a_bad_payload_on_the_bus_never_raises_into_the_publisher(payload):
    rig = Rig(cfg_with(PROXIMITY, VOICE))
    for topic in ("percept.face", "percept.entity", "percept.face_frame"):
        rig.bus.publish(topic, payload, "not-a-number", joint_state="bad")
    assert rig.engine.bad_payloads >= 1
    rig.tick()


def test_a_failing_tick_hook_is_logged_once_per_distinct_message(caplog):
    rig = Rig(cfg_with(rule()))

    def boom(now, core):
        raise RuntimeError("same")

    rig.loop.tick_hooks.insert(0, boom)
    with caplog.at_level(logging.WARNING):
        rig.tick(30)
    assert rig.loop.errors == 30
    assert len([r for r in caplog.records if "same" in r.getMessage()]) == 1


# ------------------------------------------------------------------------- own voice (SPEC 4A, 10)


def speaking_rig(until: float, tail_ms: float = 300.0):
    from roboemot.voice.activity import SpeechActivity

    rig = Rig(cfg_with(rule()))
    rig.settle_audio()  # the floor is learned before the robot speaks
    act = SpeechActivity(tail_ms)
    act.extend(until)
    rig.engine.speaking = act.speaking
    return rig, act


def test_no_startle_and_no_sound_loud_while_the_robot_speaks_and_during_the_echo_tail():
    rig, _ = speaking_rig(until=1.5)
    published: list = []
    rig.bus.subscribe("sound.loud", lambda m: published.append(m.payload))
    rig.engine.offer_audio_level(LOUD, 1.2)  # its own voice, loud over the room floor
    rig.engine.offer_audio_level(LOUD, 1.7)  # still inside the 300 ms tail
    rig.tick(5)
    assert rig.stats()["fired"] == 0 and published == []


def test_a_startle_fires_again_after_the_tail():
    rig, _ = speaking_rig(until=1.5)
    rig.engine.offer_audio_level(LOUD, 1.2)
    for t in (1.81, 1.83, 1.85):  # tail over: the room is quiet again
        rig.engine.offer_audio_level(QUIET, t)
    rig.t = 1.9
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick(2)
    assert rig.stats()["fired"] == 1


def test_the_robots_voice_does_not_raise_the_floor():
    rig, _ = speaking_rig(until=60.0)
    for i in range(200):  # ten seconds of a steady loud voice
        rig.engine.offer_audio_level(LOUD, 1.0 + i * 0.05)
    assert rig.engine._floor == pytest.approx(QUIET, rel=0.2)


def test_a_reset_lets_a_startle_through_once_the_tail_has_passed():
    rig, act = speaking_rig(until=60.0)
    act.reset(2.0)
    rig.engine.offer_audio_level(QUIET, 2.4)
    rig.t = 2.5
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick(2)
    assert rig.stats()["fired"] == 1


def test_loud_then_speaking_then_one_quiet_chunk_then_loud_fires():
    rig, _ = speaking_rig(until=1.5)
    for i in range(40):  # speaking (a chunk every 20 ms up to the tail's end): ignored
        rig.engine.offer_audio_level(LOUD, 1.0 + i * DT)
    rig.engine.offer_audio_level(LOUD, 1.81)  # first chunk after the tail: never an edge
    rig.engine.offer_audio_level(QUIET, 1.83)
    assert rig.stats()["fired"] == 0
    rig.t = 1.9
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick(2)
    assert rig.stats()["fired"] == 1


# ------------------------------------------------------------------ startle tuning (SPEC 10, 12A)


def speech_like(rig: Rig, peak_ratio: float) -> None:
    """A speech onset: the level climbs to ``peak_ratio`` x the floor in a few chunks."""
    for r in (2.0, peak_ratio / 2, peak_ratio, peak_ratio / 2, 1.5):
        rig.engine.offer_audio_level(QUIET * r, rig.t)
        rig.tick()
    rig.settle_audio(0.3)


def onset(rig: Rig, name: str = "startle-loud") -> dict:
    return rig.stats(name)["onset"]


def test_the_default_startle_threshold_is_12():
    startle = next(r for r in ReflexConfig().rules if r.name == "startle-loud")
    assert startle.threshold == 12.0


def test_a_speech_like_onset_at_ratio_8_no_longer_fires_the_default_startle():
    rig = Rig(ReflexConfig())
    rig.settle_audio()
    speech_like(rig, 8.0)
    rig.run(0.3)
    assert rig.stats("startle-loud")["fired"] == 0
    assert rig.reflex_sources() == []


def test_a_clap_like_onset_at_ratio_20_fires_the_default_startle():
    rig = Rig(ReflexConfig())
    rig.settle_audio()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    assert rig.stats("startle-loud")["fired"] == 1


def test_onset_stats_hold_the_peak_of_each_episode_fired_or_below_the_threshold():
    rig = Rig(ReflexConfig())
    rig.settle_audio()
    speech_like(rig, 8.0)
    speech_like(rig, 6.0)
    rig.settle_audio(5.0)  # the floor falls back to the room after the speech
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    rig.settle_audio(0.3)
    stats = onset(rig)
    assert stats["watch_ratio"] == ReflexConfig().onset_watch_ratio
    assert stats["below_threshold"]["count"] == 2
    assert stats["below_threshold"]["max"] == pytest.approx(8.0, rel=0.1)
    assert stats["below_threshold"]["p50"] == pytest.approx(6.0, rel=0.1)
    assert stats["fired"]["count"] == 1
    assert stats["fired"]["max"] == pytest.approx(20.0, rel=0.1)
    assert {"p50", "p90", "p99", "max"} <= set(stats["fired"])


def test_onset_stats_carry_numbers_only():
    rig = Rig(ReflexConfig())
    rig.settle_audio()
    speech_like(rig, 8.0)

    def leaves(v):
        if isinstance(v, dict):
            for x in v.values():
                yield from leaves(x)
        else:
            yield v

    assert all(isinstance(x, int | float) for x in leaves(onset(rig)))


def test_a_sound_that_has_not_ended_leaves_no_sample_until_it_does():
    rig = Rig(ReflexConfig())
    rig.settle_audio()
    rig.engine.offer_audio_level(QUIET * 8, rig.t)
    rig.tick()
    assert onset(rig)["below_threshold"]["count"] == 0
    rig.settle_audio(0.1)
    assert onset(rig)["below_threshold"]["count"] == 1


def test_onset_stats_are_bounded_by_the_window():
    rig = Rig(ReflexConfig(onset_window=10))
    rig.settle_audio()
    for _ in range(25):
        speech_like(rig, 8.0)
    assert onset(rig)["below_threshold"]["count"] == 10
    assert onset(rig)["window"] == 10


def test_a_reload_keeps_the_stats_but_a_new_watch_level_or_a_removed_rule_resets_them():
    rig = Rig(ReflexConfig())
    rig.settle_audio()
    speech_like(rig, 8.0)
    rig.engine.apply_config(ReflexConfig(), math.radians(3))
    assert onset(rig)["below_threshold"]["count"] == 1
    rig.engine.apply_config(ReflexConfig(onset_window=20), math.radians(3))
    assert onset(rig)["below_threshold"]["count"] == 1
    assert onset(rig)["window"] == 20
    rig.engine.apply_config(ReflexConfig(onset_watch_ratio=3.0), math.radians(3))
    assert onset(rig)["below_threshold"]["count"] == 0
    assert onset(rig)["watch_ratio"] == 3.0
    speech_like(rig, 8.0)
    rig.engine.apply_config(cfg_with(rule(name="other")), math.radians(3))
    rig.engine.apply_config(ReflexConfig(), math.radians(3))
    assert onset(rig)["below_threshold"]["count"] == 0


def test_the_own_motion_gate_is_converted_once_per_config_and_follows_a_reload():
    """The values the motion tick compares equal the per-tick conversion they replace."""

    def per_tick(engine: ReflexEngine) -> tuple[float, float, float]:
        gate = engine.cfg.motion_gate
        return (
            math.radians(gate.speed_dps),
            math.radians(engine.cfg.motion_eps_deg),
            gate.measured_min_span_ms / 1000,
        )

    rig = Rig(ReflexConfig())
    angles = [n for n, d in rig.manifest.dofs.items() if d.kind == "angle"]
    assert rig.engine._own_motion == per_tick(rig.engine) and rig.engine._angles == angles
    gate = {"speed_dps": 33.0, "measured_min_span_ms": 45.0}
    rig.engine.apply_config(cfg_with(motion_gate=gate, motion_eps_deg=1.5), math.radians(3))
    assert rig.engine._own_motion == per_tick(rig.engine) == (
        math.radians(33.0), math.radians(1.5), 0.045
    )  # fmt: skip
    assert rig.engine._angles == angles


def test_the_watch_level_never_sits_above_a_rules_own_threshold():
    rig = Rig(cfg_with(rule(threshold=1.5), onset_watch_ratio=4.0))
    rig.settle_audio()
    rig.engine.offer_audio_level(QUIET * 2, rig.t)
    rig.tick()
    rig.settle_audio(0.1)
    assert onset(rig, "r")["watch_ratio"] == 1.5
    assert onset(rig, "r")["fired"]["count"] == 1


def test_the_robots_own_voice_closes_the_open_episode():
    rig = Rig(ReflexConfig())
    rig.settle_audio()
    rig.engine.offer_audio_level(QUIET * 8, rig.t)
    rig.tick()
    rig.engine.speaking = lambda stamp: True
    rig.engine.offer_audio_level(QUIET * 8, rig.t)
    assert onset(rig)["below_threshold"]["count"] == 1


def test_only_loud_onset_rules_carry_onset_stats():
    rig = Rig(cfg_with(rule(), PROXIMITY))
    assert "onset" in rig.stats("r")
    assert "onset" not in rig.stats("w")


def test_an_app_layer_threshold_below_the_new_default_stays_the_installed_baseline():
    from roboemot.config.stack import ConfigStack, GuardrailError

    rules = [r.model_dump() for r in ReflexConfig().rules]
    rules[0]["threshold"] = 6.0
    stack = ConfigStack(app={"reflexes": {"rules": rules}})
    assert stack.effective().reflexes.rules[0].threshold == 6.0
    stack.set("reflexes.rules.startle-loud.threshold", 8.0)
    with pytest.raises(GuardrailError):
        stack.set("reflexes.rules.startle-loud.threshold", 4.0)


def test_a_runtime_override_below_the_new_default_is_refused_and_one_above_is_allowed():
    from roboemot.config.stack import ConfigStack, GuardrailError

    stack = ConfigStack()
    with pytest.raises(GuardrailError):
        stack.set("reflexes.rules.startle-loud.threshold", 8.0)
    stack.set("reflexes.rules.startle-loud.threshold", 15.0)
    assert stack.effective().reflexes.rules[0].threshold == 15.0


def test_turning_the_engine_off_at_runtime_stops_sound_loud_too():
    """Sweep (SPEC 11A): ``reflexes.enabled`` is not a restart field. Off at runtime, the engine
    publishes no ``sound.loud`` (as when it starts off); on again, it does."""
    rig = Rig(cfg_with(rule(), enabled=False))
    published = []
    rig.bus.subscribe("sound.loud", lambda m: published.append(m.payload))
    rig.settle_audio()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    assert published == []
    rig.engine.apply_config(cfg_with(rule()), 0.0)
    rig.settle_audio()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    assert len(published) == 1


def test_turning_the_engine_back_on_does_not_fire_on_a_sound_that_went_on_while_it_was_off():
    """A steady sound that started while the engine was off is not an onset when it comes back:
    like after the robot's own speech, the first chunk cannot be a rising edge."""
    rig = Rig(cfg_with(rule()))
    published = []
    rig.bus.subscribe("sound.loud", lambda m: published.append(m.payload))
    rig.settle_audio()
    rig.engine.apply_config(cfg_with(rule(), enabled=False), 0.0)
    for _ in range(5):  # the television goes on while the engine is off
        rig.engine.offer_audio_level(LOUD, rig.t)
        rig.tick()
    rig.engine.apply_config(cfg_with(rule()), 0.0)
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick(2)
    assert published == [] and rig.reflex_sources() == []
    rig.settle_audio()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    assert len(published) == 1  # a real onset after it fires again


# ------------------------------------------- own noise: real voice, one startle, motion (SPEC 10)


def gate(rig: Rig, name: str) -> dict:
    return rig.stats(name)["gate"]


def adds_up(g: dict) -> bool:
    return g["offered"] == g["triggered"] + sum(g["suppressed"].values())


def test_a_chip_speech_reading_without_vad_speech_does_not_turn():
    rig = Rig(cfg_with(VOICE))
    rig.hearing = False
    rig.tick(3)
    doa(rig, 0.4)
    rig.run(1.0)
    assert rig.stats("v")["fired"] == 0
    assert rig.reflex_sources() == []
    assert gate(rig, "v") == {
        "offered": 1,
        "triggered": 0,
        "suppressed": {"no_vad": 1, "motion": 0, "own_speech": 0},
    }
    assert rig.engine.snapshot()["voice_gate"] == {"vad": "available", "chip_speech": 1}


def test_a_chip_speech_reading_with_vad_speech_turns():
    rig = Rig(cfg_with(VOICE))
    rig.tick(3)
    doa(rig, 0.4)
    rig.run(1.0)
    assert rig.stats("v")["fired"] == 1
    assert gate(rig, "v")["triggered"] == 1 and adds_up(gate(rig, "v"))


def test_without_a_voice_listener_the_turn_never_fires():
    rig = Rig(cfg_with(VOICE))
    rig.engine.vad = None
    rig.tick(3)
    doa(rig, 0.4)
    rig.run(1.0)
    assert rig.stats("v")["fired"] == 0
    assert gate(rig, "v")["suppressed"]["no_vad"] == 1
    assert rig.engine.snapshot()["voice_gate"]["vad"] == "unavailable"


def test_a_reading_before_the_speech_detector_starts_does_not_spend_the_turn():
    # the chip's speech bit comes first and Silero needs min_speech_ms: the reading without VAD
    # must not move the silence clock, or the confirmed one 0.4 s later is "not new"
    rig = Rig(cfg_with(VOICE))
    rig.hearing = False
    rig.tick(3)
    doa(rig, 0.4)
    rig.run(0.24)
    rig.hearing = True
    rig.run(0.16)
    doa(rig, 0.4)
    rig.run(1.0)
    assert rig.stats("v")["fired"] == 1
    g = gate(rig, "v")
    assert g["suppressed"]["no_vad"] == 1 and g["triggered"] == 1 and adds_up(g)


def test_speech_heard_just_before_the_reading_counts_within_the_window_only():
    for gap_s, fired in ((0.2, 1), (0.6, 0)):
        rig = Rig(cfg_with(VOICE, voice_vad_window_s=0.3))
        rig.tick()  # the detector heard speech on this tick, then the utterance ended
        rig.hearing = False
        rig.run(gap_s)
        doa(rig, 0.4)
        rig.run(1.0)
        assert rig.stats("v")["fired"] == fired, gap_s


def test_a_robot_reply_does_not_re_arm_the_turn():
    from roboemot.voice.activity import SpeechActivity

    rig = Rig(cfg_with(VOICE))
    act = SpeechActivity(300.0)
    rig.engine.speaking = act.sounding
    rig.tick(3)
    doa(rig, 0.4)  # the person speaks: the robot turns
    rig.run(1.0)
    act.extend(rig.t + 5.0)  # the robot answers for 5 s (no reading while it speaks)
    rig.run(6.0)
    doa(rig, 0.4)  # the person answers right after the reply
    rig.run(1.0)
    assert rig.stats("v")["fired"] == 1
    g = gate(rig, "v")
    assert g["suppressed"]["own_speech"] == 1 and adds_up(g)
    rig.run(4.0)  # a voice after a real silence still turns
    doa(rig, -0.4)
    rig.run(1.0)
    assert rig.stats("v")["fired"] == 2


def test_regression_many_chip_readings_with_no_vad_never_turn():
    # owner report 2026-11-04: 10 turns with 0 VAD starts in 108 s
    rig = Rig(cfg_with(replace_rule(VOICE, cooldown_s=5)))
    rig.hearing = False
    rig.tick(3)
    for burst in range(27):  # a chip speech bit for 0.6 s every 4 s
        for _ in range(3):
            doa(rig, 0.3 if burst % 2 else -0.3)
            rig.run(0.2)
        rig.run(3.4)
    assert rig.stats("v")["fired"] == 0
    g = gate(rig, "v")
    assert g["triggered"] == 0 and g["suppressed"]["no_vad"] == 81 and adds_up(g)
    assert rig.engine.snapshot()["voice_gate"]["chip_speech"] == 81


def flicker(rig: Rig, cycles: int, loud: float = LOUD, dip: float = QUIET * 3) -> None:
    """A rattling sound: loud for 2 chunks, a dip for 2, ``cycles`` times."""
    for _ in range(cycles):
        for level in (loud, loud, dip, dip):
            rig.engine.offer_audio_level(level, rig.t)
            rig.tick()


def test_a_flickering_loud_sound_startles_once():
    rig = Rig(cfg_with(rule(cooldown_s=0)))
    rig.settle_audio()
    flicker(rig, 10)
    assert rig.stats()["fired"] == 1 and rig.stats()["dropped_cooldown"] == 0
    g = gate(rig, "r")
    assert g["offered"] == 10 and g["triggered"] == 1 and adds_up(g)
    assert g["suppressed"]["rearm"] + g["suppressed"]["motion"] == 9
    assert rig.stats()["armed"] is False


def test_a_flickering_sound_while_still_counts_as_rearm():
    still = {"tail_ms": 0, "speed_dps": 720}  # only the arm decides
    rig = Rig(cfg_with(rule(cooldown_s=0, duration_ms=100), motion_gate=still))
    rig.settle_audio()
    flicker(rig, 5)
    g = gate(rig, "r")
    assert g["triggered"] == 1 and g["suppressed"]["rearm"] >= 3 and adds_up(g)
    assert rig.stats()["fired"] == 1


def test_a_second_loud_sound_after_the_re_arm_startles_again():
    rig = Rig(cfg_with(rule(cooldown_s=0)))
    rig.settle_audio()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    rig.settle_audio(2.0)  # reflex, tail and re-arm hold are over
    assert rig.stats()["armed"] is True
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    assert rig.stats()["fired"] == 2


def test_the_re_arm_needs_the_hold_under_the_re_arm_level():
    rig = Rig(cfg_with(rule(cooldown_s=0, threshold=12.0)))
    rig.settle_audio()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    rig.settle_audio(0.3)  # quiet, but for less than the hold
    assert rig.stats()["armed"] is False
    rig.engine.offer_audio_level(QUIET * 8, rig.t)  # under the threshold, over a third of it
    rig.tick()
    rig.settle_audio(0.3)  # the hold starts again
    assert rig.stats()["armed"] is False
    rig.settle_audio(0.3)
    assert rig.stats()["armed"] is True


def test_the_floor_follows_the_room_level_and_is_not_pinned_by_a_quiet_moment():
    # the robot's room (2026-11-04): 1 s blocks p10 -41, p50 -34.5, p90 -27 dBFS; a quiet chunk
    # used to drop the floor at once, so it sat at min_rms (-40 dBFS)
    rig = Rig(cfg_with(rule(threshold=12.0)))
    room, dip = 10 ** (-34.5 / 20), 10 ** (-50 / 20)
    for i in range(500):
        rig.engine.offer_audio_level(dip if i % 10 == 0 else room, rig.t)
        rig.tick()
    floor_dbfs = rig.engine.snapshot()["floor_dbfs"]
    assert -37.0 < floor_dbfs < -34.0
    # a sound at -15 dBFS (ratio 17.8 over the old pinned floor) is no startle any more
    rig.engine.offer_audio_level(10 ** (-15 / 20), rig.t)
    rig.tick()
    assert rig.stats()["fired"] == 0
    rig.settle_audio(1.0, level=room)
    rig.engine.offer_audio_level(10 ** (-8 / 20), rig.t)  # a bang
    rig.tick()
    assert rig.stats()["fired"] == 1


def test_the_floor_is_still_bounded_below_by_min_rms():
    rig = Rig(cfg_with(rule()))
    rig.settle_audio(5.0, level=0.0005)
    assert rig.engine.snapshot()["floor_dbfs"] == pytest.approx(-40.0)


def test_a_reflex_moves_own_noise_fires_neither_trigger_during_the_move_and_its_tail():
    rig = Rig(cfg_with(rule(cooldown_s=0), VOICE, audio={"rearm_hold_s": 0}))
    rig.settle_audio()
    rig.engine.offer_audio_level(LOUD, rig.t)  # a real bang: startle (400 ms) + 500 ms tail
    rig.tick()
    assert rig.stats()["fired"] == 1
    rig.settle_audio(0.1)
    doa(rig, 0.4)  # the motors under the mics: a chip reading (VAD fooled too)
    rig.tick()
    rig.engine.offer_audio_level(LOUD, rig.t)  # and a loud edge of its own
    rig.tick()
    rig.settle_audio(0.5)
    assert rig.stats()["fired"] == 1 and rig.stats("v")["fired"] == 0
    assert gate(rig, "r")["suppressed"]["motion"] == 1
    assert gate(rig, "v")["suppressed"]["motion"] == 1
    rig.settle_audio(1.5)  # move, tail and re-arm over
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    assert rig.stats()["fired"] == 2


def test_regression_the_startle_does_not_feed_on_its_own_noise():
    # owner report 2026-11-04: startle 41 fired in 12 min, dropped_cooldown above fired
    rig = Rig(cfg_with(rule(cooldown_s=3), audio={"rearm_hold_s": 0}))
    rig.settle_audio()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    for _ in range(4):  # the move rattles under the mics, during the startle and its tail
        rig.settle_audio(0.1)
        flicker(rig, 1)
    stats = rig.stats()
    assert stats["fired"] == 1 and stats["dropped_cooldown"] == 0
    g = gate(rig, "r")
    assert g["suppressed"]["motion"] == 4 and adds_up(g)


def test_fast_commanded_head_motion_suppresses_both_triggers():
    rig = Rig(cfg_with(rule(cooldown_s=0), VOICE))
    rig.settle_audio()
    for i in range(10):  # an expression swings the head yaw fast
        target = 0.6 if i % 2 == 0 else -0.6
        rig.loop.feed(Command("expr", Priority.COMMANDED, {YAW: target}, rig.t))
        rig.engine.offer_audio_level(QUIET, rig.t)
        rig.tick(5)
    rig.engine.offer_audio_level(LOUD, rig.t)
    doa(rig, 0.4)
    rig.tick()
    assert rig.stats()["fired"] == 0 and rig.stats("v")["fired"] == 0
    assert gate(rig, "r")["suppressed"]["motion"] == 1
    assert gate(rig, "v")["suppressed"]["motion"] == 1


def test_a_scan_sweep_does_not_suppress():
    rig = Rig(cfg_with(rule(cooldown_s=0)))
    rig.settle_audio()
    yaw = 0.0
    for _ in range(50):  # a scan sweep at 40 deg/s (world.scan.speed_dps)
        yaw += math.radians(40) * DT
        rig.loop.feed(Command("gaze", Priority.COMMANDED, {YAW: yaw}, rig.t))
        rig.engine.offer_audio_level(QUIET, rig.t)
        rig.tick()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    assert rig.stats()["fired"] == 1


def test_fast_measured_motion_suppresses_when_the_commands_are_still():
    from roboemot.motion.state import MotionSample

    rig = Rig(cfg_with(rule(cooldown_s=0)))
    rig.settle_audio()
    # a hand turns the head: commanded still, measured 90 deg/s
    pair = (rig.t - DT, {YAW: 0.0}, rig.t, {YAW: math.radians(90) * DT})
    rig.engine.motion_sample = lambda: MotionSample(rig.t, {}, pair, False, False)
    rig.tick()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    assert rig.stats()["fired"] == 0
    assert gate(rig, "r")["suppressed"]["motion"] == 1


@pytest.mark.parametrize(
    ("span_s", "delta_deg"),
    [
        (0.003, 0.5),  # two jittery readings 3 ms apart: 167 deg/s on paper, 25 over 20 ms
        (0.001, 0.1),  # under the pose resolution (motion_eps_deg 0.2) whatever the span
    ],
)
def test_measured_jitter_does_not_count_as_fast_motion(span_s, delta_deg):
    from roboemot.motion.state import MotionSample

    rig = Rig(cfg_with(rule(cooldown_s=0)))
    rig.settle_audio()
    pair = (rig.t - span_s, {YAW: 0.0}, rig.t, {YAW: math.radians(delta_deg)})
    rig.engine.motion_sample = lambda: MotionSample(rig.t, {}, pair, False, False)
    rig.tick()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    assert rig.stats()["fired"] == 1
    assert gate(rig, "r")["suppressed"]["motion"] == 0


def test_a_reading_just_after_the_speech_end_is_still_confirmed():
    # Silero's hearing() ends end_silence_ms after the last word; the chip's bit can lag it
    rig = Rig(cfg_with(VOICE))
    rig.hearing = False
    rig.tick(3)
    rig.hearing = True
    rig.run(0.25)  # an utterance in progress
    rig.hearing = False  # SpeechEnd
    rig.run(0.14)
    doa(rig, 0.4)
    rig.run(1.0)
    assert rig.stats("v")["fired"] == 1


def test_the_listening_blip_counts_as_the_robots_own_voice():
    from roboemot.voice.activity import SpeechActivity

    rig = Rig(cfg_with(VOICE))
    act = SpeechActivity(300.0)
    rig.engine.speaking = act.sounding
    rig.tick(3)
    act.extend_own(rig.t + 0.15, 0.15)  # the blip (SPEC 8, Non-verbal cues): not speech
    rig.run(1.0)
    doa(rig, 0.4)  # someone answers the blip right away
    rig.run(1.0)
    assert rig.stats("v")["fired"] == 0
    assert gate(rig, "v")["suppressed"]["own_speech"] == 1


def test_no_vad_comes_first_so_it_counts_every_chip_bit_without_a_real_voice():
    from roboemot.voice.activity import SpeechActivity

    rig = Rig(cfg_with(VOICE))
    rig.hearing = False
    act = SpeechActivity(300.0)
    rig.engine.speaking = act.sounding
    rig.tick(3)
    act.extend(rig.t + 0.5)  # the robot just spoke ...
    rig.run(1.0)
    doa(rig, 0.4)  # ... and the chip's bit has no voice behind it: no_vad, not own_speech
    rig.tick()
    g = gate(rig, "v")
    assert g["suppressed"] == {"no_vad": 1, "own_speech": 0, "motion": 0}


def test_sound_loud_is_not_published_while_the_robot_moves():
    rig = Rig(cfg_with(rule(cooldown_s=0), motion_gate={"tail_ms": 2000}))
    published: list = []
    rig.bus.subscribe("sound.loud", lambda m: published.append(m.payload))
    rig.settle_audio()
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    rig.settle_audio(1.2)  # past sound.loud's refractory, still inside the startle's tail
    assert len(published) == 1
    rig.engine.offer_audio_level(LOUD, rig.t)
    rig.tick()
    assert len(published) == 1


def test_the_report_carries_the_floor_and_numbers_only():
    rig = Rig(ReflexConfig())
    assert rig.engine.snapshot()["floor_dbfs"] is None
    rig.settle_audio()
    snap = rig.engine.snapshot()
    assert snap["floor_dbfs"] == pytest.approx(20 * math.log10(QUIET))
    for name in ("startle-loud", "turn-to-voice"):
        g = snap["rules"][name]["gate"]
        assert adds_up(g) and all(isinstance(v, int) for v in g["suppressed"].values())
    assert "gate" not in snap["rules"]["withdraw-close"]


def test_the_default_cooldowns_were_raised():
    rules = {r.name: r for r in ReflexConfig().rules}
    assert rules["startle-loud"].cooldown_s == 10
    assert rules["turn-to-voice"].cooldown_s == 8
