"""CDR-0019: default reactions to a lift (startle-lift reflex, imu.picked_up appraisal) and a tilt
(imu.tilt appraisal event and rule)."""

from __future__ import annotations

import pytest
from roboemot.affect import AffectEngine
from roboemot.affect.appraisal import AppraisalAdapter
from roboemot.bus import Bus
from roboemot.config.schema import (
    APPRAISAL_EVENTS,
    AppraisalConfig,
    ReflexConfig,
    RoboEmotConfig,
)
from roboemot.imu import PICKED_UP, TILT, ImuEvent
from roboemot.motion import Command, Priority
from test_reflex import PITCH, Rig

CFG = RoboEmotConfig()


def lift_rule():
    return next(r for r in ReflexConfig().rules if r.name == "startle-lift")


def test_default_startle_lift_rule_is_a_picked_up_startle_in_the_loud_range():
    r = lift_rule()
    loud = next(x for x in ReflexConfig().rules if x.name == "startle-loud")
    assert r.trigger == "picked_up" and r.primitive == "startle"
    assert 0 < r.amplitude_deg <= loud.amplitude_deg
    assert 100 <= r.duration_ms <= 800 and r.cooldown_s > 0


def test_a_lift_fires_startle_lift_once_per_cooldown():
    rig = Rig(ReflexConfig())
    rig.tick(3)
    rig.bus.publish("imu.picked_up", ImuEvent(PICKED_UP, rig.t), rig.t)
    rig.tick()
    rig.bus.publish("imu.picked_up", ImuEvent(PICKED_UP, rig.t), rig.t)
    rig.tick()
    assert rig.stats("startle-lift")["fired"] == 1
    assert "reflex.startle-lift" in rig.reflex_sources()


def test_a_lift_moves_the_affect_toward_surprise():
    rules = [r for r in AppraisalConfig().rules if r.event == "imu.picked_up"]
    assert len(rules) == 1 and rules[0].label == "surprise" and rules[0].arousal > 0
    assert rules[0].cooldown_s > 0
    bus, got = Bus(), []
    AppraisalAdapter(bus, AppraisalConfig(), lambda n, t, p: got.append(n))
    bus.publish("imu.picked_up", ImuEvent(PICKED_UP, 1.0), 1.0)
    assert got == ["imu.picked_up"]
    e = AffectEngine(CFG.affect, CFG.appraisal)
    assert e.on_event("imu.picked_up", 0.0)
    assert e.state(0.0).label == "surprise" and e.arousal > 0


def test_a_tilt_edge_emits_the_appraisal_event_once():
    bus, got = Bus(), []
    AppraisalAdapter(bus, AppraisalConfig(), lambda n, t, p: got.append((n, t, p)))
    bus.publish("imu.tilt", ImuEvent(TILT, 2.0), 2.0)
    assert got == [("imu.tilt", 2.0, {})]


def test_imu_tilt_is_an_accepted_appraisal_event():
    assert "imu.tilt" in APPRAISAL_EVENTS
    cfg = AppraisalConfig.model_validate({"rules": [{"event": "imu.tilt", "valence": -0.1}]})
    assert cfg.rules[0].event == "imu.tilt"


def test_a_tilt_moves_the_affect_slightly_negative_and_does_not_stack():
    rules = [r for r in AppraisalConfig().rules if r.event == "imu.tilt"]
    assert len(rules) == 1 and rules[0].cooldown_s > 0
    assert -0.5 <= rules[0].valence < 0 and 0 <= rules[0].arousal <= 0.5
    e = AffectEngine(CFG.affect, CFG.appraisal)
    assert e.on_event("imu.tilt", 0.0)
    valence = e.valence
    assert valence < 0
    assert not e.on_event("imu.tilt", 0.5)  # a second edge inside the cooldown
    assert e.valence == pytest.approx(valence, abs=0.05) and e.valence >= valence - 1e-9


def test_a_lift_does_not_start_a_startle_while_the_tilt_hold_is_active():
    rig = Rig(ReflexConfig())
    held = 0.3

    def tick(n):
        for _ in range(n):
            rig.loop.feed(Command("imu.tilt", Priority.SAFETY, {PITCH: held}, rig.t))
            rig.tick()

    tick(10)
    rig.bus.publish("imu.picked_up", ImuEvent(PICKED_UP, rig.t), rig.t)
    tick(40)
    assert rig.stats("startle-lift")["fired"] == 1  # the reflex ran, the hold still won
    assert all(p == pytest.approx(held, abs=1e-3) for p in rig.pitch[-40:])


def test_without_an_imu_the_default_imu_rules_never_fire():
    rig = Rig(ReflexConfig())
    rig.run(3.0)
    assert rig.stats("startle-lift")["fired"] == 0
    got = []
    AppraisalAdapter(Bus(), AppraisalConfig(), lambda n, t, p: got.append(n)).tick(10.0)
    assert not any(n.startswith("imu.") for n in got)


def test_default_config_validates_with_the_new_rules():
    cfg = RoboEmotConfig()
    assert any(r.name == "startle-lift" for r in cfg.reflexes.rules)
    assert {"imu.picked_up", "imu.tilt"} <= {r.event for r in cfg.appraisal.rules}
