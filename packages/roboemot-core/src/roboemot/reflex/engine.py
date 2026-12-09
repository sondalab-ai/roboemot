"""Reflex engine (SPEC 10, Reflexes; budgets in SPEC 13; safety in SPEC 12).

Interim home: SPEC 10 compiles reflexes into ``roboemot-rt``. Until the C++ process and its bridge
land (M0) the rules, in the YAML format of ``reflexes`` (SPEC 11A), run here, on the motion loop's
tick, so a reflex waits for neither the 20 Hz app tick nor the affect engine. They are ported to
C++ later with the same semantics.

Flow. Producers on any thread offer scalars: a microphone level (``offer_audio_level``), a voice
bearing and a face size, the last two read off the bus (``attach``), and the IMU's pick-up edge
(``imu.picked_up``, ``picked_up`` rules; their threshold is not read). Nothing but scalars is kept
(SPEC 12: no frame, audio or embedding is stored or logged). A rule's trigger is a rising edge of
its threshold; the trigger waits in a small inbox. ``on_tick`` runs inside ``MotionLoop.step_once``
(the loop's lock is held, so it feeds ``core`` directly and never calls the loop's methods): it
drops triggers older than ``reflexes.max_age_ms`` (``max_age_vision_ms`` for faces: the frame
stamp is the capture time), applies each rule's cooldown, and starts a ``Player`` at
``Priority.REFLEX`` that expires after the rule's duration.

Safety. The commands go through the arbiter and the limiter like every other source: the
manifest ranges still apply, and REFLEX is not additive. Nothing tips the head forward:
``startle`` and ``withdraw`` only deflect the head away (``ReflexMap.pitch_away_sign``);
``turn_toward`` answers a voice, stays in the front half-plane, within ``amplitude_deg`` of where
the head points, and inside the manifest range and the head-body ``yaw_delta`` reach.

Not its own noise (SPEC 10). A turn needs a real voice: a direction of arrival counts only when
the voice listener's speech detector (``vad``) heard speech within ``voice_vad_window_s`` before
it, and the robot's own sound counts as recent voice, so a reply does not re-arm the turn. A
loud-onset rule fires once per loud sound: a crossing consumes its arm, which comes back only
after the level stayed under ``audio.rearm_fraction`` of the threshold for
``audio.rearm_hold_s``. Both triggers (and ``sound.loud``) are suppressed while a reflex plays or
the robot moves faster than ``motion_gate.speed_dps``, plus ``motion_gate.tail_ms``: the motion
thread publishes one stamp (``_quiet_from``) that the audio and bus threads compare with.

Latency. Each firing records the time from the producer's stamp to the command being fed (the
SPEC 13 budget) and to the first pose change of the commanded output. Producers stamp at read
time, so a poll interval or the SDK stream delay before the read is not included.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from ..attention.gaze import GazeMap, yaw_reach
from ..bus import Bus, Message
from ..config.schema import ReflexConfig, ReflexRule
from ..manifest import Constraint, Dof
from ..motion import Keyframe, MotionCore, Player, Primitive, Priority
from ..motion.state import MotionSample
from ..stats import P50, P90, P95, P99, quantile, summarise
from ..world.types import Observation

MS_PER_S = 1000.0
ONSET_LEVELS = {"p50": P50, "p90": P90, "p99": P99}
INBOX_MAX = 64
HALF_PLANE = math.pi / 2
SOURCE_PREFIX = "reflex."
DB_PER_DECADE = 20.0  # amplitude ratio to dB
GATED_TRIGGERS = {
    "loud_onset": ("music", "motion", "rearm"),
    "new_voice": ("no_vad", "own_speech", "motion"),  # in priority order (SPEC 12A)
}


@dataclass(frozen=True)
class SoundLoud:
    """Payload of ``sound.loud``: scalars only, never audio."""

    ratio: float  # level over the running floor
    level: float  # RMS, full scale 1.0


@dataclass(frozen=True)
class ReflexMap:
    """Which manifest dofs the primitives move; supplied by the robot plugin.

    ``startle_lift`` maps a dof to the sign of its lift (the startle moves each by that sign, scaled
    by ``reflexes.startle_lift_ratio``).
    ``pitch_away_sign`` is the sign of a head pitch that tips the head back, away from what is
    in front (negative where a positive pitch points the nose down).
    ``voice_sources`` names the ``Observation.source`` values that are speech directions.
    """

    head_yaw: str
    head_pitch: str
    body_yaw: str | None = None
    startle_lift: Mapping[str, float] = field(default_factory=dict)
    pitch_away_sign: float = -1.0
    voice_sources: tuple[str, ...] = ()


@dataclass
class _Pending:
    rule: str
    stamp: float
    value: float  # onset ratio, base-frame azimuth of the voice, or face height fraction


@dataclass
class _RuleStats:
    fired: int = 0
    stale: int = 0
    cooldown: int = 0
    no_motion: int = 0


@dataclass
class _GateStats:
    """What the gate of a loud-onset or new-voice rule did (SPEC 12A). ``offered`` is what the
    rule alone would fire on (a threshold crossing; a direction after a silence of real voice);
    it splits into ``triggered`` (sent on to the cooldown) and one suppression reason each."""

    reasons: tuple[str, ...]
    offered: int = 0
    triggered: int = 0
    suppressed: dict[str, int] = field(default_factory=dict)

    def suppress(self, reason: str) -> None:
        self.suppressed[reason] = self.suppressed.get(reason, 0) + 1

    def report(self) -> dict[str, Any]:
        return {
            "offered": self.offered,
            "triggered": self.triggered,
            "suppressed": {r: self.suppressed.get(r, 0) for r in self.reasons},
        }


@dataclass
class _OnsetTrack:
    """Onset peaks of one loud-onset rule: scalars only, bounded (SPEC 12A).

    An episode starts at the rising edge of ``watch`` and ends when the ratio falls below it (or
    the robot starts to speak); its peak is kept with whether it reached the rule's threshold.
    """

    watch: float
    peaks: deque[tuple[float, bool]]
    open_peak: float | None = None


def _motion_gate(cfg: ReflexConfig) -> tuple[float, float, float]:
    """The own-noise gate in the units the motion tick compares: speed limit (rad/s), pose
    resolution (rad) and least span of a measured pair (s). Converted once per config, not on
    every 50 Hz tick; one tuple, so the lock-free tick never mixes an old and a new value."""
    gate = cfg.motion_gate
    return (
        math.radians(gate.speed_dps),
        math.radians(cfg.motion_eps_deg),
        gate.measured_min_span_ms / MS_PER_S,
    )


def _clamp(v: float, lo: float, hi: float) -> float:
    return min(max(v, lo), hi)


class ReflexEngine:
    """Rule evaluation and reflex playback; see the module docstring."""

    def __init__(
        self,
        cfg: ReflexConfig,
        rmap: ReflexMap,
        dofs: Mapping[str, Dof],
        constraints: list[Constraint],
        *,
        margin_rad: float = 0.0,
        bus: Bus | None = None,
    ) -> None:
        names = [rmap.head_yaw, rmap.head_pitch, *rmap.startle_lift]
        names += [rmap.body_yaw] if rmap.body_yaw else []
        if missing := [n for n in names if n not in dofs]:
            raise KeyError(f"reflex dofs not in the manifest: {missing}")
        self.rmap, self.dofs, self.constraints, self.bus = rmap, dofs, constraints, bus
        self._gaze = GazeMap(rmap.head_yaw, rmap.head_pitch, rmap.body_yaw)
        self.audio_status: Callable[[], dict[str, Any]] | None = None
        self.speaking: Callable[[float], bool] | None = None  # "is the robot speaking at stamp"
        self.vad: Callable[[], bool] | None = None  # "the voice listener hears speech now"
        self.music_calm: Callable[[float], bool] | None = None  # "no startle: music at this stamp"
        self.motion_sample: Callable[[], MotionSample | None] | None = None
        self.bad_payloads = 0
        self._lock = threading.Lock()
        self._inbox: deque[_Pending] = deque(maxlen=INBOX_MAX)
        self._unsubscribe: list[Callable[[], None]] = []
        # audio
        self._floor: float | None = None
        self._audio_stamp = 0.0
        self._prev_ratio = 0.0
        self._last_event = -math.inf
        self._armed: dict[str, bool] = {}  # loud-onset rule -> armed (one startle per sound)
        self._below: dict[str, float] = {}  # loud-onset rule -> stamp the level fell under re-arm
        # own-noise gates: each stamp is written by one thread and read by others (one float)
        self._quiet_from = -math.inf  # the audio triggers are suppressed before this stamp
        self._measured_t: float | None = None  # stamp of the measured pair last judged
        self._vad_seen = -math.inf  # last tick the voice listener heard speech
        self._own_voice = -math.inf  # last time the robot's own sound was playing
        self._chip_speech = 0
        self._gates: dict[str, _GateStats] = {}
        # voice and face
        self._last_voice: float | None = None  # last direction confirmed as a real voice
        self._face_stamp = -math.inf
        self._face_h = 0.0
        self._face_new = False
        self._face_armed: dict[str, bool] = {}
        # playback (loop thread only)
        self._players: dict[str, Player] = {}
        self._last_fire: dict[str, float] = {}
        self._last_fired: tuple[str, float] | None = None  # (rule, stamp): one atomic store
        self._moving: dict[str, tuple[float, str, dict[str, float]]] = {}
        self._stats: dict[str, _RuleStats] = {}
        self._onset: dict[str, _OnsetTrack] = {}
        self._lat: dict[str, dict[str, deque[float]]] = {}
        self.cfg = cfg
        self.margin_rad = margin_rad
        self._rules: list[ReflexRule] = list(cfg.rules)
        self._angles = [n for n, d in dofs.items() if d.kind == "angle"]
        self._own_motion = _motion_gate(cfg)

    # ---- configuration

    def apply_config(self, cfg: ReflexConfig, margin_rad: float) -> None:
        """Hot reload (SPEC 11A): new rules and limits; running reflexes finish as started.

        Onset peaks (SPEC 12A) survive a reload like the counters do, except that a new watch
        level starts a rule's record afresh (the peaks are not comparable) and a rule that is no
        longer a loud-onset rule loses it; a new window resizes the record.
        """
        with self._lock:
            self.cfg, self.margin_rad, self._rules = cfg, margin_rad, list(cfg.rules)
            self._own_motion = _motion_gate(cfg)
            names = {r.name for r in self._rules if r.trigger == "loud_onset"}
            for name in set(self._onset) - names:
                del self._onset[name]
            for rule in self._rules:
                track = self._onset.get(rule.name)
                if track is None:
                    continue
                if track.watch != self._watch(rule):
                    del self._onset[rule.name]
                elif track.peaks.maxlen != cfg.onset_window:
                    track.peaks = deque(track.peaks, maxlen=cfg.onset_window)

    def _watch(self, rule: ReflexRule) -> float:
        return min(self.cfg.onset_watch_ratio, rule.threshold)

    def _track_onset(self, rule: ReflexRule, ratio: float, prev: float) -> None:
        """Follow one loud-onset rule's episode above its watch level (caller holds the lock)."""
        watch = self._watch(rule)
        track = self._onset.get(rule.name)
        if track is None:
            track = self._onset[rule.name] = _OnsetTrack(watch, deque(maxlen=self.cfg.onset_window))
        if track.open_peak is None:
            if ratio >= watch > prev:
                track.open_peak = ratio
        elif ratio >= watch:
            track.open_peak = max(track.open_peak, ratio)
        else:
            self._close_onset(rule, track)

    def _close_onset(self, rule: ReflexRule, track: _OnsetTrack) -> None:
        if track.open_peak is not None:
            track.peaks.append((track.open_peak, track.open_peak >= rule.threshold))
            track.open_peak = None

    def _close_onsets(self) -> None:
        for rule in self._rules:
            track = self._onset.get(rule.name)
            if track is not None:
                self._close_onset(rule, track)

    # ---- inputs (any thread; scalars only)

    def attach(self, bus: Bus) -> None:
        """Listen for voice bearings (``percept.entity``), faces (``percept.face``, and
        ``percept.face_frame``: a processed frame without a face is a height of 0, which re-arms
        a close-face rule) and the IMU's pick-up edge (``imu.picked_up``)."""
        self._unsubscribe += [
            bus.subscribe("percept.entity", self._on_entity),
            bus.subscribe("percept.face", self._on_face),
            bus.subscribe("percept.face_frame", self._on_face_frame),
            bus.subscribe("imu.picked_up", self._on_picked_up),
        ]

    def close(self) -> None:
        """Stop listening."""
        for fn in self._unsubscribe:
            fn()
        self._unsubscribe.clear()

    @property
    def noise_floor(self) -> float | None:
        """The running room level (RMS, full scale 1.0) the onsets are measured against, or None
        before the first chunk. One float read without the lock: a display, not a decision."""
        return self._floor

    def offer_audio_level(self, rms: float, stamp: float) -> None:
        """One microphone chunk's RMS (full scale 1.0) captured at ``stamp``.

        The onset is the level over a running floor that rises and falls with half-lives
        (``reflexes.audio``), so it follows the room's typical level, never below ``min_rms``. A
        rising edge of a loud-onset rule's threshold fires the rule when it is armed and the robot
        is not moving (``_quiet_from``); the edge consumes the arm either way, and the rule
        re-arms after ``rearm_hold_s`` under ``rearm_fraction`` of its threshold. ``sound.loud``
        goes on the bus on a rising edge of ``audio.loud_event_ratio``, not while the robot moves.

        While the robot speaks (``speaking``, echo tail included) the chunk is its own voice: no
        trigger, no ``sound.loud``, and the floor is not updated, so the voice never becomes the
        room level. The previous ratio is held at infinity: the first chunk after the tail
        cannot be a rising edge, a sound that is still loud then is not an onset, and a new one
        needs a quieter chunk first.

        Bounded loss, by choice: the floor is frozen for the whole speaking window (a long
        utterance leaves it as stale as the room was before), and the first chunk after the tail
        can never fire. A real bang in that one chunk is missed; the next one fires.
        """
        if not (math.isfinite(rms) and math.isfinite(stamp)) or rms < 0:
            return
        if not self.cfg.enabled:  # off at runtime as at start: no onset, no sound.loud
            with self._lock:  # and, as after speech, the first chunk once on is not an edge
                self._close_onsets()
                self._prev_ratio = math.inf
            return
        speaking = self.speaking
        if speaking is not None and speaking(stamp):
            with self._lock:
                self._close_onsets()
                self._below.clear()  # the room was not heard: a re-arm needs its hold again
                self._audio_stamp, self._prev_ratio = stamp, math.inf
                self._own_voice = max(self._own_voice, stamp)
            return
        event: SoundLoud | None = None
        moving = stamp < self._quiet_from
        with self._lock:
            audio = self.cfg.audio
            floor = max(self._floor if self._floor is not None else rms, audio.min_rms)
            ratio = rms / floor
            prev = self._prev_ratio
            for rule in self._rules:
                if not (rule.enabled and rule.trigger == "loud_onset"):
                    continue
                self._track_onset(rule, ratio, prev)
                self._onset_edge(rule, ratio, prev, stamp, moving)
            edge = ratio >= audio.loud_event_ratio > prev
            if edge and not moving and stamp - self._last_event >= audio.loud_event_refractory_s:
                self._last_event = stamp
                event = SoundLoud(ratio, rms)
            self._floor = self._next_floor(rms, stamp)
            self._audio_stamp, self._prev_ratio = stamp, ratio
        if event is not None and self.bus is not None:
            self.bus.publish("sound.loud", event, stamp)

    def _next_floor(self, rms: float, stamp: float) -> float:
        """The running floor after a chunk, toward the chunk's level (never under ``min_rms``):
        it rises with ``floor_half_life_s`` (a share of the difference, as before) and falls
        with ``floor_fall_half_life_s`` (a share of the ratio, so a quiet chunk far under it
        does not pull it down at once). A single chunk barely moves it, and it settles near the
        room's typical level rather than its quietest moment. The step counts at most one chunk
        period (``audio.poll_hz``): one chunk after a gap or a clock jump is still one chunk."""
        audio = self.cfg.audio
        level = max(rms, audio.min_rms)
        floor = self._floor
        if floor is None:
            return level
        dt = min(max(0.0, stamp - self._audio_stamp), 1.0 / audio.poll_hz)
        if level > floor:
            return floor + (1.0 - 0.5 ** (dt / audio.floor_half_life_s)) * (level - floor)
        return floor * (level / floor) ** (1.0 - 0.5 ** (dt / audio.floor_fall_half_life_s))

    def _gate(self, rule: ReflexRule) -> _GateStats:
        gate = self._gates.get(rule.name)
        if gate is None:
            gate = self._gates[rule.name] = _GateStats(GATED_TRIGGERS[rule.trigger])
        return gate

    def _onset_edge(
        self, rule: ReflexRule, ratio: float, prev: float, stamp: float, moving: bool
    ) -> None:
        """One startle per loud sound (caller holds the lock): a crossing of the threshold fires
        only an armed rule while the robot is still, and consumes the arm whatever happened;
        the rule re-arms after ``rearm_hold_s`` under ``rearm_fraction`` of its threshold."""
        audio = self.cfg.audio
        armed = self._armed.get(rule.name, True)
        if not armed:
            if ratio < audio.rearm_fraction * rule.threshold:
                since = self._below.setdefault(rule.name, stamp)
                if stamp - since >= audio.rearm_hold_s:
                    armed = True
                    del self._below[rule.name]
            else:
                self._below.pop(rule.name, None)
        if ratio >= rule.threshold > prev:
            gate = self._gate(rule)
            gate.offered += 1
            if not armed:
                gate.suppress("rearm")
            elif rule.primitive == "startle" and self.music_calm and self.music_calm(stamp):
                gate.suppress("music")
            elif moving:
                gate.suppress("motion")
            else:
                gate.triggered += 1
                self._inbox.append(_Pending(rule.name, stamp, ratio))
            armed = False
        self._armed[rule.name] = armed

    def offer_voice(self, stamp: float, azimuth_rad: float, head_yaw_rad: float = 0.0) -> None:
        """A speech direction: ``azimuth_rad`` is head-relative (positive left), ``head_yaw_rad``
        the head's yaw at capture, so their sum is the bearing in the base frame.

        A direction is a real voice only when the voice listener hears speech now (``vad``) or
        heard it within ``voice_vad_window_s`` before ``stamp``; only a real voice moves the
        silence clock. A direction after a silence of real voice of at least a ``new_voice``
        rule's threshold is offered to it, and fires it unless (the first reason counts) the voice
        is not real (``no_vad``: every chip bit without a real voice), the robot's own sound
        ended less than the threshold ago (``own_speech``) or the robot moves (``motion``)."""
        if not all(map(math.isfinite, (stamp, azimuth_rad, head_yaw_rad))):
            return
        speaking, vad = self.speaking, self.vad
        own_now = speaking is not None and speaking(stamp)
        heard_now = vad is not None and vad()
        with self._lock:
            self._chip_speech += 1
            if own_now:
                self._own_voice = max(self._own_voice, stamp)
            window = self.cfg.voice_vad_window_s
            heard = heard_now or (vad is not None and stamp - self._vad_seen <= window)
            last = self._last_voice
            gap = math.inf if last is None else stamp - last
            own_gap = stamp - self._own_voice
            moving = stamp < self._quiet_from
            for rule in self._rules:
                if not (rule.enabled and rule.trigger == "new_voice") or gap < rule.threshold:
                    continue
                gate = self._gate(rule)
                gate.offered += 1
                if not heard:  # first, so no_vad counts every chip bit without a real voice
                    gate.suppress("no_vad")
                elif own_gap < rule.threshold:
                    gate.suppress("own_speech")
                elif moving:
                    gate.suppress("motion")
                else:
                    gate.triggered += 1
                    self._inbox.append(_Pending(rule.name, stamp, azimuth_rad + head_yaw_rad))
            if heard:
                self._last_voice = stamp if last is None else max(last, stamp)

    def offer_face_height(self, stamp: float, height: float) -> None:
        """A face's box height as a fraction of the frame; several faces of one frame (same
        stamp) count as the tallest."""
        if not (math.isfinite(stamp) and math.isfinite(height)):
            return
        with self._lock:
            if stamp > self._face_stamp:
                self._face_stamp, self._face_h, self._face_new = stamp, height, True
            elif stamp == self._face_stamp:
                self._face_h = max(self._face_h, height)

    def offer_picked_up(self, stamp: float) -> None:
        """The IMU detector's pick-up edge (one per lift): every enabled ``picked_up`` rule is
        queued. Not gated by the robot's own motion: the detector already subtracts it."""
        if not math.isfinite(stamp):
            return
        with self._lock:
            for rule in self._rules:
                if rule.enabled and rule.trigger == "picked_up":
                    self._inbox.append(_Pending(rule.name, stamp, 0.0))

    # Bus handlers run inside the publisher (the vision thread): a bad payload is counted and
    # dropped, never raised into ``Bus.publish``.

    def _on_picked_up(self, msg: Message) -> None:
        try:
            self.offer_picked_up(float(msg.stamp))
        except Exception:
            self.bad_payloads += 1

    def _on_entity(self, msg: Message) -> None:
        try:
            obs = msg.payload
            voice = isinstance(obs, Observation) and obs.source in self.rmap.voice_sources
            if voice and not obs.listener_only:  # a reading over the radio: the listener's
                joints = msg.meta.get("joint_state") or {}
                head_yaw = float(joints.get(self.rmap.head_yaw, 0.0))
                self.offer_voice(obs.stamp, obs.azimuth_rad, head_yaw)
        except Exception:
            self.bad_payloads += 1

    def _on_face(self, msg: Message) -> None:
        try:
            _, y1, _, y2 = msg.payload.box
            self.offer_face_height(float(msg.stamp), float(y2) - float(y1))
        except Exception:
            self.bad_payloads += 1

    def _on_face_frame(self, msg: Message) -> None:
        try:
            self.offer_face_height(float(msg.stamp), 0.0)
        except Exception:
            self.bad_payloads += 1

    # ---- the motion loop's tick

    def on_tick(self, now: float, core: MotionCore) -> None:
        """Start due reflexes and advance the running ones. Called with the loop's lock held:
        it only uses ``core`` and never the loop's own methods."""
        self._watch_own_noise(now, core)
        triggers, cfg = self._collect(now)
        if not cfg.enabled or core.holding:
            # Disabled, or the watchdog holds the robot (the app stalled): no new reflex, and the
            # running ones end. The hold is at SAFETY priority and must stay (SPEC 10, 12).
            # A close-face trigger dropped here must not consume its arm: the face is still
            # close afterwards and the next frame has to fire the withdraw.
            self._rearm(triggers)
            self._stop_all(core)
            return
        for p in triggers:
            self._start(p, now, core, cfg)
        self._advance(now, core, cfg)
        if self._players:  # a reflex plays: its own noise until it ends, plus the tail
            self._quiet_until(now + cfg.motion_gate.tail_ms / MS_PER_S)

    def _quiet_until(self, stamp: float) -> None:
        """Suppress the audio triggers until ``stamp`` (never shortens the gate)."""
        if stamp > self._quiet_from:
            self._quiet_from = stamp

    def _measured_fast(
        self,
        prev: Mapping[str, float],
        last: Mapping[str, float],
        span: float,
        limit: float,
        eps: float,
        min_span: float,
    ) -> bool:
        """Whether a fresh pair of measured poses ``span`` seconds apart shows a dof turning
        faster than ``limit`` (rad/s). Robust to jitter: the span counts as at least
        ``motion_gate.measured_min_span_ms`` (two readings a few ms apart are not a fast move),
        and a change under ``motion_eps_deg`` (pose resolution) is not a move at all."""
        span = max(span, min_span)
        for n in self._angles:
            if n in prev and n in last:
                delta = abs(last[n] - prev[n])
                if delta > eps and delta > limit * span:
                    return True
        return False

    def _watch_own_noise(self, now: float, core: MotionCore) -> None:
        """Note the voice listener hearing speech and the robot's own sound playing, and shut
        the audio triggers' gate for the tail when the robot turns fast (commanded, or measured
        from a fresh pair of poses) or yields to external control. A few float compares per
        angular dof on the motion thread; the audio thread only reads ``_quiet_from``."""
        heard = self.vad is not None and self.vad()
        own = self.speaking is not None and self.speaking(now)
        if heard or own:
            with self._lock:  # like the other writers: a stamp never moves backwards
                if heard:
                    self._vad_seen = max(self._vad_seen, now)
                if own:
                    self._own_voice = max(self._own_voice, now)
        limit, eps, min_span = self._own_motion
        sample = self.motion_sample() if self.motion_sample is not None else None
        velocities = sample.velocities if sample is not None else core.limiter.vel
        fast = (sample is not None and sample.external) or any(
            abs(velocities.get(n, 0.0)) > limit for n in self._angles
        )
        pair = sample.measured if sample is not None else None
        if pair is not None and pair[0] is not None and pair[1] is not None:
            t0, prev, t1, last = pair
            if t1 != self._measured_t and t1 > t0:  # judge each measured pair once
                self._measured_t = t1
                fast = fast or self._measured_fast(prev, last, t1 - t0, limit, eps, min_span)
        if fast:
            self._quiet_until(now + self.cfg.motion_gate.tail_ms / MS_PER_S)

    def _collect(self, now: float) -> tuple[list[_Pending], ReflexConfig]:
        """Drain the inbox (dropping stale triggers) and add the close-face edges."""
        with self._lock:
            cfg = self.cfg
            if self._face_new:
                self._face_new = False
                for rule in self._rules:
                    if rule.enabled and rule.trigger == "proximity":
                        self._face_edge(rule, cfg)
            taken = sorted(self._inbox, key=lambda p: p.stamp)
            self._inbox.clear()
        fresh = []
        for p in taken:
            rule = self._rule(p.rule)
            vision = rule is not None and rule.trigger == "proximity"
            limit = cfg.max_age_vision_ms if vision else cfg.max_age_ms
            age = now - p.stamp
            if age > limit / MS_PER_S or age < -cfg.max_future_ms / MS_PER_S:
                self._stat(p.rule).stale += 1
                if vision:
                    self._rearm([p])
            else:
                fresh.append(p)
        return fresh, cfg

    def _rearm(self, dropped: list[_Pending]) -> None:
        """Re-arm the close-face rules whose edge was dropped without playing."""
        with self._lock:
            for p in dropped:
                if self._face_armed.get(p.rule) is False:
                    self._face_armed[p.rule] = True

    def _face_edge(self, rule: ReflexRule, cfg: ReflexConfig) -> None:
        armed = self._face_armed.get(rule.name, True)
        h = self._face_h
        if armed and h >= rule.threshold:
            self._face_armed[rule.name] = False
            self._inbox.append(_Pending(rule.name, self._face_stamp, h))
        elif not armed and h < rule.threshold * cfg.proximity_rearm_ratio:
            self._face_armed[rule.name] = True

    def _stat(self, rule: str) -> _RuleStats:
        return self._stats.setdefault(rule, _RuleStats())

    def _rule(self, name: str) -> ReflexRule | None:
        return next((r for r in self._rules if r.name == name), None)

    def _start(self, p: _Pending, now: float, core: MotionCore, cfg: ReflexConfig) -> None:
        rule = self._rule(p.rule)
        if rule is None or not rule.enabled:
            return
        stats = self._stat(rule.name)
        last = self._last_fire.get(rule.name)
        if last is not None and now - last < rule.cooldown_s:
            stats.cooldown += 1
            return
        seed = self._seed(core)
        peak = self._peak(rule, p.value, seed, core, cfg)
        if not peak:
            stats.no_motion += 1
            return
        duration = rule.duration_ms / MS_PER_S
        start = {k: seed[k] for k in peak}
        frames = [Keyframe(0.0, start), Keyframe(cfg.attack_fraction * duration, peak)]
        if rule.primitive == "turn_toward":
            frames.append(Keyframe(duration, peak))
        else:
            frames += [
                Keyframe((1.0 - cfg.release_fraction) * duration, peak),
                Keyframe(duration, start),
            ]
        source = SOURCE_PREFIX + rule.name
        self._quiet_until(now + duration + cfg.motion_gate.tail_ms / MS_PER_S)
        prim = Primitive(source, tuple(frames))
        self._players[rule.name] = Player(prim, now, source=source, priority=Priority.REFLEX)
        self._last_fire[rule.name] = now
        self._last_fired = (rule.name, now)
        stats.fired += 1
        self._record(rule.trigger, "command", max(0.0, now - p.stamp))
        self._moving[rule.name] = (p.stamp, rule.trigger, start)

    def _seed(self, core: MotionCore) -> dict[str, float]:
        """The pose a reflex starts from: the limiter's pose, inside the manifest range."""
        return {
            name: _clamp(core.limiter.pos.get(name, dof.home), dof.min, dof.max)
            for name, dof in self.dofs.items()
        }

    def _peak(
        self,
        rule: ReflexRule,
        value: float,
        seed: dict[str, float],
        core: MotionCore,
        cfg: ReflexConfig,
    ) -> dict[str, float]:
        """Targets at the top of the motion; empty when there is nothing safe to do."""
        amp = math.radians(min(rule.amplitude_deg, cfg.max_amplitude_deg))
        if amp <= 0:
            return {}
        rmap = self.rmap
        if rule.primitive == "turn_toward":
            return self._turn(value, amp, seed, core, math.radians(cfg.motion_eps_deg))
        pitch = self.dofs[rmap.head_pitch]
        away = rmap.pitch_away_sign
        out: dict[str, float] = {}
        eps = math.radians(cfg.motion_eps_deg)  # less than this is not a movement
        target = _clamp(seed[rmap.head_pitch] + away * amp, pitch.min, pitch.max)
        # If the target lands the head forward of where it is now (a pose outside the manifest
        # range), the pitch is left alone: a reflex never tips the head forward, and one that
        # cannot move it is no_motion.
        now_pitch = core.limiter.pos.get(rmap.head_pitch, pitch.home)
        if abs(target - seed[rmap.head_pitch]) > eps and (target - now_pitch) * away >= 0:
            out[rmap.head_pitch] = target
        if rule.primitive == "startle":
            for name, sign in rmap.startle_lift.items():
                d = self.dofs[name]
                lift = _clamp(seed[name] + sign * amp * cfg.startle_lift_ratio, d.min, d.max)
                if abs(lift - seed[name]) > eps:
                    out[name] = lift
        return out

    def _turn(
        self, azimuth: float, amp: float, seed: dict[str, float], core: MotionCore, eps: float
    ) -> dict[str, float]:
        rmap = self.rmap
        head = self.dofs[rmap.head_yaw]
        lo, hi = head.min, head.max
        if rmap.body_yaw is not None:
            body_now = core.limiter.pos.get(rmap.body_yaw, 0.0)
            reach = yaw_reach(self._gaze, self.constraints, self.margin_rad)
            lo, hi = max(lo, body_now - reach), min(hi, body_now + reach)
        now_yaw = seed[rmap.head_yaw]
        aim = _clamp(azimuth, -HALF_PLANE, HALF_PLANE)
        target = _clamp(now_yaw + _clamp(aim - now_yaw, -amp, amp), lo, hi)
        if abs(target - now_yaw) <= eps:
            return {}
        return {rmap.head_yaw: target}

    def _advance(self, now: float, core: MotionCore, cfg: ReflexConfig) -> None:
        ttl = cfg.command_ttl_ms / MS_PER_S
        eps = math.radians(cfg.motion_eps_deg)
        for name, player in list(self._players.items()):
            cmd = player.command(now)
            if cmd is None:
                core.arbiter.clear(player.source)
                del self._players[name]
                self._moving.pop(name, None)
                continue
            core.feed(replace(cmd, expires=now + ttl), liveness=False)
            moving = self._moving.get(name)
            if moving is not None:
                stamp, trigger, start = moving
                if any(abs(core.limiter.pos.get(k, v) - v) > eps for k, v in start.items()):
                    self._record(trigger, "motion", max(0.0, now - stamp))
                    del self._moving[name]

    def _stop_all(self, core: MotionCore) -> None:
        for player in self._players.values():
            core.arbiter.clear(player.source)
        self._players.clear()
        self._moving.clear()

    def _record(self, trigger: str, kind: str, seconds: float) -> None:
        window = self.cfg.latency_window
        series = self._lat.setdefault(trigger, {}).setdefault(kind, deque(maxlen=window))
        if series.maxlen != window:
            series = self._lat[trigger][kind] = deque(series, maxlen=window)
        series.append(seconds * MS_PER_S)

    # ---- diagnostics (SPEC 12A)

    def active(self) -> list[str]:
        """Rules whose reflex is playing now."""
        return sorted(self._players)

    @staticmethod
    def _onset_report(track: _OnsetTrack) -> dict[str, Any]:
        """Peak ratios of the sounds that rose above the watch level, split by whether they
        reached the rule's threshold; numbers only (SPEC 12A)."""

        def summary(values: list[float]) -> dict[str, Any]:
            return summarise(values, ONSET_LEVELS)

        peaks = list(track.peaks)
        return {
            "watch_ratio": track.watch,
            "window": track.peaks.maxlen,
            "fired": summary([p for p, hit in peaks if hit]),
            "below_threshold": summary([p for p, hit in peaks if not hit]),
        }

    def last_fired(self, now: float) -> tuple[str, float] | None:
        """The rule that fired last and its age in seconds at ``now`` (the loop's clock), or None
        before any fired. Safe from any thread: the pair is stored in one assignment."""
        last = self._last_fired
        return None if last is None else (last[0], max(0.0, now - last[1]))

    def snapshot(self) -> dict[str, Any]:
        """Debug-report section: counts, latencies and the audio source's state; scalars only."""
        latency: dict[str, dict[str, Any]] = {}
        for trigger, kinds in list(self._lat.items()):
            latency[trigger] = {}
            for kind, series in list(kinds.items()):
                ms = sorted(list(series))
                if ms:
                    latency[trigger][f"{kind}_ms"] = {
                        "count": len(ms),
                        "p50": quantile(ms, P50),
                        "p95": quantile(ms, P95),
                        "max": ms[-1],
                    }
        rules = {}
        for r in list(self._rules):
            s = self._stats.get(r.name) or _RuleStats()
            entry: dict[str, Any] = {
                "trigger": r.trigger,
                "primitive": r.primitive,
                "enabled": r.enabled,
                "fired": s.fired,
                "dropped_stale": s.stale,
                "dropped_cooldown": s.cooldown,
                "no_motion": s.no_motion,
            }
            if r.trigger in GATED_TRIGGERS:
                gate = self._gates.get(r.name) or _GateStats(GATED_TRIGGERS[r.trigger])
                entry["gate"] = gate.report()
            if r.trigger == "loud_onset":
                entry["armed"] = self._armed.get(r.name, True)
            track = self._onset.get(r.name)
            if r.trigger == "loud_onset" and track is not None:
                entry["onset"] = self._onset_report(track)
            elif r.trigger == "loud_onset":
                entry["onset"] = self._onset_report(
                    _OnsetTrack(self._watch(r), deque(maxlen=self.cfg.onset_window))
                )
            rules[r.name] = entry
        audio = self.audio_status() if self.audio_status is not None else {"state": "off"}
        floor = self._floor  # reported as the onsets see it: never under min_rms
        min_rms = self.cfg.audio.min_rms
        floor_dbfs = None if floor is None else DB_PER_DECADE * math.log10(max(floor, min_rms))
        return {
            "enabled": self.cfg.enabled,
            "active": self.active(),
            "rules": rules,
            "latency": latency,
            "audio": audio,
            "floor_dbfs": floor_dbfs,
            "voice_gate": {
                "vad": "available" if self.vad is not None else "unavailable",
                "chip_speech": self._chip_speech,
            },
        }
