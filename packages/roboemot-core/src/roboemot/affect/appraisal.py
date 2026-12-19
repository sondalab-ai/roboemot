"""Bus to appraisal events (SPEC 7, Appraisal events).

The adapter listens to the perception topics and names what happened; the affect engine's
appraisal rules decide what it means. Events (payload fields usable in a rule's ``when``):

- ``person.known``: any ``person.recognized`` (one event for everyone: no age groups, owner
  decision 2026-10-23). Payload: ``person_id``.
- ``person.unknown_appears``: a new face track that has no owner after
  ``appraisal.unknown_face_after_s``; not for a face recognised inside that window (one
  recognised later has already emitted it). Payload: ``track_id``.
- ``animal.appears`` (named ``animal.appeared`` in early drafts): ``world.entity_appeared`` of
  kind ``animal``. Payload: ``entity_id``, ``category``.
- ``object.shown``: an ``attention.target`` whose priority is ``shown_object`` (a person shows
  the robot an animal or object, SPEC 5A, Joint attention); once per look, again when another
  thing is shown or the same thing after the gaze left it. Payload: ``category`` only (no box,
  no entry or registry id).
- ``sound.loud``: a ``sound.loud`` message from the reflex engine's audio intake (a level scalar,
  never audio). Payload: empty.
- ``idle.long``: no face, attention target or recognised person for ``appraisal.idle_after_s``;
  once, until interaction resumes. Payload: empty. An ``addressed`` ``percept.utterance`` counts
  as interaction.
- ``speech.*`` (the voice fast path, ``roboemot.voice.fastpath``, emitted straight to the affect
  runner rather than through this adapter): ``speech.heard``, ``speech.keyword.stop``,
  ``speech.keyword.yes`` (no default rule), ``speech.keyword.no``, ``speech.keyword.greeting``,
  ``speech.name_called``, ``speech.loud``, ``speech.fast``; and ``speech.tone.<label>`` (the
  realtime route's tone tool, ``voice.realtime_route.tone_labels``, emitted by the conversation
  worker once per utterance, SPEC 8). Payload: ``language``.
- ``imu.picked_up``: the IMU detector saw the robot lifted (``roboemot.imu``; never on a robot
  without an IMU). Payload: empty. Default rule: surprise. The pick-up thresholds were
  measured on the robot.
- ``imu.tilt``: the IMU detector saw the robot become tilted (the edge, once per tilt; never on
  a robot without an IMU). Payload: empty. Default rule: a slightly negative valence.

Person ids travel in payloads for rules but are never logged at info level (SPEC 12).
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..attention.types import SHOWN, AttentionTarget
from ..bus import Bus, Message
from ..config.schema import AppraisalConfig

Emit = Callable[[str, float, dict[str, Any]], None]


@dataclass
class _Pending:
    first: float
    last: float


@dataclass
class AppraisalAdapter:
    """Turns bus messages into named appraisal events passed to ``emit(event, now, payload)``.

    Handlers run on whichever thread publishes; :meth:`tick` (the app loop) checks the two
    time-based events. State is guarded by one lock and ``emit`` is called outside it.
    """

    bus: Bus
    cfg: AppraisalConfig
    emit: Emit
    start: float = 0.0
    detection_period: Callable[[], float] = lambda: math.inf  # noqa: E731
    _pending: dict[int, _Pending] = field(default_factory=dict)
    _announced: dict[int, float] = field(default_factory=dict)  # track -> last seen
    _last_interaction: float = 0.0
    _idle_fired: bool = False
    _shown_key: str | None = None  # the shown thing of the current look, if any
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _unsubscribe: list[Callable[[], None]] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self._last_interaction = self.start
        for topic, handler in (
            ("person.recognized", self._on_recognized),
            ("percept.face", self._on_face),
            ("world.entity_appeared", self._on_entity),
            ("attention.target", self._on_attention),
            ("sound.loud", self._on_loud),
            ("percept.utterance", self._on_utterance),
            ("imu.picked_up", self._on_picked_up),
            ("imu.tilt", self._on_tilt),
        ):
            self._unsubscribe.append(self.bus.subscribe(topic, handler))

    def close(self) -> None:
        """Stop listening."""
        for fn in self._unsubscribe:
            fn()
        self._unsubscribe.clear()

    def tick(self, now: float) -> None:
        """Fire the time-based events: unknown faces past the decision window and idle.long."""
        events: list[tuple[str, dict[str, Any]]] = []
        with self._lock:
            lost = self._lost_s()
            self._announced = {t: seen for t, seen in self._announced.items() if now - seen < lost}
            for track, p in list(self._pending.items()):
                if now - p.last >= lost:
                    del self._pending[track]  # gone before it was decided: no event
                elif now - p.first >= self.cfg.unknown_face_after_s:
                    del self._pending[track]
                    self._announced[track] = p.last
                    events.append(("person.unknown_appears", {"track_id": track}))
            if not self._idle_fired and now - self._last_interaction >= self.cfg.idle_after_s:
                self._idle_fired = True
                events.append(("idle.long", {}))
        for name, payload in events:
            self.emit(name, now, payload)

    def _lost_s(self) -> float:
        """How long a face track may go unseen: at least ``track_lost_s``, and
        ``track_lost_periods`` detection periods at the rate the governor allows now."""
        period = self.detection_period()
        lost = self.cfg.track_lost_s
        return max(lost, self.cfg.track_lost_periods * period) if math.isfinite(period) else lost

    def _interaction(self, stamp: float) -> None:
        """Note an interaction (caller holds the lock): re-arms idle.long."""
        self._last_interaction = max(self._last_interaction, stamp)
        self._idle_fired = False

    def _on_face(self, msg: Message) -> None:
        p = msg.payload
        with self._lock:
            self._interaction(msg.stamp)
            if p.owner_id is not None:
                self._pending.pop(p.track_id, None)
                return
            if p.track_id in self._announced:
                self._announced[p.track_id] = msg.stamp
                return
            pend = self._pending.get(p.track_id)
            if pend is not None:
                pend.last = msg.stamp
            elif p.new_track:
                self._pending[p.track_id] = _Pending(msg.stamp, msg.stamp)

    def _on_recognized(self, msg: Message) -> None:
        p = msg.payload
        with self._lock:
            self._interaction(msg.stamp)
            self._pending.pop(p.track_id, None)
            self._announced.pop(p.track_id, None)
        self.emit("person.known", msg.stamp, {"person_id": p.person_id})

    def _on_entity(self, msg: Message) -> None:
        if msg.payload.kind == "animal":
            self.emit(
                "animal.appears",
                msg.stamp,
                {"entity_id": msg.payload.entry_id, "category": msg.payload.category},
            )

    def _on_loud(self, msg: Message) -> None:
        self.emit("sound.loud", msg.stamp, {})

    def _on_picked_up(self, msg: Message) -> None:
        self.emit("imu.picked_up", msg.stamp, {})

    def _on_tilt(self, msg: Message) -> None:
        """One event per tilt edge: the IMU monitor publishes ``imu.tilt`` only when the robot
        becomes tilted, never while the hold lasts."""
        self.emit("imu.tilt", msg.stamp, {})

    def _on_utterance(self, msg: Message) -> None:
        """Speech addressed to the robot (SPEC 8) is interaction and re-arms ``idle.long``;
        speech that is not (a television, a conversation next door) is not."""
        if getattr(msg.payload, "addressed", False):
            with self._lock:
                self._interaction(msg.stamp)

    def _on_attention(self, msg: Message) -> None:
        target = msg.payload
        shown = isinstance(target, AttentionTarget) and target.priority == SHOWN
        with self._lock:
            new_look = shown and target.key != self._shown_key
            self._shown_key = target.key if shown else None
            if target is not None:  # a cleared target: nobody to interact with
                self._interaction(msg.stamp)
        if new_look:
            self.emit("object.shown", msg.stamp, {"category": target.category})
