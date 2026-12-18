"""The robot's inner state for the web UI's Live tab (SPEC 11A, 12).

``LiveState.state()`` builds one small JSON-able dict from parts that already keep their state in
memory: the affect engine, the sleep gate, the network monitor, the register tracker, the world
model with the attention selector, the reflex engine, the motion loop and the conversation phase.
It never calls the heavy debug sources and never reads the configuration stack: the settings it
needs come from a copy kept up to date by ``apply_config`` (a stack subscriber), because the stack
validates the whole configuration on every read. State only: no audio, text, embeddings, registry
ids, bearings or positions, and nothing is logged or stored. The preview frame is ``LiveVideo``'s.

``music`` and ``dance`` feed the beat card: numbers and codes only, never audio, a spectrum or an
envelope (SPEC 12). Ages are computed here because a monotonic stamp means nothing to the browser.
Each block is None without its part (no voice listener, music off, no dance renderer).

``system`` is the System card: the CPU temperature and the blocks of ``HardwareReader``, read at
most once per ``webui.live.system_cache_s``.

``activity`` is the "What's happening" panel (``webui.live.activity``): a status code for what the
robot is doing now, the conditions that hold (offline, the cloud route down with its reason code)
and the last decision events of the runtime's ``EventRing`` (``roboemot.diag``), newest first.
Codes and numbers only (but a recognizer's words of an unconfirmed radio wake or a radio rejection,
``diag.TEXT_EVENTS``, with the live transcript on): the page builds the sentences in its language.
A host without voice has no route or listener (None): the status then comes from the other parts.

``imu`` is the IMU card: the monitor's ``tilted``, ``picked_up`` and ``errors``, or None on a
robot without an IMU.

``prompts`` is the LLM prompts panel (``webui.live.prompts``, opt-in): the host's ``PromptRing``
of cloud requests as they left, read behind the same cursor as the transcript.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import psutil

from roboemot.config.schema import RoboEmotConfig
from roboemot.config.voice_provider import decide
from roboemot.conversation.sources import entry_name
from roboemot.diag import ROUTE_REASONS, code

from .levels import AudioLevels
from .live_hardware import HardwareReader
from .live_video import LiveVideo

MS_PER_S = 1000
ROUND_DIGITS = 3  # decimals kept in the numbers sent to the page
# what the robot is doing, most telling first ("What's happening" status line)
STATUSES = (
    "asleep", "answering", "cut", "waiting", "sending", "listening", "offline", "cloud_down",
    "napping", "resting", "alone", "idle",
)  # fmt: skip
ROUTE_DOWN = ("fallback_local", "blocked")  # realtime route states that mean it cannot answer
ROUTE_UP_REASONS = (None, "off")  # a blocked route with these reasons is just not in use
NO_TRANSCRIPT = {
    "enabled": False, "epoch": "", "rev": 0, "min_seq": 0, "max_turns": 0, "turns": []
}  # fmt: skip
NO_PROMPTS = {
    "enabled": False, "epoch": "", "rev": 0, "min_seq": 0, "max_entries": 0, "entries": []
}  # fmt: skip


def cpu_temperature_c() -> float | None:
    """The hottest current sensor reading in degrees C, or None where the OS exposes none."""
    try:
        sensors = psutil.sensors_temperatures()
    except Exception:  # not available on this OS (AttributeError) or unreadable
        return None
    values = [e.current for entries in sensors.values() for e in entries if e.current is not None]
    return max(values) if values else None


class LiveState:
    """Builds the Live tab's payload. ``host`` and ``p`` are the running ``RuntimeHost`` and
    ``Pipeline``; ``clock`` is the motion loop's clock, the one the reflex stamps use."""

    def __init__(
        self,
        host: Any,
        p: Any,
        cfg: RoboEmotConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
        temperature: Callable[[], float | None] = cpu_temperature_c,
        hardware: Callable[[], dict[str, Any]] | None = None,
        audio_egress: Callable[[], bool] = lambda: False,
    ) -> None:
        self._host, self._p, self._clock, self._read_temp = host, p, clock, temperature
        self._cfg = cfg
        self._egress = audio_egress  # microphone audio may leave for the realtime route
        self._read_hardware = hardware or HardwareReader()
        self._system_read: tuple[float, dict[str, Any]] | None = None  # (read at, block)
        self._system_lock = threading.Lock()  # requests run on their own threads
        self.video = LiveVideo(host, p, cfg, clock=clock)

    def apply_config(self, change: Any) -> None:
        """``ConfigStack`` subscriber: keep the settings this view reads (hot reload)."""
        self._cfg = change.config
        self.video.apply_config(change)

    def video_frame(self, client: str) -> tuple[bytes | None, str | None]:
        """The preview JPEG for ``client`` (an IP), or ``(None, code)``; see ``LiveVideo``."""
        return self.video.frame(client)

    def video_viewers(self) -> dict[str, Any]:
        """The banner's answer: ``active``, ``count`` and the page's poll interval."""
        return self.video.viewers()

    def joint_faults(self, language: str) -> list[dict[str, str | None]]:
        """The joints that do not respond (SPEC 12A), none while asleep: ``name`` and ``part`` in
        the manifest's plain words for ``language``, else its joint name and None."""
        loop = self._p.loop
        if self._p.sleep.asleep:
            return []
        out: list[dict[str, str | None]] = []
        for joint in loop.unresponsive_joints:
            plain = loop.manifest.model.joint_names.get(joint, {}).get(language)
            out.append(
                {
                    "name": plain.name if plain is not None else joint,
                    "part": plain.part if plain is not None else None,
                }
            )
        return out

    @property
    def enabled(self) -> bool:
        return self._cfg.webui.live.enabled

    def state(self) -> dict[str, Any] | None:
        """The payload, or None while ``webui.live.enabled`` is off (the API answers
        ``live_disabled``)."""
        cfg = self._cfg
        if not cfg.webui.live.enabled:
            return None
        now = self._clock()
        rest = self._rest()  # one read per poll: the modes badge and the status line agree
        return {
            "poll_ms": cfg.webui.live.poll_ms,
            "mood": self._mood(now),
            "modes": self._modes(cfg, rest),
            "conversation": self._host.phase.snapshot(),
            "audio_egress": bool(self._egress()),
            "attention": self._attention(cfg, now),
            "reflexes": self._reflexes(now),
            "motion": self._motion(),
            "music": self._music(cfg, now),
            "dance": self._dance(now),
            "system": self._system(cfg, now),
            "activity": self._activity(cfg, rest) if cfg.webui.live.activity else None,
            "surroundings": self._surroundings(cfg),
            "imu": self._imu(),
            "video": {
                "enabled": cfg.webui.live.video,
                "poll_ms": round(MS_PER_S / cfg.webui.live.video_fps),
                "idle_stop_ms": round(MS_PER_S * cfg.webui.live.video_idle_stop_s),
            },
        }

    def audio(self, after: int = 0, epoch: str = "") -> dict[str, Any] | None:
        """The audio poll's payload: the levels in dBFS and the transcript turns added or
        changed after revision ``after`` (all of them if ``epoch`` is not the ring's); None while
        ``webui.live.enabled`` is off. Reads cached scalars and the ring: it never starts or reads
        the microphone, and while asleep or paused reports ``paused``."""
        cfg = self._cfg
        if not cfg.webui.live.enabled:
            return None
        live = cfg.webui.live
        levels, ring = self._host.levels, self._host.transcript
        if ring is not None and not live.transcript:
            ring.apply_config(live)  # the flag is off here: whatever it still holds goes
        parts = self._p.sleep.paused_parts()
        paused = self._p.sleep.asleep or "listener" in parts
        return {
            "audio_poll_ms": live.audio_poll_ms,
            "levels": (levels or AudioLevels()).snapshot(
                paused=paused, max_age_s=live.level_max_age_s, window_ms=live.level_window_ms
            ),
            "transcript": (
                ring.snapshot(after, epoch)
                if ring is not None and live.transcript
                else NO_TRANSCRIPT
            ),
        }

    def clear_transcript(self) -> bool:
        """The Clear button: the transcript, and the words the decision events carry. False
        while ``webui.live.enabled`` is off (the API answers
        ``live_disabled``)."""
        if not self._cfg.webui.live.enabled:
            return False
        ring = self._host.transcript
        if ring is not None:
            ring.clear()
        activity = self._host.activity
        if activity is not None:
            activity.forget_text()  # the words a decision event carries go with the transcript
        return True

    def prompts(self, after: int = 0, epoch: str = "") -> dict[str, Any] | None:
        """The LLM prompts panel's poll: the cloud requests added or changed after revision
        ``after`` (cursor as ``audio``) and the page's poll interval; None while
        ``webui.live.enabled`` is off. With ``webui.live.prompts`` off the ring is cleared and
        the block is ``NO_PROMPTS``; with it on and no ring on the host the block is None (the
        API answers ``live_unavailable``)."""
        live = self._cfg.webui.live
        if not live.enabled:
            return None
        ring = self._host.prompts
        if not live.prompts:
            if ring is not None:
                ring.apply_config(live)  # the flag is off here: whatever it still holds goes
            return {"poll_ms": live.audio_poll_ms, "prompts": NO_PROMPTS}
        return {
            "poll_ms": live.audio_poll_ms,
            "prompts": ring.snapshot(after, epoch) if ring is not None else None,
        }

    def clear_prompts(self) -> bool:
        """The panel's Clear button. False while ``webui.live.enabled`` is off."""
        if not self._cfg.webui.live.enabled:
            return False
        ring = self._host.prompts
        if ring is not None:
            ring.clear()
        return True

    def _activity(self, cfg: RoboEmotConfig, rest: str | None) -> dict[str, Any]:
        """The status code, the conditions that hold and the decision events (newest first)."""
        notes = self._notes(cfg)
        ring = self._host.activity
        return {
            "status": self._status(cfg, notes, rest),
            "notes": notes,
            # with the transcript off no words are served, whatever the ring still holds
            "events": ring.events(text=cfg.webui.live.transcript) if ring is not None else [],
        }

    def _notes(self, cfg: RoboEmotConfig) -> list[dict[str, Any]]:
        """The conditions that hold now: the network down, the realtime route down (its
        reason code)."""
        notes: list[dict[str, Any]] = []
        if not self._p.network.online:
            notes.append({"code": "offline", "reason": None})
        route = self._host.realtime_route
        if route is not None and decide(cfg).realtime:
            state, reason = route.state, route.reason
            if state in ROUTE_DOWN and reason not in ROUTE_UP_REASONS:
                notes.append({"code": "cloud_down", "reason": code(reason, ROUTE_REASONS)})
        return notes

    def _status(self, cfg: RoboEmotConfig, notes: list[dict[str, Any]], rest: str | None) -> str:
        """One of ``STATUSES``, from the parts' own state (the first that holds)."""
        if self._p.sleep.asleep:
            return "asleep"
        phase = self._host.phase.snapshot()["phase"]
        if phase == "speaking":
            return "answering"
        ring = self._host.activity
        age = ring.age_of("bargein", "cut") if ring is not None else None
        if age is not None and age <= cfg.webui.live.activity_cut_hold_s:
            return "cut"
        if phase == "thinking":
            return "waiting"
        listener = self._host.voice_listener
        if listener is not None and listener.awaiting_transcript():
            return "sending"
        if phase == "listening":
            return "listening"
        if notes:
            return notes[0]["code"]
        if rest in ("napping", "resting"):
            return rest
        return "alone" if self._p.alone.alone else "idle"

    def _rest(self) -> str | None:
        """The circadian rest the modes card and the status line show (SPEC 7A): ``napping``
        for a nap, ``resting`` for any other rest, ``drowsy``, or None while awake or with the
        rhythm off. Not the platform sleep (``asleep``: the motors are off, SPEC 12A)."""
        circ = self._host.circadian
        if circ is None:
            return None
        if circ.state == "resting":
            return "napping" if circ.reason == "nap" else "resting"
        return "drowsy" if circ.state == "drowsy" else None

    def _mood(self, now: float) -> dict[str, Any]:
        s = self._p.runner.engine.state(now)
        circ = self._p.circ.snapshot() if self._host.circadian is not None else None
        energy = None
        if circ is not None:
            sleepiness = circ.get("sleepiness")
            nap = circ.get("nap") or {}
            energy = {
                "state": circ["state"],
                "reason": circ.get("reason"),
                "sleepiness": None if sleepiness is None else round(sleepiness, ROUND_DIGITS),
                "nap_in_s": nap.get("due_in_s"),
                "nap_held": bool(nap.get("held")),
                "quiet": circ.get("quiet"),
            }
        return {
            "label": s.label,
            "valence": round(s.valence, ROUND_DIGITS),
            "arousal": round(s.arousal, ROUND_DIGITS),
            "intensity": round(s.intensity, ROUND_DIGITS),
            "circadian": energy,
        }

    def _modes(self, cfg: RoboEmotConfig, rest: str | None) -> dict[str, Any]:
        p = self._p
        active = p.tracker.active
        return {
            "asleep": p.sleep.asleep,
            "rest": rest,
            "alone": p.alone.alone,
            "paused": p.sleep.paused_parts(),
            "online": p.network.online,
            "people": active.people if active is not None else 0,
            "persona": cfg.personality,
        }

    def _attention(self, cfg: RoboEmotConfig, now: float) -> dict[str, Any]:
        p = self._p
        target = p.selector.target
        target_id = target.entry_id if target is not None else None
        registry = p.perception.registry
        fresh = [
            e
            for e in p.world.entries
            if e.kind == "person" and now - e.last_seen <= cfg.attention.stale_s
        ]
        fresh.sort(key=lambda e: (e.entry_id != target_id, -e.last_seen))
        faces = [
            {"name": entry_name(registry, e), "target": e.entry_id == target_id}
            for e in fresh[: cfg.webui.live.max_tracked]
        ]
        return {"count": len(fresh), "faces": faces}

    def _reflexes(self, now: float) -> dict[str, Any]:
        last = self._p.reflexes.last_fired(now)
        if last is None:
            return {"last": None}
        return {"last": {"name": last[0], "age_s": round(last[1], ROUND_DIGITS)}}

    def _motion(self) -> dict[str, Any]:
        loop = self._p.loop  # two flags read without the loop's lock: never waits for a tick
        off = loop.motors_off or self._p.sleep.asleep
        if off:
            state = "motors_off"
        elif loop.external:
            state = "external"
        else:  # holding on an unreachable target (SPEC 12A): the loop writes nothing there
            state = "held" if loop.unreachable_held else "writing"
        return {"state": state}

    def _imu(self) -> dict[str, Any] | None:
        """The IMU monitor's cached flags and error count, or None without an IMU. Never reads
        the source nor takes the motion loop's lock."""
        monitor = self._p.imu
        if monitor is None:
            return None
        state = monitor.snapshot()
        return {
            "tilted": bool(state["tilted"]),
            "picked_up": bool(state["picked_up"]),
            "errors": int(state["errors"]),
        }

    def _surroundings(self, cfg: RoboEmotConfig) -> dict[str, Any] | None:
        """The surroundings service's state (codes, counts, ages, sizes, scores), or None
        without the service. The descriptions (``described``) say what the camera saw, so they
        come under the preview's rules (SPEC 8, Surroundings snapshots; 12): ``webui.live.video``
        on, the robot awake, and a page counted as a video viewer (the banner shows)."""
        service = self._host.surroundings
        if service is None:
            return None
        watched = self.video.viewers()["video_viewers_active"]
        if cfg.webui.live.video and watched and not self._p.sleep.asleep:
            return service.live()
        return service.state()

    def surroundings_jpeg(self, client: str) -> tuple[bytes | None, str | None]:
        """The last room picture sent to an image route, for ``client`` (an IP), or
        ``(None, code)``: ``live_disabled``, ``video_off``, ``video_asleep``,
        ``surroundings_off`` (no service) or ``surroundings_none`` (nothing sent yet, or dropped).
        Serving it counts ``client`` as a video viewer, so the banner shows. From RAM; nothing is
        stored."""
        cfg = self._cfg
        if not cfg.webui.live.enabled:
            return None, "live_disabled"
        if not cfg.webui.live.video:
            return None, "video_off"
        if self._p.sleep.asleep:
            return None, "video_asleep"
        service = self._host.surroundings
        if service is None:
            return None, "surroundings_off"
        jpeg = service.jpeg()
        if jpeg is None:
            return None, "surroundings_none"
        self.video.note_viewer(client)
        return jpeg, None

    def _music(self, cfg: RoboEmotConfig, now: float) -> dict[str, Any] | None:
        """The detector's lock-free state, or None without a detector or with ``music.enabled``
        off. ``beat_phase_s`` is already the time since the last beat."""
        listener = self._host.voice_listener
        detector = listener.music if listener is not None else None
        if detector is None or not cfg.music.enabled:
            return None
        m = detector.state(now)
        return {
            "playing": m.playing,
            "tempo_bpm": None if m.tempo_bpm is None else round(m.tempo_bpm, ROUND_DIGITS),
            "confidence": round(float(m.confidence), ROUND_DIGITS),
            "beat_age_s": None if m.beat_phase_s is None else round(m.beat_phase_s, ROUND_DIGITS),
        }

    def _dance(self, now: float) -> dict[str, Any] | None:
        """The dance layer's last tick, or None without a renderer: ``state`` is ``active`` or
        ``idle``, ``bob`` and ``sway`` each role's share of its amplitude, ``tempo_bpm`` and
        ``beat_age_s`` those of the beat the dance follows (None with no beat)."""
        renderer = self._host.dance
        if renderer is None:
            return None
        d = renderer.live_snapshot(now)
        age = d.last_accent_age_s(now)
        tempo, beat_age = d.tempo_bpm(), d.beat_age_s(now)
        return {
            "state": "active" if d.active else "idle",
            "source": d.source,
            "tempo_bpm": None if tempo is None else round(tempo, ROUND_DIGITS),
            "beat_age_s": None if beat_age is None else round(beat_age, ROUND_DIGITS),
            "bob": round(d.bob, ROUND_DIGITS),
            "sway": round(d.sway, ROUND_DIGITS),
            "last_accent_age_s": None if age is None else round(age, ROUND_DIGITS),
        }

    def _system(self, cfg: RoboEmotConfig, now: float) -> dict[str, Any]:
        """The System card's block: one read per cache window, whichever request asks."""
        with self._system_lock:
            cached = self._system_read
            if cached is None or now - cached[0] >= cfg.webui.live.system_cache_s:
                temp = self._read_temp()
                block = {
                    "cpu_temp_c": None if temp is None else round(temp, 1),
                    **self._read_hardware(),
                }
                cached = self._system_read = (now, block)
            return cached[1]
