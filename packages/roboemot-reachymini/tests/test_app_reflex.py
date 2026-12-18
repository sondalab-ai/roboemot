"""The reflex engine wired into the app (SPEC 10, 12, 12A, 13), against a mocked SDK client."""

from __future__ import annotations

import threading
import time

import numpy as np
from roboemot.runtime import assembly
from roboemot.world import Observation
from test_app_perception import data, fake_mini, new_app, wait_for  # noqa: F401  (data: fixture)

QUIET, LOUD = 0.02, 0.5


class ScriptedMini:
    """A mini whose microphone returns quiet chunks until ``bang`` is set, then one loud one
    followed by an empty queue (``None``, as SDK 1.13 may return).

    The hub gives the reflex only the newest chunk of a pass, and a late pass catches up over
    several chunks. A loud chunk followed by more quiet ones would be dropped as stale whenever
    the hub thread runs late (CPU load), so the bang would never reach the engine. The ``None``
    ends the pass on the loud chunk, whatever the scheduling."""

    def __init__(self) -> None:
        self.mini = fake_mini()
        self.bang = threading.Event()
        media = self.mini.media
        media.audio = object()
        media.get_input_audio_samplerate.return_value = 16000
        media.get_input_channels.return_value = 1
        media.get_output_audio_samplerate.return_value = 16000
        media.get_audio_sample.side_effect = self._chunk
        self._drained = False

    def _chunk(self):
        if self._drained:
            self._drained = False
            return None
        loud = self.bang.is_set()
        if loud:
            self._drained = True
            self.bang.clear()
        return np.full(160, LOUD if loud else QUIET, np.float32)


def run_app(app, mini):
    stop, errors = threading.Event(), []

    def target():
        try:
            app.run(mini, stop)
        except Exception as exc:  # surfaced by the test
            errors.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return stop, thread, errors


def test_the_debug_report_has_a_reflex_section_with_the_audio_state(data):  # noqa: F811
    app = new_app()
    stop, thread, errors = run_app(app, fake_mini())  # a MagicMock media: no usable chunks
    try:
        assert wait_for(lambda: app.diagnostics is not None and app.reflexes is not None)
        assert wait_for(lambda: app.audio.snapshot()["state"] == "no_data")
        section = app.diagnostics.report()["sections"]["roboemot.reflexes"]
        assert section["ok"]
        body = section["data"]
        assert set(body["rules"]) == {
            "startle-loud",
            "startle-lift",
            "withdraw-close",
            "turn-to-voice",
        }
        assert body["audio"]["state"] == "no_data" and body["audio"]["reason"]
        assert body["latency"] == {}
    finally:
        stop.set()
        thread.join(timeout=10)
    assert not errors and not thread.is_alive()
    assert not [t for t in threading.enumerate() if t.name == "roboemot-audio"]


def test_a_loud_sound_from_the_microphone_startles_through_the_motion_loop(data):  # noqa: F811
    app = new_app()
    scripted = ScriptedMini()
    stop, thread, errors = run_app(app, scripted.mini)
    try:
        assert wait_for(lambda: app.reflexes is not None and app.audio is not None)
        assert wait_for(lambda: app.audio.snapshot()["chunks"] > 20)  # the floor is learned
        # the start-up move is fast enough to shut the own-motion gate (SPEC 10)
        assert wait_for(lambda: time.monotonic() > app.reflexes._quiet_from + 0.1)
        scripted.bang.set()
        assert wait_for(lambda: app.reflexes.snapshot()["rules"]["startle-loud"]["fired"] == 1)
        lat = app.reflexes.snapshot()["latency"]["loud_onset"]["command_ms"]
        # SPEC 13 asks 100 ms at p95; the exact budget is asserted on a fake clock in core, here
        # only that the path through real threads is nowhere near a stall.
        assert lat["max"] < 250.0
        report = app.diagnostics.report()["sections"]["roboemot.reflexes"]["data"]
        assert report["audio"]["state"] == "running"
    finally:
        stop.set()
        thread.join(timeout=10)
    assert not errors and not thread.is_alive()
    assert not [t for t in threading.enumerate() if t.name == "roboemot-audio"]
    assert scripted.mini.media.stop_recording.called


def test_the_robot_turns_toward_a_voice_from_its_first_ticks(data):  # noqa: F811
    """Owner decision 2026-10-23: no possible-minor latch holds the turn back at start-up."""
    app = new_app()
    stop, thread, errors = run_app(app, fake_mini())
    try:
        assert wait_for(lambda: app.reflexes is not None and app.diagnostics is not None)
        assert (
            "minor_present" not in app.diagnostics.report()["sections"]["roboemot.motion"]["data"]
        )

        def turn() -> dict:
            return app.reflexes.snapshot()["rules"]["turn-to-voice"]

        def voice() -> bool:
            now = time.monotonic()
            obs = Observation("unknown", now, "doa", 0.4, 0.0, confidence=0.5)
            app.bus.publish("percept.entity", obs, now, joint_state={"head.yaw": 0.0})
            return turn()["fired"] > 0

        # voice is off: no listener, so no speech detector confirms the chip (SPEC 10) ...
        assert app.reflexes.vad is None and app.reflexes.motion_sample is not None
        assert wait_for(lambda: not voice() and turn()["gate"]["suppressed"]["no_vad"] >= 1)
        assert turn()["fired"] == 0
        app.reflexes.vad = lambda: True  # ... a listener hearing speech does
        assert wait_for(lambda: time.monotonic() > app.reflexes._quiet_from + 0.1)
        assert wait_for(voice)
    finally:
        stop.set()
        thread.join(timeout=10)
    assert not errors


VOICE_YAML = "voice:\n  enabled: true\n  echo_tail_ms: 150\n"
ECHO_TAIL_S = 0.15  # VOICE_YAML's echo_tail_ms
TONE_S = 0.1  # the Tone backend's one chunk: 1600 samples at 16 kHz


def enable(folder, extra: str) -> None:
    (folder / "app.yaml").write_text((folder / "app.yaml").read_text() + extra)


def startles(app) -> int:
    return app.reflexes.snapshot()["rules"]["startle-loud"]["fired"]


def test_the_hub_starts_for_voice_alone_and_the_reflex_sink_stays_detached(
    data,  # noqa: F811
    monkeypatch,
):
    from test_app_voice import FakeASR, voice_module

    monkeypatch.setattr(voice_module.voice_models, "model_file", lambda root, name: name)
    monkeypatch.setattr(voice_module, "SileroVAD", lambda path, threads: _Quiet())
    monkeypatch.setattr(voice_module, "VoskASR", FakeASR)
    enable(data, VOICE_YAML + "reflexes:\n  audio:\n    enabled: false\n")
    app = new_app()
    scripted = ScriptedMini()
    stop, thread, errors = run_app(app, scripted.mini)
    try:
        assert wait_for(lambda: app.audio is not None and app.speaker is not None)
        assert wait_for(lambda: (app.audio.snapshot()["voice"] or {}).get("frames", 0) > 1600)
        assert app.audio.snapshot()["state"] == "running"
        assert app.audio.snapshot()["voice"]["rate_hz"] == 16000
        assert app.reflexes.vad == app.voice_listener.hearing  # a turn needs a real voice
        scripted.bang.set()
        assert wait_for(lambda: not scripted.bang.is_set())  # the loud chunk was read ...
        time.sleep(0.2)
        assert startles(app) == 0  # ... and never reached the reflex engine
    finally:
        stop.set()
        thread.join(timeout=10)
    assert not errors and not thread.is_alive()
    assert scripted.mini.media.stop_recording.called and scripted.mini.media.stop_playing.called


def test_the_hub_is_off_without_reflex_audio_and_without_voice(data):  # noqa: F811
    enable(data, "reflexes:\n  audio:\n    enabled: false\n")
    app = new_app()
    scripted = ScriptedMini()
    stop, thread, errors = run_app(app, scripted.mini)
    try:
        assert wait_for(lambda: app.audio is not None)
        time.sleep(0.2)
        assert app.audio.snapshot()["state"] == "off" and app.speaker is None
        assert not scripted.mini.media.start_recording.called
    finally:
        stop.set()
        thread.join(timeout=10)
    assert not errors


def test_no_startle_while_the_robot_speaks_and_during_the_tail_then_startle_again(data):  # noqa: F811
    enable(data, VOICE_YAML)
    app = new_app()
    scripted = ScriptedMini()
    stop, thread, errors = run_app(app, scripted.mini)
    loud = []
    try:
        assert wait_for(lambda: app.reflexes is not None and app.speaker is not None)
        assert wait_for(lambda: app.audio.snapshot()["chunks"] > 20)  # the floor is learned
        app.bus.subscribe("sound.loud", lambda m: loud.append(m))
        until = app.speaker.push_audio_sample(np.zeros(16000, np.float32), 16000)  # 1 s of speech
        scripted.bang.set()  # its own voice comes back through the microphone, loud
        assert wait_for(lambda: not scripted.bang.is_set())
        assert time.monotonic() < until
        scripted.bang.set()  # a second one inside the echo tail, after the playback ended
        time.sleep(max(0.0, until + 0.05 - time.monotonic()))
        assert wait_for(lambda: not scripted.bang.is_set())
        time.sleep(0.2)
        assert startles(app) == 0 and loud == []
        time.sleep(max(0.0, until + 0.15 + 0.1 - time.monotonic()))  # tail over, quiet chunks
        # The first chunk after the tail is never an onset: wait until a quiet one reached the
        # engine after it. A pass counted later than ``seen + 1`` started after this read.
        seen = app.audio.snapshot()["chunks"]
        assert wait_for(lambda: app.audio.snapshot()["chunks"] >= seen + 2)
        scripted.bang.set()
        assert wait_for(lambda: startles(app) == 1)
        assert len(loud) == 1
    finally:
        stop.set()
        thread.join(timeout=10)
    assert not errors and not thread.is_alive()


class GatedSource:
    """A world source with the DoA gate attribute, recording nothing itself."""

    name = "doa"
    speaking = None

    def start(self, publish) -> None:
        pass

    def stop(self) -> None:
        pass


def test_the_sound_direction_source_is_gated_by_the_speaking_window(data, monkeypatch):  # noqa: F811
    enable(data, VOICE_YAML)
    source = GatedSource()
    real = assembly.load_world_plugin

    def with_source(*args):
        plugin = real(*args)
        plugin.sources.append(source)
        return plugin

    monkeypatch.setattr(assembly, "load_world_plugin", with_source)
    app = new_app()
    scripted = ScriptedMini()
    stop, thread, errors = run_app(app, scripted.mini)
    try:
        assert wait_for(lambda: app.speaker is not None and source.speaking is not None)
        assert not source.speaking(time.monotonic())  # nothing spoken yet
        until = app.speaker.push_audio_sample(np.zeros(8000, np.float32), 16000)
        assert source.speaking(until - 0.1) and source.speaking(until + 0.1)
        assert not source.speaking(until + 0.2)  # 150 ms tail
    finally:
        stop.set()
        thread.join(timeout=10)
    assert not errors


def test_voice_builds_a_speech_output_that_plays_through_the_speaker(data):  # noqa: F811
    from roboemot.config.schema import RegisterParams, StateEffects
    from roboemot.voice.tts import AudioChunk

    class Tone:
        name, controls = "tone", frozenset()

        def available(self):
            return True

        async def synthesize(self, text, delivery, *, language, voice):
            yield AudioChunk(np.full(1600, 0.1, np.float32), 16000)

        def cancel(self):
            pass

        async def warm(self, language, voice):
            pass

        def apply_config(self, voice):
            pass

        async def aclose(self):
            pass

    enable(data, VOICE_YAML)
    app = new_app()
    scripted = ScriptedMini()
    stop, thread, errors = run_app(app, scripted.mini)
    try:
        assert wait_for(lambda: app.speech_output is not None)
        app.speech_output.backend = Tone()
        pushed = scripted.mini.media.push_audio_sample
        said_at = time.monotonic()
        app.speech_output.say(
            "Ciao.",
            language="it",
            register=RegisterParams(),
            circadian=StateEffects(),
            mood=None,
            intensity=0.0,
        )
        assert wait_for(lambda: pushed.called)
        # the robot counts as speaking for the pushed audio plus the echo tail: read as the end
        # of that window, not by polling inside it (a stalled runner can miss a 250 ms window)
        assert wait_for(lambda: app.speech.until() >= said_at + TONE_S + ECHO_TAIL_S)
    finally:
        stop.set()
        thread.join(timeout=10)
    assert not errors and not thread.is_alive()


class _Quiet:
    """A VAD that never hears speech (the listener runs, the hub counts frames)."""

    rate_hz, frame_samples = 16000, 512

    def speech_prob(self, frame):
        return 0.0

    def reset(self):
        return None
