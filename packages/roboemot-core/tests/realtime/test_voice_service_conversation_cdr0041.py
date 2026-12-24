"""CDR-0041, voice service step 9b part 2: with the decided voice ``voice_service`` the listener keeps
one conversation state. Closed: no microphone sound leaves, a segment is decided on the robot; when
the wake gate addresses it the conversation opens and its buffered sound goes as one
``open_stream`` with a deadline. Open: segments stream only with a face looking at the robot and no
music or robot radio, every audio-clock interval is sent once (as speech or as silence), and the
conversation closes (``end_streams`` and one ``forget``, the wake window closed) after
``addressed_window_s``, on music, a stop word, sleep, a nap or a provider/opt-in change.

The stand-in service is a stub route that records, in order, every sound the listener sends
(``open``, ``audio``, ``silence``), each ``forget`` and any burst or commit. Everything runs on one
audio clock (the rig's), so no test waits for the wall clock. The service's turns are the codec's
events handed to the input, as in the CDR-0039 settle tests.

The report is read without knowing its key names: any key that holds ``conversation`` is the
section, a boolean in it says open, integers under a key with ``open`` count the opens and those
under a key with ``clos`` count the closes.
"""

from __future__ import annotations

import json
import logging
import time
from types import SimpleNamespace

import numpy as np
import pytest
from reachy_config import reachy_config
from realtime_helpers import wait_until
from roboemot.realtime import protocol
from roboemot.realtime.input import InputJob, RealtimeInput
from roboemot.realtime.route import ANSWER
from roboemot.realtime.voice_service_wire import NOT_FOR_ME
from roboemot.voice.direction import DirectionSample, VoiceDirection
from roboemot.voice.facing import CpuLoad, FacingCheck
from roboemot.voice.music import STARTED
from test_realtime_listener import DecodeASR
from test_voice_listener import CHUNK, RATE, Rig, SpyMusic, silence, voice
from test_voice_service_settle_cdr0039 import GEN, WORDS, StubRoute, make_cfg

FACE_RAD = 0.2
OFF_FACE_RAD = 1.3
LOCAL = "ciao robot"  # what the robot's recognizer hears: the wake phrase
NOT_FAILED = ("not_heard", "not_heard_spoken", "dropped")
SOUNDS = ("open", "audio", "silence")


class Svc(StubRoute):
    """The voice service as the listener's input sees it: it logs every sound in order."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.log: list[tuple[str, int]] = []
        self.forgets = 0
        self.bursts = 0
        self.refuse: str | None = None
        self.connect_ok = False  # ``connect_on_speech`` brings the session up
        self.connects = 0
        self.budget = 3600.0

    def stream_audio(
        self,
        pcm,
        *,
        instructions=None,
        tools=None,
        closing=False,
        hold=None,
        track=None,
        generation=None,
        interrupt=False,
    ):
        if self.refuse:
            return self.refuse
        if hold is not None:
            why = hold()
            if why:
                return why
        if not self.connected:
            return "no_session"
        kind = "close" if closing else ("open" if instructions is not None else "audio")
        self.log.append((kind, len(pcm) // 2))
        if track is not None:
            track(self.generation)
        return None

    def stream_silence(self, samples, *, hold=lambda: None):
        if hold():
            return "asleep"
        if not self.connected:
            return "no_session"
        self.log.append(("silence", int(samples)))
        return None

    def send_audio(self, *args, **kwargs):
        self.bursts += 1
        return "no_session"

    def forget(self):
        self.forgets += 1
        self.log.append(("forget", 0))

    def connect_on_speech(self):
        self.connects += 1
        if self.connect_ok:
            self.connected = True
        return self.connect_ok

    def upload_left_s(self, cfg):
        return self.budget

    def sent_ms(self) -> int:
        return round(sum(n for k, n in self.log if k in SOUNDS) / RATE * 1000)


class FlipMusic(SpyMusic):
    """A music detector stand-in that reports ``started`` once, at the chunk where it begins."""

    def __init__(self):
        super().__init__(False)
        self._told = False

    def feed(self, samples, start):
        super().feed(samples, start)
        if self.playing and not self._told:
            self._told = True
            return STARTED
        return None

    def state(self, stamp):
        return SimpleNamespace(tempo_bpm=None, playing=self.playing)


class Look:
    bearing = FACE_RAD
    yaw = 0.0  # 0: looking at the robot


class Conv:
    """A listener on the rig's audio clock, bound to a real input over the stand-in service."""

    def __init__(
        self,
        *,
        policy="always",
        window_s=3.0,
        gates=(),
        asleep=False,
        connected=True,
        text=LOCAL,
    ):
        cfg = make_cfg(reachy_config())
        voice_cfg = cfg.voice.model_copy(
            update={
                "wake_word_policy": policy,
                "fastpath": cfg.voice.fastpath.model_copy(update={"addressed_window_s": window_s}),
                "realtime_route": cfg.voice.realtime_route.model_copy(
                    update={"server_gates": list(gates)}
                ),
                "facing": cfg.voice.facing.model_copy(update={"enabled": True}),
            }
        )
        self.cfg = cfg = cfg.model_copy(update={"voice": voice_cfg})
        self.look = Look()
        look = self.look

        def lookup(now):
            return DirectionSample(look.bearing, (FACE_RAD,), True, False, (look.yaw,), look.yaw)

        direction = VoiceDirection(
            cfg.voice.direction,
            lookup,
            doa_available=True,
            facing=FacingCheck(cfg.voice.facing, CpuLoad(reader=lambda: (0.0, 1.0))),
        )
        self.r = Rig([text], cfg=cfg, direction=direction)
        self.r.asr = DecodeASR([text])
        self.r.asr.loaded = list(cfg.voice.asr.models)
        self.r.listener._asr = self.r.asr
        self.text(text)
        self.route = Svc(cfg)
        self.route.connected = connected
        self.asleep = [asleep]
        self.inp = RealtimeInput(self.route, asleep=lambda: self.asleep[0])
        self.inp._clock = lambda: self.r.now
        self.opens: list[dict] = []
        self.submits = 0
        real_open, real_submit = self.inp.open_stream, self.inp.submit

        def open_stream(*a, **kw):
            self.opens.append(kw)
            return real_open(*a, **kw)

        def submit(*a, **kw):
            self.submits += 1
            return real_submit(*a, **kw)

        self.inp.open_stream, self.inp.submit = open_stream, submit
        self.cues: list[tuple[str, float]] = []
        self.r.listener.bind_realtime(self.inp, on_audio=lambda e, k: self.cues.append((e, k)))
        self.items = 0
        self.wait_s = cfg.voice.realtime_route.server_answer_wait_s
        self.pre_roll_s = cfg.voice.vad.pre_roll_ms / 1000

    # ---- driving

    def text(self, words: str) -> None:
        asr = self.r.asr
        asr.script, asr.decoded, asr.final_text = [words], words, words

    def fence(self) -> None:
        """Every queued stream operation ran."""
        if self.inp._stream_thread is None:
            return
        for _ in range(2):
            assert wait_until(lambda: self.inp._ops.empty())
            time.sleep(0.05)

    def pump(self, cond=lambda: True, timeout_s=5.0) -> bool:
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            self.fence()
            self.r.listener.poll_handoff()
            if cond():
                return True
            time.sleep(0.01)
        return cond()

    def turn(self, text: str = WORDS) -> None:
        """The service heard the speech sent so far and answers it."""
        self.fence()
        self.items += 1
        item = f"i{self.items}"
        end = self.route.sent_ms()
        self.inp.on_event(protocol.SpeechBoundary(protocol.SPEECH_STARTED, item, None), GEN)
        self.inp.on_event(protocol.SpeechBoundary(protocol.SPEECH_STOPPED, item, end), GEN)
        done = protocol.InputTranscript(protocol.TRANSCRIPTION_COMPLETED, item, text, True)
        self.inp.on_event(done, GEN)
        claim = self.inp.claim(GEN, self.wait_s)
        assert claim is not None and claim.verdict == ANSWER

    def not_for_me(self) -> None:
        self.fence()
        self.inp.on_event(protocol.Unknown(NOT_FOR_ME), GEN)

    def open_conversation(self) -> None:
        """Open by the wake word and have the service answer it."""
        self.text(LOCAL)
        self.r.feed(silence(1.0))
        self.r.say(1.0)
        assert self.pump(lambda: len(self.opens) == 1)
        self.turn(WORDS)
        assert self.pump(lambda: len(self.r.utterances) == 1)
        assert self.r.utterances[0].text == WORDS

    def kinds(self) -> list[str]:
        return [k for k, _ in self.route.log]

    def sounds(self) -> list[tuple[str, int]]:
        return [(k, n) for k, n in self.route.log if k in SOUNDS]

    def offsets(self) -> list[int]:
        """Samples sent before each opening, in the order sent."""
        total, out = 0, []
        for kind, n in self.route.log:
            if kind == "open":
                out.append(total)
            if kind in SOUNDS:
                total += n
        return out

    def total(self) -> int:
        return sum(n for _, n in self.sounds())

    def snap(self) -> dict:
        return self.r.listener.snapshot()

    def close(self) -> None:
        self.r.listener.stop()
        self.inp.close()


@pytest.fixture()
def convs():
    made: list[Conv] = []

    def make(**kw) -> Conv:
        c = Conv(**kw)
        made.append(c)
        return c

    yield make
    for c in made:
        c.close()


def leaves(value, path=()):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from leaves(v, (*path, str(k)))
    else:
        yield path, value


def conversation_leaves(snap, path=()):
    out = []
    for k, v in snap.items():
        if "conversation" in str(k).lower():
            out.extend(leaves(v, (*path, str(k))))
        elif isinstance(v, dict):
            out.extend(conversation_leaves(v, (*path, str(k))))
    return out


def report(c: Conv) -> tuple[bool, int, int]:
    """(open, how many times it opened, how many times it closed) as the report says."""
    found = conversation_leaves(c.snap())
    assert found, "the listener report has no conversation section"
    flags = [v for _, v in found if isinstance(v, bool)]
    assert flags, "the conversation section does not say whether it is open"
    ints = [(p, v) for p, v in found if isinstance(v, int) and not isinstance(v, bool)]
    opens = sum(v for p, v in ints if any("open" in x.lower() for x in p[1:]) or "open" in p[-1])
    closes = sum(v for p, v in ints if any("clos" in x.lower() for x in p))
    return any(flags), opens, closes


# ------------------------------------------------------------------ closed: nothing leaves


def closed_cases():
    return [
        pytest.param({"policy": "always"}, "come stai", "none", id="no_wake_word"),
        pytest.param({"policy": "never"}, "come stai", "away", id="no_face_looking"),
        pytest.param({"policy": "never"}, "come stai", "music", id="music"),
        pytest.param({"policy": "never"}, "come stai", "radio", id="radio"),
    ]


@pytest.mark.parametrize(("kw", "words", "case"), closed_cases())
def test_closed_no_sound_leaves_for_a_segment_that_is_not_addressed(convs, kw, words, case):
    c = convs(text=words, **kw)
    if case == "away":
        c.look.bearing = OFF_FACE_RAD
    if case == "music":
        c.r.listener.music = SpyMusic(playing=True)
    if case == "radio":
        c.r.listener.media_audible = lambda at: True
    c.r.feed(silence(1.0))
    c.r.say(1.0)
    c.r.feed(silence(2.0))
    c.pump()
    assert c.route.log == []
    assert c.opens == [] and c.submits == 0 and c.route.bursts == 0
    assert report(c)[0] is False


# ------------------------------------------------------------------ closed: the opening


@pytest.mark.parametrize(
    ("policy", "words"), [("always", LOCAL), ("never", "come stai")], ids=["wake_word", "face"]
)
def test_an_addressed_segment_opens_the_conversation_with_one_open_stream(convs, policy, words):
    c = convs(policy=policy, text=words)
    c.r.feed(silence(1.0))
    c.r.say(1.0)
    assert c.pump(lambda: len(c.opens) == 1)
    c.fence()
    assert len(c.opens) == 1 and c.opens[0].get("deadline") is not None
    assert c.submits == 0 and c.route.bursts == 0  # no burst, no commit
    assert [k for k in c.kinds() if k in ("audio", "close")] == []
    assert c.kinds()[0] == "open"
    assert c.sounds()[0][1] >= RATE  # its whole speech, as one piece
    assert report(c)[0] is True
    assert report(c)[1] == 1
    assert c.r.utterances == []  # the local words are never an answer: the service's come


def test_the_words_come_from_the_service_and_no_local_text_is_answered_or_reported(convs, caplog):
    caplog.set_level(logging.DEBUG)
    c = convs()
    c.open_conversation()
    assert [u.text for u in c.r.utterances] == [WORDS]
    text = caplog.text + json.dumps(c.snap(), default=str) + repr(c.r.listener) + repr(c.inp)
    assert WORDS not in text and LOCAL not in text
    assert "i1" not in json.dumps(c.snap(), default=str)


def test_a_wake_word_decision_with_no_session_starts_the_connect_and_opens(convs):
    c = convs(connected=False)
    c.route.connect_ok = True
    c.r.feed(silence(1.0))
    c.r.say(1.0)
    assert c.pump(lambda: len(c.opens) == 1)
    assert c.route.connects >= 1
    c.fence()
    assert c.kinds()[0] == "open"


@pytest.mark.parametrize("why", ["asleep", "no_session", "upload_budget"])
def test_an_opening_that_cannot_go_shows_the_cue_answers_nothing_and_closes(convs, why):
    c = convs()
    if why == "asleep":
        c.asleep[0] = True
    elif why == "no_session":
        c.route.connected = False
    else:
        c.route.budget = 0.0
        c.route.refuse = "upload_budget"
    c.r.feed(silence(1.0))
    c.r.say(1.0)
    assert c.pump(lambda: any(e in NOT_FAILED for e, _ in c.cues))
    c.pump()
    assert c.r.utterances == []  # not answered, not decoded for the chat routes
    assert c.sounds() == []
    assert report(c)[0] is False
    # closed again: a sentence without the wake word is not addressed
    c.asleep[0], c.route.connected, c.route.refuse, c.route.budget = False, True, None, 3600.0
    c.text("come stai")
    c.r.feed(silence(1.0))
    c.r.say(1.0)
    c.pump()
    assert c.sounds() == [] and len(c.opens) <= 1
    assert all(not u.addressed for u in c.r.utterances)


# ------------------------------------------------------------------ open: which segments stream


def test_an_open_segment_with_a_face_looking_streams_and_the_local_recognizer_stays_off(convs):
    c = convs(gates=())
    c.open_conversation()
    started, decodes = len(c.r.asr.started), c.r.asr.decodes
    opens = len(c.opens)
    c.text("come stai")
    c.r.feed(silence(0.6))
    c.r.say(1.0)
    assert c.pump(lambda: len(c.opens) == opens + 1)
    assert len(c.r.asr.started) == started and c.r.asr.decodes == decodes
    assert c.submits == 0


def test_an_open_segment_with_no_face_looking_is_dropped_without_a_cue_whatever_server_gates(convs):
    c = convs(gates=())  # no gate lists the face: the open conversation still needs it
    c.open_conversation()
    opens, cues = len(c.opens), len(c.cues)
    c.look.bearing = OFF_FACE_RAD
    c.text("come stai")
    c.r.feed(silence(0.6))
    c.r.say(1.0)
    c.pump()
    assert len(c.opens) == opens
    assert not [e for e, _ in c.cues[cues:] if e in NOT_FAILED]
    assert len(c.r.utterances) == 1  # only the first answer
    assert report(c)[0] is True  # still open


def test_an_open_segment_looking_away_with_the_wake_word_goes_as_in_the_opening(convs):
    c = convs(gates=())
    c.open_conversation()
    opens = len(c.opens)
    c.look.yaw = 0.7  # the face looks away
    c.text(LOCAL)
    c.r.feed(silence(0.6))
    c.r.say(1.0)
    assert c.pump(lambda: len(c.opens) == opens + 1)
    assert c.opens[-1].get("deadline") is not None
    c.turn("second words")
    assert c.pump(lambda: len(c.r.utterances) == 2)
    assert c.r.utterances[1].text == "second words"
    assert LOCAL not in [u.text for u in c.r.utterances]


def test_an_open_segment_over_music_does_not_stream(convs):
    c = convs()
    c.open_conversation()
    opens = len(c.opens)
    c.r.listener.music = SpyMusic(playing=True)
    c.text("come stai")
    c.r.feed(silence(0.6))
    c.r.say(1.0)
    c.pump()
    assert len(c.opens) == opens
    assert [k for k in c.kinds()[-3:] if k in ("open", "audio")] == []


# ------------------------------------------------------------------ open: every interval once


@pytest.mark.parametrize("failed", [False, True], ids=["plain", "failed_between"])
@pytest.mark.parametrize("pause", [0.6, 0.8, 1.2])
def test_the_sound_between_two_streamed_segments_matches_the_time_between_them(
    convs, pause, failed
):
    c = convs(window_s=60.0)
    c.open_conversation()
    c.text("come stai")
    c.r.feed(silence(pause))
    t_a = c.r.t
    c.r.feed(voice(seconds=0.8))
    c.r.feed(silence(pause))
    if failed:
        c.look.bearing = OFF_FACE_RAD  # a segment that fails its check: dropped locally
        c.r.feed(voice(seconds=0.8))
        c.r.feed(silence(pause))
        c.look.bearing = FACE_RAD
    t_b = c.r.t
    c.r.feed(voice(seconds=0.8))
    c.r.feed(silence(1.5))
    c.pump(lambda: len(c.offsets()) >= 3)
    c.fence()
    offs = c.offsets()
    assert len(offs) == 3, offs  # the wake word's, then A, then B (F never opened)
    assert abs((offs[2] - offs[1]) - (t_b - t_a) * RATE) <= CHUNK


def test_silence_goes_for_the_robots_speech_and_never_runs_ahead_of_the_audio_clock(convs):
    c = convs(window_s=60.0)
    c.open_conversation()
    first = c.offsets()[0]
    started = c.r.t - 1.0 - 1.0 - c.pre_roll_s  # the wake word's pre-roll start: 1.0 s quiet + 1.0 s
    del first
    c.r.speech.extend(c.r.t + 2.0)  # the robot speaks for two seconds
    c.r.feed(silence(3.5))
    c.fence()
    elapsed = (c.r.t - started) * RATE
    sent = c.total()
    assert sent <= elapsed + CHUNK  # no interval twice
    assert sent >= elapsed - 1.5 * RATE  # the robot's speech is silence, not a hole
    assert c.kinds().count("forget") == 0


# ------------------------------------------------------------------ closing


def test_the_conversation_closes_after_the_window_from_the_last_answered_segment(convs):
    c = convs(window_s=3.0)
    c.open_conversation()
    c.r.feed(silence(1.5))  # 2.2 s after the answered speech: inside the window
    c.pump()
    assert c.route.forgets == 0 and report(c)[0] is True
    epoch = c.inp._epoch
    c.r.feed(silence(3.0))
    assert c.pump(lambda: c.route.forgets == 1)
    c.fence()
    assert c.route.forgets == 1 and c.inp._epoch > epoch  # end_streams, one forget
    open_now, opens, closes = report(c)
    assert open_now is False and opens == 1 and closes == 1
    assert c.snap()["wake"]["window_open"] is False  # WakeGate.close_window
    frozen = list(c.route.log)
    c.r.feed(silence(2.0))
    c.text("come stai")
    c.r.say(1.0)
    c.pump()
    assert c.route.log == frozen  # no sound, no silence after the close
    assert all(not u.addressed for u in c.r.utterances[1:])  # the name is needed again


def test_a_robot_speech_end_counts_for_the_window(convs):
    c = convs(window_s=3.0)
    c.open_conversation()
    c.r.speech.extend(c.r.t + 4.0)  # the robot answers for four seconds
    c.r.feed(silence(5.0))  # 1 s after its speech; the answered segment ended 5.7 s ago
    c.pump()
    assert c.route.forgets == 0 and report(c)[0] is True


def test_segments_that_are_not_for_me_do_not_extend_the_window(convs):
    c = convs(window_s=3.0)
    c.open_conversation()
    c.text("come stai")  # no wake phrase: once closed, their talk must not open it again
    for _ in range(4):  # two people talking nearby, none to the robot
        c.r.feed(silence(0.5))
        c.r.say(0.8, tail=False)
        c.r.feed(silence(0.7))
        c.pump()
        c.not_for_me()
        c.pump()
    assert c.pump(lambda: c.route.forgets == 1)
    c.fence()
    assert c.route.forgets == 1
    assert c.opens and len(c.opens) < 5  # the later ones were not streamed: it was closed


def test_a_connection_lost_for_less_than_the_window_does_not_close_it(convs):
    c = convs(window_s=3.0)
    c.open_conversation()
    c.route.connected = False
    c.r.feed(silence(1.0))
    c.route.connected = True
    c.r.feed(silence(0.5))
    c.pump()
    assert c.route.forgets == 0 and report(c)[0] is True
    c.r.feed(silence(4.0))
    assert c.pump(lambda: c.route.forgets == 1)  # the window is not extended by the loss


def test_it_never_closes_while_a_segment_is_in_progress(convs):
    c = convs(window_s=3.0)
    c.open_conversation()
    c.text("come stai")
    c.r.feed(silence(0.6))
    c.r.feed(voice(seconds=6.0))  # a long speech: past the window while it goes on
    c.pump()
    assert c.route.forgets == 0 and report(c)[0] is True


# ------------------------------------------------------------------ music and stop words


def test_music_starting_mid_segment_stops_the_sound_cuts_the_segment_then_forgets(convs):
    c = convs(window_s=60.0)
    c.open_conversation()
    music = c.r.listener.music = FlipMusic()
    c.text("come stai")
    c.r.feed(silence(0.6))
    c.r.feed(voice(seconds=0.6))
    c.fence()
    before = len(c.route.log)
    music.playing = True
    c.r.feed(voice(seconds=0.6))
    c.r.feed(silence(1.5))
    c.fence()
    assert {k for k, _ in c.route.log[before:]} <= {"silence", "forget"}
    assert c.route.counts["streams_cut"] >= 1
    assert c.pump(lambda: c.route.forgets == 1)
    assert report(c)[0] is False


def test_music_after_a_segment_ended_still_plays_its_answer_then_forgets(convs):
    c = convs(window_s=60.0)
    c.open_conversation()
    music = c.r.listener.music = FlipMusic()
    c.text("come stai")
    c.r.feed(silence(0.6))
    c.r.say(0.8)  # the segment ended: its stream is closed and waits for the service
    c.fence()
    before = len(c.route.log)
    music.playing = True
    c.r.feed(silence(1.0))
    c.fence()
    assert {k for k, _ in c.route.log[before:]} <= {"silence"}  # silence goes on, no sound
    assert c.route.forgets == 0
    c.turn("the answer")
    assert c.pump(lambda: [u.text for u in c.r.utterances][-1:] == ["the answer"])
    assert c.pump(lambda: c.route.forgets == 1)


def test_a_stop_word_in_the_service_transcript_closes_the_conversation(convs):
    c = convs(window_s=60.0)
    c.open_conversation()
    c.text("stop")
    c.r.feed(silence(0.6))
    c.r.say(0.8)
    c.fence()
    c.turn("stop")
    assert c.pump(lambda: c.route.forgets == 1)
    c.fence()
    assert report(c)[0] is False
    frozen = list(c.route.log)
    c.text("come stai")
    c.r.feed(silence(0.6))
    c.r.say(1.0)
    c.pump()
    assert c.route.log == frozen  # a sentence without the wake word is not addressed now
    assert all(not u.addressed for u in c.r.utterances[1:] if u.text == "come stai")


# ------------------------------------------------------------------ at once


def sleep(c):
    c.asleep[0] = True
    c.r.listener.pause_listening()


def nap(c):
    c.r.listener.close_follow_up()


def provider(c):
    cfg = c.cfg
    c.r.listener.apply_config(
        cfg.model_copy(update={"voice": cfg.voice.model_copy(update={"provider": "local"})})
    )


def opt_in(c):
    cfg = c.cfg
    c.r.listener.apply_config(
        cfg.model_copy(
            update={"privacy": cfg.privacy.model_copy(update={"realtime_audio": False})}
        )
    )


@pytest.mark.parametrize("how", [sleep, nap, provider, opt_in], ids=lambda f: f.__name__)
def test_sleep_nap_and_a_provider_or_opt_in_change_close_at_once(convs, how):
    c = convs(window_s=60.0)
    c.open_conversation()
    epoch = c.inp._epoch
    how(c)  # no chunk is fed: it happens at once
    c.fence()
    assert c.route.forgets == 1
    assert c.inp._epoch > epoch  # every stream ended
    assert report(c)[0] is False
    assert c.snap()["wake"]["window_open"] is False
    frozen = list(c.route.log)
    c.r.feed(silence(3.0))
    c.fence()
    assert c.route.log == frozen  # no silence after the close, and the socket stays open
    assert c.route.connected is True


# ------------------------------------------------------------------ the whole conversation


def test_a_whole_conversation_on_one_clock(convs):
    c = convs(window_s=3.0)
    c.open_conversation()  # open by the wake word, answered
    # a follow-up without the name, a failed segment, then another follow-up
    c.text("come stai")
    c.r.feed(silence(0.6))
    c.r.say(0.8)
    c.turn("follow up one")
    assert c.pump(lambda: len(c.r.utterances) == 2)
    c.look.bearing = OFF_FACE_RAD
    c.r.feed(silence(0.6))
    c.r.say(0.8)  # fails its check: dropped, no cue
    c.look.bearing = FACE_RAD
    c.pump()
    assert len(c.r.utterances) == 2
    c.r.feed(silence(0.6))
    c.r.say(0.8)
    c.turn("follow up two")
    assert c.pump(lambda: len(c.r.utterances) == 3)
    assert [u.text for u in c.r.utterances] == [WORDS, "follow up one", "follow up two"]
    assert not [e for e, _ in c.cues if e in NOT_FAILED]
    assert c.route.forgets == 0
    c.r.feed(silence(6.0))  # close by silence
    assert c.pump(lambda: c.route.forgets == 1)
    # the next segment passes the opening rules again: no name, nothing leaves ...
    frozen = len(c.sounds())
    c.r.feed(silence(0.6))
    c.r.say(1.0)
    c.pump()
    assert len(c.sounds()) == frozen
    # ... and the wake word opens it again
    c.text(LOCAL)
    c.r.feed(silence(0.6))
    c.r.say(1.0)
    assert c.pump(lambda: len(c.sounds()) > frozen)
    assert report(c)[1] == 2
    # an announcement opening its reply window afterwards works as today
    c.r.listener.close_follow_up()
    c.r.listener.open_follow_up()
    assert c.r.listener.reply_window_open() is True
