"""CDR-0043, voice service step 9c part 2: in the open conversation of the voice service, a sentence
said over the robot's reply (after the barge-in's echo guard, own-sound check and ``sustain_ms``)
goes to the service as a stream of the conversation (``open_stream(..., playback=True)``) while the
robot keeps speaking with its voice lowered. The robot gets no ``prepare``, ``stop`` or
``interrupt``. A segment that fails ``CONVERSATION_GATES`` (nobody looks at the robot) sends no
sound, the robot plays on and that talk does not cut it while it goes on; after a pause that
ends it (``voice.vad.end_silence_ms``) new speech over the reply is a new segment with its own
checks, so a person who looks at the robot can still interrupt the reply.

The real barge-in is bound to the listener of the CDR-0041 rig (stand-in service, one audio clock);
the robot's speaking window is the rig's ``SpeechActivity``. The barge-in report is read without
knowing a new key name: the existing ``barge_ins`` section must show the stream apart.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from roboemot.voice.asr import to_int16
from roboemot.voice.bargein import BargeIn
from roboemot.voice.vad import EnergyVAD
from test_voice_listener import FRAME, RATE, silence
from test_voice_service_conversation_cdr0041 import (  # noqa: F401 (fixture)
    FACE_RAD,
    LOCAL,
    NOT_FAILED,
    OFF_FACE_RAD,
    Conv,
    convs,
    noise,
)
from test_voice_service_settle_cdr0039 import WORDS


class Rig43:
    """An open conversation, the robot speaking its reply, a real barge-in on the listener."""

    def __init__(self, c: Conv) -> None:
        self.c = c
        b = c.cfg.voice.barge_in.model_copy(update={"keyword_enabled": False})
        cfg = c.cfg.model_copy(update={"voice": c.cfg.voice.model_copy(update={"barge_in": b})})
        self.cfg = cfg
        self.calls: list[str] = []  # prepare / stop / interrupt, in order
        self.bi = BargeIn(
            cfg,
            EnergyVAD(RATE, FRAME),
            c.r.asr,
            None,
            language=lambda: "it",
            clock=lambda: c.r.now,
        )
        lst = c.r.listener
        lst._on_speaking_chunk, lst._on_speaking_end = self.bi.on_chunk, self.bi.reset
        lst._before_asr_reset = self.bi.handback_asr

        def stop() -> None:
            self.calls.append("stop")
            c.r.speech.reset(c.r.now)

        self.bi.bind(
            stop,
            lambda: self.calls.append("interrupt"),
            lst.resume,
            lambda: self.calls.append("prepare"),
            playback=lst.stream_playback,
            end_playback=lst.end_playback,
            server_mode=lst.server_turns,
            playback_job=lst.playback_job,
        )

    def speak(self, seconds: float = 60.0) -> None:
        c = self.c
        c.r.speech.extend(c.r.t + seconds)
        c.inp._speaking = lambda: True

    def robot_ends(self) -> None:
        self.c.r.speech.reset(self.c.r.now)
        self.c.inp._speaking = lambda: False

    def low(self, ahead: float = 0.05) -> bool:
        return self.bi.duck.ducking(self.c.r.now + ahead)


def open_over_reply(window_s: float = 60.0, **kw) -> tuple[Rig43, int]:
    c = kw.pop("conv")(window_s=window_s, **kw)
    c.open_conversation()
    rig = Rig43(c)
    mark = len(c.route.pcm)
    return rig, mark


def sent_since(c: Conv, mark: int) -> np.ndarray:
    c.fence()
    parts = c.route.pcm[mark:]
    return np.concatenate(parts) if parts else np.empty(0, np.int16)


def occurrences(sent: np.ndarray, sentence: np.ndarray) -> list[int]:
    hits = []
    for i in np.flatnonzero(sent == sentence[0]):
        if np.array_equal(sent[i : i + sentence.size], sentence):
            hits.append(int(i))
    return hits


def test_a_sentence_over_the_reply_streams_whole_once_and_the_robot_is_not_cut(convs):  # noqa: F811
    rig, mark = open_over_reply(conv=convs)
    c = rig.c
    rig.speak()
    c.r.feed(silence(0.5))
    s0 = c.fed_samples()
    c.r.feed(noise(2.5, seed=11))
    s1 = c.fed_samples()
    c.r.feed(silence(0.3))
    c.pump()
    heard = np.frombuffer(to_int16(np.concatenate(c.fed)), "<i2")
    pre = round(min(c.pre_roll_s, rig.cfg.voice.barge_in.pre_roll_ms / 1000) / 2 * RATE)
    sentence = heard[s0 - pre : s1]
    c.fence()
    assert any(o.get("playback") is True for o in c.opens[1:]), "no playback stream was opened"
    sent = sent_since(c, mark)
    hits = occurrences(sent, sentence)
    assert len(hits) == 1, f"the sentence reached the service {len(hits)} times"
    assert rig.calls == []  # no prepare, no stop, no interrupt
    assert rig.low(), "the robot's voice is not lowered while the sentence streams"
    snap = rig.bi.snapshot()
    stats = snap["barge_ins"]
    assert stats["local_cuts"] == 0 and stats["false"] == {"robot": 0, "server": 0}
    assert stats["released_unconfirmed"] == 0
    assert any(v == 1 for k, v in stats.items() if "stream" in k or "service" in k)
    text = json.dumps(snap, default=str) + repr(rig.bi) + repr(c.r.listener)
    assert WORDS not in text and LOCAL not in text


def test_the_end_of_the_speaking_window_and_confirm_ms_do_not_cut_or_restart_the_stream(convs):  # noqa: F811
    rig, mark = open_over_reply(conv=convs)
    c = rig.c
    confirm_s = rig.cfg.voice.barge_in.duck.confirm_ms / 1000
    rig.speak(2.2)
    c.r.feed(silence(0.5))
    s0 = c.fed_samples()
    c.r.feed(noise(1.8, seed=12))  # the reply falls silent in the middle of the sentence
    rig.robot_ends()
    c.r.feed(noise(confirm_s + 1.0, seed=13))  # past confirm_ms from the cut-off point
    s1 = c.fed_samples()
    c.r.feed(silence(0.3))
    c.pump()
    heard = np.frombuffer(to_int16(np.concatenate(c.fed)), "<i2")
    sentence = heard[s0:s1]
    sent = sent_since(c, mark)
    assert len(occurrences(sent, sentence)) == 1
    assert len([o for o in c.opens[1:] if o.get("playback") is True]) == 1  # not restarted
    assert rig.calls == []
    assert rig.bi.snapshot()["barge_ins"]["released_unconfirmed"] == 0


def test_a_segment_that_fails_the_gates_sends_nothing_and_does_not_cut_the_robot(convs):  # noqa: F811
    rig, mark = open_over_reply(conv=convs)
    c = rig.c
    c.look.bearing = OFF_FACE_RAD  # nobody looks at the robot
    rig.speak(8.0)
    c.r.feed(silence(0.5))
    c.r.feed(noise(3.0, seed=14))
    c.pump()
    assert not any(np.any(p) for p in c.route.pcm[mark:]), "microphone sound left"
    assert len(c.opens) == 1
    assert rig.calls == []
    c.r.feed(noise(3.0, seed=15))  # the same person talks on in the same speaking window
    assert rig.calls == [] and len(c.opens) == 1
    rig.robot_ends()
    c.r.feed(silence(1.0))
    c.pump()
    assert not rig.low(0.3), "the voice did not return to full gain"
    assert rig.calls == []
    assert not any(np.any(p) for p in c.route.pcm[mark:])


@pytest.mark.parametrize(
    ("failed", "pause_s"), [(1, 1.0), (1, 5.0), (2, 1.0)], ids=["once", "long_pause", "twice"]
)
def test_a_person_who_looks_interrupts_after_failed_talk(convs, failed, pause_s):  # noqa: F811
    """Somebody who does not look at the robot (or a television) talks over the reply first:
    that talk sends nothing and does not cut the robot, and after a pause that ends it a person
    who looks at the robot says a sentence that goes to the service whole, once, first words
    included, all in one reply."""
    rig, mark = open_over_reply(conv=convs)
    c = rig.c
    rig.speak()
    c.r.feed(silence(0.5))
    talks = []
    for i in range(failed):
        c.look.bearing = OFF_FACE_RAD  # nobody looks at the robot
        f0 = c.fed_samples()
        c.r.feed(noise(2.0, seed=20 + i))
        talks.append(f0)
        c.r.feed(silence(pause_s))
    c.look.bearing = FACE_RAD  # a person who looks at the robot
    s0 = c.fed_samples()
    c.r.feed(noise(2.5, seed=30))
    s1 = c.fed_samples()
    c.r.feed(silence(0.3))
    c.pump()
    heard = np.frombuffer(to_int16(np.concatenate(c.fed)), "<i2")
    pre = round(min(c.pre_roll_s, rig.cfg.voice.barge_in.pre_roll_ms / 1000) / 2 * RATE)
    sentence = heard[s0 - pre : s1]
    sent = sent_since(c, mark)
    assert len([o for o in c.opens[1:] if o.get("playback") is True]) == 1
    hits = occurrences(sent, sentence)
    assert len(hits) == 1, f"the sentence reached the service {len(hits)} times"
    for f0 in talks:  # nothing of the failed talk left
        piece = heard[f0 + RATE // 2 : f0 + RATE // 2 + RATE // 10]
        assert occurrences(sent, piece) == []
    assert rig.calls == []  # never cut: no prepare, no stop, no interrupt
    assert rig.low(), "the robot's voice is not lowered while the sentence streams"
    stats = rig.bi.snapshot()["barge_ins"]
    assert stats["service_withheld"] == failed
    assert stats["local_cuts"] == 0 and stats["false"] == {"robot": 0, "server": 0}
    assert c.r.speech.until() > c.r.now  # the reply still plays: the service decides


def test_the_voice_stays_low_for_the_whole_segment_and_returns_with_no_service_event(convs):  # noqa: F811
    rig, mark = open_over_reply(conv=convs)
    c = rig.c
    cap = rig.cfg.voice.barge_in.duck.max_episode_s
    rig.speak(30.0)
    c.r.feed(silence(0.5))
    c.r.feed(noise(cap + 2.0, seed=16))  # longer than duck.max_episode_s
    assert rig.low(), "the voice came back while the segment was in progress"
    assert rig.calls == []
    c.r.feed(silence(1.0))  # the person stops: a murmur, nothing the service says
    c.pump()
    assert not rig.low(0.3), "the voice stays low after the segment ended"
    assert rig.calls == []


def test_not_for_me_gives_no_cue_and_the_reply_plays_on_at_full_gain(convs):  # noqa: F811
    rig, mark = open_over_reply(conv=convs)
    c = rig.c
    cues = len(c.cues)
    rig.speak(30.0)
    c.r.feed(silence(0.5))
    c.r.feed(noise(2.0, seed=17))
    c.r.feed(silence(1.0))
    c.pump()
    assert any(o.get("playback") is True for o in c.opens[1:])
    c.not_for_me()
    c.pump()
    assert not [x for pair in c.cues[cues:] for x in pair if x in NOT_FAILED]
    assert rig.calls == []
    assert not rig.low(0.3)
    assert c.r.speech.until() > c.r.now  # the reply is still playing
