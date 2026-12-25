"""Barge-in: the user speaks over the robot's voice (SPEC 8 stage 8; 7A stop keyword; 13).

The listener drops every microphone chunk while the robot speaks and hands it to
:meth:`BargeIn.on_chunk`. A frame counts as the user's speech when a *second* Silero VAD
(its recurrent state is not shared with the listener's) scores it at or above
``voice.barge_in.threshold`` **and** it is not the robot's own voice coming back through the
microphone. That second test is the residual-echo guard for robots without hardware AEC (the
Wireless has XMOS AEC): the speaker keeps a short reference of what it played with the stamp each
piece starts to play (:class:`PlaybackReference`), and the last ``echo_window_ms`` of microphone
audio is compared with it, lag searched up to ``echo_max_lag_ms``, by normalised
cross-correlation (FFT). Above ``echo_corr_max`` it is echo. User speech mixed with echo
correlates less the louder it is, so a user quieter than the echo is not heard (documented limit).

A second, faster path covers words that start with a fricative (English "stop": a ~130 ms /s/ that
Silero scores at 0.35 to 0.9 until the vowel). ``onset_min_speech_ms`` of frames that are
fricative-like (``onset_hf_min_ratio`` of the energy above ``onset_hf_cutoff_hz``), scored at or
above ``onset_threshold``, louder than ``onset_min_level_db`` and correlated under
``onset_echo_corr_max`` with the played audio, both in the full band and in the band above the
cutoff (where a user's /s/ is not hidden by the robot's low-frequency voice), cut the robot off
too; frames the main path accepts count as well, under the same stricter guard. The onset is
the first of those frames, so the 200 ms of SPEC 13 count from the first sound.
``onset_echo_frames`` counts the frames this guard dropped.

After ``min_speech_ms`` of such frames the robot is cut off: ``stop`` (the speech output: sink
flushed, the speaking gate reset), ``interrupt`` (the conversation cancels the LLM stream and
trims its history to what was heard) and ``resume`` (the listener restarts on the audio from
shortly before the onset, so the first words are kept). Before the stop, ``prepare`` tells the
conversation to say nothing more. The onset-to-stop latency is measured (SPEC 13: 200 ms) from
the first speech frame to the moment ``stop()`` returned, on the audio clock; it does not include
the microphone's capture latency or the SDK's ``clear_player`` latency, which only the robot can
tell. It shows in :meth:`BargeIn.snapshot` with ``keyword_seconds``, the audio fed to the keyword
recognizer (a CPU proxy).

The stop keyword path (SPEC 7A: always active): frames the VAD scores at the looser
``keyword_threshold`` and that pass the looser ``keyword_echo_corr_max`` are fed to the listener's
idle recognizer, and a ``stop`` phrase in its partials stops the robot (and emits
``speech.keyword.stop``) even when the barge-in threshold is never met. The recognizer is the
listener's, because only one runs at a time (cm4 budget), but it is *run* by a
:class:`~roboemot.voice.keyword_worker.KeywordWorker` thread (``keyword_background``): building
it and digesting the ring take 100 to 300 ms, which on the listener thread delayed the speech
path's cut-off. The listener thread only submits frames and polls for a hit, and still performs
every cut-off itself, so the barge-in state has a single thread. It hands the recognizer back
(``reset``) before the listener restarts on the barge-in audio.

Ducking (SPEC 8 stage 8): a frame that starts or continues a run towards the cut-off (the main or
the onset path, after the echo guard) is a *candidate*. The first one opens a duck episode on
:class:`~roboemot.voice.duck.DuckGain` (``duck``): the robot's voice drops to
``voice.barge_in.duck.gain`` for the audio not yet handed to the player. The episode stays open
while candidates continue; ``release_ms`` of non-candidate frames close it (released, the voice
ramps back up from there), a cut-off ends it as cut (the keyword stop too: a stop heard during an
episode counts ``duck.cut``), and the end of the robot's speech ends it as released and clears
the gain. A gap in the microphone audio ramps the voice back up but keeps the episode: candidates
after it reopen the gain and the episode is counted once. The cut-off rules are unchanged:
ducking never stops or flushes anything, and the 200 ms of SPEC 13 still count from the first
speech frame. If the frames stop with an episode open, the gain closes on its own
``max_episode_s`` after the last candidate (``capped``), and a new answer clears it. The snapshot
counts episodes, their durations (frame-stamp clock) and the audio
already handed to the player beyond the moment each started (``handed_at_start_*_ms``): it was
out of the duck's reach and plays at full gain.

Trigger records (SPEC 8, 12A): each candidate episode (it opens and closes with the duck
episode above, and is kept when ducking is off) leaves one record in a ring of
``recent_triggers``, shown as ``bargein.recent``: the path that fired (``vad``, ``onset``) and the
one that confirmed the cut (``vad``, ``onset``, ``keyword``; a keyword stop with no episode open
gets a record of its own) and the outcome (``open``, ``cut``, ``released``). The first candidate
frame gives cheap values only: level, the onset test's own high-band share, VAD score, echo
correlation, speaking time, listener lag and a raw ``MotionProbe`` sample. The close fills the
rest: the motion derived from that sample (per-group commanded and measured speed, external
control, a reflex, ``moving``), the robot's own audio in the echo reference over the episode, the
face offset at its start, the peak VAD score and the candidate audio. A cut is recorded after
``interrupt``, ``reset`` and the hand-off, and every recording step runs guarded: a failure is
counted (``record_errors``) and never changes or delays a decision. ``cuts_by_path`` counts cuts
per confirming path. Numbers, short labels and two group-to-speed maps only. Each record that
closes also publishes a ``bargein`` decision event (``roboemot.diag``, SPEC 12A) with its outcome
(``cut``, ``released``) and its main fields, for the Live tab.

A sound of the robot's own that is not speech (a self-soothing hum, SPEC 7B) is not the robot's
voice: when only such sounds play, a speech cut-off (the ``vad`` or ``onset`` path) calls
``cut_own`` instead (``bind``), which cuts them, and skips ``prepare`` and ``interrupt``: there is
no answer to cancel or trim. The listener still restarts on the user's audio, and the cut is
counted ``own_sound_cuts`` (not ``triggers``); its record and decision event have the outcome
``cut_own``, so the Live tab does not show the person cutting the robot off. The stop keyword
cuts the robot as always. With
barge-in off (``enabled``) speech over such a sound does not cut it.

Server turns (S2, SPEC 8, Barge-in with server turns): with ``playback`` bound (the listener's
``stream_playback``) a speech cut-off point (``vad`` or ``onset``, after the echo guard and the
own-sound check) is handed to the server instead: the speech from its onset streams over the
robot's voice and the duck stays down, held until the server's VAD confirms it (``confirm``,
any thread, taken on this one at the next chunk: ``prepare``, ``stop``, ``interrupt``, no
``resume``) or ``duck.confirm_ms`` passes (released: the voice comes back and ``end_playback``
ends the stream, a false barge-in). A refused stream is cut off locally as before, and so is a
person still talking after a release in the same speaking window. The stop keyword cuts
locally at any time. ``barge_ins`` in the snapshot counts the paths of both modes alike.

The voice service's open conversation (step 9c, SPEC 8, Voice service conversation): there
``playback`` answers with the listener's segment handle instead of True. The speech then goes
to the service as a segment of the conversation and the robot is not cut (no ``prepare``,
``stop`` or ``interrupt``; the service decides about the reply): no confirmation is waited for,
``duck.confirm_ms`` does not apply, and the duck stays down for the whole segment (past
``max_episode_s``) until the handle says it is ``over``, whatever the service decides. One the
conversation's checks ``withheld`` (nobody looks at the robot) sends nothing: the voice comes
back at once and that talk never cuts the robot while it goes on. A pause of
``voice.vad.end_silence_ms`` (the one that ends the listener's segment) ends it: new speech over
the reply is a new segment, with its own onset, ``sustain_ms`` and checks, any number of times
in one reply (the robot cannot tell who talks, so a talk that failed must not block a person
who looks at the robot later). The stop keyword
cuts at any time and ends the segment's stream. ``barge_ins`` counts them as
``service_streams`` and ``service_withheld``, never as cuts or false barge-ins. A refusal (the
conversation closed, no session, no budget) cuts locally as before.

Sustain (owner decision 2026-11-09): a short phrase over the robot must not end its answer. The
cut-off point above only starts a hold: the voice stays ducked, and the robot is cut off once
``sustain_ms`` passed since the speech onset with no pause of ``sustain_gap_ms`` in it. A longer
pause releases the hold and the answer plays on at full gain. If the answer ends during a hold,
the listener restarts on the audio from the onset, so the first words are kept. The stop keyword
and a cut of the robot's own sounds do not wait.

Audio and text are never logged or published.
"""

from __future__ import annotations

import collections
import logging
import math
import threading
import time
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np

from ..config.schema import RoboEmotConfig
from ..diag import EventSink, no_events
from ..motion.state import MotionProbe, MotionSample
from .asr import ASRBackend
from .duck import DuckGain
from .fastpath import Emit, LatencyStats
from .keyword_worker import KeywordWorker
from .keywords import KeywordSpotter
from .vad import VADBackend

log = logging.getLogger(__name__)
MS_PER_S = 1000.0
# Mean-square level below which audio counts as silence for the echo check (about -80 dBFS).
SILENT_POWER = 1e-8
# The odd prime factors an FFT length may have besides 2 (NumPy's fast radices).
FFT_RADIX_3 = 3
FFT_RADIX_5 = 5
# Decibels per decade of power, and the floor that keeps log10 finite on a silent frame.
DB_PER_DECADE = 10.0
LOG_FLOOR = 1e-12
# Float slack when comparing frame stamps with the pre-roll boundary.
EDGE_S = 1e-9
# Trigger records: decimals kept per value, and the longest label (a manifest group name).
DIGITS = 3
LABEL_MAX = 24
PATHS = ("vad", "onset", "keyword")  # local paths; the server's confirmations: barge_ins (S2)
SERVER_COUNTS = (
    "playback_streams",  # a cut-off point handed to the server: a stream over the robot
    "playback_refused",  # ... refused (consent, budget, gates, a turn): cut locally instead
    "server_confirmed",  # the server's speech_started stopped the robot
    "server_confirmed_late",  # ... after the release: the server had cancelled its answer
    "released_unconfirmed",  # no confirmation within confirm_ms: voice back, stream ended
    "ended_by_speech_end",  # the robot's answer ended first: the stream goes on as any
    "confirms_idle",  # a confirmation with no barge-in waiting (nothing playing)
    # the voice service's open conversation (step 9c): a cut-off point handed to it as a
    # segment over the reply (the robot not cut, the service decides), and those of them its
    # checks withheld (nothing sent, the robot plays on): neither a cut nor a false barge-in
    "service_streams",
    "service_withheld",
)
# the record's fields the Live tab's decision event carries
EVENT_FIELDS = (
    "fired",
    "confirmed",
    "released_by",
    "level_db",
    "vad_peak",
    "echo_corr",
    "robot_playing",
    "moving",
    "speech_ms",
)
MOTION_FIELDS = (
    "moving",
    "external",
    "reflex",
    "commanded_dps",
    "measured_dps",
    "motion_offset_ms",
)
# Face offset lookup: radians from the sound direction to the nearest face at a stamp, or None.
FaceOffset = Callable[[float], float | None]


class PlaybackSegment:
    """A segment over the robot's reply that the voice service's open conversation took
    (the listener's ``stream_playback`` answer there, truthy): ``withheld`` once it failed
    ``CONVERSATION_GATES`` (nothing goes, the robot plays on), ``over`` once it ended, was cut
    or released. Written by the listener thread, read by the barge-in on the same thread."""

    __slots__ = ("over", "withheld")

    def __init__(self) -> None:
        self.over = False
        self.withheld = False

    def __bool__(self) -> bool:
        return True

    def __repr__(self) -> str:
        return f"PlaybackSegment(over={self.over}, withheld={self.withheld})"


class VoiceChunkLike(Protocol):
    samples: np.ndarray
    rate_hz: int
    stamp: float
    gap: bool


class PlaybackReference:
    """The last seconds of played audio at ``rate_hz`` with the monotonic stamp each piece
    starts to play. Written by the speaker, read by the echo check; thread-safe."""

    def __init__(self, rate_hz: int, keep_s: float) -> None:
        self.rate_hz = rate_hz
        self._keep_s = keep_s
        self._lock = threading.Lock()
        self._pieces: collections.deque[tuple[float, np.ndarray]] = collections.deque()

    def set_keep_s(self, keep_s: float) -> None:
        with self._lock:
            self._keep_s = keep_s

    def add(self, start: float, samples: np.ndarray) -> None:
        """A piece of mono float32 ``samples`` (at ``rate_hz``) that starts playing at ``start``."""
        if samples.size == 0:
            return
        with self._lock:
            self._pieces.append((start, samples.astype(np.float32, copy=True)))
            horizon = start + samples.size / self.rate_hz - self._keep_s
            while self._pieces and self._end(self._pieces[0]) < horizon:
                self._pieces.popleft()

    def _end(self, piece: tuple[float, np.ndarray]) -> float:
        return piece[0] + piece[1].size / self.rate_hz

    def truncate(self, at: float) -> None:
        """The speaker was flushed at ``at``: what was queued to play after it never will."""
        with self._lock:
            kept: collections.deque[tuple[float, np.ndarray]] = collections.deque()
            for start, samples in self._pieces:
                if start >= at:
                    continue
                keep = math.floor((at - start) * self.rate_hz)
                kept.append((start, samples[: max(0, keep)]))
            self._pieces = kept

    def window(self, t0: float, t1: float) -> np.ndarray:
        """The audio that played during ``[t0, t1)`` (zeros where nothing did)."""
        n = max(0, round((t1 - t0) * self.rate_hz))
        out = np.zeros(n, np.float32)
        with self._lock:
            for start, samples in self._pieces:
                lo = round((start - t0) * self.rate_hz)
                a, b = max(lo, 0), min(lo + samples.size, n)
                if b > a:
                    out[a:b] = samples[a - lo : b - lo]
        return out


def fft_size(n: int) -> int:
    """The smallest length of at least ``n`` whose only prime factors are 2, 3 and 5. NumPy's
    FFT is fast on such lengths, and the next one is often far below the next power of two
    (9000 against 16384 for the default echo window), which cuts the work per correlation
    without scipy's ``next_fast_len`` (scipy is not a core dependency)."""
    best = 1 << max(0, n - 1).bit_length()
    fives = 1
    while fives < best:
        odd = fives  # 3^b * 5^c; the smallest power of two that lifts it to n completes it
        while odd < best:
            best = min(best, odd << (-(-n // odd) - 1).bit_length())
            odd *= FFT_RADIX_3
        fives *= FFT_RADIX_5
    return best


def echo_correlation(mic: np.ndarray, ref: np.ndarray) -> float:
    """Highest absolute normalised cross-correlation of ``mic`` with any ``mic.size`` long
    stretch of ``ref`` (which is the longer: the extra length is the lag searched). 0 when
    either is silent. Computed with FFTs, so a few hundred microseconds for the defaults."""
    n, m = mic.size, ref.size
    if n == 0 or m < n:
        return 0.0
    mic = mic.astype(np.float64) - float(np.mean(mic))
    ref = ref.astype(np.float64) - float(np.mean(ref))
    e_mic = float(np.dot(mic, mic))
    if e_mic / n < SILENT_POWER:
        return 0.0
    size = fft_size(m + n - 1)
    cross = np.fft.irfft(np.fft.rfft(ref, size) * np.conj(np.fft.rfft(mic, size)), size)[
        : m - n + 1
    ]
    cum = np.concatenate([[0.0], np.cumsum(ref * ref)])
    e_ref = cum[n:] - cum[: m - n + 1]
    ok = e_ref / n >= SILENT_POWER
    if not ok.any():
        return 0.0
    ncc = np.abs(cross[ok]) / np.sqrt(e_mic * e_ref[ok])
    return float(min(1.0, ncc.max()))


class _Session:
    """A keyword recognizer run: started at the first candidate frame."""

    def __init__(self, started: float) -> None:
        self.started = started
        self.last_candidate = started


class _Await:
    """A barge-in handed to the server (S2): the onset of the speech (frame stamps) and the
    cut-off point it reached, from which ``duck.confirm_ms`` runs."""

    def __init__(self, onset: float, detected: float) -> None:
        self.onset = onset
        self.detected = detected


class BargeIn:
    """See the module docstring. Built before the speech output and the conversation exist;
    ``bind`` hands it the three actions (and it ignores chunks until then)."""

    def __init__(
        self,
        cfg: RoboEmotConfig,
        vad: VADBackend,
        asr: ASRBackend,
        reference: PlaybackReference | None,
        *,
        language: Callable[[], str],
        emit: Emit | None = None,
        clock: Callable[[], float] = time.monotonic,
        keyword_background: bool = False,
        motion: MotionProbe | None = None,
        face_offset: FaceOffset | None = None,
    ) -> None:
        self._vad, self._asr, self._reference = vad, asr, reference
        self._language, self._emit, self._clock = language, emit, clock
        self._rate = vad.rate_hz
        self._size = vad.frame_samples
        self._frame_s = self._size / self._rate
        self._stop: Callable[[], None] | None = None
        self._interrupt: Callable[[], Any] = lambda: None
        self._resume: Callable[[np.ndarray, float], None] | None = None
        self._prepare: Callable[[], Any] = lambda: None
        self._cut_own: Callable[[], bool] = lambda: False
        # server turns (S2): the stream over the robot's speech, its release, the mode
        self._playback: Callable[[np.ndarray, float], Any] | None = None
        self._end_playback: Callable[[], None] = lambda: None
        self._server_mode: Callable[[], bool] = lambda: False
        self._await: _Await | None = None  # a barge-in waiting for the server's confirmation
        self._released_here = False  # one was released in this speaking window
        # the voice service's open conversation took the cut-off point: its segment (the
        # listener's handle, ``over``/``withheld``), and whether its checks withheld one whose
        # talk goes on (it does not cut the robot until a pause ends it; ``_spared_last``: the
        # end of its last speech frame)
        self._segment: PlaybackSegment | None = None
        self._spared_here = False
        self._spared_last = 0.0
        self._confirm_lock = threading.Lock()  # leaf: the client thread sets, this one takes
        self._confirmed_flag = False
        self._confirmed_job: Any = None
        self._playback_job: Callable[[], Any] = lambda: None
        self._server = dict.fromkeys(SERVER_COUNTS, 0)
        self._false = {"robot": 0, "server": 0}  # episodes released with no stop, by mode
        self._episode_mode = "robot"
        # each stop of the robot's voice, (turn mode, onset to stop in s), for the realtime
        # route's report of both modes side by side (SPEC 13; ``bind``)
        self.on_stop: Callable[[str, float], None] = lambda mode, seconds: None
        self._mode_error_logged = False
        self.duck = DuckGain(cfg.voice.barge_in.duck)
        self._duck_start: float | None = None  # frame stamp of the episode's first candidate
        self._duck_quiet = 0
        self._last_end = 0.0  # end stamp of the last frame seen
        self._duck_counts = {"started": 0, "released": 0, "cut": 0}
        self._sustain = {"held": 0, "released": 0, "ended_by_speech_end": 0}
        self._held_onset: float | None = None  # a hold in progress: the speech onset (sustain)
        self._held_last = 0.0
        self._held_path = ""
        self._duck_ms: dict[str, float | None] = {
            "last_ms": None,
            "max_ms": None,
            "handed_at_start_last_ms": None,
            "handed_at_start_max_ms": None,
        }
        self.stats = LatencyStats()
        self._counts = {
            "triggers": 0,
            "keyword_triggers": 0,
            "echo_frames": 0,
            "onset_echo_frames": 0,
            "errors": 0,
            "record_errors": 0,
            "own_sound_cuts": 0,
        }
        self._keyword_s = 0.0  # audio fed to the keyword recognizer, a CPU proxy for the cm4
        self._last_corr: float | None = None
        self._lang = ""
        self._deaf_until = -math.inf
        self._session: _Session | None = None
        self._errors_seen = 0
        self._motion, self._face_offset = motion, face_offset
        self._recent_lock = threading.Lock()  # leaf: the report reads the ring from its thread
        self._recent: collections.deque[dict[str, Any]] = collections.deque(
            maxlen=cfg.voice.barge_in.recent_triggers
        )
        self._rec: dict[str, Any] | None = None  # the open trigger record
        self._rec_quiet = 0
        self._speaking_since: float | None = None  # first chunk stamp of this speaking window
        self._cuts_by_path = dict.fromkeys(PATHS, 0)
        self.events: EventSink = no_events  # the Live tab's decision events (wired at start)
        self._record_errors_seen: set[str] = set()
        self._hf: float | None = None
        self._worker = KeywordWorker(
            asr,
            lambda text, lang: "stop" in self._spotter.spot(text, lang),
            self._frame_s,
            background=keyword_background,
        )
        self.apply_config(cfg)
        self.reset()

    def close(self) -> None:
        """Stop the keyword worker thread and hand the recognizer back. Call it once the
        listener thread has stopped (``voice_close`` runs after ``listener.stop``): it writes the
        barge-in state from the caller's thread."""
        self._worker.close()

    def handback_asr(self) -> None:
        """Take the recognizer back from the keyword worker: drop the session and wait for the
        frame the worker has in hand. The listener calls it before it resets or restarts the
        shared ASR (a gap, an error, a new utterance), so the two threads never use it at once."""
        self._end_session(block=True)

    def apply_config(self, cfg: RoboEmotConfig) -> None:
        """Hot reload: thresholds, windows and the keyword lists."""
        b = cfg.voice.barge_in
        self._b = b
        # barge-in off while a barge-in waits for the server: its stream ends at the next chunk
        # (on the listener thread, which owns the stream; S2)
        self._release_pending = not b.enabled
        self._tail_s = cfg.voice.echo_tail_ms / MS_PER_S
        # Only the stop keyword is used here: no name, so no name phrases to build or check.
        self._spotter = KeywordSpotter(cfg.voice.keywords, None)
        frame_ms = self._frame_s * MS_PER_S
        self._min_frames = max(1, math.ceil(b.min_speech_ms / frame_ms))
        self._onset_frames = max(1, math.ceil(b.onset_min_speech_ms / frame_ms))
        self._echo_frames = max(1, math.ceil(b.echo_window_ms / frame_ms))
        self._pre_frames = math.ceil(b.pre_roll_ms / frame_ms)
        self._release_frames = max(1, math.ceil(b.duck.release_ms / frame_ms))
        self._sustain_s = b.sustain_ms / MS_PER_S
        self._sustain_gap_s = b.sustain_gap_ms / MS_PER_S
        # the pause that ends a withheld segment's talk: the one that ends the listener's segment
        self._spared_gap_s = cfg.voice.vad.end_silence_ms / MS_PER_S
        self._confirm_s = b.duck.confirm_ms / MS_PER_S
        self.duck.apply_config(b.duck)  # built in __init__ before the first apply_config
        cut_frames = max(self._min_frames, self._onset_frames, math.ceil(b.sustain_ms / frame_ms))
        ring = max(self._pre_frames + cut_frames, self._echo_frames) + 1
        self._ring_len = ring  # applied on the listener thread, which owns the ring
        if not hasattr(self, "_ring"):
            self._ring: collections.deque[tuple[float, np.ndarray]] = collections.deque(maxlen=ring)
        if self._reference is not None:
            self._reference.set_keep_s(b.echo_reference_s)
        with self._recent_lock:
            if self._recent.maxlen != b.recent_triggers:
                self._recent = collections.deque(self._recent, maxlen=b.recent_triggers)

    def bind(
        self,
        stop: Callable[[], None],
        interrupt: Callable[[], Any],
        resume: Callable[[np.ndarray, float], None] | None = None,
        prepare: Callable[[], Any] | None = None,
        cut_own: Callable[[], bool] | None = None,
        *,
        playback: Callable[[np.ndarray, float], Any] | None = None,
        end_playback: Callable[[], None] | None = None,
        server_mode: Callable[[], bool] | None = None,
        playback_job: Callable[[], Any] | None = None,
        on_stop: Callable[[str, float], None] | None = None,
    ) -> None:
        """Connect the actions: ``stop`` the speech output, ``interrupt`` the conversation,
        ``resume`` the listener on the barge-in audio. ``prepare`` runs before ``stop``: it
        tells the conversation to say nothing more, so a sentence queued between the stop and
        ``interrupt`` cannot play. ``cut_own`` cuts the robot's own sounds when nothing but
        sounds that are not speech plays, and says whether it did (module docstring). With
        server turns (S2): ``playback(audio, start)`` hands a cut-off point to the server
        instead (the listener streams the speech over the robot; False: refused, cut
        locally; the voice service's conversation answers with its segment handle, module
        docstring), ``end_playback`` ends that stream at the release, ``server_mode`` says
        which mode the counters of an episode belong to. ``on_stop(mode, seconds)`` hears each
        stop of the robot's voice (the realtime route's report by turn mode, SPEC 13)."""
        self._stop, self._interrupt, self._resume = stop, interrupt, resume
        self._prepare = prepare or (lambda: None)
        self._cut_own = cut_own or (lambda: False)
        self._playback = playback
        self._end_playback = end_playback or (lambda: None)
        self._server_mode = server_mode or (lambda: False)
        self._playback_job: Callable[[], Any] = playback_job or (lambda: None)
        self.on_stop = on_stop or (lambda mode, seconds: None)

    def confirm(self, job: Any = None) -> None:
        """The server's VAD started speech of the stream a barge-in opened (S2; any thread):
        the listener thread stops the robot at its next chunk, so every cut-off stays on one
        thread (``_poll_confirm``). ``job``: that stream's, checked against the one the
        listener opened for this barge-in (``playback_job``)."""
        with self._confirm_lock:
            self._confirmed_flag = True
            self._confirmed_job = job

    @property
    def bound(self) -> bool:
        """Whether ``bind`` has connected the actions; chunks are ignored until then."""
        return self._stop is not None

    def reset(self, *, gap: bool = False) -> None:
        """Forget the stretch in progress (the robot stopped speaking, or the audio has a
        ``gap``). The robot stopped: a duck in progress ends as released and the gain is
        cleared (full gain for the next answer). A gap: the voice ramps back up from the last
        frame seen, but the episode goes on (one count; later candidates reopen the gain)."""
        if gap:
            self.duck.release(self._last_end)
        else:
            if self._await is not None:  # the answer ended first: the stream goes on (S2)
                self._await = None
                self._server["ended_by_speech_end"] += 1
            self._segment = None  # a conversation's segment goes on as any of it
            self._released_here = self._spared_here = False
            with self._confirm_lock:  # a confirmation from this window is over with it
                self._confirmed_flag, self._confirmed_job = False, None
            self._end_duck("released", self._last_end)
            self.duck.clear()
            self._safe(self._close_record, "released", None, self._last_end, "speech_end")
            self._speaking_since = None
        heard = None if gap or self._held_onset is None else self._audio_from(self._held_onset)
        if heard is not None:
            self._sustain["ended_by_speech_end"] += 1
        self._held_onset = None
        self.handback_asr()
        self._vad.reset()
        self._ring.clear()
        self._pending = np.empty(0, dtype=np.float32)
        self._pending_stamp = 0.0
        self._run = 0
        self._onset = 0.0
        self._weak_run = 0
        self._weak_onset = 0.0
        if heard is not None and self._resume is not None:
            self._resume(*heard)

    def snapshot(self) -> dict[str, Any]:
        """Counters and latencies (ms) for the debug report; no audio, no text."""
        return {
            "enabled": self._b.enabled,
            "bound": self.bound,
            "keyword_enabled": self._b.keyword_enabled,
            **{**self._counts, "errors": self._counts["errors"] + self._worker.errors},
            "keyword_seconds": self._keyword_s,
            "last_echo_corr": self._last_corr,
            "latency": self.stats.snapshot(),
            "duck": {**self._duck_counts, "capped": self.duck.capped, **self._duck_ms},
            "cuts_by_path": dict(self._cuts_by_path),
            "barge_ins": self._barge_ins(),
            "sustain": dict(self._sustain),
            "recent": self.recent(),
        }

    def _barge_ins(self) -> dict[str, Any]:
        """Barge-ins by path, the same in both turn modes so QA can compare them (S2): local
        cuts (the VAD, onset or stop keyword path), the server's confirmations, releases, and
        false barge-ins by the mode at the episode's start (an episode that ended with no stop:
        released after ``duck.release_ms`` of quiet, or unconfirmed in ``duck.confirm_ms``)."""
        local = self._counts["triggers"] + self._counts["keyword_triggers"]
        return {"local_cuts": local, **self._server, "false": dict(self._false)}

    def recent(self) -> list[dict[str, Any]]:
        """The trigger records, oldest first, with ``ago_s`` (since the episode's last frame)
        instead of the internal stamp. Scalars and short labels only."""
        now = self._clock()
        with self._recent_lock:
            rows = [dict(r) for r in self._recent]
        for row in rows:
            row.pop("_start", None)
            row.pop("_sample", None)
            row["ago_s"] = round(now - row.pop("_end"), DIGITS)
        return rows

    # ----------------------------------------------------------------- chunks

    def on_chunk(self, chunk: VoiceChunkLike) -> None:
        """One microphone chunk heard while the robot speaks (the listener's hook)."""
        b = self._b
        waiting = self._await
        if waiting is not None and (
            self._release_pending or chunk.stamp - waiting.detected >= self._confirm_s
        ):  # before any early return: the stream's egress bound never depends on frames (S2)
            self._release_await(chunk.stamp)
        self._poll_segment(self._last_end)  # the conversation's segment ended: voice back up
        if self._stop is None or not (b.enabled or b.keyword_enabled):
            return
        if chunk.rate_hz != self._rate:
            self._counts["errors"] += 1
            return
        n = chunk.samples.size
        start = chunk.stamp - n / self._rate
        if chunk.gap:
            self.reset(gap=True)
        if self._ring.maxlen != self._ring_len:  # a hot reload changed the windows
            self._ring = collections.deque(self._ring, maxlen=self._ring_len)
        if self._poll_confirm():
            return
        if self._session is not None and b.keyword_enabled and self._poll_keyword():
            return
        if start < self._deaf_until:  # the cut-off just happened: this is its echo tail
            return
        if self._speaking_since is None:
            self._speaking_since = start
        if self._pending.size == 0:
            self._pending_stamp = start
        buf = (
            np.concatenate([self._pending, chunk.samples]) if self._pending.size else chunk.samples
        )
        pos = 0
        while buf.size - pos >= self._size:
            frame = buf[pos : pos + self._size]
            stamp = self._pending_stamp + pos / self._rate
            pos += self._size
            if self._frame(frame, stamp, buf[pos:]):
                return
        self._pending_stamp += pos / self._rate
        self._pending = buf[pos:].copy()

    def _frame(self, frame: np.ndarray, stamp: float, rest: np.ndarray) -> bool:
        """Advance by one frame; True when it triggered (the rest of the chunk is dropped)."""
        b = self._b
        waiting = self._await
        if waiting is not None and stamp + self._frame_s - waiting.detected >= self._confirm_s:
            self._release_await(stamp + self._frame_s)
        prob = self._vad.speech_prob(frame)
        self._ring.append((stamp, frame))
        speech = b.enabled and prob >= b.threshold
        self._hf = None  # the onset test's high-band share, kept for the trigger record
        fricative = b.enabled and b.onset_enabled and self._fricative(frame, prob)
        candidate = b.keyword_enabled and prob >= b.keyword_threshold
        corr = self._echo(stamp + self._frame_s) if (speech or fricative or candidate) else 0.0
        if speech and corr >= b.echo_corr_max:
            speech = False
            self._counts["echo_frames"] += 1
        # The onset path counts a frame that passed the main path (and then under the stricter
        # onset_echo_corr_max: a frame at threshold or more with corr in [onset_echo_corr_max,
        # echo_corr_max) counts on the main path only), or a fricative-like one.
        weak = b.enabled and b.onset_enabled and speech and corr < b.onset_echo_corr_max
        if fricative:
            weak = not self._fricative_is_echo(frame, corr, stamp + self._frame_s)
        elif speech and b.onset_enabled and not weak:
            self._counts["onset_echo_frames"] += 1
        candidate = candidate and corr < b.keyword_echo_corr_max
        end = stamp + self._frame_s
        if self._spared_here:  # the conversation withheld this talk's segment: no duck, no cut
            if speech or weak:
                self._spared_last = end
            elif end - self._spared_last >= self._spared_gap_s:
                self._spared_here = False  # a pause ended that talk: new speech, a new segment
            speech = weak = False
        quiet = not (speech or weak)
        if self._held_onset is not None and quiet and end - self._held_last >= self._sustain_gap_s:
            self._held_onset = None  # the pause ended the hold: the answer plays on
            self._sustain["released"] += 1
        self._duck_frame(speech or weak or self._held_onset is not None, end)
        self._safe(self._record_frame, frame, prob, corr, speech, weak, stamp + self._frame_s)
        if self._await is not None or self._segment is not None:
            speech = weak = False  # handed to the server: no second cut-off point (S2, 9c)
        if self._held_onset is not None and (speech or weak):
            self._held_last = end
            if end - self._held_onset >= self._sustain_s:
                self._trigger("speech", self._held_onset, end, rest, path=self._held_path)
                return True
        if speech:
            if self._run == 0:
                self._onset = stamp
            self._run += 1
            if self._run >= self._min_frames and self._reached(self._onset, end, rest, "vad"):
                return True
        else:
            self._run = 0
        if weak:
            if self._weak_run == 0:
                self._weak_onset = stamp
            self._weak_run += 1
            if self._weak_run >= self._onset_frames and self._reached(
                self._weak_onset, end, rest, "onset"
            ):
                return True
        else:
            self._weak_run = 0
        return b.keyword_enabled and self._keywords(frame, stamp, candidate)

    def _reached(self, onset: float, end: float, rest: np.ndarray, path: str) -> bool:
        """A run reached its cut-off point. True when the robot was cut off now: no sustain is
        asked, or only the robot's own sound plays. Else a hold starts (``sustain_ms``)."""
        if self._held_onset is not None:
            return False
        if self._sustain_s <= 0.0:
            self._trigger("speech", onset, end, rest, path=path)
            return True
        if self._own_cut():
            self._trigger("speech", onset, end, rest, path=path, own=True)
            return True
        self._held_onset, self._held_last, self._held_path = onset, end, path
        self._sustain["held"] += 1
        return False

    def _audio_from(self, onset: float) -> tuple[np.ndarray, float]:
        """The audio of the ring from the pre-roll before ``onset``, and the stamp it starts at."""
        audio_from = onset - self._pre_frames * self._frame_s
        kept = [(t, f) for t, f in self._ring if t >= audio_from - EDGE_S]
        if not kept:
            return np.empty(0, dtype=np.float32), onset
        return np.concatenate([f for _, f in kept]), kept[0][0]

    # ----------------------------------------------------------------- ducking

    def _duck_frame(self, heard: bool, end: float) -> None:
        """Advance the duck by one frame ending at ``end``: ``heard`` is a candidate (it counts
        towards the cut-off). Only the duck's own lock is taken, never the speech output's."""
        self._last_end = end
        if not self._b.duck.enabled:
            if self._duck_start is not None:
                self._end_duck("released", end)
                self.duck.release(end)
            return
        if (self._await is not None or self._segment is not None) and self._duck_start is not None:
            # handed to the server (S2): held low until its confirmation or the release; to the
            # voice service's conversation: until its segment ends (past max_episode_s)
            self._duck_quiet = 0
            self.duck.duck(end - self._frame_s)
            return
        if heard:
            if self._duck_start is None:
                self._duck_start = end - self._frame_s
                self._duck_counts["started"] += 1
                self._note_queued()
            self._duck_quiet = 0
            self.duck.duck(end - self._frame_s)  # open until the release is decided
        elif self._duck_start is not None:
            self._duck_quiet += 1
            if self._duck_quiet >= self._release_frames:
                self._end_duck("released", end)
                self.duck.release(end)

    def _note_queued(self) -> None:
        """Audio already handed to the player beyond the moment the duck started: out of its
        reach, it plays at full gain (with a paced speaker, at most its lead)."""
        until = self.duck.pushed_until()
        if not math.isfinite(until):
            return
        ms = max(0.0, until - self._clock()) * MS_PER_S
        top = self._duck_ms["handed_at_start_max_ms"]
        self._duck_ms["handed_at_start_last_ms"] = ms
        self._duck_ms["handed_at_start_max_ms"] = ms if top is None else max(top, ms)

    def _end_duck(self, kind: str, end: float) -> None:
        """Count the episode in progress as ``kind`` (released or cut), lasting until ``end``."""
        start = self._duck_start
        if start is None:
            return
        self._duck_start, self._duck_quiet = None, 0
        self._duck_counts[kind] += 1
        ms = max(0.0, end - start) * MS_PER_S
        top = self._duck_ms["max_ms"]
        self._duck_ms["last_ms"] = ms
        self._duck_ms["max_ms"] = ms if top is None else max(top, ms)

    # ----------------------------------------------------------------- trigger records

    def _safe(self, fn: Callable[..., Any], *args: Any) -> None:
        """Run a recording step: a failure is counted (``record_errors``) and logged once per
        exception type, and never reaches the barge-in decision or the cut."""
        try:
            fn(*args)
        except Exception as exc:
            self._counts["record_errors"] += 1
            name = type(exc).__name__
            if name not in self._record_errors_seen:
                self._record_errors_seen.add(name)
                log.warning("barge-in: trigger record: %s", name)

    def _record_frame(
        self, frame: np.ndarray, prob: float, corr: float, speech: bool, weak: bool, end: float
    ) -> None:
        """Advance the trigger record by one frame ending at ``end``, with the values the frame
        decision computed. Opens and releases as the duck episode does (``release_ms``)."""
        rec = self._rec
        if speech or weak:
            if rec is None:
                self._episode_mode = "server" if self._server_mode() else "robot"
                rec = self._open_record("vad" if speech else "onset", end, frame, prob, corr)
            with self._recent_lock:
                rec["candidate_frames"] += 1
                rec["vad_peak"] = round(max(rec["vad_peak"], prob), DIGITS)
                rec["_end"] = end
            self._rec_quiet = 0
        elif (
            rec is not None
            and self._await is None
            and self._segment is None
            and self._held_onset is None
        ):  # handed to the server it decides; a hold ends by its own pause rule
            self._rec_quiet += 1
            if self._rec_quiet >= self._release_frames:
                self._false[self._episode_mode] += 1  # a candidate that never stopped the robot
                self._close_record("released", None, end, "quiet")

    def _open_record(
        self,
        fired: str,
        end: float,
        frame: np.ndarray | None = None,
        prob: float | None = None,
        corr: float | None = None,
    ) -> dict[str, Any]:
        """Start a record at the first candidate frame (``frame`` None: a keyword stop with no
        episode open) with cheap scalars only, and put it in the ring at once, so a report taken
        mid-episode shows it. The high-band share is the one the onset test computed (None when
        it did not run); the motion is a raw sample, derived at close."""
        start = end - self._frame_s
        since = self._speaking_since
        sample = None
        if self._motion is not None:
            try:
                sample = self._motion.motion_sample()
            except Exception as exc:
                self._counts["record_errors"] += 1
                log.warning("barge-in: motion sample: %s", type(exc).__name__)
        hf = self._hf if frame is not None else None
        rec: dict[str, Any] = {
            "outcome": "open",
            "released_by": None,
            "fired": fired,
            "confirmed": None,
            "speaking_ms": None if since is None else self._ms(max(0.0, start - since)),
            "level_db": None if frame is None else round(self._level_db(frame), DIGITS),
            "hf_ratio": None if hf is None else round(hf, DIGITS),
            "vad_prob": None if prob is None else round(prob, DIGITS),
            "vad_peak": 0.0 if prob is None else round(prob, DIGITS),
            "echo_corr": None if corr is None else round(corr, DIGITS),
            "candidate_frames": 0,
            "speech_ms": None,
            "episode_ms": None,
            "lag_ms": self._ms(self._clock() - end),
            "robot_playing": None,
            "robot_level_db": None,
            "face_offset_deg": None,
            **dict.fromkeys(MOTION_FIELDS),
            "_start": start,
            "_end": end,
            "_sample": sample,
        }
        self._rec, self._rec_quiet = rec, 0
        with self._recent_lock:
            self._recent.append(rec)
        return rec

    def _close_record(
        self, outcome: str, confirmed: str | None, end: float, by: str | None = None
    ) -> None:
        """End the open record as ``released`` (``by``: ``quiet`` after release_ms,
        ``speech_end`` when the robot stopped speaking); a cut ends through ``_record_cut``."""
        rec = self._rec
        if rec is None:
            return
        self._rec, self._rec_quiet = None, 0
        self._finish(rec, outcome, confirmed, end, by)

    def _record_cut(
        self, rec: dict[str, Any] | None, path: str, detected: float, outcome: str = "cut"
    ) -> None:
        """After a cut (``interrupt``, ``reset`` and the hand-off are done): end the episode's
        record as cut by ``path``, or make one for a keyword stop with no episode open.
        ``outcome`` is ``cut_own`` when only the robot's own sounds were cut."""
        if rec is None:
            rec = self._open_record(path, detected)
            self._rec = None
        self._finish(rec, outcome, path, detected, None)

    def _finish(
        self,
        rec: dict[str, Any],
        outcome: str,
        confirmed: str | None,
        end: float,
        by: str | None,
    ) -> None:
        """Fill the closing fields, and the lookups deferred from the first frame: the robot's
        own audio over the episode, the face offset at its start and the motion sample."""
        start = rec["_start"]
        later = {
            **self._reference_level(start, max(end, start + self._frame_s)),
            "face_offset_deg": self._face_offset_deg(start),
            **self._motion_fields(rec["_sample"], start + self._frame_s),
        }
        with self._recent_lock:
            rec.update(later)
            rec["outcome"] = outcome
            rec["confirmed"] = confirmed
            rec["released_by"] = by if outcome == "released" else None
            rec["speech_ms"] = self._ms(rec["candidate_frames"] * self._frame_s)
            rec["episode_ms"] = self._ms(max(0.0, end - start))
            rec["_end"] = max(rec["_end"], end)
            rec["_sample"] = None
            fields = {k: rec.get(k) for k in EVENT_FIELDS}
        self.events("bargein", outcome, ducking=self._b.duck.enabled, **fields)

    def _reference_level(self, start: float, end: float) -> dict[str, Any]:
        """Whether the robot's own audio was in the echo reference over the episode, and its
        level (dBFS); None without a reference."""
        if self._reference is None:
            return {"robot_playing": None, "robot_level_db": None}
        ref = self._reference.window(start, end)
        power = float(np.mean(ref * ref)) if ref.size else 0.0
        return {
            "robot_playing": power >= SILENT_POWER,
            "robot_level_db": round(DB_PER_DECADE * math.log10(power + LOG_FLOOR), DIGITS),
        }

    def _motion_fields(self, sample: MotionSample | None, end: float) -> dict[str, Any]:
        """The motion at the first candidate frame, derived from its raw sample: commanded and
        measured speed per manifest group, external control, an active reflex, ``moving`` (the
        configured group, measured when known, at least ``moving_min_speed_dps``, or external)
        and ``motion_offset_ms`` (the sample's tick minus the frame's end)."""
        if sample is None or self._motion is None:
            return dict.fromkeys(MOTION_FIELDS)
        state = self._motion.motion_state(sample)
        b = self._b
        speeds = state.measured_dps or state.commanded_dps
        if b.moving_group is None:
            speed = max(speeds.values(), default=None)
        else:
            speed = speeds.get(b.moving_group, state.commanded_dps.get(b.moving_group))
        moving = state.external or (None if speed is None else speed >= b.moving_min_speed_dps)
        return {
            "moving": moving,
            "external": state.external,
            "reflex": state.reflex,
            "commanded_dps": self._by_group(state.commanded_dps),
            "measured_dps": self._by_group(state.measured_dps),
            "motion_offset_ms": self._ms(state.stamp - end),
        }

    @staticmethod
    def _by_group(speeds: dict[str, float]) -> dict[str, float]:
        return {g[:LABEL_MAX]: round(v, DIGITS) for g, v in speeds.items()}

    def _face_offset_deg(self, stamp: float) -> float | None:
        """Angle from the sound direction to the nearest visible face at ``stamp`` (None: no
        reading, no face, or no lookup; the robot may mute its sound direction while it speaks)."""
        if self._face_offset is None:
            return None
        offset = self._face_offset(stamp)
        return None if offset is None else round(math.degrees(offset), DIGITS)

    @staticmethod
    def _ms(seconds: float) -> float:
        return round(seconds * MS_PER_S, DIGITS)

    def _fricative(self, frame: np.ndarray, prob: float) -> bool:
        """A frame the main path does not count but the onset path may: scored from
        ``onset_threshold`` up to ``threshold`` and mostly high-frequency energy (an /s/)."""
        b = self._b
        if prob < b.onset_threshold:
            return False
        self._hf = self._hf_ratio(frame)
        return self._hf >= b.onset_hf_min_ratio

    def _fricative_is_echo(self, frame: np.ndarray, corr: float, end: float) -> bool:
        """Whether a fricative-like frame is dropped: too quiet to tell from the echo of the
        robot's own "s" at the noise floor, or correlated with the played audio in the high band
        (the caller has checked the full band)."""
        b = self._b
        if (
            self._level_db(frame) < b.onset_min_level_db
            or self._echo_hf(end) >= b.onset_echo_corr_max
        ):
            self._counts["onset_echo_frames"] += 1
            return True
        return False

    @staticmethod
    def _level_db(frame: np.ndarray) -> float:
        return DB_PER_DECADE * math.log10(float(np.mean(frame * frame)) + LOG_FLOOR)

    def _hf_ratio(self, frame: np.ndarray) -> float:
        """Share of the frame's energy above ``onset_hf_cutoff_hz`` (0 for a silent frame)."""
        power = np.abs(np.fft.rfft(frame)) ** 2
        total = float(power.sum())
        if total <= 0.0:
            return 0.0
        freqs = np.fft.rfftfreq(frame.size, 1.0 / self._rate)
        return float(power[freqs >= self._b.onset_hf_cutoff_hz].sum()) / total

    def _echo_hf(self, end: float) -> float:
        """Echo correlation in the band above ``onset_hf_cutoff_hz`` only: that is where a
        fricative's evidence is, and a user's /s/ is not hidden by the robot's low-frequency
        voice in it (the full-band value is ~1 while the robot speaks)."""
        if self._reference is None:
            return 0.0
        frames = list(self._ring)[-self._echo_frames :]
        mic = np.concatenate([f for _, f in frames])
        lag_s = self._b.echo_max_lag_ms / MS_PER_S
        ref = self._reference.window(end - mic.size / self._rate - lag_s, end)
        return echo_correlation(self._high_pass(mic), self._high_pass(ref))

    def _high_pass(self, x: np.ndarray) -> np.ndarray:
        spec = np.fft.rfft(x)
        spec[np.fft.rfftfreq(x.size, 1.0 / self._rate) < self._b.onset_hf_cutoff_hz] = 0
        return np.fft.irfft(spec, x.size).astype(np.float32)

    def _echo(self, end: float) -> float:
        """Correlation of the latest microphone audio (ending at ``end``) with what played."""
        self._last_corr = 0.0
        if self._reference is None:
            return 0.0
        frames = list(self._ring)[-self._echo_frames :]
        mic = np.concatenate([f for _, f in frames])
        lag_s = self._b.echo_max_lag_ms / MS_PER_S
        ref = self._reference.window(end - mic.size / self._rate - lag_s, end)
        self._last_corr = echo_correlation(mic, ref)
        return self._last_corr

    # ----------------------------------------------------------------- keywords

    def _poll_keyword(self) -> bool:
        """The worker's news: a failed session is dropped (the next candidate restarts it, as
        when the recognizer was called inline); True when "stop" was heard and the robot was cut
        off."""
        if self._worker.errors != self._errors_seen:
            self._errors_seen = self._worker.errors
            self._end_session()
            return False
        detected = self._worker.take_hit()
        if detected is None:
            return False
        self._trigger("keyword", detected, detected, np.empty(0, np.float32), path="keyword")
        return True

    def _keywords(self, frame: np.ndarray, stamp: float, candidate: bool) -> bool:
        """Hand the frame to the keyword worker; True when it has heard "stop" (inline mode: at
        once; background: on a later frame or chunk) and the robot was cut off."""
        session = self._session
        b = self._b
        try:
            if session is None:
                if not candidate:
                    return False
                lang = self._language()
                if lang not in self._asr.languages:
                    self._asr.load([lang])  # on this thread: the worker never mutates the models
                self._lang = lang
                session = self._session = _Session(stamp)
                frames = list(self._ring)
                self._keyword_s += sum(f.size for _, f in frames) / self._rate
                self._worker.start(lang, frames)
            else:
                self._keyword_s += frame.size / self._rate
                self._worker.feed(stamp, frame)
            if candidate:
                session.last_candidate = stamp
        except Exception as exc:
            self._counts["errors"] += 1
            log.warning("barge-in: keyword recognizer: %s", type(exc).__name__)
            self._end_session()
            return False
        if self._poll_keyword():  # before the window check: a hit counts on its own frame
            return True
        if self._session is None:  # the worker failed on this very frame
            return False
        over = stamp - session.started >= b.keyword_window_s
        idle = stamp - session.last_candidate >= b.keyword_hold_ms / MS_PER_S
        if over or idle:
            self._end_session()
        return False

    def _own_cut(self) -> bool:
        """``cut_own``, guarded: a failure is a normal cut-off."""
        try:
            return bool(self._cut_own())
        except Exception as exc:
            log.warning("barge-in: own-sound cut: %s", type(exc).__name__)
            return False

    def _end_session(self, *, block: bool = False) -> None:
        """Drop the keyword session. ``block`` also waits for the worker and resets the
        recognizer, which the listener may use next (``reset``, after a cut-off)."""
        self._session = None
        self._worker.end(block=block)

    # ----------------------------------------------------------------- the cut

    def _trigger(
        self,
        kind: str,
        onset: float,
        detected: float,
        rest: np.ndarray,
        *,
        path: str,
        own: bool = False,
    ) -> None:
        """Cut the robot off. ``stop`` comes first (it is the budgeted step), then the
        conversation, then the listener's handoff. ``path`` (``vad``, ``onset``, ``keyword``)
        is the one that confirmed the cut, for the trigger record. ``own``: the robot's own
        sound was already cut (``_reached``)."""
        self._held_onset = None
        heard, audio_stamp = self._audio_from(onset)
        samples = np.concatenate([heard, rest])
        self._end_session()  # not blocking: the stop is the budgeted step; ``reset`` waits later
        stop = self._stop
        if stop is None:  # unbound: on_chunk never gets here, but a caller may
            return
        t0 = time.perf_counter()
        own = own or (kind == "speech" and self._own_cut())
        server = not own and kind == "speech"
        if server and self._hand_to_server(samples, audio_stamp, onset, detected):
            return
        if self._await is not None:  # the stop keyword while the server had not confirmed:
            self._await = None  # its stream ends (cut: never answered, its items deleted)
            self._call_end_playback()
        if self._segment is not None:  # the stop keyword during the conversation's segment:
            self._segment = None  # its stream ends (the stop word also closes the conversation)
            self._call_end_playback()
        self._end_duck("cut", detected)
        mode = self._episode_mode if self._rec is not None else self._mode_now()
        rec, self._rec = self._rec, None  # recorded after the cut: ``reset`` must not release it
        if not own:
            try:
                self._prepare()
            except Exception as exc:
                log.warning("barge-in: prepare: %s", type(exc).__name__)
            stop()
        stopped = self._clock()
        self._deaf_until = stopped + self._tail_s  # the speaking window the stop leaves behind
        self.stats.record("stop_call", time.perf_counter() - t0)
        self.stats.record("onset_to_stop", stopped - onset)  # until ``stop()`` returned
        self.stats.record("detect_to_stop", stopped - detected)
        if not own:
            self._note_stop(mode, stopped - onset)
        if own:  # a sound that is not speech: no answer to cancel or trim
            self._counts["own_sound_cuts"] += 1
            self.reset()
            if self._resume is not None:
                self._resume(samples, audio_stamp)
            self._safe(self._record_cut, rec, path, detected, "cut_own")
            return
        self._counts["keyword_triggers" if kind == "keyword" else "triggers"] += 1
        self._cuts_by_path[path] += 1
        if kind == "keyword" and self._emit is not None:
            try:
                self._emit("speech.keyword.stop", stopped, {"language": self._lang})
            except Exception as exc:
                log.warning("barge-in: stop event: %s", type(exc).__name__)
        try:
            self._interrupt()
        except Exception as exc:
            log.warning("barge-in: interrupt: %s", type(exc).__name__)
        self.reset()
        if kind == "speech" and self._resume is not None:
            self._resume(samples, audio_stamp)
        self._safe(self._record_cut, rec, path, detected)

    # ----------------------------------------------------------------- server turns (S2)

    def _hand_to_server(
        self, samples: np.ndarray, start: float, onset: float, detected: float
    ) -> bool:
        """At the cut-off point with server turns: the speech streams over the robot's voice
        (``playback``, the audio from the onset) and the server's VAD decides; the duck stays
        down meanwhile. Once per speaking window: after a release the person still talking is
        cut off locally. False: no server turns, or the stream was refused (cut locally).

        The voice service's open conversation answers with its segment (``_segment``, a handle
        with ``over`` and ``withheld``): no confirmation is waited for and the robot is not cut;
        the duck stays down until the segment is over. One its checks withheld lets the robot
        play on, and its talk does not cut it until a pause ends that talk (``_spared_here``)."""
        if self._spared_here or self._segment is not None:
            return True  # the conversation has this talk's segment: no cut here
        if self._playback is None or self._await is not None or self._released_here:
            return False
        try:
            taken = self._playback(samples, start)
        except Exception as exc:
            log.warning("barge-in: playback stream: %s", type(exc).__name__)
            taken = False
        if not taken:
            if self._episode_mode == "server":
                self._server["playback_refused"] += 1
            return False
        self._run = self._weak_run = 0
        if isinstance(taken, PlaybackSegment):
            self._segment = taken  # the voice service's conversation took it as its segment
            self._server["service_streams"] += 1
            self._poll_segment(detected)
            return True
        self._await = _Await(onset, detected)
        self._server["playback_streams"] += 1
        return True

    def _poll_segment(self, end: float) -> None:
        """The conversation's segment over the reply: withheld by its checks (the voice comes
        back now, and the talk going on does not cut the robot until a pause of
        ``voice.vad.end_silence_ms`` ends it) or over (ended, cut or released: the voice comes
        back from ``end``). Neither is a cut nor a false barge-in; the record closes as
        released by it."""
        seg = self._segment
        if seg is None:
            return
        withheld = seg.withheld
        if not withheld and not seg.over:
            return
        self._segment = None
        if withheld:
            self._spared_here = True
            self._spared_last = end
            self._held_onset = None
            self._server["service_withheld"] += 1
        self._end_duck("released", end)
        self.duck.release(end)
        by = "withheld" if withheld else "segment_end"
        self._safe(self._close_record, "released", None, end, by)

    def _poll_confirm(self) -> bool:
        """The server's confirmation, taken on this thread (``confirm``): the robot is cut off
        when a barge-in waits for it, or was released in this speaking window (late: the
        server already cancelled its answer). Any other is idle. True when it cut."""
        with self._confirm_lock:
            flag, self._confirmed_flag = self._confirmed_flag, False
            job, self._confirmed_job = self._confirmed_job, None
        if not flag:
            return False
        ours = job is None or job is self._playback_job()  # the stream this barge-in opened
        if not ours or (self._await is None and not self._released_here):
            self._server["confirms_idle"] += 1
            return False
        self._server_cut(late=self._await is None)
        return True

    def _mode_now(self) -> str:
        """The turn mode now, as an episode's start keys it (a stop with no episode open). A
        failing check counts as robot, logged once (a report must not stop a cut)."""
        try:
            return "server" if self._server_mode() else "robot"
        except Exception as exc:
            if not self._mode_error_logged:
                self._mode_error_logged = True
                log.warning("barge-in: turn mode: %s (counted as robot)", type(exc).__name__)
            return "robot"

    def _note_stop(self, mode: str, seconds: float) -> None:
        """Hand one stop of the robot's voice to ``on_stop`` (a report must not stop a cut)."""
        try:
            self.on_stop(mode, seconds)
        except Exception as exc:
            log.warning("barge-in: on_stop: %s", type(exc).__name__)

    def _server_cut(self, *, late: bool) -> None:
        """The server confirmed: ``prepare``, ``stop``, ``interrupt`` as for a local cut-off,
        and no ``resume`` while the barge-in waited: the listener hears the person already. A
        late one (after the release, its stream cut) resumes the listener on the audio in the
        ring, as a local cut-off does, so the person's words are heard. The onset-to-stop
        latency of server mode is its own (``onset_to_stop_server``)."""
        waiting, self._await = self._await, None
        heard = [(t, f) for t, f in self._ring] if late else []
        self._end_session()
        stop = self._stop
        if stop is None:
            return
        t0 = time.perf_counter()
        try:
            self._prepare()
        except Exception as exc:
            log.warning("barge-in: prepare: %s", type(exc).__name__)
        stop()
        stopped = self._clock()
        self._deaf_until = stopped + self._tail_s
        self.stats.record("stop_call", time.perf_counter() - t0)
        if waiting is not None:
            self.stats.record("onset_to_stop_server", stopped - waiting.onset)
            self._note_stop("server", stopped - waiting.onset)
        self._end_duck("cut", self._last_end)
        rec, self._rec = self._rec, None
        self._server["server_confirmed_late" if late else "server_confirmed"] += 1
        try:
            self._interrupt()
        except Exception as exc:
            log.warning("barge-in: interrupt: %s", type(exc).__name__)
        self.reset()
        if heard and self._resume is not None:
            self._resume(np.concatenate([f for _, f in heard]), heard[0][0])
        self._safe(self._record_cut, rec, "server", self._last_end)

    def _release_await(self, end: float) -> None:
        """No confirmation within ``duck.confirm_ms``: a false barge-in. The voice comes back
        and the stream ends at once (with the voice up its echo would reach the server)."""
        self._await = None
        self._released_here = True
        self._server["released_unconfirmed"] += 1
        self._false["server"] += 1
        self._end_duck("released", end)
        self.duck.release(end)
        self._safe(self._close_record, "released", None, end, "unconfirmed")
        self._call_end_playback()

    def _call_end_playback(self) -> None:
        """End the barge-in's stream (the listener's ``end_playback``), guarded."""
        try:
            self._end_playback()
        except Exception as exc:
            log.warning("barge-in: end playback: %s", type(exc).__name__)
