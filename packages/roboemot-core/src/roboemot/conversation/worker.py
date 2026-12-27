"""The conversation worker (SPEC 8 stage 6, Conversation state; 12 Behaviour and content).

Addressed final utterances in, spoken sentences out. One thread with its own event loop (the
pattern of the persona traits worker) runs one turn at a time: it composes the request
(``system_prompt`` with the persona-shaped register, the speaker and scene summaries under their
caps, the affect state, the session's history), streams the answer through the shared router,
cuts it into sentences and hands each to the speech output as soon as it is complete.

Sessions: the first addressed utterance starts one; it ends ``session_timeout_min`` after the
last utterance or the last time the app reported the person in view (``note_presence``), and the
history of whole turns (RAM only, at most ``history_turns``) is dropped by a timer on the loop,
not on the next utterance. Nothing is persisted.

One behaviour for everyone (owner decision 2026-10-23, SPEC 8, 12): no age or possible-minor
signal changes the prompt, the register, the lines or what is spoken. Replies are cut to the
register's sentence cap.

Realtime speech route (SPEC 8, Realtime speech route): with a ready ``RealtimeRoute`` the turn
goes to the server instead. The transcript is sent as ``input_text``, ``session.update`` carries
parts 1 to 4 (without the mood-tag rule) and the tools, and each ``response.create`` carries parts
1 to 5, the mood's voice instructions and, after a reconnect, the turns the server's session does
not hold (data, not instructions). The server's voice plays through ``SpeechOutput.stream``; tool
calls run through the same executor; the history mirror keeps what was heard and deletes the
server's items of turns beyond ``history_turns``. A failure before any audio played answers the
turn through the chat routes; after audio played the reply is cut like a barge-in. Fixed lines
(the confirmation question and replies, the fallback, the offline cue) use the server's voice
while the route is up and Piper only when it is down. The session end closes the server session.

Without a local voice (the cloud voice provider, SPEC 8, Non-verbal cues) nothing is said with
Piper: a turn the route cannot answer sends no chat request (nobody would hear the answer) and
shows a non-verbal cue instead (the offline reaction while the network is down, else
``fallback``); a fixed line the route cannot say becomes its cue, and a confirmation question that
cannot be spoken fails closed (``confirm_unspoken``). An utterance whose audio left but whose
transcript never came (``local_only``) is never answered: the listener already showed the
``not_heard`` cue. Every utterance whose audio went ends the listening cue once it is over.

Server turns (SPEC 8; no setting turns them on now): the server answers a stream on its
own. The route hands the worker each response it created for a stream that ended whole
(``_server_response``): taken as a turn of its own, queued first, it follows that response like
any realtime round (``ResponseRun.adopt``) with no ``response.create`` of the robot (one only for
a skill's follow-up, or the one more response after a tone-only one). One that comes while a turn
runs or waits is refused (the route cancels it) and its stream's words join that turn. The
stream's transcript may come before or after the answer: it joins the turn that took the
stream's response (``_attach``: its words in the history entry, its items with the turn's), and a
streamed utterance never starts a turn itself. A stream's opening carries the instructions and
tools such a turn would send (``_stream_session``), since the server answers with them.

Decision events (``roboemot.diag``, SPEC 12A): every cue the worker asks for carries the turn's
outcome as its reason, with why the realtime route failed it (``rt_failure``: ``not_ready``,
``no_session``, ``refused`` with the server's error code, ``closed`` with the close reason,
``exception`` with its type) and the route's last reset when it came during the turn. A skip
(``ignore_utterance``), a refused skip, a stop phrase consumed, a replaced utterance and every
turn the cue does not already explain publish one too.

Tone tool (SPEC 8, Tone tool; SPEC 7): with ``voice.realtime_route.tone_tool`` the server's
model reports the user's tone of voice with ``note_tone`` beside its spoken reply. The first
valid label of a turn becomes one appraisal event ``speech.tone.<label>`` (``emit``, the fast
path's affect runner) when the turn ends, unless the turn was skipped. Each call gets a
``function_call_output`` and never starts a round of its own, except one more response when a
response held only tone calls and no speech.

Robot-initiated turns (SPEC 8, Conversation state; SPEC 11, Voice tools): ``event_turn`` queues
a turn with no user utterance, first in line. Its event text takes the user text's place in the
chat request, or goes as a text item before ``response.create`` on a realtime route (both wires).
The history keeps the reply only and the live transcript records the event as kind ``event``.
It never skips (no skip or tone tool), says no fallback line of its own (the announcer has one)
and keeps the open session's person. Its future is True once the reply audio started, False
when none started within ``tools.scheduler.announce_timeout_s``, counted from when the route
can take the request (the open realtime session, else the chat request); a late reply is then
cancelled.

Reactions (SPEC 8, Robot expression): ``reaction_turn`` queues the same turn, but it never jumps
ahead of a person. When the loop takes it, and again after the realtime connect, it gives way
(``busy``) while another item waits, a turn is open, a confirmation waits or the room is not
quiet; nothing of it is then sent or kept. It has its own audio timeout and may leave out the
profile summary (a greeting never recalls an earlier conversation).

Voice service (step 10 part 1): on a ``voice_service`` route no instructions are built (the
``hello``'s character takes their place, ``_service_character``). The situation of the moment
(mood, quiet hours, the robot's radio, the person and scene summaries: ``service_situation``)
is built on the loop for a stream's opening (``_stream_situation``, waited for at most
``SITUATION_WAIT_S``: late or failed, the sound goes without it, counted) and right before a
text the robot sends (``_send_situation``; a greeting with ``profile`` False leaves the person
summary out). While idle, the loop lets the route renew its session for a changed character.

Voice service, waiting texts (CDR-0046): a fixed line goes as ``say`` with exactly its text. A
robot text (an event turn, from its start) or line that waits for its own ``response.created``
holds nothing (``_Wait``: the realtime lock, the active turn, the ``_serve`` slot, the audio
input are given up while it waits), so the service's answer to a person meanwhile is a turn of
its own; its start puts it back in the queue as the next item (``_Resume``). No wait of it runs
out while the service is busy (``_waiting_busy``); a ``stop`` or ``forget`` the route sends
ends each waiting one at once (``_drop_waiting``).

Privacy (SPEC 12): neither logs nor the bus carry a transcript, prompt or reply, only ids,
lengths and exception types.
"""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import contextlib
import dataclasses
import json
import logging
import math
import threading
import time
from collections.abc import Awaitable, Callable, Collection, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

from .. import shutdown
from ..bus import Bus
from ..config.schema import (
    TONE_EVENT_PREFIX,
    VOICE_SERVICE_PROTOCOL,
    RegisterParams,
    RoboEmotConfig,
    StateEffects,
    active_realtime_route,
    realtime_connect_timeout_s,
)
from ..config.stack import ConfigStack
from ..config.voice_provider import decide
from ..diag import EventSink, exception_code, no_events
from ..llm.hub import RouterHub
from ..llm.prompt import (
    ADDRESSED,
    CHARS_PER_TOKEN,
    IN_PROGRESS,
    LANGUAGE_NAMES,
    NO_CONVERSATION,
    max_reply_sentences,
    max_story_sentences,
    realtime_instructions,
    service_character,
    service_situation,
    system_prompt,
)
from ..llm.pseudonyms import NameSource, Pseudonyms
from ..llm.router import (
    ActiveRoute,
    Done,
    NoRouteAvailable,
    Offline,
    TextDelta,
    ToolCall,
    build_messages,
    tool_arguments,
)
from ..persona import apply_to_register, effects
from ..realtime import protocol as rt_protocol
from ..realtime.route import RealtimeRoute
from ..realtime.turn import (
    SKIP_TOOL,
    TONE_NOTED,
    TONE_TOOL,
    Reply,
    ResponseRun,
    heard_words,
    line_instructions,
    replay_block,
    session_tools,
    truncate_played,
    wait_in_order,
)
from ..skills import Skill, SkillContext, SkillRegistry, ToolOutcome, execute
from ..voice.clip_cache import Clip, ClipPlay, same_words
from ..voice.cues import CueKind, CueSink, NoCues
from ..voice.keywords import normalise
from ..voice.listener import Utterance
from ..voice.prosody import Delivery, compose_delivery, resolve_tag
from ..voice.robot_name import RobotName
from ..voice.speech_features import Prosody
from ..voice.tts import NO_VOICE, Sentence, SentenceSplitter
from .confirm import Pending, PreferenceStore, reply_kind, sanitise_preference
from .lines import pick
from .phase import ConversationPhase
from .transcript import CLOUD, NOT_RECORDED, ROBOT, TranscriptRing

if TYPE_CHECKING:  # the runtime imports the conversation: the type only
    from ..runtime.clips import CaptureSpeech
    from ..skill_packs.session import SkillPackSession

log = logging.getLogger(__name__)

TOPIC = "conversation.turn"
SECONDS_PER_MIN = 60.0
MS_PER_S = 1000.0
JOIN_TIMEOUT_S = 2.0
READY_TIMEOUT_S = 5.0
AFTER_TURN_POLL_S = 0.05  # how often an after-turn wait looks whether the reply audio ended
RETRY_POLL_S = 0.1  # how often a lost reply's retry asks again whether the route is ready
# voice_service (step 10): how long a stream's opening waits for the situation built on the
# loop (then its sound goes without a new one, counted ``situations_late``), and how often the
# idle loop looks whether a changed character renews the session (``renew_character``)
SITUATION_WAIT_S = 0.2
CHARACTER_CHECK_S = 1.0
# the lost reply retry's counts (SPEC 8, Lost reply retry; 12A), all in the report from the start
RETRY_COUNTS = (
    "attempts", "recovered_1", "recovered_2", "gave_up", "skipped_played", "skipped_tool_ran",
    "skipped_newer_utterance", "skipped_no_words", "skipped_budget",
)  # fmt: skip
INTERRUPTED_MARK = " …"  # ends an assistant message the person cut off (history, SPEC 8)
TOO_MANY_ROUNDS = '{"error": "too_many_rounds"}'  # a tool call after the realtime round cap
# ignore_utterance after a skill acted in the turn: refused, the exchange stays (SPEC 8)
SKIP_REFUSED = '{"error": "skip_unavailable_after_an_action"}'
TONE_INVALID = '{"error": "unknown_tone"}'  # not one of voice.realtime_route.tone_labels
CANCELLED = "cancelled"  # the response.done status of a response cancelled (S2: by the server)
EVENT = "event"  # the live transcript's kind of a robot-initiated turn's event text (SPEC 8)
# what became of a reaction turn (SPEC 8, Robot expression): its reply audio started, no route
# answered in time, or it gave way to a person before anything was sent
ReactionResult = Literal["spoken", "no_route", "busy"]


class Speech(Protocol):
    """What the worker needs of ``SpeechOutput``."""

    def new_utterance(self) -> int: ...
    def say(self, text: str, **kwargs: Any) -> int | None: ...
    def stop(self) -> None: ...
    def first_audio_at(self, utterance: int) -> float | None: ...
    def played(self, job_id: int) -> bool: ...
    def ended_at(self, job_id: int) -> float | None: ...
    def speaking_at(self, now: float) -> bool: ...

    @property
    def backend(self) -> Any:
        """The TTS backend it was built with (``name``: ``none`` without a local voice)."""
        ...


@dataclass
class _Session:
    last_active: float
    speaker: str | None = None  # registry id of the person it belongs to; None: unknown


@dataclass
class _Turn:
    """State of the answer being prepared."""

    utterance: Utterance
    cfg: RoboEmotConfig
    language: str
    register: RegisterParams
    speech_id: int
    cap: int
    spoken: list[str] = field(default_factory=list)
    queued: list[tuple[int, str]] = field(default_factory=list)  # (speech job id, text)
    exchange: list[dict[str, Any]] = field(default_factory=list)  # tool calls and results
    speaker: str | None = None
    interrupted: bool = False  # a barge-in is under way: nothing more is said (set first)
    stopped: bool = False  # ... and the speech was stopped: history keeps what was heard
    reply_seq: int | None = None  # this reply's entry in the live transcript
    ring_gen: int = NOT_RECORDED  # the transcript generation of the utterance it answers
    speech_stopped: bool = False  # the speech was stopped during the turn (barge-in, stop)
    done: bool = False  # the turn is over: a late skill callback does nothing
    exchange_spoken: int = 0  # queued sentences already in the exchange messages
    cut: bool = False  # stop_talking cut it
    # the voice service cut its reply (a person talked over it, step 9c): interrupted and
    # stopped like a barge-in, and the service's new answer is the next turn
    service_cut: bool = False
    tool_calls: int = 0
    rounds: int = 0
    sentences: int = 0
    outcome: str = "ok"
    route: str | None = None
    tokens: int = 0
    reasoning_chars: int = 0  # the route's non-standard reasoning deltas (a count, never text)
    out_chars: int = 0
    stamps: dict[str, float] = field(default_factory=dict)
    active: ActiveRoute = field(default_factory=ActiveRoute)
    voice: str = "local"  # "realtime": the server's voice speaks this turn
    lines: list[tuple[str, tuple[str, str, str] | None, CueKind | None]] = field(
        default_factory=list, repr=False
    )  # fixed lines to say; a question carries the preference (person's data); the cue shown
    # when no voice can say it
    rt_gen: int = 0  # the realtime session generation this turn's items belong to
    rt_items: list[str] = field(default_factory=list)  # server item ids of this turn
    rt_jobs: list[tuple[int, str | None]] = field(default_factory=list)  # (speech job, item)
    rt_partial: bool = False  # a realtime reply was cut part way (history: interrupted)
    rt_cut: bool = False  # its played audio items were truncated (``_cut_realtime``)
    rt_tools: bool = False  # a skill ran in this realtime turn: it is never answered again
    rt_round: tuple[list[ToolCall], list[ToolOutcome], int] | None = None  # round in flight
    rt_run: Any = None  # the ResponseRun of that round
    rt_audio: bool = False  # the server's own items of the utterance's audio were answered
    skipped: str | None = None  # the model called ignore_utterance: the route counter to move
    conversation: str | None = None  # its conversation state (skip tool on), else None
    fell_back: bool = False  # the fallback line or cue was said: no answer, no conversation
    began: float = 0.0  # clock stamp of the turn's start
    rt_failure: str | None = None  # why the realtime route did not answer (a code)
    rt_detail: str | None = None  # its server error code, close reason or exception type
    cued: bool = False  # a cue was asked for in this turn (its decision event explains it)
    tone: str | None = None  # the first valid note_tone label of the utterance (a config value)
    tone_emitted: bool = False  # its speech.tone event went to the affect runner
    tone_retry: bool = False  # the one more response after a tone-only, speechless one ran
    rt_tones: dict[str, str] = field(default_factory=dict)  # the round's note_tone call results
    server: Any = None  # server turns: the _ServerTurn whose server-created response it follows
    rt_hold: bool = False  # it holds the audio input (from its first response.create)
    # its history entry, once written (_finish)
    messages: list[dict[str, Any]] | None = field(default=None, repr=False)
    # one-shot callbacks run once its last reply audio has ended (after_turn)
    after: list[Callable[[], None]] = field(default_factory=list, repr=False)
    event: bool = False  # a robot-initiated turn: its utterance text is the event text
    event_from: float | None = None  # when its route could take the request (announce timeout)
    event_timeout_s: float | None = None  # its own audio timeout (a reaction), else the announce
    profile: bool = True  # its request carries the speaker's profile summary (SPEC 8)
    # a retry of a lost reply: the words go as an input_text item, never as the server's audio
    # items (deleted with the failed attempt), and the robot asks (no server turn adopted)
    rt_force_text: bool = False
    rt_lost: str | None = None  # a loss that ended it unanswerable: "played" or "tool_ran"
    rt_gave_up: bool = False  # every retry failed: the fallback line is the sorry line
    rt_retries: int = 0  # the retries of a lost reply that began (the gave_up event's attempt)
    # a status clip (thinking, retrying) played for it: no thinking clip plays again
    filled: bool = False
    rt_filler: asyncio.Task[None] | None = field(default=None, repr=False)  # the reply filler
    # voice_service (CDR-0046): an event turn whose text has not started yet (from its start to
    # its own response.created): a person's answer meanwhile is a turn of its own
    rt_waiting: bool = False
    rt_lock: Any = field(default=None, repr=False)  # its hold of _rt_lock (_LockHold)
    rt_inner: asyncio.Future | None = field(default=None, repr=False)  # its own inner task


class _LockHold:
    """One turn's or line's hold of the realtime lock: a text that waits for its start gives
    it up and takes it again (CDR-0046); released at the end only when held."""

    def __init__(self, lock: asyncio.Lock) -> None:
        self.lock, self.held = lock, False

    async def __aenter__(self) -> _LockHold:
        await self.acquire()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self.release()

    async def acquire(self) -> None:
        if not self.held:
            await self.lock.acquire()
            self.held = True

    def release(self) -> None:
        if self.held:
            self.held = False
            self.lock.release()


class _Wait:
    """A robot text or line on a ``voice_service`` route that waits for its own
    ``response.created`` (CDR-0046; the ``waiter`` of its ``ResponseRun``). Parked, it holds
    nothing: not the realtime lock, not the active turn, not the ``_serve`` slot, not the audio
    input, so the service's answer to a person is a turn of its own meanwhile. Its start puts
    it back in line (``_Resume``, first in the queue); a ``stop`` or ``forget`` ends it at once
    (``dropped``). The worker's ``_lock`` guards its flags."""

    def __init__(self, worker: ConversationWorker, turn: _Turn, hold: _LockHold) -> None:
        self.worker, self.turn, self.hold = worker, turn, hold
        self.run: Any = None
        self.slot = False  # it held the _serve slot: it comes back through the queue
        self.item: Any = None  # the _serve item it belongs to
        self.task: asyncio.Task | None = None  # that item's task
        self.input = False  # it held the audio input: taken again at its resume
        self.parked = False
        self.queued = False  # its _Resume is in the queue (or, with no slot, may go on)
        self.dropped = False  # a stop or forget ended it: it never takes anything back
        self.granted: asyncio.Future | None = None  # resolved when it may go on

    def park(self, run: Any) -> None:
        self.worker._park(self, run)

    def created(self) -> None:
        self.worker._wait_created(self)

    async def resume(self) -> None:
        await self.worker._resume_wait(self)

    def left(self) -> None:
        self.worker._wait_gone(self)

    def busy(self) -> bool:
        return self.worker._waiting_busy(self.turn)


@dataclass
class _Resume:
    """A parked text or line whose start came, back in the ``_serve`` queue (CDR-0046)."""

    wait: _Wait = field(repr=False)


def _settle(future: asyncio.Future | None) -> None:
    """Resolve a loop future once (the loop)."""
    if future is not None and not future.done():
        future.set_result(None)


@dataclass
class _EventTurn:
    """A queued robot-initiated turn (``event_turn``): the event text, its language and the
    future that says whether its reply audio started in time."""

    text: str = field(repr=False)
    language: str
    future: concurrent.futures.Future[bool] = field(repr=False)
    timeout_s: float | None = None  # its own audio timeout, else announce_timeout_s
    reaction: bool = False  # a reaction (``reaction_turn``): it gives way to a person
    profile: bool = True  # its request carries the speaker's profile summary
    quiet: Callable[[], bool] | None = field(default=None, repr=False)  # the room is quiet now
    # it still applies: not past its max age, its cause still there (the caller's clock)
    fresh: Callable[[], bool] | None = field(default=None, repr=False)
    refused: bool = False  # it gave way before anything was sent
    cancelled: bool = False  # its caller gave it up (closed): it gives way if not started


@dataclass
class _ServerTurn:
    """A response the server created on its own for a stream (server turns): the route's offer
    (``ServerResponse``) and the turn that follows it once the loop starts it. Words of its
    stream, and of a stream whose response was a duplicate while it ran, join it when their
    transcript comes (``words`` until the turn exists)."""

    offer: Any
    turn: _Turn | None = None
    words: list[Utterance] = field(default_factory=list, repr=False)
    adopted: bool = False  # its run follows the response: else it is released (stopped)
    # the voice service cut its response before its turn ran (step 9c): the turn ends at once
    cut: bool = False


@dataclass
class _Tail:
    """The latest turn's history entry, so a barge-in after the stream ended (the speech is
    still playing) can cut it back to what was heard."""

    messages: list[dict[str, Any]]
    queued: list[tuple[int, str]]
    cut: bool = False
    rt: list[tuple[int, str | None]] | None = None  # realtime: (speech job, server item)
    rt_gen: int = 0


class _NoSend:
    """A route stand-in that sends nothing (the server session the items belonged to is gone)."""

    def send_control(self, event: dict[str, Any]) -> bool:
        return False


class ConversationWorker:
    """See the module docstring. Callables are injected so core stays robot-agnostic:

    ``register()`` the persona-shaped active register (None before the first tick),
    ``circadian()`` the circadian state's effects, ``profile(max_chars)`` and
    ``scene(max_chars)`` the summaries (None when empty).
    ``skills`` are the tools offered to the model (SPEC 11) and ``preferences`` where a
    confirmed preference is written (SPEC 6); without them the model gets no tools.
    ``emit(event, now, payload)`` takes the appraisal events of the tone tool (the affect
    runner's ``on_event``, as for the fast path). ``name_source`` is the process's one pseudonym
    map (shared with the traits rating and the route checks, SPEC 8): the registry display names
    that ``privacy.pseudonyms_to_cloud`` swaps for aliases on routes that are not local
    (SPEC 12). When it is given, ``known_names`` is not used; without it the worker keeps its
    own map, fed by ``known_names()`` (every record's display name).
    """

    def __init__(
        self,
        stack: ConfigStack,
        hub: RouterHub,
        speech: Speech,
        *,
        affect: Any,
        responder: Any,
        register: Callable[[], RegisterParams | None],
        circadian: Callable[[], StateEffects],
        profile: Callable[[int], str | None] = lambda cap: None,
        scene: Callable[[int], str | None] = lambda cap: None,
        speaker: Callable[[], str | None] = lambda: None,
        skills: SkillRegistry | None = None,
        preferences: PreferenceStore | None = None,
        bus: Bus | None = None,
        clock: Callable[[], float] = time.monotonic,
        names: RobotName | None = None,
        known_names: Callable[[], Iterable[str]] = lambda: (),
        name_source: NameSource | None = None,
        phase: ConversationPhase | None = None,
        transcript: TranscriptRing | None = None,
        realtime: Any = None,
        cues: CueSink | None = None,
        emit: Callable[[str, float, dict[str, Any]], None] | None = None,
        skill_packs: SkillPackSession | None = None,
        night: Callable[[], bool] = lambda: False,
        media: Callable[[], str | None] = lambda: None,
    ) -> None:
        self.phase = phase if phase is not None else ConversationPhase()
        # the name of the radio station the robot plays now, None when none (the situation of
        # a voice_service route, step 10)
        self._media = media
        # whether the quiet hours' night level applies now: realtime turns then ask the voice to
        # whisper (``circadian.quiet_hours_instructions``, SPEC 7A, 8)
        self.night = night
        # appraisal events to the affect runner, the fast path's path (the tone tool, SPEC 7)
        self._emit = emit if emit is not None else lambda event, now, payload: None
        self.cues: CueSink = cues if cues is not None else NoCues()  # SPEC 8, Non-verbal cues
        self.events: EventSink = no_events  # the Live tab's decision events (wired at start)
        # a streamed, addressed utterance no server answer took: whether the robot asks about it
        # in its own words (SPEC 8, Robot expression; the expressor), in the cue sound's place
        self.on_not_heard: Callable[[str], bool] = lambda why: False
        # plays a saved clip of the cloud voice ("retrying", "sorry", "thinking") and says what
        # it did (SPEC 8, Lost reply retry; the runtime's voice clips)
        self.play_clip: Callable[[str], ClipPlay] = lambda kind: "refused"
        self._retry_counts: collections.Counter[str] = collections.Counter()
        # thinking clips for a slow first reply: played, or not for a missing clip (SPEC 12A)
        self._fillers = {"reply": {"played": 0, "missing": 0}}
        self.transcript = transcript  # the Live tab's opt-in ring of turns (SPEC 11A, 12)
        self._reply: tuple[int, list[tuple[int, str]]] | None = (
            None  # (ring seq, queued) of the last reply
        )
        self.names = names if names is not None else RobotName()
        self.skill_packs = skill_packs  # the active skill pack (SPEC 8, design 2026-11-24)
        self.stack, self.hub, self.speech = stack, hub, speech
        self.affect, self.responder = affect, responder
        self._register, self._circadian = register, circadian
        self._profile, self._scene, self._speaker = profile, scene, speaker
        self.skills, self.preferences = skills, preferences
        self.bus, self.clock = bus, clock
        self._known_names = known_names
        self._name_source = (
            name_source if name_source is not None else NameSource(lambda: self._known_names())
        )
        self._refused_names = 0  # last count of registry names that cannot be aliased
        self._active_turn: _Turn | None = None
        self._inner: asyncio.Future | None = None
        self._confirm: Pending | None = None
        self._tail: _Tail | None = None
        self._barge_at = -math.inf  # when the last barge-in or stop keyword cut the robot off
        self._person_at = -math.inf  # when the last turn answering a person's words began
        self._spoke_at = -math.inf  # when the last turn in which the robot spoke ended
        self._lock = threading.Lock()
        # (utterance, the live transcript's generation when it was recorded)
        self._pending: collections.deque[tuple[Utterance, int]] = collections.deque()
        self._turns: collections.deque[list[dict[str, Any]]] = collections.deque()
        self._max_turns = 0
        self._session: _Session | None = None
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._main: asyncio.Task | None = None
        self._wake: asyncio.Event | None = None
        self._timer: asyncio.TimerHandle | None = None
        self._ready = threading.Event()
        self._closed = False
        self._counts: collections.Counter[str] = collections.Counter()
        self._last: dict[str, Any] | None = None
        self.realtime = realtime  # the realtime speech route (SPEC 8), or None
        self._rt_lock: asyncio.Lock | None = None  # one realtime response at a time
        self._tagged_noted = False
        # server turns: the stream (its input job) -> the server turn its words join; streamed
        # utterances whose stream no server turn took yet; the skills, choices and conversation
        # state the last stream's opening offered (what the server's own answer may call)
        self._claims: collections.OrderedDict[Any, _ServerTurn] = collections.OrderedDict()
        # (the utterance, when it came: the worker's clock)
        self._unclaimed: collections.OrderedDict[Any, tuple[Utterance, float]] = (
            collections.OrderedDict()
        )
        # what _serve took off the queue and has not finished yet (a turn in service, before
        # it sets _active_turn): a server response then is refused as one while a turn runs
        self._serving: Any = None
        # the _serving item whose turn the voice service cut (step 9c): while it still ends
        # (also once its turn finished) the service's new answer is the next turn, no duplicate
        self._cut_serving: Any = None
        self._after_tasks: set[asyncio.Task] = set()  # after_turn waits (kept from the GC)
        # voice_service (CDR-0046): the robot texts and lines parked while they wait for their
        # start; the slot of the item _serve serves now (resolved when it parks) and its task
        self._waits: set[_Wait] = set()
        self._slot: asyncio.Future | None = None
        self._item_task: asyncio.Task | None = None
        if realtime is not None:
            realtime.base_instructions = self._base_instructions
            realtime.character = self._service_character
            realtime.situation = self._stream_situation
            realtime.burst_instructions = self._burst_instructions
            realtime.server_turn = self._server_response
            realtime.service_cut = self._service_cut
            realtime.service_stop = self._drop_waiting
            realtime.stream_session = self._stream_session
            realtime.connect_session = self._connect_session
            # the transcription hint is the name the prompt and the wake word use (SPEC 8)
            realtime.transcription_name = lambda: self._prompt_name(self.stack.effective())
        self.apply_config(stack.effective())

    # ----------------------------------------------------------------- lifecycle

    def start(self) -> None:
        """Start the worker thread and wait briefly for its loop."""
        self._thread = threading.Thread(target=self._run, name="conversation", daemon=True)
        self._thread.start()
        if not self._ready.wait(READY_TIMEOUT_S):
            log.warning("conversation: worker did not start in time")

    def close(self) -> None:
        """Cancel the turn in flight (its stream closes and its tokens are charged), stop the
        thread and drop the session. Close it before the speech output."""
        self._closed = True
        loop, main = self._loop, self._main
        if loop is not None and main is not None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(main.cancel)
        if self._thread is not None:
            shutdown.join(self._thread, JOIN_TIMEOUT_S)
        self._end_session("closed")
        with self._lock:
            dropped = [u for u, _ in self._pending]
            self._pending.clear()
        for utterance in dropped:  # never answered: they no longer hold the listening cue
            if isinstance(utterance, _Resume):  # its task ended with the loop
                continue
            if isinstance(utterance, _EventTurn):  # never announced: the announcer falls back
                _resolve(utterance.future, False)
                continue
            if isinstance(utterance, _ServerTurn):  # its response is cancelled, never played
                self.realtime.release(utterance.offer.request)
                continue
            self._heard_done(utterance)

    def apply_config(self, cfg: RoboEmotConfig) -> None:
        """Hot reload: the history cap follows the configuration (the rest is read from the stack
        at each turn)."""
        with self._lock:
            self._max_turns = cfg.conversation.history_turns
            dropped = self._cap_history()
        self._delete_items(dropped)

    def _cap_history(self) -> list[list[dict[str, Any]]]:
        """Drop the oldest turns beyond the cap (lock held); returns them."""
        dropped = []
        while len(self._turns) > self._max_turns:
            dropped.append(self._turns.popleft())
        return dropped

    def _delete_items(self, turns: list[list[dict[str, Any]]]) -> None:
        """Delete the realtime server's items of turns that left the history (SPEC 8,
        Conversation state): only those of the server session still open."""
        route = self.realtime
        if route is None:
            return
        for turn in turns:
            mark = turn[0].get("rt") if turn else None
            if mark:
                route.delete_items(*mark)

    # ----------------------------------------------------------------- input

    def submit(self, utterance: Utterance) -> bool:
        """Queue an utterance for an answer; only addressed final ones with text count. While a
        turn runs, at most ``conversation.pending_utterances`` wait and a newer one replaces the
        oldest. Safe from any thread (the listener's). Returns whether it was taken."""
        if self._closed or not (utterance.final and utterance.addressed and utterance.text.strip()):
            self._drop_audio(utterance)  # not answered: the server must not answer it either
            self._heard_done(utterance)
            return False
        if utterance.stream is not None:  # server turns: the server answers it on its own
            self._server_words(utterance)
            return True
        cfg = self.stack.effective()
        if self.clock() - self._barge_at <= cfg.conversation.stop_drop_window_s and (
            self._only_stop(utterance, cfg)
        ):
            self._counts["stop_consumed"] += 1  # the command that already stopped the robot
            self.events("unanswered", "stop_consumed")
            self._drop_audio(utterance)
            self._heard_done(utterance)
            return False
        limit = cfg.conversation.pending_utterances
        gen = NOT_RECORDED
        if self.transcript is not None:
            _, gen = self.transcript.begin(
                "user",
                utterance.text.strip(),
                utterance.language or cfg.conversation.language,
                source=words_source(utterance),
            )
        replaced = []
        with self._lock:
            while (old := self._oldest_utterance(limit)) is not None:
                replaced.append(old)
                self._counts["replaced"] += 1
            self._pending.append((utterance, gen))
        for old in replaced:
            self.events("unanswered", "replaced", limit=limit)
            self._drop_audio(old)  # never answered: the server must not answer it either
            self._heard_done(old)
        loop, wake = self._loop, self._wake
        if loop is not None and wake is not None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(wake.set)
        return True

    def _oldest_utterance(self, limit: int) -> Utterance | None:
        """Take the oldest waiting utterance when ``limit`` or more wait (lock held); a queued
        server turn is no utterance: its response is already playing on the server."""
        waiting = [i for i, (u, _) in enumerate(self._pending) if isinstance(u, Utterance)]
        if len(waiting) < limit:
            return None
        oldest = self._pending[waiting[0]][0]
        del self._pending[waiting[0]]
        return oldest  # type: ignore[return-value]

    def _drop_audio(self, utterance: Utterance) -> None:
        """Delete the server's user items of an utterance's audio (the realtime route's audio
        input) that no realtime response answered: otherwise the next ``response.create``
        would answer it (SPEC 8, Realtime speech route)."""
        if utterance.realtime is not None and self.realtime is not None:
            generation, items = utterance.realtime
            self.realtime.delete_items(generation, list(items))

    def _heard_done(self, utterance: Utterance) -> None:
        """An utterance whose audio the server transcribed is over (answered or not): it no
        longer holds the listening cue (keyed by its start stamp, as the listener began it; a
        second end is ignored by the cues)."""
        if utterance.realtime is not None:
            self.cues.listening_end(utterance.start_stamp)

    def after_turn(self, callback: Callable[[], None]) -> None:
        """Run ``callback`` once, after the open turn's last reply audio has ended, or at once
        when no turn is open. A skill uses it to act after the robot said what it says about it
        (``go_to_sleep``: the nap starts after the good night, SPEC 7A, 11). It waits for any
        turn queued meanwhile too. A turn that raises or is cancelled still runs them once
        (:meth:`_abandon`). Safe from any thread."""
        with self._lock:
            turn = self._active_turn
            if turn is not None and not turn.done:
                turn.after.append(callback)
                return
        self._run_after(callback)

    def _abandon(self, turn: _Turn, *, cancelled: bool) -> None:
        """A turn that raised or was cancelled before :meth:`_finish`: it is over, it is no
        longer the open turn, and its ``after_turn`` callbacks still run once (an armed nap
        still starts): after the reply audio, or at once when the worker itself is being
        cancelled (its loop ends)."""
        with self._lock:
            if turn.done:
                return
            turn.done = True
            after, turn.after = turn.after, []
            if self._active_turn is turn:
                self._active_turn = None
        if not after:
            return
        log.info("conversation: turn ended early, %d after-turn callback(s) kept", len(after))
        if cancelled or self._closed:
            for callback in after:
                self._run_after(callback)
        else:
            self._wait_after(after)

    def _wait_after(self, callbacks: list[Callable[[], None]]) -> None:
        """Start :meth:`_after_audio` for ``callbacks`` on the running loop, keeping the task."""
        task = asyncio.get_running_loop().create_task(self._after_audio(callbacks))
        self._after_tasks.add(task)
        task.add_done_callback(self._after_tasks.discard)

    async def _after_audio(self, callbacks: list[Callable[[], None]]) -> None:
        """Wait until no reply audio is queued or playing and no other turn is being served,
        then run ``callbacks`` (an ended turn's ``after_turn``) on the worker's loop."""
        while not self._closed:
            with self._lock:
                busy = self._serving is not None or bool(self._pending)
            if not busy and not self.speech.speaking_at(self.clock()):
                break
            await asyncio.sleep(AFTER_TURN_POLL_S)
        else:
            return
        for callback in callbacks:
            self._run_after(callback)

    @staticmethod
    def _run_after(callback: Callable[[], None]) -> None:
        """Run one after-turn callback; one that raises is logged by type and never ends the
        worker."""
        try:
            callback()
        except Exception as exc:
            log.warning("conversation: after-turn callback failed (%s)", type(exc).__name__)

    def _no_voice(self) -> bool:
        """Whether there is no local voice: the speech output was built for the cloud voice
        provider (a restart field, so the built backend, not the live config, decides)."""
        return bool(self.speech.backend.name == NO_VOICE)

    def local_voice(self) -> bool:
        """Whether a local voice can say a fixed line (``local_line``). Any thread."""
        return not self._no_voice()

    @staticmethod
    def _only_stop(utterance: Utterance, cfg: RoboEmotConfig) -> bool:
        """Whether the text is nothing but stop phrases of its language ("stop", "basta
        basta")."""
        keywords = cfg.voice.keywords.get(utterance.language)
        phrases = sorted(
            (p.split() for p in (normalise(x) for x in (keywords.stop if keywords else [])) if p),
            key=len,
            reverse=True,
        )
        words = normalise(utterance.text).split()
        while words:
            hit = next((p for p in phrases if words[: len(p)] == p), None)
            if hit is None:
                return False
            words = words[len(hit) :]
        return True

    def note_presence(self, now: float, speaker: str | None = None) -> None:
        """The session's person is still in view (app tick): keeps it alive. ``speaker`` is who
        is in view now (registry id, None when unknown); anyone else does not refresh it."""
        with self._lock:
            if self._session is not None and self._session.speaker == speaker:
                self._session.last_active = now

    # ----------------------------------------------------------------- session

    def in_session(self) -> bool:
        """Whether a conversation session is open (the idle runner waits while it is)."""
        with self._lock:
            return self._session is not None

    def expire(self, now: float) -> bool:
        """End the session when it has been idle for ``session_timeout_min``; returns whether it
        ended. The loop's timer calls it; tests call it with their own clock. It also ends an
        idle skill pack first (``skill_packs.idle_end_s``)."""
        if self.skill_packs is not None:
            self.skill_packs.tick()
        timeout = self._timeout_s()
        with self._lock:
            session = self._session
            if session is None or now - session.last_active < timeout:
                return False
        self._end_session("timeout")
        return True

    def _timeout_s(self) -> float:
        return self.stack.effective().conversation.session_timeout_min * SECONDS_PER_MIN

    def _end_session(self, why: str) -> None:
        with self._lock:
            had = self._session is not None
            self._session = None
            self._turns.clear()
            self._confirm = None
            self._tail = None
        if self.skill_packs is not None:
            self.skill_packs.end("conversation_end")
        if had:
            log.debug("conversation: session ended (%s)", why)
            if self.realtime is not None and why != "closed":
                self.realtime.close_soon("conversation_end")  # the server session ends with it

    def _skill_pack_heard(self, addressed: bool) -> None:
        """A person's turn starts: an idle skill pack ends first, then addressed speech starts
        its idle time again (``skill_packs.idle_end_s``)."""
        if self.skill_packs is None:
            return
        self.skill_packs.tick()
        if addressed:
            self.skill_packs.heard_addressed()

    def _with_skill_packs(self, text: str) -> str:
        """``text`` followed by the skill pack catalogue, the active skill pack and pending end
        lines (SPEC 8; design 2026-11-24-skill-packs 5.4, 5.5). After the fixed parts, so the
        cached prefix of the instructions stays the same."""
        extra = self.skill_packs.instructions() if self.skill_packs is not None else ""
        return f"{text}\n{extra}" if extra and text else (extra or text)

    def _who(self) -> str | None:
        try:
            return self._speaker()
        except Exception as exc:
            log.warning("conversation: speaker unavailable (%s)", type(exc).__name__)
            return None

    def _touch(self, now: float, speaker: str | None) -> None:
        """Start the session if none is open and stamp the activity. A session belongs to the
        person who opened it: another speaker (a different known person, or an unknown one
        taking over a known person's session, or the reverse) ends it first, so nobody inherits
        someone else's history. Two unknown speakers cannot be told apart and share a session."""
        with self._lock:
            s = self._session
            other = s is not None and s.speaker != speaker
        if other:
            self._end_session("speaker changed")
            self._counts["speaker_changes"] += 1
        with self._lock:
            if self._session is None:
                self._session = _Session(now, speaker)
                self._counts["sessions"] += 1
            else:
                self._session.last_active = now
        self._arm_timer(self._timeout_s())

    def _arm_timer(self, delay_s: float) -> None:
        loop = self._loop
        if loop is None:
            return
        if self._timer is not None:
            self._timer.cancel()
        self._timer = loop.call_later(delay_s, self._on_timer)

    def _on_timer(self) -> None:
        self._timer = None
        now = self.clock()
        if self.expire(now):
            return
        with self._lock:
            session = self._session
        if session is not None:
            self._arm_timer(max(0.0, session.last_active + self._timeout_s() - now))

    # ----------------------------------------------------------------- loop thread

    def _run(self) -> None:
        try:
            asyncio.run(self._serve())
        except asyncio.CancelledError:
            pass
        finally:
            self._ready.set()

    async def _serve(self) -> None:
        self._loop, self._main = asyncio.get_running_loop(), asyncio.current_task()
        self._wake = asyncio.Event()
        self._rt_lock = asyncio.Lock()
        self._ready.set()
        loop = asyncio.get_running_loop()
        while not self._closed:
            with self._lock:
                item = self._pending.popleft() if self._pending else None
                head: Any = item[0] if item is not None else None
                back = head.wait if isinstance(head, _Resume) else None
                if back is not None and (back.dropped or not back.parked or back.task is None):
                    continue  # it ended meanwhile (a stop, a forget, a cancel)
                self._serving = back.item if back is not None else head
                # the slot: resolved when the item parks (a voice_service text waits for its
                # start, CDR-0046), so the next item is served meanwhile
                slot = self._slot = loop.create_future() if item is not None else None
            if item is None:
                if not self._service_route(self.stack.effective()):
                    await self._wake.wait()
                else:  # an idle voice_service session takes a changed character (step 10)
                    await self._renew_character()
                    with contextlib.suppress(TimeoutError):
                        async with asyncio.timeout(CHARACTER_CHECK_S):
                            await self._wake.wait()
                self._wake.clear()
                continue
            if back is not None:  # a parked text's start came: it goes on in this slot
                task = back.task
                assert task is not None
                _settle(back.granted)
            else:
                task = loop.create_task(self._serve_item(item))
            self._item_task = task
            assert slot is not None
            try:
                await asyncio.wait({task, slot}, return_when=asyncio.FIRST_COMPLETED)
            except asyncio.CancelledError:
                task.cancel()
                with self._lock:
                    parked = [w.task for w in self._waits if w.task is not None]
                for t in parked:
                    t.cancel()
                raise
            finally:
                with self._lock:
                    self._serving = self._cut_serving = None
                    self._slot = self._item_task = None

    async def _serve_item(self, item: tuple[Any, int]) -> None:
        """One item of the queue (its own task: a voice_service text that waits for its start
        parks it, CDR-0046); one bad turn must not end the worker."""
        try:
            if isinstance(item[0], _ServerTurn):
                await self._answer_server(item[0])
            elif isinstance(item[0], _EventTurn):
                await self._answer_event(item[0])
            else:
                await self._answer(*item)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # one bad turn must not end the worker
            self._counts["errors"] += 1
            log.warning("conversation: turn failed (%s)", type(exc).__name__)

    async def _renew_character(self) -> None:
        """(The loop, idle.) Let the ``voice_service`` route renew its session for a changed
        character (``RealtimeRoute.renew_character``) while nothing waits for the worker, no
        turn runs and no reply plays; the route checks its own side (no conversation open, no
        request, no segment waiting) and that the character really changed."""
        route = self.realtime
        with self._lock:
            busy = bool(self._pending) or self._active_turn is not None
        if not isinstance(route, RealtimeRoute) or busy:  # a route stand-in renews nothing
            return
        renew = route.renew_character
        try:
            if self.speech.speaking_at(self.clock()):
                return  # a reply still plays
            await asyncio.get_running_loop().run_in_executor(None, renew)
        except Exception as exc:
            log.warning("conversation: character renewal: %s", type(exc).__name__)

    @staticmethod
    def _service_route(cfg: RoboEmotConfig) -> bool:
        """Whether the decided voice's realtime route is a ``voice_service`` one (step 10: no
        per-response instructions; the character and the situation carry what it needs)."""
        route = active_realtime_route(cfg)
        return route is not None and route.protocol == VOICE_SERVICE_PROTOCOL

    def _build_situation(self, *, profile: bool = True) -> str:
        """(The loop.) The ``situation`` of this moment for a ``voice_service`` session
        (``service_situation``): the mood, the quiet hours, the radio the robot plays, the
        person summary (left out with ``profile`` False: a greeting) and the scene summary,
        under the conversation's caps. A summary source that raises raises here: no situation
        rather than an old one."""
        cfg = self.stack.effective()
        conv = cfg.conversation
        state = self.affect.state(self.clock())
        return service_situation(
            speaker=self._profile(conv.profile_summary_max_chars) if profile else None,
            scene=self._scene(conv.scene_summary_max_chars),
            mood=f"{state.label}, intensity {state.intensity:.1f}",
            quiet=bool(self.night()),
            playing=self._media(),
            summary_max_chars=(conv.profile_summary_max_chars, conv.scene_summary_max_chars),
        )

    def _stream_situation(self) -> str | None:
        """The situation for a stream's opening (the route asks on the stream thread, never the
        audio thread): built on the loop for this moment, waited for at most
        ``SITUATION_WAIT_S``. Late (``situations_late``) or failed (``situations_failed``, a
        summary source raised): None, and the sound goes at once without a new one."""
        loop = self._loop
        if loop is None or self._closed:
            self._counts["situations_late"] += 1
            return None

        async def build() -> str:
            return self._build_situation()

        future = asyncio.run_coroutine_threadsafe(build(), loop)
        try:
            text = future.result(SITUATION_WAIT_S)
        except concurrent.futures.TimeoutError:
            future.cancel()
            self._counts["situations_late"] += 1
            return None
        except Exception as exc:
            log.warning("conversation: situation unavailable (%s)", type(exc).__name__)
            self._counts["situations_failed"] += 1
            return None
        self._counts["situations_built"] += 1
        return text

    def _send_situation(self, turn: _Turn) -> None:
        """(The loop.) Right before a text the robot sends on a ``voice_service`` session: the
        situation of this moment (without the person summary for a turn with ``profile``
        False). One that fails to build is counted and the text goes without it."""
        try:
            text = self._build_situation(profile=turn.profile)
        except Exception as exc:
            log.warning("conversation: situation unavailable (%s)", type(exc).__name__)
            self._counts["situations_failed"] += 1
            return
        self._counts["situations_built"] += 1
        route = self.realtime
        if isinstance(route, RealtimeRoute):  # a route stand-in takes none
            route.send_situation(text)

    # ----------------------------------------------------------------- one turn

    def _register_for(self, cfg: RoboEmotConfig) -> RegisterParams:
        """The persona-shaped active register; the configured register, persona-shaped, before
        the first tick or when it cannot be read."""
        try:
            active = self._register()
        except Exception as exc:
            log.warning("conversation: register unavailable (%s)", type(exc).__name__)
            active = None
        if active is None:
            return apply_to_register(cfg.register.params, effects(cfg.persona))
        return active

    def _summary(self, source: Callable[[int], str | None], cap: int) -> str | None:
        try:
            return source(cap)
        except Exception as exc:  # a missing record must not stop the answer
            log.warning("conversation: summary unavailable (%s)", type(exc).__name__)
            return None

    def _history(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {**m, "content": m["content"] + INTERRUPTED_MARK} if m.get("interrupted") else m
                for turn in self._turns
                for m in turn
            ]

    # ----------------------------------------------------------------- barge-in

    def mark_interrupting(self) -> None:
        """First step of a barge-in, before the speech is stopped: from now on the turn in
        flight says nothing more, so a sentence it queues between the stop and ``interrupt``
        cannot play. Any thread."""
        with self._lock:
            if self._active_turn is not None:
                self._active_turn.interrupted = True

    def interrupt(self) -> bool:
        """Barge-in or the stop keyword (SPEC 8 stage 8), from any thread, after the speech was
        stopped: cancel the answer in flight (its stream is closed and charged), or, when the
        stream already ended and only the speech was running, cut the turn's history entry back
        to the sentences that were heard. A question cut off before it finished is no longer
        pending. With no turn active, every text or line that waits for its start on a
        ``voice_service`` route is dropped (``_stop_waiting``). Returns whether there was
        anything to cut."""
        with self._lock:
            self._barge_at = self.clock()
            turn = self._active_turn
            if turn is not None:
                turn.interrupted = turn.stopped = turn.speech_stopped = True
            self._drop_unheard_question()
        if turn is None:
            dropped = self._stop_waiting()
            self._settle_reply()
            return self._trim_tail() or dropped
        self._counts["interrupts"] += 1
        loop = self._loop
        if loop is not None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._cancel_inner)
        return True

    def _settle_reply(self) -> None:
        """A barge-in after the stream ended: the last reply in the live transcript becomes the
        sentences that played, marked interrupted (nothing played removes it)."""
        with self._lock:
            reply, self._reply = self._reply, None
        if reply is None or self.transcript is None:
            return
        seq, queued = reply
        heard = [text for job, text in queued if self.speech.played(job)]
        if len(heard) < len(queued):
            self.transcript.settle(seq, " ".join(heard), interrupted=True)

    def _drop_unheard_question(self) -> None:
        """Forget a pending confirmation unless its question finished playing before now
        (called with the lock held). A cut-off question was not heard to the end."""
        pending = self._confirm
        if pending is None:
            return
        ended = self.speech.ended_at(pending.job)
        if not self.speech.played(pending.job) or ended is None or ended > self.clock():
            self._confirm = None
            self._counts["confirm_cut"] += 1

    def _cancel_inner(self) -> None:
        inner = self._inner
        if inner is not None and not inner.done():
            inner.cancel()

    def _trim_tail(self) -> bool:
        """A barge-in after the latest turn's stream ended: cut its history entry back to what
        was heard. An entry left empty (an event turn's only reply, none of it heard) leaves
        the history, and its realtime server items are deleted with it."""
        orphans: list[list[dict[str, Any]]] = []
        with self._lock:
            trimmed = self._trim_tail_locked(orphans)
        self._delete_items(orphans)
        return trimmed

    def _trim_tail_locked(self, orphans: list[list[dict[str, Any]]]) -> bool:
        """``_trim_tail`` with the lock held; an emptied entry goes to ``orphans``."""
        tail = self._tail
        if tail is None or tail.cut or not any(tail.messages is m for m in self._turns):
            return False
        tail.cut = True
        if tail.rt is not None:
            return self._trim_realtime_tail(tail, orphans)
        played = [text for job, text in tail.queued if self.speech.played(job)]
        if len(played) == len(tail.queued):
            return False
        if played:
            tail.messages[-1].update(content=" ".join(played), interrupted=True)
        else:
            self._pop_reply(tail, orphans)
        self._counts["history_trimmed"] += 1
        return True

    def _pop_reply(self, tail: _Tail, orphans: list[list[dict[str, Any]]]) -> None:
        """Drop the tail's reply message (none of it was heard; lock held). When that leaves
        the entry empty (an event turn keeps no user line), the entry leaves the history, so it
        takes no ``history_turns`` slot, and its ``rt`` mark, which sat on that message, goes
        to ``orphans`` so its server items are deleted."""
        mark = tail.messages[0].get("rt")
        tail.messages.pop()
        if tail.messages:
            return
        self._turns = collections.deque(t for t in self._turns if t is not tail.messages)
        self._tail = None
        if mark:
            orphans.append([{"rt": mark}])

    def _trim_realtime_tail(self, tail: _Tail, orphans: list[list[dict[str, Any]]]) -> bool:
        """``_trim_tail`` for a realtime reply still playing after its response ended: the
        server's items are truncated at what played (when its session is still the same) and
        the history keeps the words heard (lock held)."""
        route = self.realtime
        assert tail.rt is not None
        same = route is not None and route.generation == tail.rt_gen
        heard = truncate_played(route if same else _NoSend(), self.speech, tail.rt)
        kept, partial = [], False
        for job, text in tail.queued:
            fraction = heard.get(job)
            if fraction is None:
                partial = True
                continue
            if fraction < 1.0:
                text, partial = heard_words(text, fraction), True
            if text:
                kept.append(text)
        if not partial:
            return False
        if kept:
            tail.messages[-1].update(content=" ".join(kept), interrupted=True)
        else:
            self._pop_reply(tail, orphans)
        self._counts["history_trimmed"] += 1
        return True

    async def _answer(self, utterance: Utterance, ring_gen: int = NOT_RECORDED) -> None:
        """Answer one utterance; whatever fails, it no longer holds the listening cue."""
        try:
            await self._answer_turn(utterance, ring_gen)
        finally:
            self._heard_done(utterance)

    async def _answer_turn(self, utterance: Utterance, ring_gen: int) -> None:
        now = self.clock()
        cfg = self.stack.effective()
        self.apply_config(cfg)
        router = self.hub.sync(cfg)
        self.expire(now)
        speaker = self._who()
        self._touch(now, speaker)
        self._skill_pack_heard(utterance.addressed)
        register = self._register_for(cfg)
        turn = _Turn(
            utterance,
            cfg,
            utterance.language or cfg.conversation.language,
            register,
            self.speech.new_utterance(),
            max_story_sentences(cfg, register),
            speaker=speaker,
        )
        turn.ring_gen = ring_gen
        turn.began = now
        turn.stamps["heard"] = utterance.last_speech_stamp
        if cfg.voice.realtime_route.skip_tool:
            turn.conversation = self._conversation_state(utterance, cfg, now)
        self.affect.new_turn()
        with self._lock:
            self._active_turn = turn
        try:
            if utterance.local_only:  # its audio left, no transcript came: not_heard showed
                turn.outcome = "not_heard"
            else:
                with self._lock:
                    self._person_at = now
                await self._respond(turn, router, now)
        except BaseException as exc:
            self._abandon(turn, cancelled=isinstance(exc, asyncio.CancelledError))
            raise
        finally:
            self._end_inner(turn)
            if not (turn.rt_audio or turn.rt_force_text):  # a retry dropped them already
                self._drop_audio(utterance)
        self._finish(turn)

    async def _respond(
        self, turn: _Turn, router: Any, now: float, ready: bool | None = None
    ) -> None:
        """The answer: the pending confirmation, the realtime route, else the chat routes (or,
        without a local voice, the cue in their place); then the fixed lines it left.
        ``ready``: whether the realtime route is ready, when the caller already asked."""
        if ready is None:
            ready = await self._realtime_ready(turn)
        if ready:
            turn.voice = "realtime"
        if turn.event:  # the session is open, or the chat request goes now
            turn.event_from = self.clock()
        answered = False if turn.event else self._confirmation_reply(turn, now)
        if not answered and turn.voice == "realtime":
            answered = await self._realtime_retried(turn)
        if not answered:
            turn.voice = "local"
            if self._no_voice():
                # owner decision 2026-10-30: the cue only, no chat request (a silent chat turn
                # would be _converse here: _say_local already drops every sentence); after
                # the retries the sorry clip, when there is one, says it in the cloud voice
                if turn.rt_gave_up and self._play_clip("sorry") == "played":
                    turn.outcome, turn.fell_back = "realtime_lost", True
                    self._apologised(turn)
                else:
                    self._unvoiced(turn, router)
            else:
                await self._converse(turn, router)  # failing, it says the sorry line
                if turn.rt_gave_up and turn.spoken and not turn.fell_back:
                    self._retry_event(turn, "backup")  # the chat route answered: no apology
        await self._speak_lines(turn)

    def _unvoiced(self, turn: _Turn, router: Any) -> None:
        """The realtime route cannot answer and there is no local voice (SPEC 8, Non-verbal
        cues): no chat request, since nobody would hear its answer. While the network is down,
        the offline reaction (the puzzled gesture and the offline cue); else the fallback cue."""
        if router.offline:
            turn.outcome = "offline"
            if not turn.event:  # an event turn's fallback is the announcer's
                self.responder.speech_while_offline(self.clock(), turn.language)
            return
        turn.outcome = "no_voice"
        self._say_fallback(turn)

    # ----------------------------------------------------------------- realtime route

    async def _realtime_ready(self, turn: _Turn) -> bool:
        """Whether this turn goes to the realtime route: it is configured, may answer and is
        connected (a connect runs off the loop, within ``connect_timeout_s``). A route in
        realtime mode that is not ready is a fallback at start (the local pipeline answers)."""
        route = self.realtime
        if route is None or not decide(turn.cfg).realtime:
            return False
        if turn.utterance.local_only:  # its audio went, no transcript came: the chat routes
            return False
        loop = asyncio.get_running_loop()
        try:
            ready = await loop.run_in_executor(None, route.ready, turn.cfg)
        except Exception as exc:
            log.warning("conversation: realtime route: %s", type(exc).__name__)
            ready = False
        if not ready:
            route.count("fallbacks_start")
            turn.rt_failure, turn.rt_detail = "not_ready", route.reason or route.state
        elif turn.cfg.voice.mood_source == "llm_tagged" and not self._tagged_noted:
            self._tagged_noted = True
            log.info("conversation: realtime route: mood_source llm_tagged acts as auto")
        return bool(ready) and not turn.interrupted

    def _conversation_state(self, utterance: Utterance, cfg: RoboEmotConfig, now: float) -> str:
        """Whether a conversation with the robot is in progress for this turn (SPEC 8,
        Conversation start): ``addressed`` when the wake gate's wake decision holds (a wake
        phrase, or the bare name in a short final: never the name inside a longer sentence),
        ``in_progress`` while a confirmation waits or the robot's last spoken answer ended at
        most ``conversation_span_s`` ago, else ``none``."""
        return self._state_of(utterance.wake_word, cfg, now)

    def _state_of(self, wake_word: bool, cfg: RoboEmotConfig, now: float) -> str:
        """``_conversation_state`` from the wake decision alone (no loop: any thread)."""
        if wake_word:
            return ADDRESSED
        span = cfg.voice.realtime_route.conversation_span_s
        with self._lock:
            recent = self._confirm is not None or now - self._spoke_at <= span
        return IN_PROGRESS if recent else NO_CONVERSATION

    def _base_instructions(self, *, tone_rule: bool | None = None) -> str:
        """Parts 1 to 4 for the realtime route's ``session.update`` (no mood-tag rule). The tone
        tool's rule follows the tool: ``tone_rule`` says whether the update it goes with offers
        ``note_tone``; None (an update that leaves the tools as they are: the connect, an audio
        burst) asks whether the session holds it now (``tools_offered``). '' on a
        ``voice_service`` route: none is built (its ``hello`` carries the character)."""
        cfg = self.stack.effective()
        if self._service_route(cfg):
            return ""
        if tone_rule is None:
            route = self.realtime
            tone_rule = route is not None and TONE_TOOL in route.tools_offered
        return self._with_skill_packs(
            realtime_instructions(
                cfg,
                self._register_for(cfg),
                robot_name=self._prompt_name(cfg),
                extra_names=self._prompt_extra_names(cfg),
                tone_rule=tone_rule,
            )
        )

    def _service_character(self) -> dict[str, str]:
        """The robot's character for a ``voice_service`` session's ``hello`` (asked on the
        client thread at each connect): persona, body and safety from the same parts as the
        system prompt, for the persona-shaped active register and the robot's names
        (``service_character``; raises ``CharacterBlocked`` when the route must be blocked)."""
        cfg = self.stack.effective()
        return service_character(
            cfg,
            self._register_for(cfg),
            robot_name=self._prompt_name(cfg),
            extra_names=self._prompt_extra_names(cfg),
        )

    def _burst_instructions(self, job: Any) -> str:
        """An audio burst's ``session.update`` instructions (asked on the input thread, no
        loop): parts 1 to 4 as ``_base_instructions`` gives them, plus, with ``skip_tool``, the
        conversation hint of the burst's state: ``addressed`` when the local wake decision held
        for it (``job.wake_word``), else ``in_progress`` or ``none``. A server that answers the
        commit by itself (Gemini) reads only these; the mood, the summaries and the replay stay
        in ``response.create``, so the text changes only with the state (SPEC 8). '' on a
        ``voice_service`` route (step 10)."""
        route = self.realtime
        tone_rule = route is not None and TONE_TOOL in route.tools_offered
        cfg = self.stack.effective()
        if self._service_route(cfg):
            return ""
        state = None
        if cfg.voice.realtime_route.skip_tool:
            state = self._state_of(job.wake_word, cfg, self.clock())
        return self._with_skill_packs(
            realtime_instructions(
                cfg,
                self._register_for(cfg),
                robot_name=self._prompt_name(cfg),
                extra_names=self._prompt_extra_names(cfg),
                tone_rule=tone_rule,
                conversation=state,
            )
        )

    def _delivery(self, turn: _Turn) -> Delivery:
        """The delivery of a realtime reply: the volume (applied as gain) and the mood's
        voice instructions; rate, pitch and pauses are lost (SPEC 8)."""
        cfg = turn.cfg
        state = self.affect.state(self.clock())
        return compose_delivery(
            cfg.voice,
            register=turn.register,
            circadian=self._circadian(),
            mood=state.label,
            intensity=state.intensity,
            persona=effects(cfg.persona),
            seed=turn.speech_id,
        )

    def _rt_instructions(
        self,
        turn: _Turn,
        delivery: Delivery,
        *,
        line: bool = False,
        generation: int | None = None,
    ) -> str:
        """``response.create`` instructions: parts 1 to 5, the turns the server's session does
        not hold (after a reconnect), and the mood's voice instructions. A fixed ``line`` leaves
        out the skip rule and the conversation hint (the server must say it, not judge it), and
        the tone rule too, as do the round after a tone-only response and every tool round
        after the first. The ask rule (``expression.reactions.model_asks``, SPEC 8 Robot
        expression) goes with a turn clearly meant for the robot: the wake decision
        (``addressed``) or the voice-at-face rule; never with a fixed line or an event turn.
        ``generation``: the session the replay is for (default: the current one). On a
        ``voice_service`` route none is built ('', step 10): the session's character and the
        situation sent before the sound or text carry what the service reads."""
        cfg, conv = turn.cfg, turn.cfg.conversation
        if self._service_route(cfg):
            return ""
        state = self.affect.state(self.clock())
        meant = turn.conversation == ADDRESSED or turn.utterance.at_face
        ask = cfg.expression.reactions.model_asks and meant and not (line or turn.event)
        system = build_messages(
            system=self._with_skill_packs(
                realtime_instructions(
                    cfg,
                    turn.register,
                    language=turn.language,
                    robot_name=self._prompt_name(cfg),
                    extra_names=self._prompt_extra_names(cfg),
                    skip_rule=not (line or turn.event),
                    conversation=None if line else turn.conversation,
                    tone_rule=not (line or turn.tone_retry or turn.rounds or turn.event),
                    ask_rule=ask,
                )
            ),
            profile_summary=(
                self._summary(self._profile, conv.profile_summary_max_chars)
                if turn.profile
                else None
            ),
            scene_summary=self._summary(self._scene, conv.scene_summary_max_chars),
            history=[],
            user_text="",
            affect=f"{state.label}, intensity {state.intensity:.1f}",
            summary_max_chars=(conv.profile_summary_max_chars, conv.scene_summary_max_chars),
        )[0]["content"]
        if generation is None:
            generation = self.realtime.generation
        with self._lock:
            missing = [t for t in self._turns if not t or t[0].get("rt", (None,))[0] != generation]
        mood = delivery.instructions if cfg.voice.realtime_route.mood_instructions else ""
        # an announcement plays at day volume, so it is not whispered either (SPEC 7A)
        whisper = cfg.circadian.quiet_hours_instructions if self.night() and not turn.event else ""
        return "\n".join(p for p in (system, replay_block(missing), mood, whisper) if p)

    async def _realtime_turn(self, turn: _Turn) -> bool:
        """Answer through the realtime route; False when nothing played and the session was
        lost (or refused the response): the chat routes then answer this turn."""
        inner = self._inner = turn.rt_inner = asyncio.ensure_future(self._realtime_rounds(turn))
        if turn.interrupted:
            inner.cancel()
        try:
            return await self._realtime_answer(turn, inner)
        finally:
            self._emit_tone(turn)

    async def _realtime_retried(self, turn: _Turn) -> bool:
        """``_realtime_turn``, asked again while its reply is lost before the robot said
        anything (SPEC 8, Lost reply retry): a person's turn with words, no newer utterance
        waiting, at most ``retry.max_retries`` more attempts, each started within
        ``retry.total_budget_s`` of the first loss; the first one announced with the
        ``retrying`` clip. False when it stays unanswered (``rt_gave_up`` once a retry ran or
        the turn has no words to resend); a newer utterance ends it unanswered, no apology."""
        answered = await self._realtime_turn(turn)
        retry = turn.cfg.voice.realtime_route.retry
        if answered or not retry.enabled or turn.event or turn.interrupted:
            if answered and turn.rt_lost is not None:
                self._retry_counts[f"skipped_{turn.rt_lost}"] += 1
            return answered
        if not turn.utterance.text.strip():  # a server turn whose words never came
            self._retry_counts["skipped_no_words"] += 1
            turn.rt_gave_up = True
            return False
        first, attempt = self.clock(), 0
        while attempt < retry.max_retries:
            if self._newer_utterance():
                self._retry_counts["skipped_newer_utterance"] += 1
                turn.outcome = "realtime_lost"
                return True
            if self.clock() - first >= retry.total_budget_s:
                self._retry_counts["skipped_budget"] += 1
                break
            attempt = turn.rt_retries = attempt + 1
            self._retry_counts["attempts"] += 1
            self.events("reply", "retry", attempt=attempt, limit=retry.max_retries)
            announce = attempt == 1 and retry.announce_first_retry
            if announce and self._play_clip("retrying") == "played":
                turn.filled = True  # one status clip per wait: no thinking clip after it
            wait_until = min(self.clock() + retry.reconnect_wait_s, first + retry.total_budget_s)
            ready = await self._retry_ready(turn, wait_until)
            if turn.interrupted:  # a barge-in: nothing more is said over the person
                turn.outcome = "interrupted"
                return True
            if self._newer_utterance():
                self._retry_counts["skipped_newer_utterance"] += 1
                turn.outcome = "realtime_lost"
                return True
            if not ready:
                turn.rt_failure, turn.rt_detail = "not_ready", self.realtime.reason
                continue
            self._retry_reset(turn)
            if await self._realtime_turn(turn):
                if turn.rt_lost is not None:
                    self._retry_counts[f"skipped_{turn.rt_lost}"] += 1
                else:
                    self._retry_counts[f"recovered_{attempt}"] += 1
                    self.events("reply", "recovered", attempt=attempt, limit=retry.max_retries)
                return True
            if turn.interrupted:  # a barge-in: nothing more is said over the person
                turn.outcome = "interrupted"
                return True
        if attempt == 0:
            return False
        turn.rt_gave_up = True
        self._retry_counts["gave_up"] += 1  # its Live event comes with the apology, if one is said
        return False

    def _retry_event(self, turn: _Turn, reason: str) -> None:
        """The Live tab's ``reply`` event ``reason`` for ``turn``'s lost reply, with the retries
        that ran (SPEC 8, Lost reply retry; SPEC 12A)."""
        limit = turn.cfg.voice.realtime_route.retry.max_retries
        self.events("reply", reason, attempt=turn.rt_retries, limit=limit)

    def _apologised(self, turn: _Turn) -> None:
        """The robot said, or played, its apology for ``turn``'s lost reply: ``gave_up``."""
        self._retry_event(turn, "gave_up")

    def _newer_utterance(self) -> bool:
        """Whether a person's newer words wait for the worker (an utterance, or a response the
        server created for a stream): they win over a retry."""
        with self._lock:
            return any(isinstance(u, (Utterance, _ServerTurn)) for u, _ in self._pending)

    async def _retry_ready(self, turn: _Turn, until: float) -> bool:
        """Whether the realtime route is ready for a retry by ``until`` (the worker's clock):
        asked off the loop every ``RETRY_POLL_S`` (a route in its reconnect backoff says no at
        once); False at once after a barge-in or when a newer utterance waits (it wins)."""
        route, loop = self.realtime, asyncio.get_running_loop()
        while not (turn.interrupted or self._newer_utterance()):
            try:
                ready = await loop.run_in_executor(None, route.ready, turn.cfg)
            except Exception as exc:
                log.warning("conversation: realtime route: %s", type(exc).__name__)
                ready = False
            if ready:
                return True
            if self.clock() >= until:
                return False
            await asyncio.sleep(RETRY_POLL_S)
        return False

    def _retry_reset(self, turn: _Turn) -> None:
        """Before a retry: the failed attempt's server items still held, and the utterance's
        audio items no attempt answered, are deleted on the session that holds them (the same
        words must not be there twice); the turn's per-attempt state is cleared, and the words
        go as text (``rt_force_text``)."""
        if turn.rt_items:
            self.realtime.delete_items(turn.rt_gen, list(turn.rt_items))
            turn.rt_items.clear()
        if not (turn.rt_audio or turn.rt_force_text):  # a failure before the request went
            self._drop_audio(turn.utterance)
        turn.rt_force_text, turn.rt_audio = True, False
        turn.rt_failure = turn.rt_detail = turn.rt_run = turn.rt_round = None
        turn.rt_tones = {}
        turn.rounds = turn.exchange_spoken = 0
        turn.exchange = []
        turn.tone_retry = turn.cut = turn.rt_partial = turn.rt_cut = False
        turn.outcome = "ok"

    async def _reply_filler(self, turn: _Turn) -> None:
        """``retry.filler_after_s`` after an attempt's request, while none of the turn's reply
        audio came, the robot's ``thinking`` clip plays, at most once per turn (none after the
        listener's for its transcript, or the ``retrying`` clip); the reply queues behind it.
        Cancelled when the attempt ends (SPEC 8, Lost reply retry)."""
        await asyncio.sleep(turn.cfg.voice.realtime_route.retry.filler_after_s)
        run = turn.rt_run
        if turn.filled or turn.interrupted or turn.done or turn.skipped:
            return
        if (run is not None and run.reply.first_audio is not None) or turn.spoken:
            return  # its reply began: a clip now would only hold it back
        if self.speech.first_audio_at(turn.speech_id) is not None:
            return
        outcome = self._play_clip("thinking")
        turn.filled = outcome == "played"
        if outcome != "refused":
            self._fillers["reply"][outcome] += 1

    def _play_clip(self, kind: str) -> ClipPlay:
        """``play_clip``; one that raises is logged by type and counts as refused."""
        try:
            return self.play_clip(kind)
        except Exception as exc:
            log.warning("conversation: %s clip failed (%s)", kind, type(exc).__name__)
            return "refused"

    async def _realtime_answer(self, turn: _Turn, inner: asyncio.Future) -> bool:
        """``_realtime_turn`` once its rounds run in ``inner``."""
        try:
            return bool(await inner)
        except asyncio.CancelledError:
            if not ((turn.interrupted or turn.stopped) and inner.cancelled()):
                inner.cancel()
                raise
            turn.outcome = "skipped" if turn.skipped else "interrupted"  # the skip came first
            return True
        except Exception as exc:
            log.warning("conversation: realtime turn failed (%s)", type(exc).__name__)
            turn.rt_failure, turn.rt_detail = "exception", exception_code(exc)
            if turn.skipped:  # never answered by the chat routes
                return self._skip(turn)
            # a response in flight was already abandoned (cancelled) by its run; the failing
            # round's audio is stopped with the rest
            run = turn.rt_run
            if run is not None:
                turn.rt_jobs += [j for j in run.reply.jobs if j not in turn.rt_jobs]
            answered = self._realtime_lost(turn)
            turn.outcome = "error"
            return answered

    async def _realtime_rounds(self, turn: _Turn) -> bool:
        """The transcript as ``input_text``, then one response per round: tool calls run as
        they arrive, their results go back as ``function_call_output`` and one more response
        is asked, until the reply has no call, a skill ends the turn, the reply spoke and
        called only fire-and-forget skills (``follow_up=False``: their results go back, no
        response follows) or ``conversation.max_tool_rounds`` rounds ran (the next request has
        ``tool_choice: none``; a call after that gets an error result and ends the turn). The
        tone tool is offered in the first round only."""
        route = self.realtime
        assert self._rt_lock is not None
        async with _LockHold(self._rt_lock) as lock:
            turn.rt_lock = lock  # a voice_service text that waits for its start gives it up
            # no other utterance's audio lands between this turn's response.create calls; a
            # server turn holds it from its first one (a skill's follow-up): a stream that opens
            # while the server's own answer runs is a duplicate (SPEC 8, Server turns)
            if turn.server is None or turn.rt_force_text:
                self._hold(turn)
            try:
                return await self._realtime_rounds_held(turn)
            finally:
                if turn.rt_filler is not None:
                    turn.rt_filler.cancel()
                    turn.rt_filler = None
                if turn.rt_hold:
                    turn.rt_hold = False
                    route.release_input()

    def _hold(self, turn: _Turn) -> None:
        """The turn holds the audio input (once): no stream opens and no burst goes until it
        ends."""
        if not turn.rt_hold:
            turn.rt_hold = True
            self.realtime.hold_input()

    async def _realtime_rounds_held(self, turn: _Turn) -> bool:
        """``_realtime_rounds`` with ``_rt_lock`` held and the audio input held."""
        route, conv = self.realtime, turn.cfg.conversation
        rt_cfg = turn.cfg.voice.realtime_route
        # an event turn is never skipped and has no user voice to note the tone of
        skip, tone = rt_cfg.skip_tool and not turn.event, rt_cfg.tone_tool and not turn.event
        server = None if turn.rt_force_text else turn.server  # a retry is always robot-asked
        adopt = server.offer.request if server is not None else None
        if server is None:
            # nothing goes to a session an abandoned request still holds: wait it out first
            # (an expiry resets it), then make sure a session is up for this turn
            await wait_in_order(route, self.clock)
            loop = asyncio.get_running_loop()
            if not route.up() and not await loop.run_in_executor(None, route.ready, turn.cfg):
                turn.rt_failure, turn.rt_detail = "no_session", route.reason or route.state
                return False
            turn.rt_gen = route.generation
        turn.route = decide(turn.cfg).route
        if server is not None:
            # the server answers with what the stream's opening gave it: the executor checks
            # the choices that opening showed (SPEC 11)
            offered, choices, functions, toned = self._rt_tools(turn, server.offer.job.shown)
        else:
            offered, choices, functions, toned = self._rt_tools(turn)
            if turn.event:
                toned = []
            sent = route.send(
                route.session_update(
                    turn.cfg, self._base_instructions(tone_rule=bool(toned)), functions + toned
                )
            )
            if not sent:
                return False
            audio = turn.utterance.realtime
            if audio is not None and audio[0] == route.generation and not turn.rt_force_text:
                # the server heard the audio: its own user items hold the words, answered by
                # the response below (no input_text: the words would be there twice)
                turn.rt_items += list(audio[1])
                turn.rt_audio = True
            else:  # text input, or the session that heard the audio is gone: the words as text
                if self._service_route(turn.cfg):
                    self._send_situation(turn)  # right before the text (step 10)
                item = route.new_item_id()
                if not route.send(rt_protocol.text_item(turn.utterance.text, item)):
                    return False
                turn.rt_items.append(item)
            route.count("utterances_sent")
        if turn.conversation is not None:
            route.count_state("turns", turn.conversation)
        turn.stamps["request"] = self.clock()
        if rt_cfg.retry.enabled and not (turn.event or turn.filled or turn.utterance.filled):
            turn.rt_filler = asyncio.ensure_future(self._reply_filler(turn))
        self.phase.begin_thinking()
        self.phase.set_route(turn.route)
        delivery = self._delivery(turn)
        while True:
            in_cap = turn.rounds < conv.max_tool_rounds and bool(offered)
            calls: list[ToolCall] = []  # skill calls (and the skip, refused): never note_tone
            results: list[ToolOutcome] = []
            tones = turn.rt_tones = {}  # this round's note_tone calls: call id -> result
            on_call = self._rt_caller(turn, choices, in_cap, calls, results)
            instructions = self._rt_instructions(turn, delivery)
            run = ResponseRun(
                route,
                self.speech,
                utterance=turn.speech_id,
                mood=delivery.mood,
                volume_db=delivery.volume_db,
                language=turn.language,
                clock=self.clock,
                on_call=on_call,
                input_chars=len(turn.utterance.text),
                generation=turn.rt_gen,  # the session that holds the turn's words
                mute_on=SKIP_TOOL if skip and not turn.rounds else None,
                on_late=lambda items, t=turn: self._late_items(t, items),
                passive=frozenset({TONE_TOOL}) if tone else frozenset(),
                server_turn=server is not None,
                # an event turn's text on a voice_service route waits for its start without
                # holding the worker (CDR-0046): the request that carries it, the first one
                waiter=self._text_waiter(turn) if server is None and not turn.rounds else None,
            )
            round_from = len(turn.spoken)
            turn.rt_round = (calls, results, round_from)
            turn.rt_run = run
            try:
                # the skip tool is honoured in the first round only, as its first call; the
                # tone tool is offered there too, until a tone-only response took it away
                toning = tone and not turn.tone_retry
                ask = in_cap or (skip and not turn.rounds) or (toning and not turn.rounds)
                choice = "auto" if ask else "none" if offered or skip or toning else None
                if adopt is not None:  # the server's own response: the robot asked nothing
                    server.adopted = True
                    reply = await run.adopt(adopt)
                    adopt = None
                else:
                    self._hold(turn)  # a server turn's follow-up: no stream lands in between
                    reply = await run.run(instructions, choice)
            except asyncio.CancelledError:
                self._absorb(turn, run.reply, instructions)
                if turn.skipped:
                    self._skip(turn)
                    raise
                self._cut_realtime(turn)
                self._settle_calls(turn)  # every call of the cut response gets an output
                self._keep_round(turn)  # a skill that ran stays in the history
                raise
            self._absorb(turn, reply, instructions)
            if turn.skipped:  # before a loss: the chat routes must not answer it either
                return self._skip(turn)
            if reply.closed or reply.status == "error":
                if reply.status == "error":
                    turn.rt_failure, turn.rt_detail = "refused", reply.error
                else:
                    turn.rt_failure, turn.rt_detail = "closed", reply.closed
                return self._realtime_lost(turn)
            if turn.cut:
                self._cut_realtime(turn)
            # the server cancelled it on its own (interrupt_response: it heard the person, S2):
            # nothing more is asked and no fallback line is said over the person
            interrupted = reply.status == CANCELLED and run.interrupted
            # the voice service cut the reply (step 9c), also during a tool run: the rest of
            # it is never asked, and no fallback line is said over the person
            ended = turn.cut or interrupted or turn.service_cut or any(r.end_turn for r in results)
            # note_tone is fire-and-forget: only a response of tone calls and no speech gets one
            # more response, once, without the tool (SPEC 8, Tone tool)
            noted = TONE_NOTED in tones.values()  # an invalid-only tone round is not retried
            retry = not (ended or calls or reply.audio or turn.tone_retry) and noted
            # spoke and only gestured: one more response would only say it again (SPEC 8). A
            # response the server ended otherwise (incomplete: token cap, content filter) may
            # have been cut mid-sentence: it keeps the follow-up
            spoke = reply.audio or len(turn.spoken) > round_from
            finished = reply.status == "completed"
            quiet = not ended and finished and spoke and self._fire_and_forget(calls, choices)
            more = not ended and not quiet and (bool(calls) or retry)
            done = [(c.id, r.content) for c, r in zip(calls, results, strict=True)]
            for call_id, content in [*done, *tones.items()]:
                out_id = route.new_item_id()
                if not route.send(rt_protocol.function_output(call_id, content, out_id)):
                    if not more:
                        self._settle_calls(turn)  # the rest still need a result, if it holds
                        break  # no response follows: nothing is lost
                    return self._realtime_lost(turn)  # a skill ran: B1 (cut, Piper line)
                run.answered(call_id)
                turn.rt_items.append(out_id)
            if not more:
                if quiet:
                    self._end_after_speech(turn, calls, results)
                elif turn.rounds and not (ended or turn.spoken):
                    turn.outcome = "no_text"
                    self._say_fallback(turn)
                return True
            turn.rt_round = None  # its calls are answered and go into the exchange below
            # not a tool round: the tool and its rule go for this one response, which is still
            # the turn's first round (turn.rounds 0): nothing acted yet, so a skip there stands
            if retry:
                turn.tone_retry = True
                self._counts["tone_retry"] += 1  # how often the model spoke only after the tone
                update = route.session_update(
                    turn.cfg, self._base_instructions(tone_rule=False), functions
                )
                if not route.send(update):
                    return self._realtime_lost(turn)
                continue
            turn.rounds += 1
            said = " ".join(turn.spoken[round_from:]) or None
            turn.exchange += self._exchange(calls, results, turn.rounds, said)
            turn.exchange_spoken = len(turn.queued)
            if toned and not turn.tone_retry and turn.rounds == 1:
                # note_tone is for the first response only: a later round would invite a second
                # call for the same utterance (SPEC 8, Tone tool); the next turn offers it again
                update = route.session_update(
                    turn.cfg, self._base_instructions(tone_rule=False), functions
                )
                if not route.send(update):
                    return self._realtime_lost(turn)

    def _rt_tools(
        self, turn: _Turn, shown: tuple[list[Skill], dict[str, Any], Any] | None = None
    ) -> tuple[list[Skill], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
        """The skills offered to the realtime model, their choices snapshot and the session's
        function tools (skills, the skip tool) and tone tool; ``shown``: the skills and choices
        a stream's opening already gave the server (a server turn's), else taken now. With
        ``max_tool_rounds`` 0 the skip and tone tools are the only ones offered."""
        conv = turn.cfg.conversation
        if shown is not None:
            offered, choices = shown[0], shown[1]
        else:
            offered = self._offer(turn)
            choices = SkillRegistry.snapshot_choices(offered, conv.tool_enum_max_items)
        tools = SkillRegistry.tools(
            offered,
            enum_max=conv.tool_enum_max_items,
            max_chars=conv.tool_arg_max_chars,
            choices=choices,
        )
        functions, toned = session_tools(tools, turn.cfg)
        return offered, choices, functions, toned

    def _stream_session(self, job: Any) -> tuple[str, Any]:
        """What a stream's opening ``session.update`` carries with server turns (asked on the
        stream thread, built on the worker's loop, which alone reads the affect, register,
        profile and scene): the instructions and tools a turn would send (parts 1 to 5 with the
        skip rule and the conversation state, the replay after a reconnect, the mood; the
        skills, the skip and tone tools), since the server answers with them on its own. The
        skills, their choices and the conversation state are kept on the stream's ``job``
        (``shown``) for its server turn. Whatever fails here, or a loop busy past the
        active route's ``connect_timeout_s`` (else the shared one), the opening goes with parts
        1 to 4 and the session's tools as they are (counted ``stream_session_fallbacks``): a
        stream never stops on it."""
        return self._session_parts(lambda: self._stream_session_on_loop(job))

    def _connect_session(self, generation: int, wait_s: float) -> tuple[str, Any]:
        """What a ``gemini_live`` connect carries (SPEC 8, Gemini Live wire; asked on the
        connecting thread): Gemini answers an audio turn before that turn's update and
        instructions reach it, so its setup holds what a turn would send, as a stream's
        opening does, with the replay of the turns ``generation`` (the session being opened)
        lacks, within ``wait_s`` (the connect's budget: the socket gets what is left). It falls
        back as ``_stream_session`` does (no tools: the route then opens no session)."""
        return self._session_parts(lambda: self._stream_session_on_loop(None, generation), wait_s)

    def _session_parts(self, make: Any, wait_s: float | None = None) -> tuple[str, Any]:
        """Run ``make()`` (a coroutine building the instructions and tools) on the worker's
        loop from another thread, bounded by ``wait_s`` (None: the active route's
        ``connect_timeout_s``); parts 1 to 4 and no tools when it fails
        (``stream_session_fallbacks``)."""
        loop = self._loop
        try:
            if loop is None:
                raise RuntimeError("no loop")
            cfg = self.stack.effective()
            wait = realtime_connect_timeout_s(active_realtime_route(cfg), cfg.voice.realtime_route)
            wait = wait if wait_s is None else wait_s
            future = asyncio.run_coroutine_threadsafe(make(), loop)
            try:
                return future.result(wait)
            except BaseException:
                future.cancel()
                raise
        except Exception as exc:
            log.warning("conversation: stream session: %s", type(exc).__name__)
            self._counts["stream_session_fallbacks"] += 1
            return self._base_instructions(), None

    async def _stream_session_on_loop(
        self, job: Any, generation: int | None = None
    ) -> tuple[str, list[dict[str, Any]]]:
        """The instructions and tools a fresh turn would send now (``_stream_session``); the
        skills shown go on ``job`` when there is one; the replay is for ``generation``."""
        cfg, now = self.stack.effective(), self.clock()
        language = cfg.conversation.language
        quiet = Prosody(0.0, None, None, 0.0)
        utterance = Utterance("", language, now, now, now, True, False, frozenset(), quiet)
        turn = _Turn(utterance, cfg, language, self._register_for(cfg), 0, 0)
        if cfg.voice.realtime_route.skip_tool:
            turn.conversation = self._conversation_state(utterance, cfg, now)
        offered, choices, functions, toned = self._rt_tools(turn)
        instructions = self._rt_instructions(turn, self._delivery(turn), generation=generation)
        if job is not None:
            job.shown = (offered, choices, turn.conversation)
        return instructions, functions + toned

    def _server_response(self, offer: Any) -> bool:
        """A response the server created on its own for a stream that ended whole (the client's
        thread; server turns, SPEC 8): taken as a turn of its own, queued first, or refused
        while a turn runs or one waits (a duplicate: the route cancels it, and its stream's
        words join the server turn that runs or waits, if one does). A turn whose reply the
        voice service cut (``_service_cut``) refuses nothing: the new answer is the next turn,
        whatever the stream's ``playback`` says (step 9c)."""
        loop, wake = self._loop, self._wake
        if self._closed or loop is None or wake is None:
            return False
        conv = self.stack.effective().conversation  # never under _lock (the stack's order)
        cap = conv.history_turns + conv.pending_utterances
        with self._lock:
            queued = next((u for u, _ in self._pending if isinstance(u, _ServerTurn)), None)
            # a server turn whose response the voice service cut before it ran: it ends at once
            # and the new answer follows it (step 9c)
            after = queued if queued is not None and queued.cut else None
            if after is not None:
                queued = None
            active, serving = self._active_turn, self._serving
            if isinstance(active, _Turn) and active.rt_waiting:
                # an event turn whose text has not started (voice_service, CDR-0046): the
                # person's answer is a turn of its own, served while the text waits
                active = serving = None
            barge_in = offer.job.playback and queued is None
            # the voice service cut the turn's reply (whatever the stream's playback says)
            cut = isinstance(active, _Turn) and active.service_cut and queued is None
            if (barge_in or cut) and active is not None and active.interrupted:
                # a turn the barge-in (or the service's cut) cut is ending: the new answer is
                # next (S2, step 9c)
                active = serving = None
            if isinstance(serving, _ServerTurn) and serving.cut and queued is None:
                serving = None
            if serving is not None and serving is self._cut_serving and queued is None:
                serving = None  # its turn the service cut finished, its service not yet
            host: _ServerTurn | None
            if active is not None or queued is not None or serving is not None:
                if active is not None:  # a robot turn's words join it too
                    host = active.server or _ServerTurn(None, turn=active)
                elif isinstance(serving, _ServerTurn):
                    host = serving
                else:
                    host = queued  # None: a robot turn about to start, its words join nothing
                words = self._claim(offer.job, host, cap) if host is not None else None
                taken = False
            else:
                host = _ServerTurn(offer)
                words = self._claim(offer.job, host, cap)
                entry = (host, NOT_RECORDED)
                at = next((i for i, (u, _) in enumerate(self._pending) if u is after), None)
                if at is not None:  # right behind the cut one, which ends at once
                    self._pending.insert(at + 1, entry)  # type: ignore[arg-type]
                else:  # first, behind a parked text whose start came before (CDR-0046)
                    self._pending.insert(self._queue_front(_Resume), entry)  # type: ignore[arg-type]
                taken = True
            if host is not None:  # answered, or joined to a turn: its items leave with it
                offer.job.answered = True
        if words is not None and host is not None and host.turn is not None:
            self._attach(host.turn, words)
        if taken:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(wake.set)
        elif offer.job.start_stamp is not None:  # no answer of its own: the cue ends now
            self.cues.listening_end(offer.job.start_stamp)
        return taken

    def _service_cut(self, request: Any) -> None:
        """The voice service cut a reply (a person talked over it, step 9c; the route calls
        this on the client thread before it handles the next event, so the new answer's
        ``response.created`` finds the old turn interrupted). ``request``: the route's request
        whose response ended cancelled unasked; None: the reply of the turn running now, when
        a new spoken answer comes. The turn that follows that reply (and whose reply began, for
        None) is marked interrupted and stopped as by a barge-in, once, and the speech stops
        now: no sound of the old reply plays, and the new answer's sound, queued after this,
        plays whole. The turn then ends at once, as after a barge-in (its round in flight is
        cancelled, a tool that still runs included: its late result does nothing), so the new
        answer is not held back. History and the live transcript keep what played; nothing is
        cancelled at the service. A server turn not running yet whose response was cut ends
        at once when it runs."""
        stop = False
        with self._lock:
            turn = self._active_turn
            if turn is not None and self._follows(turn, request):
                stop = not turn.service_cut
                if stop:
                    turn.service_cut = True
                    turn.interrupted = turn.stopped = turn.speech_stopped = True
                    self._cut_serving = self._serving
            elif request is not None:
                waiting = [self._serving, *(u for u, _ in self._pending)]
                for st in waiting:
                    offer = st.offer if isinstance(st, _ServerTurn) else None
                    if offer is not None and offer.request is request:
                        st.cut = True
                # a parked text or line the service ended (CDR-0046): its turn says no more,
                # and its audio already queued never plays on
                for w in self._waits:
                    t = w.turn
                    if w.dropped or t.service_cut:  # a stop's end is the robot's own
                        continue
                    if w.run is not None and w.run.owns(request):
                        t.service_cut = t.interrupted = t.stopped = True
                        if w.run.reply.jobs:
                            t.speech_stopped = True
                            turn, stop = t, True
        if not stop or turn is None:
            return
        self._counts["service_cuts"] += 1
        self.speech.stop()
        loop = self._loop
        if loop is not None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._cancel_inner_of, turn)

    def _cancel_inner_of(self, turn: _Turn) -> None:
        """(The loop.) Cancel ``turn``'s round in flight, when it is still the active turn."""
        with self._lock:
            mine = self._active_turn is turn
        if mine:
            self._cancel_inner()

    # ----------------------------------------------------------------- waiting texts (CDR-0046)

    def _text_waiter(self, turn: _Turn) -> _Wait | None:
        """The waiter of an event turn's text request on a ``voice_service`` route (the text
        then waits for its start without holding the worker); None on any other route."""
        if not (turn.event and turn.rt_lock is not None and self._service_route(turn.cfg)):
            return None
        return _Wait(self, turn, turn.rt_lock)

    def _park(self, w: _Wait, run: Any) -> None:
        """(The loop, right after ``w``'s request went.) The text or line waits for its start
        holding nothing: the active turn and the ``_serve`` slot when it holds them (the loop
        serves the next item meanwhile), the audio input and the realtime lock."""
        loop = asyncio.get_running_loop()
        turn = w.turn
        slot = None
        with self._lock:
            w.run, w.granted, w.parked = run, loop.create_future(), True
            if self._active_turn is turn and self._slot is not None:
                self._active_turn = None
                w.slot, w.item, w.task = True, self._serving, self._item_task
                self._serving = None
                slot, self._slot = self._slot, None
                if self._inner is turn.rt_inner:  # a barge-in meanwhile cuts the turn that runs
                    self._inner = None
            self._waits.add(w)
        if turn.rt_hold:
            turn.rt_hold, w.input = False, True
            self.realtime.release_input()
        w.hold.release()
        _settle(slot)

    def _queue_front(self, *kinds: type) -> int:
        """(Lock held.) How many items of ``kinds`` lead the queue."""
        n = 0
        for u, _ in self._pending:
            if not isinstance(u, kinds):
                break
            n += 1
        return n

    def _requeue(self, w: _Wait) -> bool:
        """(Lock held.) ``w`` goes back in line: one that held the ``_serve`` slot as the
        queue's next item (behind the answers and texts whose start came first: they play
        before it); True when the loop must wake."""
        w.queued = True
        if not w.slot:
            return False
        entry = (_Resume(w), NOT_RECORDED)
        self._pending.insert(self._queue_front(_ServerTurn, _Resume), entry)  # type: ignore[arg-type]
        return True

    def _wake_loop(self) -> None:
        """Wake the loop's queue wait (any thread)."""
        loop, wake = self._loop, self._wake
        if loop is not None and wake is not None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(wake.set)

    def _wait_created(self, w: _Wait) -> None:
        """(The client's thread, at ``w``'s ``response.created``.) Its text started: no
        person's answer is a turn of its own over it any more, and it goes back in line now
        (its audio is kept meanwhile and plays after what plays)."""
        with self._lock:
            w.turn.rt_waiting = False
            wake = w.parked and not (w.queued or w.dropped) and self._requeue(w)
        if wake:
            self._wake_loop()

    async def _resume_wait(self, w: _Wait) -> None:
        """(The loop.) ``w`` takes back what it gave up once the loop serves it again (it held
        the slot) and the realtime lock is free; also when its response ended before it
        started. One a stop or forget dropped takes nothing back: its turn ends at once."""
        with self._lock:
            if not w.parked:
                return
            wake = not (w.queued or w.dropped) and self._requeue(w)
            wait = w.slot and not w.dropped
        if wake and self._wake is not None:
            self._wake.set()
        try:
            if wait and w.granted is not None:
                await w.granted
        except BaseException:
            self._wait_gone(w)
            raise
        with self._lock:
            w.parked = False
            self._waits.discard(w)
            back = not w.dropped
            if back and w.slot and not w.turn.done:
                self._active_turn = w.turn
        if not back:
            return
        await w.hold.acquire()
        if w.input:
            w.input = False
            self._hold(w.turn)
        if w.slot and w.turn.rt_inner is not None:
            self._inner = w.turn.rt_inner

    def _wait_gone(self, w: _Wait) -> None:
        """``w``'s run ended while parked (cancelled): it no longer waits; its place in the
        queue, if any, is skipped."""
        with self._lock:
            w.parked, w.dropped = False, True
            self._waits.discard(w)

    def _drop_waiting(self) -> None:
        """(Any thread: the route, right before it sends ``stop`` or ``forget`` on a
        ``voice_service`` session.) Every parked text or line ends at once: its turn is
        stopped, it takes nothing back, and its run follows the cancelled end the codec gives
        it (nothing of it plays). One whose own run gave up its request is ending already."""
        with self._lock:
            waits = [
                w
                for w in self._waits
                if w.parked and not w.dropped and not (w.run is not None and w.run.reply.abandoned)
            ]
            for w in waits:
                w.dropped = True
                w.turn.interrupted = w.turn.stopped = True
                w.turn.rt_waiting = False
        loop = self._loop
        for w in waits:
            if loop is not None:
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(_settle, w.granted)

    def _stop_waiting(self) -> bool:
        """(Any thread: ``interrupt`` with no turn active.) The stop keyword drops every text
        or line that waits for its start: ``stop`` goes to the service (the route's
        ``service_stop`` then drops them, ``_drop_waiting``; the codec ends each one
        cancelled, so its event's future is False and nothing of it plays). True when one
        waited."""
        with self._lock:
            waiting = any(w.parked and not w.dropped for w in self._waits)
        if not waiting:
            return False
        route = self.realtime
        if isinstance(route, RealtimeRoute):
            route.cancel_response()
        self._drop_waiting()  # also without a session (its close ends their runs)
        return True

    def _waiting_busy(self, turn: _Turn) -> bool:
        """Whether the service is busy with something else while ``turn``'s text or line
        waits: another turn runs or waits in line (a person's answer, a text whose start came),
        a segment of the person waits, or the robot plays a reply. No wait of ``turn`` runs out
        meanwhile."""
        with self._lock:
            active = self._active_turn
            other = active is not None and active is not turn
            other = other or (self._serving is not None and active is not turn)
            other = other or any(isinstance(u, (_ServerTurn, _Resume)) for u, _ in self._pending)
        if other:
            return True
        route = self.realtime
        if isinstance(route, RealtimeRoute) and route.segment_waits():
            return True
        return bool(self.speech.speaking_at(self.clock()))

    @staticmethod
    def _follows(turn: _Turn, request: Any) -> bool:
        """(Lock held.) Whether ``turn`` follows ``request``'s response (its run, or its server
        response); for None, whether its realtime reply began."""
        run = turn.rt_run
        if request is None:
            return turn.voice == "realtime" and run is not None and run.began
        if run is not None and run.owns(request):
            return True
        st = turn.server
        return st is not None and st.offer is not None and st.offer.request is request

    def _claim(self, job: Any, st: _ServerTurn, cap: int) -> Utterance | None:
        """``job``'s words join ``st`` (lock held); returns its utterance when it came already
        and ``st``'s turn runs (the caller attaches it outside the lock). At most ``cap``
        (``history_turns`` plus ``pending_utterances``) streams are remembered."""
        self._claims[job] = st
        while len(self._claims) > cap:
            self._claims.popitem(last=False)
        waiting = self._unclaimed.pop(job, None)
        words = waiting[0] if waiting is not None else None
        if words is not None and st.turn is None:
            st.words.append(words)
            return None
        return words

    def _server_words(self, utterance: Utterance) -> None:
        """The transcript of a stream the server answers on its own (listener thread): it joins
        the turn that took that stream's response, also once that turn ended, or waits for it
        (the transcript may come first), at most ``server_answer_wait_s`` and at most
        ``conversation.pending_utterances`` of them: past either it goes unanswered
        (``_unanswered``)."""
        rt_cfg = self.stack.effective()
        limit = rt_cfg.conversation.pending_utterances
        wait = rt_cfg.voice.realtime_route.server_answer_wait_s
        dropped: list[Utterance] = []
        with self._lock:
            st = self._claims.get(utterance.stream)
            if st is None:
                self._unclaimed[utterance.stream] = (utterance, self.clock())
                while len(self._unclaimed) > limit:
                    dropped.append(self._unclaimed.popitem(last=False)[1][0])
            elif st.turn is None:
                st.words.append(utterance)
            turn = st.turn if st is not None else None
        if turn is not None:
            self._attach(turn, utterance)
        loop = self._loop
        if st is None and loop is not None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(loop.call_later, wait, self._expire_unclaimed)
        for old in dropped:
            self._unanswered(old)

    def _expire_unclaimed(self) -> None:
        """The loop's timer: a streamed utterance whose transcript came and whose answer did not
        within ``server_answer_wait_s`` goes unanswered (``_unanswered``)."""
        wait = self.stack.effective().voice.realtime_route.server_answer_wait_s
        now = self.clock()
        with self._lock:
            old = [k for k, (_, at) in self._unclaimed.items() if now - at >= wait]
            gone = [self._unclaimed.pop(k)[0] for k in old]
        for utterance in gone:
            self._unanswered(utterance)

    def _unanswered(self, utterance: Utterance) -> None:
        """A streamed utterance no server answer took (none came in time, it was a fragment's
        or ambiguous, the server ignores create_response): its server items are deleted, the
        listening cue ends and the did-not-get-it cue shows (``server_unanswered``). When its
        words hold the robot's name (a stream carries no other wake decision: it may be a
        television) the robot may ask again in its own words (``on_not_heard``): the cue then
        shows its gesture alone (SPEC 8, Robot expression)."""
        self._counts["server_unanswered"] += 1
        self._drop_audio(utterance)
        self._heard_done(utterance)
        self.events("unanswered", "no_server_answer")
        taken = False
        if utterance.addressed and utterance.wake_word:
            try:
                taken = bool(self.on_not_heard("no_server_answer"))
            except Exception as exc:
                log.warning("conversation: not-heard consumer raised %s", type(exc).__name__)
        self.cues.play("not_heard", "no_server_answer", sound=not taken)

    def _attach(self, turn: _Turn, utterance: Utterance) -> None:
        """Join a stream's words to the server turn that answered it (any thread): the user's
        text of the turn (its history entry too, once written), the stream's items with the
        turn's (deleted with it; a turn no longer held deletes them now) and the live
        transcript."""
        text = utterance.text.strip()
        audio = utterance.realtime
        with self._lock:
            joined = " ".join(t for t in (turn.utterance.text, text) if t)
            turn.utterance = dataclasses.replace(turn.utterance, text=joined)
            if turn.messages is not None:
                turn.messages[0]["content"] = joined
            items = []
            if audio is not None and audio[0] == turn.rt_gen:
                # the offer's items are the turn's already (a skip deleted them once)
                known = set(turn.rt_items) | set(turn.server.offer.items if turn.server else ())
                items = [i for i in audio[1] if i not in known]
        if items:
            self._late_items(turn, items)
        if self.transcript is not None and text:
            self.transcript.add(
                "user", text, utterance.language or turn.language, source=words_source(utterance)
            )

    async def _answer_server(self, st: _ServerTurn) -> None:
        """A turn the server answers on its own (server turns, SPEC 8): its response is already
        created; the turn follows it like any realtime round (audio, tool calls, the skip,
        barge-in), with no ``response.create`` of the robot but a skill's follow-up. Its words
        come with the stream's transcript, now or later (``_attach``); its latency starts at the
        segment's last speech (the listener's). A turn whose session went before anything
        played says the fallback line: no words reached the robot, so no chat route answers.
        A response its run never adopted (a failure, a cut first) is released: it stops at the
        server and its items go."""
        try:
            await self._answer_server_turn(st)
        except BaseException as exc:
            if st.turn is not None:  # it failed before _finish: no turn runs now
                self._abandon(st.turn, cancelled=isinstance(exc, asyncio.CancelledError))
            raise
        finally:
            if not st.adopted:
                self.realtime.release(st.offer.request)

    async def _answer_server_turn(self, st: _ServerTurn) -> None:
        offer, now = st.offer, self.clock()
        job, cfg = offer.job, self.stack.effective()
        self.apply_config(cfg)
        self.hub.sync(cfg)
        self.expire(now)
        speaker = self._who()
        self._touch(now, speaker)
        self._skill_pack_heard(True)  # a server turn answers speech meant for the robot
        heard = job.speech_end if job.speech_end is not None else now
        start = job.start_stamp if job.start_stamp is not None else heard
        quiet = Prosody(0.0, None, None, 0.0)
        language = cfg.conversation.language
        utterance = Utterance(
            "", language, start, heard, heard, True, False, frozenset(), quiet,
            realtime=(offer.generation, offer.items), stream=job,
        )  # fmt: skip
        register = self._register_for(cfg)
        turn = _Turn(
            utterance,
            cfg,
            language,
            register,
            self.speech.new_utterance(),
            max_story_sentences(cfg, register),
            speaker=speaker,
            server=st,
            voice="realtime",
            rt_gen=offer.generation,
            rt_items=list(offer.items),
            rt_audio=True,
        )
        turn.began, turn.stamps["heard"] = now, heard
        with self._lock:
            self._person_at = now
        if self.transcript is not None:
            turn.ring_gen = self.transcript.current()
        shown = job.shown
        with self._lock:
            if shown is not None and cfg.voice.realtime_route.skip_tool:
                turn.conversation = shown[2]
            self._active_turn = turn
            st.turn = turn
            words, st.words = st.words, []
            if st.cut:  # the voice service cut its response before it ran: nothing plays
                turn.service_cut = turn.interrupted = turn.stopped = True
        self.affect.new_turn()
        self.cues.listening_end(start)  # the answer starts: the listening cue ends
        for u in words:
            self._attach(turn, u)
        try:
            if not await self._realtime_retried(turn):
                # nothing played and no skill ran: no chat route answers (the words, if any,
                # came from the server); after the retries the sorry clip, else Piper (the sorry
                # line) or the cue says the fallback, never the server on its own turn
                turn.outcome, turn.voice = "realtime_lost", "local"
                if turn.rt_gave_up and self._no_voice() and self._play_clip("sorry") == "played":
                    turn.fell_back = True
                    self._apologised(turn)
                else:
                    self._say_fallback(turn)
            await self._speak_lines(turn)  # a fixed line a round left (no_text), as _respond
        finally:
            self._end_inner(turn)
        self._finish(turn)

    def _fire_and_forget(self, calls: list[ToolCall], offered: Collection[str]) -> bool:
        """Whether a round's calls are all offered skills with ``follow_up=False`` (SPEC 8, 11):
        what they do never changes what the robot says, so after speech no request follows,
        whatever their results (an error such as ``nothing_to_look_at`` included: the robot
        already answered). A name that is no offered skill (the refused skip, a plugin skill,
        an unknown name) keeps the follow-up."""
        if not calls or self.skills is None:
            return False
        return all(
            c.name in offered and (s := self.skills.get(c.name)) is not None and not s.follow_up
            for c in calls
        )

    def _end_after_speech(
        self, turn: _Turn, calls: list[ToolCall], results: list[ToolOutcome]
    ) -> None:
        """A round that spoke and called only fire-and-forget skills ends the turn: it is a tool
        round (``rounds``) with no request after it. Its calls and results join the exchange
        with ``content: None`` and the speech stays for the closing assistant message
        (``exchange_spoken`` unchanged), so a barge-in on audio still playing trims it as for
        any reply. Audio with no transcript leaves no closing message (and no tail to trim), as
        for a reply without tools: the history holds words only, never a placeholder the model
        would read as its own. Counted ``follow_ups_skipped``."""
        turn.rounds += 1
        turn.exchange += self._exchange(calls, results, turn.rounds, None)
        self._counts["follow_ups_skipped"] += 1

    def _realtime_lost(self, turn: _Turn) -> bool:
        """The session was lost (or refused the response, or the turn failed) during the turn.
        Audio that arrived but did not play yet is dropped. If nothing played and no skill ran,
        False: the chat routes answer the turn. Otherwise it is never answered again (a skill
        would run twice): the reply is cut like a barge-in, the history is marked interrupted
        and, when a skill ran, the fallback line is said with Piper."""
        route = self.realtime
        if turn.rt_jobs:
            self.speech.stop()  # first: whether anything played is then settled
        played = any(self.speech.played(job) for job, _ in turn.rt_jobs)
        self._settle_calls(turn)  # before any delete: those items go with the turn's
        if not played:
            turn.spoken.clear()
            turn.queued.clear()
            turn.rt_jobs.clear()
            turn.sentences = turn.exchange_spoken = 0
            if self.transcript is not None and turn.reply_seq is not None:
                self.transcript.settle(turn.reply_seq, "", interrupted=False)
                turn.reply_seq = None
            if not turn.rt_tools:
                route.count("fallbacks_mid_turn")
                # the server must not keep a question the chat routes answer: its items go,
                # and the turn (no server items) is replayed like a local one
                route.delete_items(turn.rt_gen, turn.rt_items)
                turn.rt_items.clear()
                return False
        route.count("cut_mid_turn")
        turn.outcome = "realtime_lost"
        turn.rt_lost = "tool_ran" if turn.rt_tools else "played"  # never asked again
        self._keep_round(turn)
        if played:
            turn.speech_stopped = turn.stopped = True
            self._cut_realtime(turn)
        else:
            turn.rt_partial = True  # the fallback line below closes an unfinished turn
        if turn.rt_tools:
            turn.voice = "local"  # the route is down: Piper (owner decision 4)
            self._say_fallback(turn)
        return True

    def _settle_calls(self, turn: _Turn) -> None:
        """The round in flight was cut or failed: every call of its response gets a
        ``function_call_output`` (the skill's result if it ran, else an interrupted error), on
        the turn's session only, with no further response; the server would otherwise refuse
        every later ``response.create`` (SPEC 8). Their items join the turn's."""
        run = turn.rt_run
        if run is None:
            return
        results: dict[str, str] = dict(turn.rt_tones)
        if turn.rt_round is not None:
            calls, outcomes, _ = turn.rt_round
            results |= {c.id: r.content for c, r in zip(calls, outcomes, strict=False)}
        turn.rt_items += [i for i in run.settle(results) if i not in turn.rt_items]

    def _late_items(self, turn: _Turn, items: list[str]) -> None:
        """Server items of a call answered after its turn was cut (client thread): they join
        the turn's items, also once the turn is in the history (its mark shares the list), so
        they are deleted with it; a turn no longer held deletes them now (SPEC 8, 12)."""
        with self._lock:
            held = not turn.done or any(
                t and t[0].get("rt", (None, None))[1] is turn.rt_items for t in self._turns
            )
            if held:
                turn.rt_items.extend(items)
        if not held:
            self.realtime.delete_items(turn.rt_gen, items)

    def _keep_round(self, turn: _Turn) -> None:
        """The tool calls of the round the loss interrupted go into the history."""
        if turn.rt_round is None or not turn.rt_round[0]:
            return
        calls, results, _ = turn.rt_round
        n = min(len(calls), len(results))
        if n:
            turn.exchange += self._exchange(calls[:n], results[:n], turn.rounds + 1, None)
        turn.rt_round = None

    def _rt_caller(
        self,
        turn: _Turn,
        choices: dict[str, Any],
        in_cap: bool,
        calls: list[ToolCall],
        results: list[ToolOutcome],
    ) -> Callable[[rt_protocol.FunctionCall], Awaitable[bool]]:
        """The tool-call handler of one realtime round: runs the call through the executor
        (the per-round cap applies) and says whether it ends the turn. After the round cap a
        call gets an error result and ends the turn. A ``note_tone`` call is noted in the
        round's ``rt_tones`` only: never a skill call, never in ``calls``."""
        cap = turn.cfg.conversation.max_tool_calls_per_round
        tones = turn.rt_tones

        async def on_call(ev: rt_protocol.FunctionCall) -> bool:
            if turn.skipped:
                return True  # the skip came first: no later call of its response runs
            if ev.name == TONE_TOOL and turn.cfg.voice.realtime_route.tone_tool:
                tones[ev.call_id] = self._tone_call(turn, ev)
                return False
            if ev.name == SKIP_TOOL and turn.cfg.voice.realtime_route.skip_tool:
                if not (turn.event or turn.rounds or calls):  # nothing acted in the turn yet
                    self._skip_call(turn)
                    return True
                calls.append(ToolCall(ev.call_id, ev.name, {}))
                results.append(ToolOutcome(SKIP_REFUSED, False, not in_cap, ev.name, "skip"))
                self.realtime.count("skips_refused")
                self.events("turn", "skip_refused", rounds=turn.rounds)
                return not in_cap
            call = ToolCall(ev.call_id, ev.name, tool_arguments(ev.arguments))
            calls.append(call)
            if not in_cap:
                self._counts["tool_errors"] += 1
                results.append(ToolOutcome(TOO_MANY_ROUNDS, False, True, ev.name, "rounds"))
                return True
            turn.rt_tools = True
            results.append(await self._call(turn, call, choices, len(calls) > cap))
            self.realtime.count("tool_calls")
            return turn.cut or results[-1].end_turn

        return on_call

    def _tone_call(self, turn: _Turn, ev: rt_protocol.FunctionCall) -> str:
        """``note_tone`` (SPEC 8, Tone tool): the first valid label of the utterance is kept for
        its appraisal event; a later one is ignored. An argument that is not one of
        ``tone_labels`` is counted (``tone_invalid``, and a decision event) and never kept or
        logged: it is the model's own text. Returns the call's result."""
        args = tool_arguments(ev.arguments)
        label = args.get("tone")
        if not (isinstance(label, str) and label in turn.cfg.voice.realtime_route.tone_labels):
            self._counts["tone_invalid"] += 1
            self.events("turn", "tone_invalid", rounds=turn.rounds)
            return TONE_INVALID
        if turn.tone is None:
            turn.tone = label
        else:
            self._counts["tone_repeated"] += 1
        return TONE_NOTED

    def _emit_tone(self, turn: _Turn) -> None:
        """The turn's tone as one appraisal event, ``speech.tone.<label>`` with the language
        only (as the fast path's ``speech.*`` events), unless the turn was skipped."""
        if turn.tone is None or turn.skipped or turn.tone_emitted or turn.event:
            return
        turn.tone_emitted = True
        self._counts["tones"] += 1
        self._emit(f"{TONE_EVENT_PREFIX}{turn.tone}", self.clock(), {"language": turn.language})

    def _skip_call(self, turn: _Turn) -> None:
        """``ignore_utterance`` (SPEC 8, skip tool): the response plays nothing more (muted, then
        the speech is stopped like a barge-in); ``skipped_late`` once any of its audio played,
        else ``skipped``. Its items go when the response ends (``_skip``)."""
        if turn.skipped:
            return
        run = turn.rt_run
        if run is not None:
            run.mute()
        jobs = turn.rt_jobs + (run.reply.jobs if run is not None else [])
        if jobs:
            self.speech.stop()  # first: whether anything played is then settled
        late = any(self.speech.played(job) for job, _ in jobs)
        turn.skipped = "skipped_late" if late else "skipped"

    def _skip(self, turn: _Turn) -> bool:
        """End a skipped turn: no tool result and no further response (the call item is deleted
        with the rest), the user's and the response's items deleted on the server, nothing kept
        in the history mirror or the live transcript (it is not a turn of ``history_turns``).
        Only once per turn."""
        if turn.outcome == "skipped":
            return True
        route = self.realtime
        route.delete_items(turn.rt_gen, turn.rt_items)
        turn.rt_items.clear()
        turn.spoken.clear()
        turn.queued.clear()
        turn.rt_jobs.clear()
        turn.exchange.clear()
        turn.lines.clear()
        turn.rt_round = None
        turn.sentences = turn.exchange_spoken = 0
        if self.transcript is not None and turn.reply_seq is not None:
            self.transcript.settle(turn.reply_seq, "", interrupted=False)
            turn.reply_seq = None
        route.count(turn.skipped or "skipped")
        self.events("unanswered", turn.skipped or "skipped", conversation=turn.conversation)
        if turn.conversation is not None:
            route.count_state("skipped", turn.conversation)
        turn.outcome = "skipped"
        return True

    def _absorb(self, turn: _Turn, reply: Reply, instructions: str) -> None:
        """Book a response into the turn: its audio items (history, live transcript), its
        server items, the latency and the budget (usage, or the chars/4 estimate)."""
        route = self.realtime
        for job, item in reply.jobs:
            turn.rt_jobs.append((job, item))
            text = reply.texts.get(item, "").strip()
            if text:
                turn.spoken.append(text)
                turn.queued.append((job, text))
                self._note_reply(turn, text)
            turn.sentences += 1
        turn.rt_items += reply.item_ids()
        if reply.first_audio is not None and "token" not in turn.stamps:
            turn.stamps["token"] = turn.stamps.setdefault("say", reply.first_audio)
            heard = turn.utterance.last_speech_stamp
            # how it ran (SPEC 13): a retry is robot-asked
            mode = "server" if turn.server and not turn.rt_force_text else "robot"
            route.note_first_audio((reply.first_audio - heard) * MS_PER_S, turns=mode)
            if turn.utterance.addressed:  # a person's turn, not a fixed line (_cue_line)
                route.note_turn((reply.first_audio - heard) * MS_PER_S, turns=mode)
        if reply.status is None and reply.closed is None and not reply.cancelled:
            return
        text = reply.text()
        turn.out_chars += len(text)
        if reply.tokens is not None:
            tokens = reply.tokens
        else:
            chars = len(instructions) + len(turn.utterance.text) + len(text)
            tokens = chars // CHARS_PER_TOKEN
        turn.tokens += tokens  # the report; the route charges every response once itself

    def _cut_realtime(self, turn: _Turn) -> None:
        """After a stop: truncate the server's audio items at what played and keep, in the
        history and the live transcript, the words heard (an estimate by played time)."""
        route = self.realtime
        turn.rt_cut = True
        heard = truncate_played(route, self.speech, turn.rt_jobs)
        for i, (job, text) in enumerate(turn.queued):
            fraction = heard.get(job)
            if fraction is not None and fraction < 1.0:
                cut = heard_words(text, fraction)
                turn.queued[i] = (job, cut)
                if i < len(turn.spoken) and turn.spoken[i] == text:
                    turn.spoken[i] = cut
                turn.rt_partial = True
        turn.speech_stopped = True
        route.count("cuts")

    async def _speak_lines(self, turn: _Turn) -> None:
        """Say the fixed lines the turn left for the server's voice (the confirmation question
        and replies, the fallback): one response each while the route is up, Piper once it is
        down. A question that played leaves the confirmation pending."""
        while turn.lines and not turn.interrupted:
            text, ask, cue = turn.lines.pop(0)
            job = None
            if turn.voice == "realtime" and self.realtime.up():
                inner = asyncio.ensure_future(self._rt_line(turn, text))
                self._inner = turn.rt_inner = inner
                try:
                    job = await inner
                except asyncio.CancelledError:
                    if not (turn.interrupted and inner.cancelled()):
                        raise
                    return
                if job is None and turn.stopped and self._service_route(turn.cfg):
                    return  # a stop or forget ended the line while it waited (CDR-0046)
            if job is None:
                if turn.voice == "realtime" and self.realtime.up() and ask is None:
                    continue  # the server spoke nothing: the line is not said twice
                # (a confirmation question is retried with Piper: Pending needs its audio)
                before = len(turn.queued)
                mood, intensity = self._mood(turn.cfg, None)
                self._say_local(turn, text, mood, intensity)
                job = turn.queued[-1][0] if len(turn.queued) > before else None
                if job is None and ask is not None:  # fails closed: nothing is pending
                    self._counts["confirm_unspoken"] += 1
                elif job is None and cue is not None and not turn.interrupted:
                    self._cue(turn, cue)
            if ask is not None and job is not None:
                with self._lock:
                    if not (turn.done or turn.interrupted):
                        expires = self.clock() + turn.cfg.conversation.confirm_timeout_s
                        self._confirm = Pending(*ask, expires, job)

    async def _rt_line(self, turn: _Turn, text: str) -> int | None:
        """One fixed line in the server's voice; returns its first speech job (None when no
        audio came). On a ``voice_service`` route the line goes as ``say``, exactly its text
        (no instructions, situation or emotion), and while it waits for its start it holds
        nothing of the worker (CDR-0046)."""
        route = self.realtime
        assert self._rt_lock is not None
        async with _LockHold(self._rt_lock) as lock:
            if not route.up():
                return None  # went down (or spent its budget) while the line waited
            delivery = self._delivery(turn)
            service = self._service_route(turn.cfg)
            if service:
                instructions = ""
            else:
                language = LANGUAGE_NAMES.get(turn.language, turn.language)
                instructions = line_instructions(
                    self._rt_instructions(turn, delivery, line=True), text, language
                )
            run = ResponseRun(
                route,
                self.speech,
                utterance=turn.speech_id,
                mood=delivery.mood,
                volume_db=delivery.volume_db,
                language=turn.language,
                clock=self.clock,
                waiter=_Wait(self, turn, lock) if service else None,
            )
            try:
                if service:
                    reply = await run.run(instructions, None, say=text)
                else:
                    reply = await run.run(instructions, "none")
            except asyncio.CancelledError:
                self._absorb(turn, run.reply, instructions)
                self._cut_realtime(turn)
                raise
            self._absorb(turn, reply, instructions)
            route.count("lines")
            return reply.jobs[0][0] if reply.jobs else None

    def record_line(
        self, text: str, language: str, capture: CaptureSpeech
    ) -> concurrent.futures.Future[Clip | None]:
        """Have the open realtime session say ``text`` in ``language`` once, into ``capture``
        (its audio kept, never played), for a saved clip of the robot's cloud voice (SPEC 8,
        Lost reply retry). The future is the clip, None when no session is up, a turn is
        waiting, the response failed or its transcript does not say ``text``;
        ``capture.outcome`` says which. Any thread; it never waits and never connects."""
        loop = self._loop
        if self._closed or loop is None or self.realtime is None:
            future: concurrent.futures.Future[Clip | None] = concurrent.futures.Future()
            future.set_result(None)
            return future
        return asyncio.run_coroutine_threadsafe(self._record_line(text, language, capture), loop)

    async def _record_line(self, text: str, language: str, capture: CaptureSpeech) -> Clip | None:
        """``record_line`` on the worker's loop, under ``_rt_lock`` like ``_rt_line``, with no
        history (no ``_absorb``), holding the audio input like a turn: a person's burst waits,
        so the recording's ``response.create`` never sees it. Skipped while a burst already
        sent waits for its turn. The response's server items are deleted afterwards (on Gemini
        Live the route only emulates the delete)."""
        route = self.realtime
        assert self._rt_lock is not None
        async with self._rt_lock:
            if not route.up() or self.busy():
                return None  # skipped: a person's turn goes first, and it never connects
            if not route.hold_idle_input():
                return None  # skipped: a person's words went, their turn comes first
            try:
                return await self._record_held(route, text, language, capture)
            finally:
                route.release_input()

    async def _record_held(
        self, route: Any, text: str, language: str, capture: CaptureSpeech
    ) -> Clip | None:
        """``_record_line`` with ``_rt_lock`` and the audio input held."""
        generation = route.generation
        run = ResponseRun(
            route,
            capture,
            utterance=capture.new_utterance(),
            mood=None,
            volume_db=0.0,
            language=language,
            clock=self.clock,
            generation=generation,
        )
        name = LANGUAGE_NAMES.get(language, language)
        capture.outcome = "failed"  # from here a request may go out: an error is an attempt
        try:
            reply = await run.run(line_instructions("", text, name), "none")
        finally:
            route.delete_items(generation, run.reply.item_ids())
        if reply.closed or reply.status != "completed":
            capture.outcome = "failed"
            return None
        if not same_words(reply.text(), text):
            capture.outcome = "rejected_mismatch"
            return None
        clip = capture.clip()
        capture.outcome = "recorded" if clip is not None else "failed"
        return clip

    def busy(self) -> bool:
        """Whether a turn is open, being served or waiting (a tool round included): the
        announcer's idle check (SPEC 11, Voice tools). A voice_service text or line that waits
        for its start counts (CDR-0046). Any thread."""
        with self._lock:
            open_ = self._active_turn is not None or self._serving is not None
            return open_ or bool(self._pending) or bool(self._waits)

    def event_turn(self, text: str, language: str) -> concurrent.futures.Future[bool]:
        """Queue a robot-initiated turn for ``text`` (an event text, SPEC 8, Conversation state)
        in ``language``, first in line, after the turn in flight. The future is True once its
        reply audio started, False when no route answered in time or the worker is closed.
        Any thread; it never waits."""
        future: concurrent.futures.Future[bool] = concurrent.futures.Future()
        loop, wake = self._loop, self._wake
        if self._closed or loop is None or wake is None:
            future.set_result(False)
            return future
        item = _EventTurn(text, language, future)
        with self._lock:
            self._pending.appendleft((item, NOT_RECORDED))  # type: ignore[arg-type]
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(wake.set)
        return future

    def confirming(self) -> bool:
        """Whether a confirmation question waits for the person's answer (a reaction then
        waits, SPEC 8, Robot expression). Any thread."""
        with self._lock:
            return self._confirm is not None

    def person_turn_at(self) -> float:
        """When the last turn answering a person's words began (this worker's clock; -inf
        before any): a "did not catch it" question older than it is stale. Any thread."""
        with self._lock:
            return self._person_at

    def conversed(self) -> bool:
        """Whether the open session holds a person's words (a greeting is never said into such
        a session: it would follow an earlier conversation). A session that holds only the
        robot's own lines (an earlier greeting) does not count. Any thread."""
        with self._lock:
            return self._session is not None and any(
                m.get("role") == "user" for turn in self._turns for m in turn
            )

    def reaction_turn(
        self,
        text: str,
        language: str,
        *,
        timeout_s: float,
        quiet: Callable[[], bool],
        profile: bool = True,
        fresh: Callable[[], bool] | None = None,
    ) -> concurrent.futures.Future[ReactionResult]:
        """Queue a reaction (SPEC 8, Robot expression): an event turn for ``text`` that never
        jumps ahead of a person. On the loop it gives way (``busy``: nothing sent, no session
        opened, no trace in the history or the transcript) when another item waits, a turn is
        open, a confirmation waits or ``quiet()`` is False, checked when the loop takes it and
        again right before its text goes out (after the realtime connect). Else it runs as
        ``event_turn``'s: ``spoken`` at its first reply audio, ``no_route`` when none started
        within ``timeout_s`` from when the route could take it (a late reply is cancelled).
        ``profile`` False leaves the profile summary out. ``fresh()`` False (past its max age,
        its cause gone) also makes it give way, however long it waited in line. Cancelling the
        returned future before the loop takes it makes it give way too (the caller closed).
        Any thread; it never waits; the future always resolves."""
        outer: concurrent.futures.Future[ReactionResult] = concurrent.futures.Future()
        inner: concurrent.futures.Future[bool] = concurrent.futures.Future()
        item = _EventTurn(
            text,
            language,
            inner,
            timeout_s=timeout_s,
            reaction=True,
            profile=profile,
            quiet=quiet,
            fresh=fresh,
        )

        def settle(done: concurrent.futures.Future[bool]) -> None:
            try:
                spoke = not done.cancelled() and done.exception() is None and bool(done.result())
            except Exception:  # a cancelled or failed inner future: nothing played
                spoke = False
            result: ReactionResult = "busy" if item.refused else "spoken" if spoke else "no_route"
            with contextlib.suppress(concurrent.futures.InvalidStateError):
                outer.set_result(result)

        def given_up(done: concurrent.futures.Future[ReactionResult]) -> None:
            if done.cancelled():
                item.cancelled = True

        inner.add_done_callback(settle)
        outer.add_done_callback(given_up)
        loop, wake = self._loop, self._wake
        if self._closed or loop is None or wake is None:
            _resolve(inner, False)
            return outer
        with self._lock:
            self._pending.appendleft((item, NOT_RECORDED))  # type: ignore[arg-type]
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(wake.set)
        return outer

    def _gives_way(self, ev: _EventTurn) -> bool:
        """Whether reaction ``ev`` gives way now (on the loop): its caller gave it up, another
        item waits, another turn is open, a confirmation waits, it no longer applies
        (``fresh()``) or the room is not quiet. The worker's state is read under its lock;
        ``fresh()`` and ``quiet()`` are called outside it (``quiet`` takes the listener's, the
        speech's and the phase's locks)."""
        if ev.cancelled:
            return True
        with self._lock:
            other = bool(self._pending) or self._active_turn is not None
            other = other or self._confirm is not None or bool(self._waits)
        if other:
            return True
        try:
            if ev.fresh is not None and not ev.fresh():
                return True
            return ev.quiet is not None and not ev.quiet()
        except Exception as exc:
            log.warning("conversation: reaction quiet check failed (%s)", type(exc).__name__)
            return True

    def _give_way(self, ev: _EventTurn) -> None:
        """Reaction ``ev`` gave way: nothing was sent, its future says ``busy``."""
        self._counts["reactions_busy"] += 1
        ev.refused = True
        _resolve(ev.future, False)

    def local_line(self, text: str, language: str) -> concurrent.futures.Future[bool]:
        """Say a fixed line with the local voice now (the announcer's fallback sentence,
        SPEC 11); the future is whether it was queued (False without a local voice). Runs on
        the worker's loop, which alone reads the affect and the register. Any thread."""
        loop = self._loop
        if loop is None or self._closed:
            future: concurrent.futures.Future[bool] = concurrent.futures.Future()
            future.set_result(False)
            return future
        return asyncio.run_coroutine_threadsafe(self._local_line(text, language), loop)

    async def _local_line(self, text: str, language: str) -> bool:
        """``local_line`` on the loop: a turn of its own that only says ``text``."""
        cfg, now = self.stack.effective(), self.clock()
        quiet = Prosody(0.0, None, None, 0.0)
        utterance = Utterance("", language, now, now, now, False, False, frozenset(), quiet)
        turn = _Turn(
            utterance, cfg, language, self._register_for(cfg), self.speech.new_utterance(), 0
        )
        mood, intensity = self._mood(cfg, None)
        return self._say_local(turn, text, mood, intensity)

    async def _answer_event(self, ev: _EventTurn) -> None:
        """Answer one robot-initiated turn; a turn that fails resolves its future False (else
        its watcher resolves it)."""
        try:
            await self._answer_event_turn(ev)
        except BaseException:
            _resolve(ev.future, False)
            raise

    async def _answer_event_turn(self, ev: _EventTurn) -> None:
        """The turn of ``event_turn``: as an utterance's, with the event text as its words, not
        addressed (no turn latency), the session's own person (never a speaker change), and a
        watcher that resolves the future (``_watch_event``). A reaction gives way to a person
        (``_gives_way``) before anything of it is kept or sent: when the loop takes it, and
        after the realtime connect, before the session is touched and its text goes out."""
        if ev.reaction and self._gives_way(ev):
            self._give_way(ev)
            return
        now = self.clock()
        cfg = self.stack.effective()
        self.apply_config(cfg)
        router = self.hub.sync(cfg)
        self.expire(now)
        with self._lock:
            session = self._session
        # the open session's person (never a speaker change); with none open, the person in
        # view, as for an utterance, so that person's reply continues it (SPEC 8)
        speaker = session.speaker if session is not None else self._who()
        if not ev.reaction:
            self._touch(now, speaker)
        quiet = Prosody(0.0, None, None, 0.0)
        utterance = Utterance(ev.text, ev.language, now, now, now, False, False, frozenset(), quiet)
        register = self._register_for(cfg)
        turn = _Turn(
            utterance,
            cfg,
            ev.language,
            register,
            self.speech.new_utterance(),
            max_reply_sentences(cfg, register),
            speaker=speaker,
            event=True,
            event_timeout_s=ev.timeout_s,
            profile=ev.profile,
        )
        turn.began, turn.stamps["heard"] = now, now
        ready = None
        if ev.reaction:
            ready = await self._realtime_ready(turn)
            if self._gives_way(ev):
                self._give_way(ev)
                return
            self._touch(now, speaker)
        if self.transcript is not None:
            _, turn.ring_gen = self.transcript.begin(EVENT, ev.text, ev.language)
        self.affect.new_turn()
        with self._lock:
            self._active_turn = turn
            # voice_service: until its text starts a person's answer is a turn of its own
            turn.rt_waiting = self._service_route(cfg)
        task = asyncio.get_running_loop().create_task(self._watch_event(turn, ev.future))
        self._after_tasks.add(task)
        task.add_done_callback(self._after_tasks.discard)
        try:
            await self._respond(turn, router, now, ready)
        except BaseException as exc:
            self._abandon(turn, cancelled=isinstance(exc, asyncio.CancelledError))
            raise
        finally:
            turn.rt_waiting = False
            self._end_inner(turn)
        self._finish(turn)

    def _end_inner(self, turn: _Turn) -> None:
        """A turn's code is over: its inner task and thinking phase go, unless another turn
        runs now (one that waited for its start ended outside the slot, CDR-0046)."""
        with self._lock:
            mine = self._active_turn is None or self._active_turn is turn
        if mine:
            self._inner = None
            self.phase.end_thinking()

    async def _watch_event(self, turn: _Turn, future: concurrent.futures.Future[bool]) -> None:
        """Resolve an event turn's future: True at its first reply audio; False once the turn
        ended with nothing queued, or ``announce_timeout_s`` after its route could take the
        request (``event_from``) with no audio. A timeout cancels the turn, so a late reply
        never plays after the announcer's fallback."""
        try:
            await self._watch_event_audio(turn, future)
        finally:  # the worker closing cancels it: never announced
            _resolve(future, False)

    async def _watch_event_audio(
        self, turn: _Turn, future: concurrent.futures.Future[bool]
    ) -> None:
        """``_watch_event``'s polling loop."""
        timeout = turn.event_timeout_s
        if timeout is None:
            timeout = turn.cfg.tools.scheduler.announce_timeout_s
        busy_at: float | None = None  # a voice_service text waited while the service was busy
        while not future.done():
            if self.speech.first_audio_at(turn.speech_id) is not None:
                _resolve(future, True)
                return
            if turn.done and not turn.queued:
                _resolve(future, False)
                return
            if self._service_route(turn.cfg) and self._waiting_busy(turn):
                # the service answers a person or the robot plays another reply (CDR-0046):
                # nothing runs out meanwhile, the wait counts whole after it
                busy_at = self.clock()
            start = turn.event_from
            if start is not None and busy_at is not None:
                start = max(start, busy_at)
            if start is not None and self.clock() - start >= timeout:
                self._counts["event_timeouts"] += 1
                with self._lock:
                    turn.interrupted = turn.stopped = True
                    parked = any(w.turn is turn for w in self._waits)
                if turn.queued:
                    self.speech.stop()  # its sentences never started: none plays late
                if parked and turn.rt_inner is not None:
                    turn.rt_inner.cancel()  # its own, not the turn that runs meanwhile
                else:
                    self._cancel_inner()
                _resolve(future, False)
                return
            await asyncio.sleep(AFTER_TURN_POLL_S)

    def say_line(self, text: str, language: str) -> bool:
        """A fixed line from outside a turn (the offline cue) in the server's voice while the
        route is up; False when it is not (the caller then says it with Piper). Any thread."""
        route, loop = self.realtime, self._loop
        if route is None or loop is None or self._closed or not route.up():
            return False
        asyncio.run_coroutine_threadsafe(self._cue_line(text, language), loop)
        return True

    async def _cue_line(self, text: str, language: str) -> None:
        cfg, now = self.stack.effective(), self.clock()
        quiet = Prosody(0.0, None, None, 0.0)
        utterance = Utterance("", language, now, now, now, False, False, frozenset(), quiet)
        turn = _Turn(
            utterance,
            cfg,
            language,
            self._register_for(cfg),
            self.speech.new_utterance(),
            0,
            voice="realtime",
        )
        try:
            job = await self._rt_line(turn, text)
        except Exception as exc:
            log.warning("conversation: realtime line failed (%s)", type(exc).__name__)
            job = None
        if job is None and not self.realtime.up():  # the route went down: Piper says it
            if self._no_voice():
                self.cues.play("offline", "offline")
                return
            mood, intensity = self._mood(cfg, None)
            self._say_local(turn, text, mood, intensity)

    async def _converse(self, turn: _Turn, router: Any) -> None:
        """Request, stream, run tool calls, repeat (see ``_rounds``); the errors that end a turn
        become the spoken fallbacks. The rounds run as an inner task, so ``interrupt`` can
        cancel the answer without touching the worker's own shutdown."""
        cfg, conv = turn.cfg, turn.cfg.conversation
        state = self.affect.state(self.clock())
        try:
            protect = self._learn_names(turn)  # the summary caps must not cut a name
        except Exception as exc:  # without the map a cap could cut inside a name: no request
            turn.outcome = "error"
            log.warning("conversation: registry names unavailable (%s)", type(exc).__name__)
            self._say_fallback(turn)
            return
        messages = build_messages(
            system=self._with_skill_packs(
                system_prompt(
                    cfg,
                    turn.register,
                    language=turn.language,
                    robot_name=self._prompt_name(cfg),
                    extra_names=self._prompt_extra_names(cfg),
                )
            ),
            profile_summary=(
                self._summary(self._profile, conv.profile_summary_max_chars)
                if turn.profile
                else None
            ),
            scene_summary=self._summary(self._scene, conv.scene_summary_max_chars),
            history=self._history(),
            user_text=turn.utterance.text,
            affect=f"{state.label}, intensity {state.intensity:.1f}",
            summary_max_chars=(conv.profile_summary_max_chars, conv.scene_summary_max_chars),
            protect=protect,
        )
        splitter = SentenceSplitter(cfg.voice.sentence_max_chars, strip_tags=True)
        turn.stamps["request"] = self.clock()
        self.phase.begin_thinking()
        inner = self._inner = asyncio.ensure_future(self._rounds(turn, router, messages, splitter))
        if turn.interrupted:  # a barge-in landed before the task existed
            inner.cancel()
        try:
            await inner
        except Offline:
            turn.outcome = "offline"
            if not turn.event:  # an event turn's fallback is the announcer's
                self.responder.speech_while_offline(self.clock(), turn.language)
        except NoRouteAvailable:
            turn.outcome = "no_route"
            self._say_fallback(turn)
        except asyncio.CancelledError:
            if not ((turn.interrupted or turn.stopped) and inner.cancelled()):
                inner.cancel()
                raise
            turn.outcome = "interrupted"
        except Exception as exc:
            turn.outcome = "error"
            log.warning("conversation: stream failed (%s)", type(exc).__name__)
            if not turn.spoken:
                self._say_fallback(turn)

    async def _rounds(
        self, turn: _Turn, router: Any, messages: list[dict[str, Any]], splitter: SentenceSplitter
    ) -> None:
        """One request per round: the text is spoken as it streams, each tool call runs as soon
        as it is complete, and a round that called tools is followed by another request with
        the results, until the model answers in text, a skill ends the turn, the round spoke
        and called only fire-and-forget skills (``follow_up=False``: no request follows), or
        ``conversation.max_tool_rounds`` rounds ran (the next request then has no tools)."""
        conv = turn.cfg.conversation
        cap = conv.max_tool_calls_per_round
        while True:
            offered = self._offer(turn) if turn.rounds < conv.max_tool_rounds else []
            choices = SkillRegistry.snapshot_choices(offered, conv.tool_enum_max_items)
            tools = (
                SkillRegistry.tools(
                    offered,
                    enum_max=conv.tool_enum_max_items,
                    max_chars=conv.tool_arg_max_chars,
                    choices=choices,
                )
                or None
            )
            round_from = len(turn.spoken)
            pseudonyms = self._learn_names(turn)
            active = turn.active = ActiveRoute()
            stream = router.stream(messages, tools, active=active, pseudonyms=pseudonyms)
            calls: list[ToolCall] = []
            results: list[ToolOutcome] = []
            cut = False
            async with contextlib.aclosing(stream):
                async for ev in stream:
                    if active.route is not None:
                        self.phase.set_route(active.route.name)
                    if isinstance(ev, TextDelta):
                        turn.stamps.setdefault("token", self.clock())
                        turn.out_chars += len(ev.text)
                        cut = not self._speak_all(turn, splitter.feed(ev.text))
                    elif isinstance(ev, ToolCall) and offered:  # (none offered: ignored)
                        # what the model said before the call is said before the skill acts
                        cut = not self._speak_all(turn, splitter.flush())
                        if not cut:
                            calls.append(ev)
                            results.append(await self._call(turn, ev, choices, len(calls) > cap))
                            cut = turn.cut or results[-1].end_turn
                    elif isinstance(ev, Done):
                        turn.route, turn.tokens = ev.route, turn.tokens + ev.tokens
                        turn.reasoning_chars += ev.reasoning_chars
                    if cut:
                        break
            if not cut:
                self._speak_all(turn, splitter.flush())
            ended = any(r.end_turn for r in results)
            spoke = len(turn.spoken) > round_from
            if not (cut or ended) and spoke and self._fire_and_forget(calls, choices):
                self._end_after_speech(turn, calls, results)
                return
            if cut or ended or not calls:
                if turn.rounds and not (cut or ended or turn.spoken):
                    turn.outcome = "no_text"
                    self._say_fallback(turn)
                return
            turn.rounds += 1
            said = " ".join(turn.spoken[round_from:]) or None
            turn.exchange += self._exchange(calls, results, turn.rounds, said)
            turn.exchange_spoken = len(turn.queued)
            messages += turn.exchange[-(len(calls) + 1) :]

    def _learn_names(self, turn: _Turn) -> Pseudonyms | None:
        """With ``privacy.pseudonyms_to_cloud``: bring the shared map in line with the registry as
        it is now (new names get aliases, forgotten ones are dropped) and return a snapshot of it,
        with the skills' structural keys, for the router, which applies it to routes that are not
        local. Read before every request. If the names cannot be read the exception ends the turn:
        sending without the map would put real names on the cloud route. None when the option is
        off. A change in the number of registry names that cannot be aliased (they reach a cloud
        route as typed) is logged for the admin, as a count only."""
        pseudonyms = self._name_source.for_config(
            turn.cfg,
            turn.language,
            self.skills.structural_keys() if self.skills is not None else (),
        )
        if pseudonyms is None:
            return None
        if pseudonyms.refused != self._refused_names:
            self._refused_names = pseudonyms.refused
            log.warning(
                "conversation: %d registry names cannot be aliased for cloud routes (no letter, "
                "a template word or a request keyword); rename them to keep them private",
                self._refused_names,
            )
        return pseudonyms

    def _offer(self, turn: _Turn) -> list[Skill]:
        """The skills the model may call in this request (visible and listed)."""
        if self.skills is None:
            return []
        return self.skills.offered(turn.cfg.conversation.llm_skills)

    @staticmethod
    def _exchange(
        calls: list[ToolCall], results: list[ToolOutcome], round_no: int, said: str | None
    ) -> list[dict[str, Any]]:
        """The assistant message carrying the calls (and what was spoken in the round, as
        ``content``) and one ``tool`` message per result. Arguments that are not an object, or
        broken, are not sent back (they are the model's raw text)."""
        ids = [c.id or f"call_{round_no}_{i}" for i, c in enumerate(calls)]
        assistant = {
            "role": "assistant",
            "content": said,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": c.name,
                        "arguments": (
                            json.dumps(c.arguments, ensure_ascii=False)
                            if isinstance(c.arguments, dict) and "_raw" not in c.arguments
                            else "{}"
                        ),
                    },
                }
                for call_id, c in zip(ids, calls, strict=True)
            ],
        }
        tool = [
            {"role": "tool", "tool_call_id": call_id, "content": r.content}
            for call_id, r in zip(ids, results, strict=True)
        ]
        return [assistant, *tool]

    async def _call(
        self, turn: _Turn, call: ToolCall, choices: dict[str, Any], over_cap: bool
    ) -> ToolOutcome:
        conv = turn.cfg.conversation
        if over_cap:
            self._counts["tool_errors"] += 1
            return ToolOutcome('{"error": "too_many_calls"}', False, False, call.name, "too_many")
        ctx = SkillContext(
            turn.speaker,
            turn.language,
            self.clock(),
            stop_speech=lambda: self._stop_talking(turn),
            ask_confirmation=lambda key, value: self._ask(turn, key, value),
        )
        outcome = await execute(
            self.skills or SkillRegistry(),
            set(choices),
            call.name,
            call.arguments,
            ctx,
            timeout_s=conv.tool_timeout_s,
            max_chars=conv.tool_arg_max_chars,
            enum_max=conv.tool_enum_max_items,
            choices=choices,
        )
        turn.tool_calls += 1
        self._counts["tool_calls" if outcome.ok else "tool_errors"] += 1
        return outcome

    def _stop_talking(self, turn: _Turn) -> None:
        """``stop_talking``: stop the speech, drop the rest of the answer."""
        if turn.done or turn.interrupted:
            return
        self.speech.stop()
        turn.cut = turn.speech_stopped = True
        turn.outcome = "stopped"

    # ----------------------------------------------------------------- confirmation

    def _ask(self, turn: _Turn, key: Any, value: Any) -> str:
        """``remember_preference``: speak the question and leave a pending request (SPEC 8, 12).
        Returns ``asked`` or why not. Nothing is stored until the same person's next utterance
        says yes."""
        conv = turn.cfg.conversation
        person, store = turn.speaker, self.preferences
        if turn.done or turn.interrupted:
            return "cancelled"
        if person is None or store is None:
            return "not_allowed"
        pair = sanitise_preference(
            key, value, conv.preference_key_max_chars, conv.preference_value_max_chars
        )
        if pair is None:
            return "invalid"
        key, value = pair
        template = pick(conv.confirm_ask_lines, turn.language, conv.language)
        if not store.allowed(person, key) or not template:
            return "not_allowed"
        text = template.replace("{key}", key).replace("{value}", value)
        if turn.voice == "realtime":  # asked in the server's voice once the response is over
            turn.lines.append((text, (person, key, value), None))
            self._counts["confirm_asked"] += 1
            return "asked"
        mood, intensity = self._mood(turn.cfg, None)
        before = len(turn.queued)
        self._say(turn, text, mood, intensity)
        if len(turn.queued) == before:  # fails closed: nothing is pending
            self._counts["confirm_unspoken"] += 1
            return "unavailable"
        with self._lock:
            if turn.done or turn.interrupted:
                return "cancelled"
            self._confirm = Pending(
                person, key, value, self.clock() + conv.confirm_timeout_s, turn.queued[-1][0]
            )
        self._counts["confirm_asked"] += 1
        return "asked"

    def _confirmation_reply(self, turn: _Turn, now: float) -> bool:
        """If a question is pending, the next utterance is its answer, whatever it says: it
        counts only from the same person (the attended face, until speaker ID exists), in time,
        spoken after the question finished playing, as a short yes (stored) or a no
        (declined); anything else drops the question and the turn goes on as usual. An
        utterance that started before the question ended (queued behind it, or a voice over
        it) is not the answer and leaves the question pending. True when the turn is done."""
        conv = turn.cfg.conversation
        with self._lock:
            pending = self._confirm
            if pending is None:
                return False
            ended = self.speech.ended_at(pending.job)
            if not self.speech.played(pending.job):
                self._confirm = None
                self._counts["confirm_cut"] += 1
                return False
            if ended is None or turn.utterance.start_stamp <= ended:
                self._counts["confirm_early"] += 1
                return False
            self._confirm = None
        if now > pending.expires:
            self._counts["confirm_expired"] += 1
            return False
        if turn.speaker is None or turn.speaker != pending.person_id:
            self._counts["confirm_other"] += 1
            return False
        kind = reply_kind(
            turn.utterance.text,
            turn.language,
            conv.confirm_yes,
            conv.confirm_no,
            conv.confirm_fillers,
            conv.confirm_max_words,
        )
        if kind == "other":
            self._counts["confirm_ignored"] += 1
            return False
        stored = (
            kind == "yes"
            and self.preferences is not None
            and self.preferences.store(pending.person_id, pending.key, pending.value)
        )
        if stored:
            lines = conv.confirm_saved_lines
        elif kind == "yes":
            lines = conv.confirm_failed_lines  # said yes, but it could not be kept: say so
        else:
            lines = conv.confirm_declined_lines
        mood, intensity = self._mood(turn.cfg, None)
        self._say(turn, pick(lines, turn.language, conv.language) or "", mood, intensity)
        turn.outcome = "confirmed" if stored else "declined"
        self._counts["confirm_saved" if stored else "confirm_declined"] += 1
        return True

    def _speak_all(self, turn: _Turn, sentences: list[Sentence]) -> bool:
        """Speak the sentences; False when the answer must stop (cap reached)."""
        return all(self._speak(turn, sentence) for sentence in sentences)

    def _speak(self, turn: _Turn, sentence: Sentence) -> bool:
        if turn.sentences >= turn.cap:
            turn.outcome = "capped"
            return False
        mood, intensity = self._mood(turn.cfg, sentence.mood)
        self._say(turn, sentence.text, mood, intensity, continued=sentence.continued)
        turn.sentences += 1
        if turn.sentences >= turn.cap:
            turn.outcome = "capped"
            return False
        return True

    def _mood(self, cfg: RoboEmotConfig, tag: str | None) -> tuple[str, float]:
        """Mood label and intensity for a sentence per ``voice.mood_source``: the affect label,
        or the LLM's tag when it is close enough to the affect state (``llm_tagged``); ``fixed``
        is applied by ``compose_delivery``."""
        state = self.affect.state(self.clock())
        label = state.label
        if cfg.voice.mood_source == "llm_tagged":
            label = resolve_tag(
                tag,
                affect_label=state.label,
                valence=state.valence,
                arousal=state.arousal,
                affect=cfg.affect,
                voice=cfg.voice,
            )
        return label, state.intensity

    def _say(
        self,
        turn: _Turn,
        text: str,
        mood: str | None,
        intensity: float,
        continued: bool = False,
        cue: CueKind | None = None,
    ) -> bool:
        """Say a sentence or a fixed line: in a realtime turn it waits for the server's voice
        (``_speak_lines``), else Piper says it now. ``cue`` shows when no voice can say it.
        Whether a voice took the text (queued for the server's voice, or Piper said it)."""
        if text and not turn.interrupted and turn.voice == "realtime":
            turn.lines.append((text, None, cue))
            return True
        spoken = self._say_local(turn, text, mood, intensity, continued)
        if not spoken and cue is not None and not turn.interrupted:
            self._cue(turn, cue)
        return bool(spoken)

    def _cue(self, turn: _Turn, cue: CueKind) -> None:
        """Show ``cue`` for ``turn``: its reason is the turn's outcome, with why the realtime
        route did not answer and the route's reset that came during the turn, if any."""
        turn.cued = True
        reset = self.realtime.last_reset if self.realtime is not None else None
        self.cues.play(
            cue,
            turn.outcome,
            failure=turn.rt_failure,
            detail=turn.rt_detail,
            reset=reset[0] if reset is not None and reset[1] >= turn.began else None,
        )

    def _say_local(
        self, turn: _Turn, text: str, mood: str | None, intensity: float, continued: bool = False
    ) -> bool:
        """Say ``text`` with the local voice now; whether it was queued. Without a local voice
        (the cloud voice provider) nothing is (counted ``lines_unspoken``)."""
        if not text or turn.interrupted:  # a barge-in is under way: nothing more is said
            return False
        if self._no_voice():
            self._counts["lines_unspoken"] += 1
            return False
        job = self.speech.say(
            text,
            language=turn.language,
            register=turn.register,
            circadian=self._circadian(),
            mood=mood,
            intensity=intensity,
            utterance=turn.speech_id,
            continued=continued,
        )
        if job is not None:
            turn.stamps.setdefault("say", self.clock())
            turn.spoken.append(text)
            turn.queued.append((job, text))
            if self.transcript is not None:
                self._note_reply(turn, text)
        return job is not None

    def _note_reply(self, turn: _Turn, text: str) -> None:
        """Add a queued sentence to the live transcript's reply, if the ring still accepts the
        turn's generation."""
        ring = self.transcript
        if ring is None:
            return
        if turn.reply_seq is None:
            turn.reply_seq = ring.add("robot", text, turn.language, generation=turn.ring_gen)
        else:
            ring.extend(turn.reply_seq, text)

    def _prompt_name(self, cfg: RoboEmotConfig) -> str:
        """The robot's name as safe to say and to put in a prompt ('' without one)."""
        self.names.configure(cfg.voice)
        return self.names.prompt_name(cfg.voice.wake_word)

    def _prompt_extra_names(self, cfg: RoboEmotConfig) -> tuple[str, ...]:
        """The extra names the robot answers to (``voice.extra_names``), as safe to put in a
        prompt as ``_prompt_name``, without the robot's own name (SPEC 8)."""
        self.names.configure(cfg.voice)
        return self.names.prompt_extra_names(cfg.voice.wake_word)

    def _say_fallback(self, turn: _Turn) -> None:
        """No route answered: the "can't think right now" line, or its cue where no voice can
        say it (SPEC 8, Non-verbal cues)."""
        turn.fell_back = True
        if turn.event:  # the announcer says the event's own fixed sentence (SPEC 11)
            self._counts["event_fallbacks"] += 1
            return
        lines = (
            turn.cfg.voice.realtime_route.retry.sorry_lines
            if turn.rt_gave_up
            else turn.cfg.conversation.fallback_lines
        )  # after the retries of a lost reply: the sorry line (SPEC 8, Lost reply retry)
        text = pick(lines, turn.language, turn.cfg.conversation.language)
        state = self.affect.state(self.clock())
        said = self._say(turn, text or "", state.label, state.intensity, cue="fallback")
        if said and turn.rt_gave_up:  # a voice says the sorry line, not the fallback cue
            self._apologised(turn)
        self._counts["fallbacks"] += 1

    def _spoken_until(self, jobs: list[tuple[int, str]]) -> float:
        """When the robot stopped speaking for this turn: the later of now and the end of the
        played audio of ``jobs`` (it may still be playing after the response ended), so a long
        answer does not eat ``conversation_span_s`` (SPEC 8, Conversation start)."""
        ends = [self.speech.ended_at(job) for job, _ in jobs if self.speech.played(job)]
        return max([self.clock(), *(e for e in ends if e is not None)])

    def _finish(self, turn: _Turn) -> None:
        """Keep the whole turn (the user's words, the tool exchange and what was actually
        spoken) in the session's history, record the latency stamps and announce the turn
        without its text. After a barge-in or stop_talking only the sentences that began to play
        are kept, and the message says it was cut. Sentences already in the exchange messages
        are not repeated in the closing one."""
        if turn.stopped and turn.voice == "realtime" and turn.rt_jobs and not turn.rt_cut:
            # a barge-in after its last response ended (the server cancelled it first, S2):
            # the audio items still played, so they are truncated at what was heard
            self._cut_realtime(turn)
        with self._lock:
            turn.done = True
            after, turn.after = turn.after, []
            cut = turn.stopped or turn.cut
            items = turn.queued[turn.exchange_spoken :]
            texts = turn.spoken[turn.exchange_spoken :]
            kept = [t for job, t in items if self.speech.played(job)] if cut else texts
            spoken = " ".join(t for t in kept if t)
            if spoken and not turn.fell_back:  # a skip or a fallback never stamps it
                self._spoke_at = self._spoken_until(items if cut else turn.queued)
            dropped: list[list[dict[str, Any]]] = []
            if (spoken or turn.exchange) and self._max_turns > 0:
                # an event turn keeps the reply only: its event text is never a user line
                user = [] if turn.event else [{"role": "user", "content": turn.utterance.text}]
                messages: list[dict[str, Any]] = [*user, *turn.exchange]
                if spoken:
                    messages.append({"role": "assistant", "content": spoken})
                    if len(kept) < len(texts) or turn.rt_partial:
                        messages[-1]["interrupted"] = True
                # the server's items of this turn (deleted with it), on its first message;
                # _history_message sends a chat route only the chat fields, so this mark never
                # leaves the robot
                if turn.rt_items:
                    # the turn's own list: items of a late call join it (_late_items)
                    messages[0]["rt"] = (turn.rt_gen, turn.rt_items)
                self._turns.append(messages)
                turn.messages = messages  # a server turn's words may come later (_attach)
                dropped = self._cap_history()
                rt = list(turn.rt_jobs) if turn.voice == "realtime" else None
                self._tail = (
                    _Tail(messages, list(items), cut=cut, rt=rt, rt_gen=turn.rt_gen)
                    if spoken
                    else None
                )
            elif turn.rt_items and self.realtime is not None:
                dropped = [[{"role": "user", "rt": (turn.rt_gen, list(turn.rt_items))}]]
                self._tail = None
            else:
                self._tail = None
            if self._active_turn is turn or self._active_turn is None:
                self._active_turn = None
            self._reply = None
            if turn.reply_seq is not None and self.transcript is not None:
                if cut or turn.speech_stopped:  # the transcript keeps what was heard
                    heard = [t for job, t in turn.queued if self.speech.played(job)]
                    self.transcript.settle(
                        turn.reply_seq, " ".join(heard), interrupted=len(heard) < len(turn.queued)
                    )
                else:  # a barge-in while the last sentences still play settles it later
                    self._reply = (turn.reply_seq, list(turn.queued))
        self._delete_items(dropped)
        self._counts[turn.outcome] += 1
        if not (turn.cued or turn.outcome in ("skipped", "not_heard")):
            # a cue, a skip and the did-not-get-it cue published their own reason
            self.events(
                "turn",
                turn.outcome,
                voice=turn.voice,
                failure=turn.rt_failure,
                detail=turn.rt_detail,
            )
        with self._lock:
            self._last = {
                "speech_id": turn.speech_id,
                "reasoning_chars": turn.reasoning_chars,
                **turn.stamps,
            }
        if self.bus is not None:
            self.bus.publish(
                TOPIC,
                {
                    "turn": self._counts["turns"] + 1,
                    "language": turn.language,
                    "chars_in": len(turn.utterance.text),
                    "chars_out": len(spoken),
                    "sentences": turn.sentences,
                    "route": turn.route,
                    "tokens": turn.tokens,
                    "reasoning_chars": turn.reasoning_chars,
                    "tool_calls": turn.tool_calls,
                    "rounds": turn.rounds,
                    "outcome": turn.outcome,
                },
                self.clock(),
            )
        # counted last: a reader that waits on ``turns`` then finds the turn's record published
        self._counts["turns"] += 1
        if after:
            self._wait_after(after)

    # ----------------------------------------------------------------- report

    def snapshot(self) -> dict[str, Any]:
        """Counts and the last turn's latencies (ms from the last speech frame) for the debug
        report; never text."""
        with self._lock:
            last = dict(self._last) if self._last else None
            out: dict[str, Any] = {
                "session": self._session is not None,
                "history_turns": len(self._turns),
                "pending": len(self._pending),
                **dict(self._counts),
                "retry": {**dict.fromkeys(RETRY_COUNTS, 0), **self._retry_counts},
                "fillers": {cause: dict(n) for cause, n in self._fillers.items()},
            }
        if last is not None:
            heard = last["heard"]
            first_audio = self.speech.first_audio_at(last["speech_id"])

            def ms(stamp: float | None) -> float | None:
                return None if stamp is None else (stamp - heard) * MS_PER_S

            out["last_reasoning_chars"] = last["reasoning_chars"]
            out["latency_ms"] = {
                "request": ms(last.get("request")),
                "first_token": ms(last.get("token")),
                "first_sentence": ms(last.get("say")),
                "first_audio": ms(first_audio),
            }
        return out


def words_source(utterance: Utterance) -> str:
    """Where an utterance's words came from, for the Live transcript (SPEC 12, Live tab; owner
    decision 2026-11-20): ``CLOUD`` when they are the realtime route's transcript of its audio
    (its server items are known), else ``ROBOT`` (the robot's own recognizer: Vosk, a local
    decode after a refusal or a timeout)."""
    return CLOUD if utterance.realtime is not None else ROBOT


def _resolve(future: concurrent.futures.Future[bool], value: bool) -> None:
    """Set ``future`` to ``value`` unless it is already done (a watcher and a turn's end may
    both try; the first wins)."""
    with contextlib.suppress(concurrent.futures.InvalidStateError):
        if not future.done():
            future.set_result(value)
