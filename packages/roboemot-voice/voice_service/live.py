"""A conversation over one connection: finds out when someone talks, answers, and stops when interrupted.

The other side only sends its microphone and plays what it gets. Sound goes out at the speed it plays, so this side always
knows how much was heard. `dashboard/ear.js` finds turns in the same way, for the browser."""

import asyncio
import re
import time
from collections import deque
from contextlib import aclosing

import numpy as np

PIECE = 0.02         # seconds
BEFORE = 1           # seconds kept from before the voice was noticed, so the first word is whole
SILENCE = 1          # seconds of silence that end a turn
AFTER_LITTLE = 1.3   # the same after a word or two: more is probably coming
AFTER_A_WORD = 0.6   # the same for a word or two while a reply plays: it waits to know whether to go on
VOICELESS = 2        # seconds without a voice that end a turn, however loud the room is
LITTLE = 0.6         # seconds of voice that count as a word or two
NOISE = 0.24         # seconds of voice below which it was a cough or a click
SURE = 0.7           # seconds of voice after which it is certainly meant

AHEAD = 0.2          # seconds of sound the other side has in reserve, against an uneven connection
QUIETER = 0.25       # the volume while it is unclear whether someone is interrupting
HUSH = 0.6           # seconds to find that out before going silent: talking on over someone is worse
NEARLY_DONE = 2.5    # seconds before the end of a reply from which a "yes" is an answer
MOST_WAITING = 8     # texts and says that wait for their turn
NO_SOUND = 2         # seconds without microphone sound after which nobody is talking any more

# What people say to show that they are listening, in all nine languages. It is no reason to stop.
MURMUR = re.compile(
    r"(?:(?:m+|h+m+|m+h+m*|uh+ ?huh|a+h+|o+h+|e+h+|aha|ok|okay|okej|wow|yes|yeah|yep|right|sure|s[iìí]|certo|claro|vale|oui|"
    r"ouais|ja|genau|sim|pois|да|ага|угу|так|tak|no tak|м+|хм+|ach so|d.accord)(?: |$))+", re.I)


def is_murmur(text: str) -> bool:
    return bool(MURMUR.fullmatch(" ".join(re.sub(r"[^\w' ]|[\d_]", " ", text).split())))


class TurnFinder:
    """Finds turns in a stream of 20 ms pieces (float32, mono)."""

    def __init__(self, rate: int, longest: float):
        self.step = max(1, round(rate / 8000))
        self.rate, self.longest = rate / self.step, longest
        self.floor = 0.004  # the loudness of the room
        self.recent, self.kept, self.last = deque(maxlen=25), deque(), np.zeros(0, np.float32)
        self.quiet = self.voiceless = self.voiced = 0.0
        self.talking = self.sure = self.guarded = False

    def feed(self, piece: np.ndarray, guarded: bool = False) -> str | None:
        """Returns "start", "sure", "end", "noise" or None. After "end", take() has the sound.

        `guarded` while a reply plays: its echo must not count, so a voice has to be louder."""
        self.kept.append(piece)
        loud = float(np.sqrt(np.mean(piece * piece)))
        hum = self._hum(piece)
        # Noticing a voice takes more than following it to its soft end.
        voice = (loud > max(0.004, self.floor * 1.6) and hum > 0.45) if self.talking else \
            (loud > max(0.02 if guarded else 0.008, self.floor * (4 if guarded else 3)) and hum > 0.55)
        self.recent.append(voice)

        if not self.talking:
            self.floor = min(0.05, self.floor * 0.8 + loud * 0.2 if loud < self.floor else self.floor * 0.99 + loud * 0.01)
            enough = 6  # pieces, so 0.12 s, of the last 0.36 or 0.3 s
            if sum(list(self.recent)[-18 if guarded else -15:]) >= enough:
                self.talking, self.sure, self.guarded = True, False, guarded
                self.voiced, self.quiet, self.voiceless = enough * PIECE, 0.0, 0.0
                return "start"
            while len(self.kept) > (BEFORE + 0.5) / PIECE:
                self.kept.popleft()
            return None

        if voice:
            self.voiced += PIECE
            self.quiet = self.voiceless = 0.0
        else:
            self.voiceless += PIECE
            if loud < max(0.006, self.floor * 2):  # an "s" or a breath is no silence
                self.quiet += PIECE
        if not self.sure and self.voiced >= SURE:
            self.sure = True
            return "sure"
        enough = SILENCE if self.voiced >= LITTLE else AFTER_A_WORD if self.guarded else AFTER_LITTLE
        if self.quiet < enough and self.voiceless < VOICELESS and len(self.kept) * PIECE < self.longest:
            return None
        self.talking = False
        self.recent.clear()
        if self.voiced >= NOISE:
            return "end"
        self.take()
        return "noise"

    def take(self) -> np.ndarray:
        sound = np.concatenate(self.kept)
        self.kept.clear()
        return sound

    def _hum(self, piece: np.ndarray) -> float:
        """How regular the sound is, from 0 to 1. Voices repeat 70 to 400 times a second; keys, clicks and fans do not."""
        small = piece[:len(piece) // self.step * self.step].reshape(-1, self.step).mean(1)
        x, self.last = np.concatenate([self.last, small]).astype(np.float64), small
        n = len(x)
        lags = np.arange(int(self.rate / 400), int(min(self.rate / 70, n * 0.6)) + 1)
        both = np.correlate(x, x, "full")[n - 1 + lags]
        power = np.concatenate([[0], np.cumsum(x * x)])
        return max(0.0, float(np.max(both / np.sqrt((power[n] - power[lags] + 1e-9) * (power[n - lags] + 1e-9)))))


class Player:
    """Sends one reply at the speed it plays, and knows how much of it was heard."""

    def __init__(self, rate: int, send, tell, held: bool = False):
        self.rate, self.send, self.tell = rate, send, tell
        self.parts = []          # (samples, event or None, whether it counts as a passage)
        self.at = self.sent = 0  # the part being sent, and how many of its samples are gone
        self.ends = 0.0          # when the other side runs out of sound
        self.volume, self.held, self.closing, self.over = 1.0, held, None, False
        self.change = asyncio.Event()
        self.task = asyncio.create_task(self._run())

    def add(self, samples: np.ndarray, event: dict | None, counts: bool = True):
        self.parts.append((samples, event, counts))
        self.change.set()

    def finish(self, event: dict | None):
        """Nothing more will come. `event` is told once everything has been heard."""
        self.closing = event or {}
        self.change.set()

    @property
    def buffered(self) -> float:
        return max(0.0, self.ends - time.perf_counter())

    @property
    def unsent(self) -> float:
        return (sum(len(samples) for samples, *_ in self.parts[self.at:]) - self.sent) / self.rate

    @property
    def playing(self) -> bool:
        return not self.over and not self.held and (self.unsent > 0 or self.buffered > 0)

    @property
    def heard(self) -> int:
        """How many passages were played at least for the larger part."""
        played = sum(len(samples) for samples, *_ in self.parts[:self.at]) + self.sent - self.buffered * self.rate
        count = start = 0
        for samples, _, counts in self.parts:
            count += counts and played > start + len(samples) / 2
            start += len(samples)
        return count

    def hold(self):
        self.held = True

    def go_on(self):
        self.held, self.volume = False, 1.0
        self.change.set()

    async def stop(self):
        self.over = True
        self.task.cancel()
        await asyncio.wait({self.task})

    async def _run(self):
        size = round(self.rate * PIECE * 2)
        while True:
            if self.held or self.at >= len(self.parts):
                if self.closing is not None and not self.held:
                    await asyncio.sleep(self.buffered)
                    if self.held:
                        continue
                    self.over = True
                    # A reply whose making was stopped has no event of its own, and the other side must hear that it is over.
                    await self.tell(self.closing or {"type": "cut", "heard": self.heard})
                    return
                self.change.clear()
                await self.change.wait()
                continue
            samples, event, _ = self.parts[self.at]
            if not self.sent and event:
                await self.tell(event)
            piece = samples[self.sent:self.sent + size]
            # Counted before it is sent: if this is stopped meanwhile, the other side has it all the same.
            self.sent += len(piece)
            self.ends = max(self.ends, time.perf_counter()) + len(piece) / self.rate
            if self.sent >= len(samples):
                self.at, self.sent = self.at + 1, 0
            await self.send((np.clip(piece * self.volume, -1, 1) * 32767).astype("<i2").tobytes())
            await asyncio.sleep(max(0, self.buffered - AHEAD))


class Refused(Exception):
    """The service could not answer: `status` as in HTTP."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


class Conversation:
    """Connects the parts above. `tell` sends an event, `send` sound, `hear(sound)` returns text, and
    `reply(sound, heard)` yields the events of a reply, with samples under "sound_samples".

    `add(make, remembered)` puts a reply that does not answer speech (a text or a say) in the queue: `make(heard)` yields its
    events as `reply` does. It waits until nobody talks and nothing is made or played."""

    def __init__(self, rate: int, play_rate: int, longest: float, interrupt: bool, tell, send, hear, reply):
        self.rate, self.play_rate, self.longest, self.interrupt = rate, play_rate, longest, interrupt
        self.tell, self.send, self.hear, self.reply = tell, send, hear, reply
        self.finder, self.left_over = TurnFinder(rate, longest), b""
        self.player: Player | None = None
        self.counted: Player | None = None  # the player of the last reply that is remembered: a say is not
        self.answering: asyncio.Task | None = None
        self.turns, self.order = set(), asyncio.Lock()  # one turn is dealt with at a time
        self.number = 0      # of times that someone began to talk
        self.unsent = None   # speech that is not part of the conversation yet
        self.stopped = False  # whether a stop came before the answer to it: then only more speech brings it back
        self.fed = 0.0       # when the last microphone sound came
        self.state = None
        self.waiting = deque()  # (make, remembered) of the texts and says that wait, oldest first
        self.server = asyncio.create_task(self._serve())

    @property
    def thinking(self) -> bool:
        return bool(self.answering and not self.answering.done())

    @property
    def playing(self) -> bool:
        return bool(self.player and self.player.playing)

    @property
    def free(self) -> bool:
        """Nobody talks, no speech waits for its answer, and nothing is made or played."""
        return not (self._busy or self.unsent is not None and not self.stopped or self.player and not self.player.over)

    @property
    def _busy(self) -> bool:
        return bool(self.finder.talking or self.thinking or self.turns)

    def add(self, make, remembered: bool):
        """A text or a say. _serve() starts it when the conversation is free. This never waits, so the connection goes on."""
        if len(self.waiting) >= MOST_WAITING + self.free:  # when free, the first one does not wait
            raise Refused(503, f"At most {MOST_WAITING} texts and says can wait. Send it again when one was spoken.")
        self.waiting.append((make, remembered))

    async def _next(self):
        """Whatever comes next when nobody talks and nothing is made. Without it, a sound at an unlucky moment could leave
        speech without an answer, or a reply held for ever, and what waits would never be spoken."""
        async with self.order:
            if self._busy:
                return
            if self.unsent is not None and not self.stopped:
                self.stopped = True  # one try only: a failure must not repeat for ever
                self.answering = asyncio.create_task(self._answer())
            elif self.player and not self.player.over:
                if self.player.held:
                    self.player.go_on()
            elif self.waiting:
                self.unsent = None  # a stopped question is not joined to what comes after a text or a say
                make, remembered = self.waiting.popleft()
                self.answering = asyncio.create_task(self._answer(make, remembered))

    async def _serve(self):
        """Starts the next text or say once the turn before it is over. See _next()."""
        while True:
            await asyncio.sleep(PIECE)
            if self.waiting and self.finder.talking and time.perf_counter() - self.fed > NO_SOUND:
                self._fresh_ear()
            if not self._busy and (self.waiting or self.unsent is not None
                                       or self.player and self.player.held and not self.player.over):
                await self._next()

    def _fresh_ear(self):
        self.finder, self.left_over = TurnFinder(self.rate, self.longest), b""

    async def tell_state(self):
        state = "hearing" if self.finder.talking else "speaking" if self.playing else \
            "thinking" if self.thinking or self.turns else "listening"
        if state != self.state:
            self.state = state
            await self.tell({"type": "state", "state": state})

    async def feed(self, data: bytes):
        """Microphone sound: mono, 16-bit, little-endian, in pieces of any length."""
        self.fed = time.perf_counter()
        data, size = self.left_over + data, round(self.rate * PIECE) * 2
        whole = len(data) // size * size
        self.left_over = data[whole:]
        for piece in np.frombuffer(data[:whole], "<i2").astype(np.float32).reshape(-1, size // 2) / 32768:
            if not self.interrupt and (self.playing or self.thinking or self.turns):
                self.finder = TurnFinder(self.rate, self.longest)
            elif event := self.finder.feed(piece, self.playing):
                self._heard(event)
            await self.tell_state()

    def _heard(self, event: str):
        player = self.player if self.player and not self.player.over else None
        if event == "start":
            self.number += 1
            if player and player.playing:
                player.volume = QUIETER
            elif player and self.thinking:
                player.hold()  # its first words could come any moment
        elif event == "sure":
            if player:
                player.hold()
            if self.thinking:
                self.answering.cancel()  # no use making the rest
        elif event == "noise":
            self._go_on()
        else:
            task = asyncio.create_task(self._turn(self.finder.take(), self.finder.sure, self.number))
            self.turns.add(task)
            task.add_done_callback(self.turns.discard)

    async def _turn(self, sound: np.ndarray, sure: bool, number: int):
        async with self.order:
            player = self.player if self.player and not self.player.over else None
            if player and not sure:
                murmur = await self._only_murmur(sound, player)
                if self.number != number:  # they went on: both belong together
                    if not murmur:
                        self._keep(sound)
                    return
                if murmur:
                    return self._go_on()
                player.hold()
            await self.stop_answering()
            self._keep(sound)
            self.answering = asyncio.create_task(self._answer())

    def _go_on(self):
        # With speech still waiting for its answer, the reply here is an old one that was rightly interrupted.
        if self.player and not self.player.over and self.unsent is None:
            self.player.go_on()

    def _keep(self, sound: np.ndarray):
        self.stopped = False
        most = round(self.longest * self.rate)
        self.unsent = (sound if self.unsent is None else np.concatenate([self.unsent, sound]))[-most:]

    async def _only_murmur(self, sound: np.ndarray, player: Player) -> bool:
        left = player.unsent + player.buffered
        hush = asyncio.get_running_loop().call_later(HUSH, player.hold)
        try:
            text = await self.hear(sound)
        except Refused as exc:
            return exc.status == 422  # no words at all
        finally:
            hush.cancel()
        return is_murmur(text) and (self.thinking or left >= NEARLY_DONE)

    async def _answer(self, make=None, remembered: bool = True):
        """Answer the speech in `unsent`, or with `make` run a text or a say from the queue."""
        spoken, sound = make is None, None
        if spoken:
            sound = self.unsent
            make = lambda heard: self.reply(sound, heard)  # noqa: E731
        before, player, counted = self.player, None, self.counted
        try:
            async with aclosing(make(counted.heard if counted else None)) as events:
                async for event in events:
                    samples = event.pop("sound_samples", None)
                    if event["type"] == "start":
                        if spoken:
                            self.unsent = None  # from here on it is remembered
                        await self._drop(before)
                        player = self.player = Player(self.play_rate, self.send, self.tell, held=self.finder.talking)
                        if remembered:
                            self.counted = player
                        await self.tell(event)
                    elif event["type"] in ("tool_call", "tool_cancel", "looking_up", "heard"):
                        await self.tell(event)  # at once, not when the sound before it plays
                    elif event["type"] == "not_for_me":
                        if spoken and self.unsent is sound:  # more speech joined to it is answered next
                            self.unsent = None  # answered, in a way: the same sound must not go to the model again
                        await self.tell(event)
                        self._carry_on(before)
                    elif samples is not None:
                        player.add(samples, event, event["type"] == "passage")
                    else:
                        player.finish(event)
        except Refused as exc:
            if spoken:
                self.unsent = None if player is None else self.unsent
            if player:
                player.finish({"type": "error", "status": None, "detail": exc.detail})
            else:
                if exc.status != 422:  # no words in it is nothing to complain about
                    await self.tell({"type": "error", "status": exc.status, "detail": exc.detail})
                if before and not before.over and not self.finder.talking:
                    before.go_on()
        finally:
            if player and player.closing is None:
                player.finish(None)

    def _carry_on(self, player: Player | None):
        """After a turn that was not for the robot, the reply before it goes on and is not cut. When its making was
        stopped as they began to talk, what was made is the whole reply, and it ends as one."""
        if player and not player.over:
            if player.closing == {}:
                player.closing = {"type": "end", "seconds": {}}
            if not self.finder.talking:
                player.go_on()

    async def _drop(self, player: Player | None):
        """End a reply that someone talked over."""
        if player and not player.over:
            heard = player.heard
            await player.stop()
            await self.tell({"type": "cut", "heard": heard})

    async def stop_answering(self):
        if self.thinking:
            self.answering.cancel()
        if self.answering:
            await asyncio.wait({self.answering})

    def _hold(self):
        # Without this, a reply stopped before its first sound would be over at once, and nobody would hear of it: no cut.
        if self.player and not self.player.over:
            self.player.hold()

    async def stop_reply(self):
        """Stop talking because the other side says so. The texts and says that wait are dropped too."""
        self.waiting.clear()
        async with self.order:
            self._hold()
            await self.stop_answering()
            await self._drop(self.player)
            self.stopped = self.unsent is not None

    async def forget(self):
        """Cut the reply, and drop the texts and says that wait and all speech without an answer, also unfinished. An answer that was
        being made is ended before this returns, so the caller can empty the memory after it."""
        self.waiting.clear()
        turns = list(self.turns)
        for task in turns:
            task.cancel()
        if turns:
            await asyncio.wait(turns)
        async with self.order:
            self._hold()
            await self.stop_answering()
            await self._drop(self.player)
            self.waiting.clear()
            self.unsent = self.counted = self.player = None  # a player holds the words it played
            self._fresh_ear()

    async def close(self):
        self.server.cancel()
        await asyncio.wait({self.server})
        self.waiting.clear()
        for task in list(self.turns):
            task.cancel()
        await self.stop_answering()
        if self.player:
            await self.player.stop()
