"""Short-term conversation memory. Held in RAM only: it expires, and a restart clears it."""

import asyncio
import copy
import time
from collections import OrderedDict, deque


MAX_HISTORY = 9000  # characters. A few long stories would otherwise fill the model's context.
SHARED = ("lock", "used", "gone")  # never put back by Session.restore: they belong to whoever holds the session now


class Session:
    def __init__(self, turns: int):
        self.turns = deque(maxlen=turns)  # (user message, assistant message), oldest first
        self.lock = asyncio.Lock()        # one turn at a time, so replies follow each other
        self.used = 0.0
        self.hummed, self.last_hum = False, ""  # whether the last turn had a thinking sound, and which came last
        self.asked, self.parts, self.note = "", [], ""  # the last question, the passages of its answer, and what came before them
        self.since_sound = self.since_stress = 10_000  # characters said since the last laugh, sigh or sniff, and the last stressed word
        self.left = None  # how many of them were heard when a live connection ended
        self.gone = False  # whether it was forgotten: an answer still in work must not remember or warm anything

    def saved(self) -> dict:
        """What a turn may change, to put back with restore() when the turn turns out to be none."""
        return {name: copy.copy(value) for name, value in vars(self).items() if name not in SHARED}

    def restore(self, saved: dict):
        vars(self).update(saved)

    def heard(self, passages: int) -> tuple[str, bool]:
        """Forget the passages of the last answer that were never heard.

        Returns (words to put before the new question, whether the answer was cut short). When nothing was heard,
        the person was simply not done talking: both questions are one."""
        if self.parts and passages >= len(self.parts):
            return "", False
        question = self.turns.pop()[0] if self.parts and self.turns else None
        self.parts = self.parts[:passages]
        if not self.parts:
            return self.asked, False
        self.turns.append((question, "\n".join(filter(None, (self.note, *self.parts)))))
        return "", True

    def messages(self) -> list[dict]:
        kept, size = [], 0
        for turn in reversed(self.turns):
            size += sum(map(len, turn))
            if kept and size > MAX_HISTORY:
                break
            kept.insert(0, turn)
        return [m for user, assistant in kept
                for m in ({"role": "user", "content": user}, {"role": "assistant", "content": assistant})]


class Memory:
    def __init__(self, settings, clock=time.monotonic):
        self.s, self.clock, self.sessions = settings, clock, OrderedDict()

    def _expire(self):
        # Ordered by last use, so the stale ones are always at the front.
        oldest_allowed = self.clock() - self.s.session_minutes * 60
        while self.sessions and next(iter(self.sessions.values())).used < oldest_allowed:
            self.sessions.popitem(last=False)

    def open(self, session_id: str | None) -> Session:
        """Find or start a session. Without an id, return a throwaway one."""
        self._expire()
        if session_id is None:
            return Session(0)
        session = self.sessions.setdefault(session_id, Session(self.s.session_turns))
        self.sessions.move_to_end(session_id)
        session.used = self.clock()
        while len(self.sessions) > self.s.max_sessions:
            self.sessions.popitem(last=False)
        return session

    def forget(self, session_id: str) -> bool:
        self._expire()
        if session := self.sessions.pop(session_id, None):
            session.gone = True
        return session is not None
