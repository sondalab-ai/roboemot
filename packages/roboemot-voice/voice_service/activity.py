"""What the service is doing right now, for the dashboard's diagram.

Only steps, tool names, tones and timings. Never what people say, what was looked up, or what a tool was given or gave back."""

import asyncio
import time
from collections import deque

KEEP = 300          # recent steps a new viewer gets first
LISTENERS = 8       # dashboards watching at once
BACKLOG = 1000      # steps one viewer may fall behind before it misses some


class Activity:
    def __init__(self):
        self.recent: deque[dict] = deque(maxlen=KEEP)
        self.listeners: set[asyncio.Queue] = set()

    def emit(self, job, node: str, on: bool | None = None, **detail):
        """`node` is a part of the diagram: request, listen, think, lookup, tool, speak or filler.

        `on` says whether the request is in that part now. Without it the event is a moment, like a request's end."""
        event = {"type": "step", "at": round(time.time(), 3), "request": job.id[:6], "kind": job.kind, "node": node,
                 **({} if on is None else {"on": on}), **{k: v for k, v in detail.items() if v is not None}}
        self.recent.append(event)
        self.send(event)

    def send(self, event: dict):
        """To every dashboard watching now, without keeping it for later ones."""
        for queue in self.listeners:
            if queue.qsize() < BACKLOG:
                queue.put_nowait(event)

    def listen(self) -> asyncio.Queue | None:
        """A queue of new events, or None when enough dashboards are watching already."""
        if len(self.listeners) >= LISTENERS:
            return None
        queue: asyncio.Queue = asyncio.Queue()
        self.listeners.add(queue)
        return queue

    def leave(self, queue: asyncio.Queue):
        self.listeners.discard(queue)
