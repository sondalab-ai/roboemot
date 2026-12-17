"""What the service is doing and how well. Keeps timings and errors, never what people say."""

import time
import uuid
from collections import deque
from statistics import median

STUCK_AFTER = 180           # seconds before a running request counts as stuck
RECENT = 15 * 60            # seconds a failure keeps counting against health
LOW_GPU_MEMORY = 400 * 2**20


class Job:
    """One request, with the time each step took."""

    def __init__(self, kind: str):
        self.id, self.kind, self.at = uuid.uuid4().hex, kind, time.time()
        self.started = self.clock = time.perf_counter()
        self.heard_until = 0.0  # when the listener runs out of speech
        self.times, self.facts, self.status, self.error = {}, {}, 500, None

    def received(self):
        """The sound is in. Someone may have sent it while talking, and only now starts to wait."""
        self.started = self.clock = time.perf_counter()

    def lap(self, name: str):
        now = time.perf_counter()
        self.times[name], self.clock = round(self.times.get(name, 0) + now - self.clock, 2), now

    def summary(self) -> dict:
        return {"id": self.id, "at": self.at, "kind": self.kind, "status": self.status,
                "error": self.error, "seconds": self.times, "total": self.total, **self.facts}


class Health:
    def __init__(self):
        self.started, self.running, self.recent = time.time(), {}, deque(maxlen=50)
        self.answered = self.failed = self.refused = self.busy = 0

    def begin(self, kind: str) -> Job:
        job = Job(kind)
        self.running[job.id] = job
        return job

    def end(self, job: Job):
        del self.running[job.id]
        job.total = round(time.perf_counter() - job.started, 2)
        self.recent.appendleft(job)
        if job.status < 400:
            self.answered += 1
        elif job.status < 500:
            self.refused += 1
        else:
            self.failed += 1

    def checks(self, llm: dict, gpu: dict | None, place: str, voice: bool, waiting: int, room: int) -> list[dict]:
        def check(name, state, detail):
            return {"name": name, "state": state, "detail": detail}

        longest = max((time.perf_counter() - j.clock for  # since its last finished step
                       j in self.running.values()), default=0)
        if longest > STUCK_AFTER:
            queue = "fail", f"A request has made no progress for {longest:.0f} s. Restart the service if it does not finish."
        elif waiting >= room:
            queue = "warn", f"Full: {waiting} of {room} places taken. New requests get a 503."
        else:
            queue = "ok", f"{waiting} of {room} places taken."

        since = time.time() - RECENT
        recent = [j for j in self.recent if j.at > since and (j.status < 400 or j.status >= 500)][:10]
        bad = [j for j in recent if j.status >= 500]
        if bad:
            replies = ("fail" if recent[0] is bad[0] and len(bad) * 2 >= len(recent) else "warn",
                       f"{len(bad)} of the last {len(recent)} failed. Latest: {bad[0].error}")
        else:
            replies = "ok", (f"No failures. Counted over {len(recent)} in the last 15 minutes." if recent
                             else "None in the last 15 minutes.")

        found = [check("Speech models", "ok", f"Listening and speaking models are loaded on {place}.") if voice else
                 check("Speech models", "warn", "The voice engine stopped. The next reply starts it again."),
                 check("Language model", llm["state"], llm["detail"])]
        if gpu:
            low = gpu["free"] < LOW_GPU_MEMORY
            found.append(check("GPU memory", "warn" if low else "ok",
                               f"{gpu['free'] / 2**30:.1f} of {gpu['total'] / 2**30:.1f} GB free."
                               + (" Long replies may fail. Close other GPU apps." if low else "")))
        return [*found, check("Queue", *queue), check("Recent requests", *replies)]

    def totals(self) -> dict:
        done = [j for j in self.recent if j.status < 400 and j.kind in ("converse", "reply")]
        steps = {name: round(median(v), 2) for name in ("listen", "think", "speak")
                 if (v := [j.times[name] for j in done if name in j.times])}
        return {"answered": self.answered, "refused": self.refused, "failed": self.failed, "busy": self.busy,
                "median_seconds": round(median(j.total for j in done), 2) if done else None, "median_steps": steps}
