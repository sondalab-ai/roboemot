"""HTTP API: POST audio to /v1/converse, get the spoken reply. Also serves the dashboard."""

import asyncio
import base64
import ipaddress
import json
import logging
import mimetypes
import secrets
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing, asynccontextmanager, suppress
from datetime import datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect, HTTPConnection

from . import audio, builtins
from .activity import Activity
from .brain import EMOTIONS, SOUNDS, Brain, BrainError, Passages, Reply, build_prompt, clock, remember
from .config import Settings
from .context import Character, Contexts, Registration
from .harness import Harness
from .health import Health
from .helper import ASK, Calls, Helper, Tools, instructions
from .live import Conversation, Refused
from .memory import Memory, Session
from .profile import Profile, ProfileStore
from .speech import Speech, SpeechError, voices_by_language

log = logging.getLogger("voice_service")
FORMAT = Query("wav", pattern="^(wav|json|stream)$")
DEBUG = Query(False, description="Also return what the language model wrote, and what the voice engine got.")
MAX_LINE_CHARS = 6000
MAX_QUESTION_CHARS = 2000
STALLED = 20        # seconds without any data before an upload is given up, because it keeps a place in the queue
LEFT = "The caller left before the end."
# Seconds of silence before a passage. With the edges of the clips this makes the pause a voice makes between sentences.
PAUSE = 0.3
NEW_TONE = 0.4      # when the tone changes
# Speaking a character takes about this long, checking included. Passages must be ready before the listener needs them.
MAKE_PER_CHARACTER = 0.045
COMFORTABLE = 10    # seconds of speech the listener still has, before a passage may take longer
# Seconds before a thinking sound fills the silence. Right after a turn that had one it waits longer, or it becomes a tic.
HUM_AFTER, HUM_AGAIN_AFTER = 0.7, 4
LOOKUP_HUMS = 2     # thinking sounds at most while a helper finds the facts, or 1 after a spoken reaction
HUM = object()      # where one of them may go
LIGHT = {"neutral", "calm", "happy", "curious", "interested", "excited", "surprised"}  # moods that bear a "let me see"
VERSION = "1.19.0"
FEATURES = ["character", "situation", "say", "text", "forget", "not_for_me"]  # what /v1/live understands beyond sound, stop and tool_result
MAX_SITUATION = 4000
BAD_SITUATION = f"Send a situation as {{\"type\": \"situation\", \"text\"}}, with at most {MAX_SITUATION} characters."
# Never with the text itself: what someone types or has said is private.
BAD_TEXT = f"Send a text as {{\"type\": \"text\", \"text\"}}, with 1 to {MAX_QUESTION_CHARS} characters."
BAD_SAY = f"Send a say as {{\"type\": \"say\", \"text\"}}, with 1 to {MAX_LINE_CHARS} characters."
NO_LANGUAGE = "Send a language, or fix one in the hello."
DASHBOARD = Path(__file__).with_name("dashboard")
LOOPBACK = ("127.0.0.1", "localhost", "::1")
HEARD = {"alias": "X-Heard", "ge": 0, "description": "How many passages of the last reply were heard, if not all."}
# A header, not a URL parameter: ids may identify people, and URLs end up in access logs.
SESSION_ID = {"alias": "X-Session-Id", "pattern": r"^[A-Za-z0-9._:@+-]{1,128}$"}
CONTEXT_ID = {"alias": "X-Context-Id", "pattern": r"^c_[0-9a-f]{24}$", "description": "A context from POST /v1/context."}
UNKNOWN_CONTEXT = "Unknown or expired context. Register it again with POST /v1/context."
TOOL_EVENTS = ("tool_call", "tool_cancel", "looking_up")
PING = 15           # seconds between keep-alive lines on /v1/activity


async def read_body(request: Request, limit: int) -> bytes:
    """Read at most `limit` bytes, whatever Content-Length claims."""
    body, clock = bytearray(), asyncio.get_running_loop()
    try:
        async with asyncio.timeout(STALLED) as patience:
            async for chunk in request.stream():
                patience.reschedule(clock.time() + STALLED)
                body += chunk
                if len(body) > limit:
                    raise HTTPException(413, "The upload is too large.")
    except TimeoutError as exc:
        raise HTTPException(408, "The upload stopped halfway.") from exc
    except ClientDisconnect as exc:
        raise HTTPException(499, LEFT) from exc
    return bytes(body)


async def read_audio(request: Request, limit: int) -> bytes:
    """Accept the audio as the raw body, or as the `file` field of a form."""
    body = await read_body(request, limit)
    if not request.headers.get("content-type", "").startswith("multipart/form-data"):
        return body

    async def replay():
        return {"type": "http.request", "body": body, "more_body": False}

    async with Request(request.scope, replay).form(max_files=1, max_fields=5) as form:
        upload = form.get("file")
        if upload is None or isinstance(upload, str):
            raise HTTPException(400, "Put the audio in a form field called 'file'.")
        return await upload.read()


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    language: str


class Line(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_LINE_CHARS)
    language: str
    emotion: Literal[EMOTIONS] = "mundane"
    voice: str | None = None
    delivery: Literal["stable", "expressive", "dramatic"] | None = None
    samples: Literal["generated", "human"] | None = None


class Hello(BaseModel):
    """The first message of a live conversation."""
    type: Literal["hello"]
    rate: int = Field(16000, ge=8000, le=96000)
    play_rate: int = Field(24000, ge=8000, le=96000)
    language: str | None = None
    session: str | None = Field(None, pattern=SESSION_ID["pattern"])
    interrupt: bool = True
    context: str | None = Field(None, pattern=CONTEXT_ID["pattern"])
    # Or register one here, as with POST /v1/context
    skills: list | None = None
    tools: list | None = None
    helper: Literal["service", "client"] | None = None
    helper_model: dict | None = None
    # Who the voice is on this connection, in place of the profile's name, persona and traits
    character: Character | None = None
    # The model may decide that a spoken turn is not for the robot: then "heard" and "not_for_me", and no reply
    not_for_me: bool = False


class ToolResult(BaseModel):
    request_id: str = Field(max_length=64)
    call_id: str = Field(max_length=64)
    content: object = ""
    error: bool = False


class EventStream(StreamingResponse):
    """One JSON object per line. Stops the work at once when the caller leaves."""
    media_type = "application/x-ndjson"

    async def __call__(self, *args):
        async with aclosing(self.body_iterator):
            await super().__call__(*args)


class Dashboard(StaticFiles):
    """Static files that only run their own code and are checked for updates on every visit."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers.update({
            "Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                                       "media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'"})
        return response


def hello_given(exc: ValidationError) -> bool:
    """Whether the hello was JSON, so its errors are worth telling."""
    return all(e["type"] != "json_invalid" for e in exc.errors())


def is_loopback(host: str) -> bool:
    try:
        return urlsplit(f"//{host}").hostname in LOOPBACK
    except ValueError:
        return False


def is_local_url(url: str) -> bool:
    """Whether a URL's host is this computer or the local network, by its name or address alone: no DNS lookup."""
    try:
        host = (urlsplit(url).hostname or "").rstrip(".").lower()
    except ValueError:
        return False
    if host == "localhost" or host.endswith(".local"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False  # any other name could be anywhere
    return address.is_loopback or address.is_private or address.is_link_local


def create_app(settings=None, speech_factory=Speech, brain_factory=Brain, helper_factory=Helper) -> FastAPI:
    s = settings or Settings()
    harness = Harness(s.tool_config) if s.tool_config else None

    def worker(context):
        return harness.for_context(context) if harness and context else None

    @asynccontextmanager
    async def lifespan(app):
        # One thread speaks, so requests take turns. Another listens, so nobody waits for speech to be made to be heard.
        app.state.gpu, app.state.ear = ThreadPoolExecutor(1, "gpu"), ThreadPoolExecutor(1, "ear")
        app.state.pending, app.state.live, app.state.chores = 0, 0, set()
        app.state.health = Health()
        app.state.brain = brain_factory(s)
        app.state.helper = helper_factory(s)
        app.state.memory = Memory(s)
        app.state.contexts, app.state.calls = Contexts(s, has_worker=bool(harness)), Calls()
        app.state.speech = await asyncio.get_running_loop().run_in_executor(
            app.state.gpu, speech_factory, s)
        try:
            app.state.profiles.fit(app.state.speech.voices)
            app.state.profiles.check(app.state.profiles.current, app.state.speech.voices)
        except ValueError as exc:
            app.state.speech.close()
            raise SystemExit(f"{app.state.profiles.path}: {exc}") from exc
        warm(Session(0), app.state.profiles.current, menu_of(app.state.contexts.default, True))
        if app.state.contexts.default:
            chore(app.state.helper.warm(app.state.contexts.default, Tools(app.state.calls, "", [], s.tool_timeout,
                                                                          built_in=s.built_in_groups, harness=harness)))
        log.info("ready")
        yield
        for task in app.state.chores:
            task.cancel()
        app.state.ear.shutdown(wait=True, cancel_futures=True)
        await asyncio.get_running_loop().run_in_executor(app.state.gpu, app.state.speech.close)
        app.state.gpu.shutdown(wait=True, cancel_futures=True)
        await app.state.brain.close()
        await app.state.helper.close()

    app = FastAPI(title="roboemot-extra voice service", version=VERSION, lifespan=lifespan)
    app.state.profiles = ProfileStore(s)
    app.state.activity = Activity()

    def mark(job, node: str, on: bool | None = None, **detail):
        """Tell the dashboard's diagram where a request is. Never with what anyone said."""
        app.state.activity.emit(job, node, on, **detail)

    def programs() -> dict:
        """The registered programs and their tools' names, for the diagram."""
        registered = list(app.state.contexts.all.values()) if hasattr(app.state, "contexts") else []
        names = sorted({t["function"]["name"] for c in registered for t in c.tools()})
        return {"programs": len(registered), "program_tools": names[:40]}

    def authorise(request: HTTPConnection):
        given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if s.api_key:
            if not secrets.compare_digest(given.encode(), s.api_key.encode()):
                raise HTTPException(401, "Missing or wrong API key.", {"WWW-Authenticate": "Bearer"})
        elif (origin := request.headers.get("origin")) is not None:
            # Without a key, any website open in a browser on this PC could send requests here.
            site = origin.partition("://")[2]
            if site != request.headers.get("host") or not is_loopback(site):
                raise HTTPException(403, "Requests from other websites are refused.")

    def authorise_dashboard(request: Request):
        authorise(request)
        if not s.api_key and not is_loopback(request.headers.get("host", "")):
            raise HTTPException(403, "Without VOICE_API_KEY, open it at 127.0.0.1 or localhost.")

    def context_for(context_id: str | None):
        """The registered context, or without an id the built-in tools alone (or None when there are none)."""
        try:
            return app.state.contexts.get(context_id) or app.state.contexts.default
        except KeyError:
            raise HTTPException(404, UNKNOWN_CONTEXT) from None

    def menu_of(context, events: bool) -> str:
        return context.menu(events, s.built_in_groups, worker(context)) if context else ""

    def register(registration: Registration):
        try:
            context = app.state.contexts.add(registration)
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        tools = Tools(app.state.calls, "", context.tools(), s.tool_timeout, built_in=s.built_in_groups, harness=worker(context))
        chore(app.state.helper.warm(context, tools))
        app.state.activity.send({"type": "programs", **programs()})
        return context

    def llm_local(context) -> bool:
        """Network tools also prevent the robot from assuming the session stays local."""
        active = worker(context)
        if active and active.network:
            return False
        urls = [s.llm_url, *([s.info_llm_url] if s.info_llm_url else [])]
        if context and context.r.helper_model:
            urls.append(context.r.helper_model.url)
        return all(is_local_url(url) for url in urls)

    def voice_of(profile, language: str | None) -> str:
        """The voice a connection speaks with: of its language, or of English when that is not fixed."""
        name = profile.voices.get(language or "English", "")
        return f"{name} (human)" if name and profile.samples == "human" and s.tts_engine == "higgs" else name

    def known_language(language: str) -> str:
        language = language.strip().capitalize()
        if language not in s.voices:
            raise HTTPException(422, f"Unsupported language. Use one of: {', '.join(sorted(s.voices))}.")
        return language

    async def on_gpu(work, *args):
        return await asyncio.get_running_loop().run_in_executor(app.state.gpu, work, *args)

    async def hear(job, samples, language: str | None):
        mark(job, "listen", True)
        try:
            return await asyncio.get_running_loop().run_in_executor(app.state.ear, app.state.speech.hear, samples,
                                                                    audio.SAMPLE_RATE, language)
        finally:
            mark(job, "listen", False)

    @asynccontextmanager
    async def new_job(kind: str):
        """Take a place in the queue, time the steps, and turn failures into HTTP errors."""
        health = app.state.health
        if app.state.pending >= s.max_pending:
            health.busy += 1
            raise HTTPException(503, "Busy, try again shortly.", {"Retry-After": "5"})
        app.state.pending += 1
        job = health.begin(kind)
        mark(job, "request", True)
        try:
            try:
                yield job
                job.status = 502 if job.error else 200  # a full check reports its failure this way
            except (asyncio.CancelledError, GeneratorExit):
                job.status, job.error = 499, LEFT
                raise
            except audio.AudioTooLong as exc:
                raise HTTPException(413, str(exc)) from exc
            except audio.BadAudio as exc:
                raise HTTPException(400, str(exc)) from exc
            except (BrainError, SpeechError) as exc:
                log.error("request=%s %s", job.id, exc)
                raise HTTPException(502, str(exc)) from exc
        except HTTPException as exc:
            job.status, job.error = exc.status_code, exc.detail
            raise
        except Exception as exc:
            job.error = type(exc).__name__  # the message could quote what someone said
            raise
        finally:
            app.state.pending -= 1
            health.end(job)
            mark(job, "request", False, status=job.status, seconds=job.total)
            # What people say is private, so transcripts are never logged.
            log.info("request=%s kind=%s status=%s times=%s", job.id, kind, job.status, job.times)

    async def think(job, question: str, session, profile, written, eager: bool, menu: str = "", find_out=None, character=None,
                    not_for_me: bool = False):
        """The model's passages. It keeps writing while earlier ones are being spoken.

        Also yields the events of a lookup, as dicts, and HUM where a thinking sound may fill the wait for the facts. With
        `not_for_me`, also {"type": "for_me"} or {"type": "not_for_me"} first, as Brain.passages gives them."""
        ready: asyncio.Queue = asyncio.Queue()
        looking, hums, spoke = False, 0, False

        async def write():
            mark(job, "think", True)
            node = "think"  # or "lookup", while layer 2 finds the facts
            try:
                async with aclosing(app.state.brain.passages(question, session, profile, written, eager, menu, find_out,
                                                                   character=character,
                                                                   **({"not_for_me": True} if not_for_me else {}))) as made:
                    async for reply in made:
                        if isinstance(reply, dict) and reply["type"] in ("looking_up", "found"):
                            mark(job, node, False)
                            node = "lookup" if reply["type"] == "looking_up" else "think"
                            mark(job, node, True)
                        ready.put_nowait(reply)
                ready.put_nowait(None)
            except Exception as exc:
                ready.put_nowait(exc)
            finally:
                mark(job, node, False)

        async def next_item():
            nonlocal hums
            # After spoken words a quick "mmh" would sound acted: then one at most, and only after a long silence.
            if looking and hums < (1 if spoke else LOOKUP_HUMS):
                wait = max(0.0, job.heard_until - time.perf_counter()) + (HUM_AGAIN_AFTER if hums or spoke else HUM_AFTER)
                try:
                    return await asyncio.wait_for(ready.get(), wait)
                except TimeoutError:
                    hums += 1
                    return HUM
            return await ready.get()

        def fits(reply) -> bool:
            """Whether it can be spoken before the listener has heard everything so far."""
            return not eager or len(reply.text) * MAKE_PER_CHARACTER < job.heard_until - time.perf_counter()

        writer = asyncio.create_task(write())
        try:
            item = await next_item()
            while item is not None:
                if isinstance(item, Exception):
                    raise item
                if not isinstance(item, Reply):
                    looking = looking or isinstance(item, dict) and item["type"] == "looking_up"
                    yield item
                    item = await next_item()
                    continue
                looking, spoke = False, True
                # Passages in the same tone that are already written are spoken in one go, which sounds best.
                after = await ready.get() if ready.qsize() else ...
                while isinstance(after, Reply) and (both := item.join(after)) and fits(both):
                    item, after = both, await ready.get() if ready.qsize() else ...
                yield item
                item = await next_item() if after is ... else after
        finally:
            writer.cancel()

    async def speak_all(job, passages, language: str, profile, live: bool, hum=None):
        """Yield (reply, samples, takes, word match) for each passage, as soon as it is spoken.

        Events of a lookup come through as dicts, and thinking sounds made by `hum()` as plain samples."""
        count, tone, failed = 0, None, None
        skipped, looked = 0, False
        async with aclosing(passages):
            async for reply in passages:
                if reply is HUM:
                    if hum and (voice := await made_by(job, "filler", hum)) is not None:
                        job.heard_until = max(job.heard_until, time.perf_counter()) + len(voice) / app.state.speech.rate
                        yield voice
                    continue
                if isinstance(reply, dict):
                    if reply["type"] in ("for_me", "not_for_me"):
                        yield reply  # whether the turn is for the robot, for live_events
                        continue
                    if reply["type"] == "found":
                        looked = True  # the next words spoken say the facts
                        continue
                    if reply["type"] == "looking_up":
                        job.times["lookup"] = round(time.perf_counter() - job.started, 2)
                    yield {**reply, "request_id": job.id}
                    continue
                job.lap("think")
                ahead = job.heard_until - time.perf_counter()  # speech the listener has not heard yet
                try:
                    # Checking takes as long as speaking. Someone who already waits should not wait for that too.
                    check = (True if not (live and profile.quick) else  # None: unless someone wants to be heard
                             None if ahead > len(reply.text) * MAKE_PER_CHARACTER else False)
                    mark(job, "speak", True, emotion=reply.emotion)
                    try:
                        voice, takes, match = await on_gpu(app.state.speech.speak, reply, language, profile,
                                                           live and ahead < COMFORTABLE, check)
                    finally:
                        mark(job, "speak", False)
                    match = match if match is None else round(match, 2)
                except SpeechError as exc:
                    # One garbled passage should not end a long story, nor a garbled first reaction the answer.
                    failed = exc
                    log.warning("request=%s left out a passage that did not come out right", job.id)
                    skipped += 1
                    continue
                voice = audio.join_ready(voice, app.state.speech.rate,
                                         0 if not count else PAUSE if reply.emotion == tone else NEW_TONE)
                tone = reply.emotion
                job.lap("speak")
                if looked and "facts" not in job.times:
                    job.times["facts"] = round(time.perf_counter() - job.started, 2)  # the first words with them
                if not count:
                    job.times["first"] = round(time.perf_counter() - job.started, 2)
                    job.facts = {"language": language, "emotion": reply.emotion, "takes": takes, "word_match": match}
                job.facts["takes"] = max(job.facts["takes"], takes)
                job.facts["word_match"] = min((m for m in (job.facts["word_match"], match) if m is not None), default=None)
                count += 1
                job.heard_until = max(job.heard_until, time.perf_counter()) + len(voice) / app.state.speech.rate
                yield reply, voice, takes, match
        if failed and not count:
            raise failed
        if skipped:
            job.facts["skipped"] = skipped

    def describe(reply, takes: int, match: float | None) -> dict:
        return {"text": reply.plain, "markup": reply.markup, "emotion": reply.emotion, "sound": reply.sound,
                "takes": takes, "word_match": match}

    def describe_for(profile, debug: bool):
        """The same, when debugging with the text the voice engine got."""
        if not debug:
            return describe
        return lambda reply, takes, match: {**describe(reply, takes, match), "sent": app.state.speech.sent(reply, profile)}

    def thinking(session, said: dict, language: str, profile):
        """(seconds to wait, what then makes a thinking sound), or None."""
        if not profile.quick:
            return None
        after, session.hummed = HUM_AGAIN_AFTER if session.hummed else HUM_AFTER, False
        # After sad news a "let me see" would hurt, and after a remark it makes no sense. A "mmh" always does.
        words = said["text"].rstrip().endswith("?") and set(said["emotions"]) <= LIGHT

        def hum():
            if found := app.state.speech.thinking(language, profile, words, session.last_hum):
                session.hummed, session.last_hum = True, found[0]
                return found[1]
        return after, hum

    async def made_by(job, node: str, make):
        """`make()` in a thread, shown in the diagram while it runs."""
        mark(job, node, True)
        try:
            return await run_in_threadpool(make)
        finally:
            mark(job, node, False)

    async def fill_silence(running, job, hum):
        """The same events, with a thinking sound (just samples) before the first when that one takes too long."""
        if hum:
            after, make = hum
            first = asyncio.ensure_future(anext(running))  # always comes: the end is an event too
            try:
                await asyncio.wait({first}, timeout=max(0, after + job.started - time.perf_counter()))
                if not first.done() and (voice := await made_by(job, "filler", make)) is not None and not first.done():
                    job.times["filler"] = round(time.perf_counter() - job.started, 2)
                    yield voice
                yield await first
            finally:
                if not first.done():
                    first.cancel()
                    await asyncio.wait({first})
        async for event in running:
            yield event

    async def stages(kind: str, work, live: bool):
        """Run `work(job, live)` in the queue. Yields (job, step), and (job, None) at the end."""
        async with new_job(kind) as job:
            async with aclosing(work(job, live)) as steps:
                async for step in steps:
                    yield job, step
            yield job, None

    def opening(job, first: dict) -> dict:
        said = first["input"]
        return {"type": "start", "request_id": job.id, "language": first["language"],
                "input": said and {k: v for k, v in said.items() if k != "cut_off"}}

    async def deliver(request_kind: str, format: str, work, describe=describe, written: list | None = None) -> Response:
        """Run `work(job, live)`, a generator of events, and send them live or as one reply at the end."""
        def raw() -> dict:
            return {"llm": "".join(written)}

        rate = app.state.speech.rate
        running = stages(request_kind, work, format == "stream")
        if format == "stream":
            # Waiting for the first event means bad requests still get a proper HTTP error.
            try:
                job, first = await anext(running)
            except BaseException:
                await running.aclose()
                raise

            async def lines():
                async with aclosing(running):
                    try:
                        yield to_line(opening(job, first))
                        async for event in fill_silence(running, job, first.get("thinking")):
                            if isinstance(event, np.ndarray):
                                yield to_line({"type": "filler", "audio_wav_base64": encode(event)})
                                continue
                            _, step = event
                            if step is None:
                                if written is not None:
                                    yield to_line({"type": "debug", **raw()})
                                yield to_line({"type": "end", "seconds": job.times})
                                continue
                            if isinstance(step, dict):
                                yield to_line(step)
                                continue
                            if isinstance(step, np.ndarray):
                                yield to_line({"type": "filler", "audio_wav_base64": encode(step)})
                                continue
                            reply, voice, takes, match = step
                            yield to_line({"type": "passage", **describe(reply, takes, match),
                                        "audio_wav_base64": encode(voice)})
                    except HTTPException as exc:
                        if written:  # an answer that could not be used is the most interesting one
                            yield to_line({"type": "debug", **raw()})
                        yield to_line({"type": "error", "detail": exc.detail})
                    except Exception as exc:
                        log.error("request=%s failed", job.id, exc_info=exc)
                        yield to_line({"type": "error", "detail": "Something went wrong. See the log."})

            return EventStream(lines(), headers={"X-Request-Id": job.id, "X-Language": first["language"],
                                                 "Cache-Control": "no-store", "X-Accel-Buffering": "no"})

        start, spoken = None, []
        async with aclosing(running):
            async for job, step in running:
                if start is None:
                    start = step
                elif isinstance(step, tuple):
                    spoken.append(step)
        replies = [reply for reply, *_ in spoken]
        wav = audio.encode_wav(np.concatenate([voice for _, voice, *_ in spoken]), rate)
        headers = {"X-Request-Id": job.id, "X-Language": start["language"], "X-Emotion": replies[0].emotion,
                   "Server-Timing": ", ".join(f"{k};dur={v * 1000:.0f}" for k, v in job.times.items())}
        if format == "wav":
            return Response(wav, media_type="audio/wav", headers=headers)
        return JSONResponse(headers=headers, content={
            "request_id": job.id, "language": start["language"], **({"input": start["input"]} if start["input"] else {}),
            "reply": {"text": "\n".join(r.plain for r in replies), "markup": "\n".join(r.markup for r in replies),
                      "emotion": replies[0].emotion, "sound": next((r.sound for r in replies if r.sound), None),
                      "takes": job.facts["takes"], "word_match": job.facts["word_match"]},
            "passages": [describe(reply, takes, match) for reply, _, takes, match in spoken],
            **({"debug": raw()} if written is not None else {}),
            "seconds": job.times, "audio_wav_base64": base64.b64encode(wav).decode()})

    def to_line(event: dict) -> bytes:
        return json.dumps(event, ensure_ascii=False).encode() + b"\n"

    def encode(voice) -> str:
        return base64.b64encode(audio.encode_wav(voice, app.state.speech.rate)).decode()

    def chore(work):
        task = asyncio.create_task(work)
        app.state.chores.add(task)  # or it could be thrown away before it is done
        task.add_done_callback(app.state.chores.discard)

    def warm(session, profile, menu: str = "", character=None, not_for_me: bool = False):
        if profile.quick:
            chore(app.state.brain.warm(session, profile, menu, character, **({"not_for_me": True} if not_for_me else {})))

    def add_to_last(session, said: dict, heard: int | None) -> dict:
        """What was said, seen together with how the last reply ended."""
        before, cut_off = ("", False) if heard is None else session.heard(heard)
        said = {**said, "text": f"{before} {said['text']}".strip()[-MAX_QUESTION_CHARS:], **({"cut_off": True} if cut_off else {})}
        session.asked, session.parts = said["text"], []
        return said

    def earlier(session) -> str:
        """The last two turns in plain words, for the helper."""
        lines = []
        for asked, said in list(session.turns)[-2:]:
            try:
                asked = json.loads(asked)["transcript"]
            except (ValueError, KeyError, TypeError):
                pass
            said = [Passages().read(line) for line in said.splitlines() if not line.startswith((">>", "("))]
            lines += [f"Person: {asked}", "Assistant: " + " ".join(r.plain for found in said for r in found)]
        return "\n".join(lines)

    def lookup_for(job, context, session, said: dict, language: str, events: bool, owner: str | None, cancelled):
        """(menu, find_out) for this turn, or ("", None) without a helper."""
        menu = menu_of(context, events)
        if not menu:
            return "", None
        client = [*context.tools(), *([ASK] if context.r.helper == "client" else [])] if events else []
        tools = Tools(app.state.calls, owner or job.id, client, s.tool_timeout,
                      cancelled and (lambda call_id: cancelled({"type": "tool_cancel", "call_id": call_id, "request_id": job.id})),
                      s.built_in_groups,
                      lambda on, name, by, error=None: mark(job, "tool", on, name=name, by=by, error=error or None),
                      harness=worker(context))
        before = earlier(session)

        def find_out(what: str):
            ask = {"find_out": what, "said": said["text"], "earlier": before, "local_time": clock(datetime.now()),
                   "answer_in": language}
            return app.state.helper.find_out(context, ask, tools)
        return menu, find_out

    def lookup_hum(session, language: str, profile):
        def hum():
            if found := app.state.speech.thinking(language, profile, True, session.last_hum):
                session.last_hum = found[0]
                return found[1]
        return hum

    async def answer(job, session, said: dict, language: str, profile, live: bool, written, context=None, events: bool = False,
                     owner: str | None = None, cancelled=None, character=None, situation: str | None = None,
                     not_for_me: bool = False, may_ignore: bool = False):
        """Think of a reply and speak it. Run it while holding the session's lock.

        `character` and `situation` come from a live connection. The situation goes only into this question: never into
        the instructions, the memory (see remember) or the helper. `not_for_me`, from a live connection, puts the rule in the
        instructions, and `may_ignore`, only for a spoken turn, lets the model decide that the turn is not for the robot."""
        question = app.state.brain.question(said["text"], said["emotions"] + said["delivery"], language, said.pop("cut_off", False),
                                            situation=situation, **({"may_ignore": True} if may_ignore else {}))
        menu, find_out = lookup_for(job, context, session, said, language, events, owner, cancelled)
        spoken, lines = [], []
        try:
            async with aclosing(speak_all(job, think(job, question, session, profile, written, live and profile.quick, menu, find_out,
                                                     character, not_for_me),
                                          language, profile, live, lookup_hum(session, language, profile) if live else None)) as made:
                async for step in made:
                    if isinstance(step, tuple):
                        spoken.append(step[0])
                        lines.append(step[0])
                    elif isinstance(step, dict) and step["type"] == "looking_up":
                        lines.append(f">> {step['what']}")
                    elif isinstance(step, dict) and step["type"] == "no_lookup":
                        lines.append(">> -")
                        continue
                    yield step
        finally:
            if spoken and not session.gone:
                session.turns.append(remember(question, lines, session.note))  # see Session.heard for what was made but not heard
                session.parts = [reply.markup for reply in spoken]
                warm(session, profile, menu, character, not_for_me)

    async def talk(job, live: bool, samples, language: str | None, session, heard_before: int | None, profile, written, left,
                   may_ignore: bool = False, **lookup):
        """Listen to 16 kHz samples and answer them. `left` says whether the caller is gone. `lookup` goes to answer().

        With `may_ignore` the model may decide that the turn is not for the robot. Until it decides that it is, the session is
        put back as it was when the turn ends: when it is not for the robot, cancelled or failed. Not after a forget."""
        async with session.lock:
            job.lap("wait")
            heard = await hear(job, samples, language)
            job.lap("listen")
            if not any(c.isalnum() for c in heard.text):
                raise HTTPException(422, "No speech was recognised.")
            spoken = language or heard.language
            if spoken not in s.voices:
                raise HTTPException(422, f"Unsupported language: {spoken or 'unknown'}.")
            if left and await left():
                raise HTTPException(499, LEFT)  # and nothing is remembered: they will send this sound again
            said = {"text": heard.text, "emotions": heard.emotions, "delivery": heard.delivery, "sounds": heard.sounds}
            kept = session.saved() if may_ignore else None
            said = add_to_last(session, said, heard_before)
            decided = not may_ignore
            try:
                yield {"language": spoken, "input": said, "thinking": live and thinking(session, said, spoken, profile)}
                async with aclosing(answer(job, session, said, spoken, profile, live, written, may_ignore=may_ignore,
                                           **lookup)) as steps:
                    async for step in steps:
                        decided = decided or isinstance(step, dict) and step["type"] == "for_me"
                        yield step
            finally:
                if not decided and not session.gone:
                    session.restore(kept)  # still holding the lock, so no other turn saw the change

    sound = {"response_class": Response,
             "responses": {200: {"content": {"audio/wav": {}, "application/json": {}}}}}

    @app.get("/health")
    async def health():
        """Answers only once the models are loaded."""
        return {"status": "ok", "languages": sorted(s.voices)}

    @app.post("/v1/converse", dependencies=[Depends(authorise)], **sound)
    async def converse(request: Request, format: str = FORMAT, language: str | None = None, debug: bool = DEBUG,
                       session_id: str | None = Header(None, **SESSION_ID), heard_before: int | None = Header(None, **HEARD),
                       context_id: str | None = Header(None, **CONTEXT_ID)):
        """Send speech, get a spoken reply."""
        language = known_language(language) if language is not None else None
        context = context_for(context_id)
        profile = app.state.profiles.current  # the same one for the whole request
        written = [] if debug else None

        async def work(job, live):
            data = await read_audio(request, s.max_upload_bytes)
            job.received()
            samples = await run_in_threadpool(audio.decode, data, s.max_audio_seconds)
            job.lap("decode")
            async with aclosing(talk(job, live, samples, language, app.state.memory.open(session_id), heard_before, profile,
                                     written, request.is_disconnected, context=context, events=live)) as steps:
                async for step in steps:
                    yield step

        return await deliver("converse", format, work, describe_for(profile, debug), written)

    @app.post("/v1/listen", dependencies=[Depends(authorise)])
    async def listen(request: Request, language: str | None = None):
        """Send speech, get only what was said and how. Nothing is answered or remembered."""
        language = known_language(language) if language is not None else None
        async with new_job("listen") as job:
            data = await read_audio(request, s.max_upload_bytes)
            job.received()
            samples = await run_in_threadpool(audio.decode, data, s.max_audio_seconds)
            job.lap("decode")
            heard = await hear(job, samples, language)
            job.lap("listen")
            if not any(c.isalnum() for c in heard.text):
                raise HTTPException(422, "No speech was recognised.")
            return {"language": language or heard.language, "text": heard.text, "emotions": heard.emotions,
                    "delivery": heard.delivery, "sounds": heard.sounds}

    @app.post("/v1/reply", dependencies=[Depends(authorise)], **sound)
    async def reply_to_text(message: Message, format: str = FORMAT, debug: bool = DEBUG,
                            session_id: str | None = Header(None, **SESSION_ID), heard_before: int | None = Header(None, **HEARD),
                            context_id: str | None = Header(None, **CONTEXT_ID)):
        """Send text instead of speech, get a spoken reply."""
        language, profile = known_language(message.language), app.state.profiles.current
        context = context_for(context_id)
        written = [] if debug else None

        async def work(job, live):
            session = app.state.memory.open(session_id)
            async with session.lock:
                job.lap("wait")
                said = add_to_last(session, {"text": message.text, "emotions": [], "delivery": [], "sounds": []}, heard_before)
                yield {"language": language, "input": said, "thinking": live and thinking(session, said, language, profile)}
                async with aclosing(answer(job, session, said, language, profile, live, written, context, live)) as steps:
                    async for step in steps:
                        yield step

        return await deliver("reply", format, work, describe_for(profile, debug), written)

    @app.post("/v1/context", dependencies=[Depends(authorise)])
    async def add_context(registration: Registration):
        """Register skills and tools once. Send the id as X-Context-Id, or as "context" in the hello of /v1/live."""
        context = register(registration)
        return {"context": context.id, "menu_tokens": len(menu_of(context, True)) // 4,
                "helper_tokens": (len(instructions(context)) + len(json.dumps(context.tools()))) // 4}

    @app.post("/v1/tool-result", status_code=204, dependencies=[Depends(authorise)])
    async def tool_result(result: ToolResult):
        """The result of a tool_call event from a reply stream."""
        if not app.state.calls.resolve(result.request_id, result.call_id, result.content, result.error):
            raise HTTPException(404, "No tool call waits for that id.")

    @app.post("/v1/say", dependencies=[Depends(authorise)], **sound)
    async def say(line: Line, format: str = FORMAT):
        """Speak a text as given, without the language model. A line can start with its own [tone]."""
        language, profile = known_language(line.language), app.state.profiles.current
        if line.voice is not None and line.voice not in app.state.speech.voices:
            raise HTTPException(422, "Unknown voice.")
        reader = Passages(emotion=line.emotion)
        replies = [reply for row in line.text.splitlines() for reply in reader.read(row)]
        if not replies:
            raise HTTPException(422, "There is nothing to say.")
        profile = profile.model_copy(update={
            "voices": {**profile.voices, **({language: line.voice} if line.voice else {})},
            "delivery": line.delivery or profile.delivery, "samples": line.samples or profile.samples})

        async def given():
            for reply in replies:
                yield reply

        async def work(job, live):
            yield {"language": language, "input": None}
            async with aclosing(speak_all(job, given(), language, profile, live)) as steps:
                async for step in steps:
                    yield step

        return await deliver("say", format, work)

    @app.websocket("/v1/live")
    async def live_conversation(socket: WebSocket):
        """Talk in both directions over one connection. See integration/SPEC.md."""
        try:
            authorise(socket)
            if app.state.live >= s.max_live:
                raise HTTPException(503, "Too many live conversations.", {"Retry-After": "5"})
        except HTTPException as exc:
            return await socket.send_denial_response(JSONResponse({"detail": exc.detail}, exc.status_code, exc.headers))
        app.state.live += 1
        conversation = None
        try:
            await socket.accept()
            try:
                hello = Hello.model_validate_json(await asyncio.wait_for(socket.receive_text(), STALLED))
                language = known_language(hello.language) if hello.language else None
                if hello.skills is not None or hello.tools is not None or hello.helper is not None or hello.helper_model is not None:
                    context = register(Registration(skills=hello.skills or [], tools=hello.tools or [], helper=hello.helper or "service",
                                                    helper_model=hello.helper_model))
                else:
                    context = context_for(hello.context)
            except (ValidationError, HTTPException, KeyError, TimeoutError) as exc:
                detail = exc.detail if isinstance(exc, HTTPException) else "Send a valid hello first."
                status = exc.status_code if isinstance(exc, HTTPException) else 422
                if isinstance(exc, ValidationError) and hello_given(exc):
                    detail = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:3])
                await socket.send_json({"type": "error", "status": status, "detail": detail})
                return await socket.close(1008)
            session_id = hello.session or secrets.token_urlsafe(24)
            spoken = language
            situation = None  # the latest one the robot sent: it goes with every question until replaced or removed
            owner = "live:" + secrets.token_urlsafe(12)  # tool results on this connection belong to its calls only

            async def tell(event: dict):
                with suppress(WebSocketDisconnect, RuntimeError):  # they left, which the loop below notices
                    await socket.send_text(json.dumps(event, ensure_ascii=False))

            def cancelled(event: dict):
                chore(tell(event))

            async def send(piece: bytes):
                with suppress(WebSocketDisconnect, RuntimeError):
                    await socket.send_bytes(piece)

            def refused(exc: Exception) -> Refused:
                if isinstance(exc, HTTPException):
                    return Refused(exc.status_code, exc.detail)
                # Without its message, which could quote what someone said.
                log.error("a live conversation failed: %s\n%s", type(exc).__name__, "".join(traceback.format_tb(exc.__traceback__)))
                return Refused(500, "Something went wrong. See the log.")

            async def to_hear(samples):
                return await run_in_threadpool(audio.resample, samples, hello.rate, audio.SAMPLE_RATE)

            async def text_of(samples) -> str:
                try:
                    async with new_job("listen") as job:
                        heard = await hear(job, await to_hear(samples), spoken)
                        job.lap("listen")
                        return heard.text
                except Exception as exc:
                    raise refused(exc) from exc

            def out(voice):
                return audio.resample(voice, app.state.speech.rate, hello.play_rate)

            async def live_events(job_kind: str, work, kind: str | None = None, judged: bool = False):
                """The events of `work(job, live)` for the Conversation. `kind` goes into the start of a text or a say.

                `judged`, for a spoken turn on a connection with not_for_me: "heard" as soon as it is understood, and "start"
                only once the model decided that the turn is for the robot. Otherwise "not_for_me" ends it."""
                nonlocal spoken
                try:
                    async with aclosing(stages(job_kind, work, True)) as running:
                        job, first = await anext(running)
                        opened = {**opening(job, first), **({"kind": kind} if kind else {})}
                        if judged:
                            said = opened["input"] = {**opened["input"], "language": first["language"]}
                            yield {"type": "heard", "text": said["text"], "language": said["language"], "emotions": said["emotions"]}
                            async for _, step in running:
                                if isinstance(step, dict) and step["type"] == "for_me":
                                    break
                                if isinstance(step, dict) and step["type"] == "not_for_me":
                                    yield {"type": "not_for_me"}
                                    async for _ in running:
                                        pass  # to its end, so the request counts as done
                                    return
                            else:
                                return  # it ended without a decision, and without anything to say
                        if kind is None:  # the language of the person, not of a text or a say
                            spoken = first["language"]
                        yield opened
                        async with aclosing(fill_silence(running, job, first.get("thinking"))) as events:
                            async for event in events:
                                if isinstance(event, np.ndarray):
                                    yield {"type": "filler", "sound_samples": out(event)}
                                elif isinstance(event[1], dict):
                                    if event[1]["type"] != "for_me":  # a text's, which is never judged
                                        yield event[1]
                                elif isinstance(event[1], np.ndarray):
                                    yield {"type": "filler", "sound_samples": out(event[1])}
                                elif event[1] is None:
                                    yield {"type": "end", "seconds": job.times}
                                else:
                                    made, voice, takes, match = event[1]
                                    yield {"type": "passage", **describe(made, takes, match), "seconds": round(len(voice) / app.state.speech.rate, 2),
                                           "sound_samples": out(voice)}
                except Exception as exc:
                    raise refused(exc) from exc

            async def reply(samples, heard_before):
                profile, session = app.state.profiles.current, app.state.memory.open(session_id)
                around = situation  # as it is when the turn ends
                if heard_before is None:
                    heard_before = session.left  # they were here before

                async def work(job, live):
                    async with aclosing(talk(job, live, await to_hear(samples), language, session, heard_before, profile, None, None,
                                             may_ignore=hello.not_for_me, context=context, events=True, owner=owner,
                                             cancelled=cancelled, character=hello.character, situation=around,
                                             not_for_me=hello.not_for_me)) as steps:
                        async for step in steps:
                            yield step

                async with aclosing(live_events("live", work, judged=hello.not_for_me)) as events:
                    async for event in events:
                        yield event

            def language_of(order: dict) -> str:
                given = order.get("language")
                if given is None and language:
                    return language
                if not isinstance(given, str):
                    raise HTTPException(422, NO_LANGUAGE)
                return known_language(given)

            def typed(order: dict):
                """A text, answered as POST /v1/reply answers it, once its turn comes. Raises HTTPException when it is wrong."""
                text = order.get("text")
                if not isinstance(text, str) or not text.strip() or len(text) > MAX_QUESTION_CHARS:
                    raise HTTPException(422, BAD_TEXT)
                asked_in = language_of(order)

                async def make(heard_before):
                    profile, session = app.state.profiles.current, app.state.memory.open(session_id)
                    around = situation  # the latest, when its turn comes
                    if heard_before is None:
                        heard_before = session.left

                    async def work(job, live):
                        async with session.lock:
                            job.lap("wait")
                            session.asked = ""  # a question that was stopped unheard is not part of this text
                            said = add_to_last(session, {"text": text, "emotions": [], "delivery": [], "sounds": []}, heard_before)
                            session.asked = ""  # typed, so never joined to what someone says next when nothing of it was heard
                            yield {"language": asked_in, "input": said, "thinking": thinking(session, said, asked_in, profile)}
                            async with aclosing(answer(job, session, said, asked_in, profile, live, None, context=context, events=True,
                                                       owner=owner, cancelled=cancelled, character=hello.character,
                                                       situation=around, not_for_me=hello.not_for_me)) as steps:
                                async for step in steps:
                                    yield step

                    async with aclosing(live_events("live", work, "text")) as events:
                        async for event in events:
                            yield event
                return make

            def given_line(order: dict):
                """A say, spoken as POST /v1/say speaks it, once its turn comes. Raises HTTPException when it is wrong."""
                text = order.get("text")
                if not isinstance(text, str) or not text or len(text) > MAX_LINE_CHARS:
                    raise HTTPException(422, BAD_SAY)
                said_in = language_of(order)
                emotion = order.get("emotion", "mundane")
                if not isinstance(emotion, str) or emotion not in EMOTIONS:
                    raise HTTPException(422, f"Unknown emotion. Use one of: {', '.join(EMOTIONS)}.")
                reader = Passages(emotion=emotion)
                replies = [found for row in text.splitlines() for found in reader.read(row)]
                if not replies:
                    raise HTTPException(422, "There is nothing to say.")

                async def make(heard_before):
                    profile = app.state.profiles.current

                    async def lines():
                        for line in replies:
                            yield line

                    async def work(job, live):
                        yield {"language": said_in, "input": None}
                        async with aclosing(speak_all(job, lines(), said_in, profile, live)) as steps:
                            async for step in steps:
                                yield step

                    async with aclosing(live_events("say", work, "say")) as events:
                        async for event in events:
                            yield event
                return make

            conversation = Conversation(hello.rate, hello.play_rate, s.max_audio_seconds - 1, hello.interrupt, tell, send, text_of, reply)
            await tell({"type": "ready", "session": session_id, "rate": hello.rate, "play_rate": hello.play_rate,
                        **({"context": context.id} if context and context is not app.state.contexts.default else {}),
                        "version": VERSION, "features": FEATURES, "llm_local": llm_local(context),
                        "voice": voice_of(app.state.profiles.current, language)})
            while (message := await socket.receive())["type"] != "websocket.disconnect":
                if piece := message.get("bytes"):
                    await conversation.feed(piece)
                elif message.get("text"):
                    try:
                        order = json.loads(message["text"])
                        json.dumps(order, ensure_ascii=False).encode()  # half a character could not be sent on or back
                        kind = order["type"]
                    except (ValueError, KeyError, TypeError):
                        order, kind = None, None
                    if kind == "stop":
                        await conversation.stop_reply()
                    elif kind == "situation":
                        text = order.get("text")
                        if not isinstance(text, str) or len(text) > MAX_SITUATION:
                            await tell({"type": "error", "status": 422, "detail": BAD_SITUATION})  # never with the text
                        else:
                            situation = text if text.strip() else None
                    elif kind == "tool_result":
                        if not app.state.calls.resolve(owner, str(order.get("call_id")), order.get("content", ""), bool(order.get("error"))):
                            await tell({"type": "error", "status": 404, "detail": "No tool call waits for that id."})
                    elif kind in ("text", "say"):
                        try:
                            conversation.add(typed(order) if kind == "text" else given_line(order), kind == "text")
                        except HTTPException as exc:
                            await tell({"type": "error", "status": exc.status_code, "detail": exc.detail})  # never with the text
                        except Refused as exc:
                            await tell({"type": "error", "status": exc.status, "detail": exc.detail})
                    elif kind == "forget":
                        app.state.memory.forget(session_id)  # first, so the answer in work, ended next, keeps nothing
                        await conversation.forget()
                        app.state.memory.forget(session_id)  # a turn may have opened it again meanwhile
                        situation = None
                        await tell({"type": "forgotten"})
                    else:
                        await tell({"type": "error", "status": 422,
                                    "detail": "Unknown message. Send sound, {\"type\": \"stop\"}, {\"type\": \"tool_result\"}, "
                                              "{\"type\": \"situation\"}, {\"type\": \"text\"}, {\"type\": \"say\"} "
                                              "or {\"type\": \"forget\"}."})
        except WebSocketDisconnect:
            pass
        finally:
            app.state.live -= 1
            if conversation:
                await conversation.close()
                if conversation.counted:  # a say is not part of the conversation, and after forget nothing is
                    app.state.memory.open(session_id).left = conversation.counted.heard

    @app.delete("/v1/session", status_code=204, dependencies=[Depends(authorise)])
    async def forget(session_id: str = Header(**SESSION_ID)):
        """Forget a conversation now instead of waiting for it to expire."""
        if not app.state.memory.forget(session_id):
            raise HTTPException(404, "No such session.")

    def describe_profile():
        profiles = app.state.profiles
        return {"profile": profiles.current, "defaults": profiles.defaults, "saved": profiles.saved,
                "prompt": build_prompt(profiles.current),
                "options": {"emotions": EMOTIONS, "sounds": SOUNDS, "max_audio_seconds": s.max_audio_seconds,
                            "max_line_chars": MAX_LINE_CHARS,
                            "voices": voices_by_language(app.state.speech.voices, sorted(s.voices))}}

    @app.get("/v1/profile", dependencies=[Depends(authorise_dashboard)])
    async def get_profile():
        """The persona, attitude and voices in use, the defaults, and what can be chosen."""
        return describe_profile()

    @app.put("/v1/profile", dependencies=[Depends(authorise_dashboard)])
    async def put_profile(profile: Profile):
        """Save a whole profile. The next request already uses it."""
        try:
            app.state.profiles.check(profile, app.state.speech.voices)
            app.state.profiles.save(profile)
            warm(Session(0), profile, menu_of(app.state.contexts.default, True))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(500, f"The profile could not be written ({type(exc).__name__}).") from exc
        return describe_profile()

    @app.delete("/v1/profile", dependencies=[Depends(authorise_dashboard)])
    async def reset_profile():
        """Delete the saved profile and go back to the environment variables."""
        try:
            app.state.profiles.reset()
        except OSError as exc:
            raise HTTPException(500, f"The profile could not be deleted ({type(exc).__name__}).") from exc
        return describe_profile()

    @app.get("/v1/status", dependencies=[Depends(authorise_dashboard)])
    async def status():
        """Everything needed to see whether the service is healthy. `state` is ok, warn or fail."""
        health, speech = app.state.health, app.state.speech
        llm, gpu = await app.state.brain.check(), speech.gpu()
        checks = health.checks(llm, gpu, speech.place(), speech.voice.alive(), app.state.pending, s.max_pending)
        worst = max((c["state"] for c in checks), key=("ok", "warn", "fail").index)
        return {"state": worst, "checks": checks, "version": VERSION, "now": time.time(), "started": health.started,
                "models": {"listen": s.asr_model, "think": llm["model"], "speak": "Higgs TTS 3" if s.tts_engine == "higgs" else s.tts_model},
                "llm_server": llm["server"], "gpu": gpu,
                "queue": {"used": app.state.pending, "size": s.max_pending},
                "conversations": len(app.state.memory.sessions),
                "totals": health.totals(), "recent": [j.summary() for j in health.recent]}

    @app.post("/v1/check", dependencies=[Depends(authorise_dashboard)])
    async def full_check():
        """Run every step once with fixed sentences. Takes as long as a normal reply."""
        profile, speech = app.state.profiles.current, app.state.speech
        line, made, steps = Reply("mundane", "This is a short test of the voice."), {}, []

        async def speaking():
            made["audio"], _, match = await on_gpu(speech.speak, line, "English", profile)
            return f"Spoke a sentence with {profile.voices['English']}. {match:.0%} of the words came back."

        async def listening():
            heard = await on_gpu(speech.listen, made["audio"], speech.rate, None)
            if heard.language != "English":
                raise SpeechError(f"It took the English sentence for {heard.language or 'no language'}.")
            return "Recognised that sentence as English."

        async def thinking():
            brain = app.state.brain
            async with aclosing(brain.passages(brain.question("Hello, how are you today?", [], "English"),
                                               Session(0), profile)) as written:
                reply = await anext(written)
            return f"The language model answered in the right format, in a {reply.emotion} tone."

        async with new_job("check") as job:
            for name, step in (("speak", speaking), ("listen", listening), ("think", thinking)):
                if name == "listen" and "audio" not in made:
                    steps.append({"name": name, "ok": False, "detail": "Skipped, because there was no speech to hear."})
                    continue
                mark(job, name, True)
                try:
                    detail, ok = await step(), True
                except Exception as exc:
                    known = isinstance(exc, (BrainError, SpeechError))
                    detail, ok = str(exc) if known else f"Failed with {type(exc).__name__}. See the log.", False
                    log.error("request=%s check %s failed", job.id, name, exc_info=None if known else exc)
                mark(job, name, False)
                job.lap(name)
                steps.append({"name": name, "ok": ok, "detail": detail, "seconds": job.times[name]})
            if failed := [step for step in steps if not step["ok"]]:
                job.error = f"Full check: {failed[0]['detail']}"
        return {"ok": not failed, "steps": steps}

    @app.get("/v1/activity", dependencies=[Depends(authorise_dashboard)])
    async def activity():
        """What the service does now, one JSON object per line: the parts of the system first, then the recent steps,
        then each new step as it happens. Steps, tool names and timings only, never what was said."""
        watching = app.state.activity
        queue = watching.listen()
        if queue is None:
            raise HTTPException(503, "Too many dashboards are watching.", {"Retry-After": "10"})
        llm = await app.state.brain.check()
        names = builtins.names(s.built_in_groups)
        groups = list(s.built_in_groups)
        if harness:
            names.update(harness.options)
            groups.append("worker")

        async def lines():
            try:
                yield to_line({"type": "map", "listen": s.asr_model, "think": llm["model"] or s.llm_model,
                               "lookup": (s.info_llm_model or "default") if s.info_llm_url else None,
                               "speak": "Higgs TTS 3" if s.tts_engine == "higgs" else s.tts_model,
                               "built_in": sorted(names), "built_in_groups": groups, **programs(),
                               "running": len(app.state.health.running)})
                for event in list(watching.recent):
                    yield to_line({**event, "past": True})
                while True:
                    try:
                        yield to_line(await asyncio.wait_for(queue.get(), PING))
                    except TimeoutError:
                        yield to_line({"type": "ping"})  # so a dashboard that left is noticed
            finally:
                watching.leave(queue)

        return EventStream(lines(), headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.get("/", include_in_schema=False)
    async def home():
        return RedirectResponse("/dashboard/")

    # Windows can have these registered as plain text, and browsers refuse such scripts.
    mimetypes.add_type("text/javascript", ".js")
    mimetypes.add_type("text/css", ".css")
    mimetypes.add_type("font/woff2", ".woff2")
    app.mount("/dashboard", Dashboard(directory=DASHBOARD, html=True), name="dashboard")
    return app
