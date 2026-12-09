"""Builds the runtime's parts from the manifest, the platform and the bound session (SPEC 4A, 11).

``assemble`` constructs every part and wires them together without starting a thread; ``Pipeline``
is the bundle ``startup``, ``reload`` and ``loop`` work on. The parts are also published on the
host (``RuntimeHost``) as they are built. Nothing here names a robot: the robot's joints, camera,
microphone and speaker enter through the platform and the session.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from roboemot import paths, priority
from roboemot.affect.clips import load_clip_library
from roboemot.affect.dance import DanceRenderer
from roboemot.affect.expression import ExpressionRenderer
from roboemot.affect.register import RegisterTracker
from roboemot.affect.runner import AffectRunner
from roboemot.affect.speaking import SpeakingRenderer
from roboemot.attention import AttentionSelector, GazeController
from roboemot.bus import Bus
from roboemot.circadian import CircadianRunner, IdleLightReader
from roboemot.config import ConfigStack
from roboemot.conversation import ConversationPhase, TranscriptRing
from roboemot.conversation.sources import registry_names, speaker_source
from roboemot.diag import BusEvents, EventRing
from roboemot.health.network import NetworkMonitor
from roboemot.health.responder import OfflineResponder
from roboemot.imu import ImuMonitor, load_imu_source
from roboemot.imu.monitor import HeadState, commanded_state
from roboemot.llm.hub import RouterHub
from roboemot.llm.prompt_log import PromptRing
from roboemot.llm.pseudonyms import NameSource
from roboemot.manifest import ECHO_CANCELLED, Manifest
from roboemot.motion import MotionCore, MotionLoop
from roboemot.motion.beat import Beat, BeatSource, room_beat
from roboemot.persona.llm_traits import TraitCache, TraitsWorker
from roboemot.realtime.route import select_provider
from roboemot.reflex import ReflexEngine
from roboemot.robot_platform import AudioHub, RobotPlatform, RobotSession, Speaker
from roboemot.vision import LockedSource
from roboemot.vision.service import Perception, open_perception
from roboemot.voice.activity import SpeechActivity
from roboemot.voice.bargein import BargeIn, PlaybackReference
from roboemot.voice.cues import CueSound, load_cue_sounds
from roboemot.voice.listener import VoiceListener
from roboemot.voice.pipeline import build_listener
from roboemot.voice.robot_name import RobotName
from roboemot.voice.yes_no import YesNoGestures
from roboemot.webui.catalogue import open_catalogue
from roboemot.world import (
    AloneWatch,
    Observation,
    ObserveResult,
    ScanController,
    WorldModel,
    feed_world,
    load_world_plugin,
)
from roboemot.world.autoenroll import open_autoenroll, purge_stored

from .host import RuntimeHost
from .levels import AudioLevels
from .radio_stop import FistStop, stop_and_nod
from .reports import register_overrides
from .sleep import SleepGate, mic_needed_asleep
from .ticks import dance_calm, in_conversation

log = logging.getLogger(__name__)
MS_PER_S = 1000.0


@dataclass
class Pipeline:
    """The parts of one run, built by :func:`assemble` and shared by the start, reload and loop
    steps. ``cfg`` is the effective config at build time (the start-up values)."""

    cfg: Any
    expression: ExpressionRenderer
    speaking: SpeakingRenderer
    dance: DanceRenderer
    responder: OfflineResponder
    loop: MotionLoop
    bus: Bus
    reflexes: ReflexEngine
    speech: SpeechActivity
    audio: AudioHub
    reflex_audio: bool
    reference: PlaybackReference | None
    speaker: Speaker | None
    runner: AffectRunner
    world: WorldModel
    selector: AttentionSelector
    gaze: GazeController
    plugin: Any
    scan: ScanController | None
    tracker: RegisterTracker
    clock: Any
    circ: CircadianRunner
    perception: Perception
    light_reader: IdleLightReader
    publish: Callable[[Observation, Any], None]
    network: NetworkMonitor
    hub: RouterHub
    worker: TraitsWorker
    yes_no: YesNoGestures
    names: RobotName
    listener: VoiceListener | None
    voice_close: Callable[[], None] | None
    bargein: BargeIn | None
    conv_speaker: Callable[[], str | None]
    value_cap: Callable[[], int]
    pitch_dof: str
    sleep: SleepGate
    alone: AloneWatch
    fist_stop: FistStop  # a fist stops the radio (SPEC 5, 11 Radio)
    realtime_provider: Any = None  # the realtime route's session provider (None: unavailable)
    imu: ImuMonitor | None = None  # tilt and picked-up detection (None: no IMU on this robot)
    cue_sounds: dict[str, CueSound] = field(default_factory=dict)  # the robot's (SPEC 8)
    echo_cancelled: bool = False  # the manifest's hardware echo cancellation (the radio's duck)
    voice_heard: list[float] = field(
        default_factory=lambda: [-math.inf]
    )  # last utterance, monotonic


def make_yes_no(
    host: RuntimeHost, expression: ExpressionRenderer, speech: SpeechActivity, fastpath: Any
) -> YesNoGestures:
    """The nod / shake handler. The robot's last question is read from ``host.speech_output``
    when it exists (it is built after the listener), and the window comes from the config the
    reload keeps pushing in, never from a per-event config validation."""
    return YesNoGestures(
        expression.request,
        lambda: out.question_end() if (out := host.speech_output) is not None else None,
        speech.speaking,
        fastpath,
    )


def measured_head(loop: MotionLoop) -> HeadState:
    """The IMU monitor's head state: the newest measured pose and the velocity between the last
    two measured poses, so the subtracted head motion is where the head is, not where the
    commands lead it; the commanded pose and velocity before the first measurement."""

    def state(core: MotionCore) -> tuple[dict[str, float], dict[str, float]]:
        sample = loop.motion_sample()
        pair = sample.measured if sample is not None else None
        if pair is None:
            pose, velocity = commanded_state(core)
            return dict(pose), dict(velocity)
        t0, prev, t1, last = pair
        if t0 is None or prev is None or t1 <= t0:
            return dict(last), dict(core.limiter.vel)
        span = t1 - t0
        return dict(last), {n: (v - prev[n]) / span for n, v in last.items() if n in prev}

    return state


def ducked_channels(expression: ExpressionRenderer, circ: CircadianRunner) -> frozenset[str]:
    """Channels the speaking motion yields: those of the expression playing and of the circadian
    yawn or stretch playing (SPEC 7, Speaking motion)."""
    return expression.channels | (circ.motion.channels if circ.motion else frozenset())


RESTING = "resting"  # the circadian state name (circadian.model.State)


def dance_beat(host: RuntimeHost) -> BeatSource:
    """The dance's beat source (SPEC 7, Dance motion): the runner's planned hum grid and blirp
    accents, then room music from the listener's detector. Both read lazily: the runner and the
    listener are built after the dance."""

    def own(now: float) -> Beat | None:
        runner = host.soothe_runner
        return runner.beat_at(now) if runner is not None else None

    def accents(since: float, now: float) -> list[float]:
        runner = host.soothe_runner
        return runner.accents(since, now) if runner is not None else []

    def room(now: float) -> Beat | None:
        listener = host.voice_listener
        if listener is None:
            return None
        dance = listener.config.dance
        return room_beat(listener.music_state(now), (dance.free_bpm, dance.free_strength))

    return BeatSource(own, room, accents=accents)


def speech_playing(host: RuntimeHost) -> Callable[[float], bool]:
    """Whether the robot's speech is under way at a stamp (``SpeechOutput.speaking_at``): the
    gaps between the sentences of an answer count, a hum does not (SPEC 7, Dance motion)."""

    def playing(now: float) -> bool:
        out = host.speech_output
        return out is not None and out.speaking_at(now)

    return playing


def preview_landmarks(stack: ConfigStack) -> Callable[[], bool]:
    """The pipeline's ``landmarks_wanted`` (SPEC 11A): the effective ``webui.live`` at each
    preview frame, so a runtime switch applies at once. On only with the preview itself
    (``enabled`` and ``video``); the runner asks only while a viewer watches."""

    def wanted() -> bool:
        live = stack.effective().webui.live
        return live.enabled and live.video and live.video_landmarks

    return wanted


def assemble(
    host: RuntimeHost,
    stack: ConfigStack,
    manifest: Manifest,
    platform: RobotPlatform,
    session: RobotSession,
) -> Pipeline:
    """Build every part of the runtime and publish it on ``host``; nothing is started."""
    gaze_map, frame, reflex_map = (
        platform.gaze_map(),
        platform.frame_spec(),
        platform.reflex_map(),
    )
    # the expression map and its channels (SPEC 11A); the speaking motion never turns the body
    clips = load_clip_library(manifest)
    cue_sounds = load_cue_sounds(manifest)  # refused with the manifest when broken
    stack.set_manifest_behaviour(
        manifest.model.behaviour, manifest.channels, clips, body_yaw=gaze_map.body_yaw
    )
    cfg = stack.effective()
    expression = host.expression = ExpressionRenderer(
        cfg.expression,
        cfg.expression_map,
        manifest.dofs,
        cfg.motion.arbiter.crossfade_ms / MS_PER_S,
        cfg.gesture_map,
        body_yaw=gaze_map.body_yaw,
        clips=clips,
    )
    responder = OfflineResponder(cfg.connectivity, expression, cfg.conversation.language)
    loop = MotionLoop(
        manifest,
        session.driver(),
        cfg,
        on_link_change=responder.on_event,
    )
    bus = host.bus = Bus()
    # Reflexes run in the motion loop's own tick (not the 20 Hz app tick below): audio level,
    # voice bearing and face size in, REFLEX-priority commands to the arbiter (SPEC 10).
    reflexes = host.reflexes = ReflexEngine(
        cfg.reflexes,
        reflex_map,
        manifest.dofs,
        manifest.constraints,
        margin_rad=math.radians(cfg.safety.constraint_margin_deg),
        bus=bus,
    )
    loop.tick_hooks.append(reflexes.on_tick)
    reflexes.motion_sample = loop.motion_sample  # the own-motion gate (SPEC 10)
    # Tilt and picked-up detection (SPEC 10, 12): only with an IMU source for this robot.id; it
    # runs on the motion loop's tick, holds the pose at SAFETY while tilted, and publishes
    # imu.tilt and imu.picked_up for appraisal and the reflexes.
    imu_source = load_imu_source(manifest, session)
    imu: ImuMonitor | None = None
    if imu_source is not None:
        monitor = imu = ImuMonitor(imu_source, cfg.imu, bus, head_state=measured_head(loop))
        loop.tick_hooks.append(monitor.on_tick)
        stack.subscribe(lambda change: monitor.apply_config(change.config.imu))
    # The robot's own voice must not startle it or draw its gaze: the speaker feeds this
    # window (playback end + echo tail) and the reflex engine and the DoA source read it, with
    # the robot's other own sounds (the listening blip: ``sounding``).
    speech = host.speech = SpeechActivity(cfg.voice.echo_tail_ms)
    reflexes.speaking = speech.sounding
    phase = host.phase = ConversationPhase(speech.speaking)
    # The microphone opens only for a consumer: the reflex engine with its audio on, or voice. An
    # engine turned on later runs at once, but its loud-onset part needs a restart (the reload
    # warns); turned off, it stops reading the level at once (it checks ``reflexes.enabled``).
    reflex_audio = cfg.reflexes.enabled and cfg.reflexes.audio.enabled
    # The Live tab's levels ride on the hub's reflex sink (one tuple store more, no new work on
    # the microphone thread); the transcript ring is cleared whenever the robot falls asleep.
    levels = host.levels = AudioLevels(reflexes.offer_audio_level if reflex_audio else None)
    levels.noise_floor = lambda: reflexes.noise_floor
    transcript = host.transcript = TranscriptRing(cfg.webui.live)
    bus.subscribe("robot.asleep", lambda msg: transcript.set_asleep(True))
    bus.subscribe("robot.awake", lambda msg: transcript.set_asleep(False))
    transcript.attach(stack)  # its own listener: runs before the reload fan-out is subscribed
    # The cloud LLM requests (Live tab, opt-in): the router hub's routers and the realtime
    # clients get it through ``make_router`` and the realtime route, so a rebuild keeps it.
    host.prompts = PromptRing(cfg.webui.live)
    host.prompts.attach(stack)
    # Decision events ("What's happening", SPEC 12A): one diag.event per decision, kept in a
    # small ring only while the Live tab and its panel are on.
    host.events = BusEvents(bus)
    activity = host.activity = EventRing(cfg.webui.live)
    activity.attach(bus)
    bus.subscribe("robot.asleep", lambda msg: activity.set_asleep(True))  # words go, as above
    bus.subscribe("robot.awake", lambda msg: activity.set_asleep(False))
    stack.subscribe(lambda change: activity.apply_config(change.config.webui.live))
    audio = host.audio = session.audio(cfg, levels.offer if reflex_audio else None)
    reflexes.audio_status = audio.snapshot
    reference = (
        PlaybackReference(cfg.voice.sample_rate_hz, cfg.voice.barge_in.echo_reference_s)
        if cfg.voice.enabled
        else None
    )
    levels.reference = reference
    speaker = host.speaker = session.speaker(cfg, speech, reference) if cfg.voice.enabled else None
    # The one affect engine: appraisal events from the bus and the responder feed it, the
    # app tick decays it and publishes affect.state (SPEC 7).
    runner = host.affect_runner = AffectRunner(
        cfg.affect, cfg.appraisal, bus, time.monotonic(), host.detection_period
    )
    responder.affect = runner.engine
    world = host.world = WorldModel(cfg.world, frame, bus)
    selector = host.selector = AttentionSelector(cfg.attention, bus)
    gaze = GazeController(
        cfg.attention,
        gaze_map,
        manifest.dofs,
        manifest.constraints,
        margin_rad=math.radians(cfg.safety.constraint_margin_deg),
    )
    plugin = load_world_plugin(manifest, cfg, session, loop.driver.read_state)
    scan = (
        ScanController(cfg.world.scan, plugin.planner, manifest.dofs)
        if plugin.planner is not None
        else None
    )

    def on_result(obs: Observation, result: ObserveResult) -> None:
        if scan is not None and result.unexplained_bearing is not None:
            scan.policy.note_unexplained(*result.unexplained_bearing, obs.stamp)
        if host.autoenroll is not None:  # runs on the vision thread: never let it raise
            try:
                host.autoenroll.observe(obs, result)
            except Exception as exc:
                log.warning("auto-enrollment: %s", type(exc).__name__)

    feed_world(bus, world, on_result)
    alone = AloneWatch(cfg, bus, detection_period=host.detection_period)  # SPEC 5A
    alone.events = host.events
    reflexes.attach(bus)
    tracker = host.register_tracker = RegisterTracker(
        bus,
        cfg.expression,
        overrides_for=lambda person_id: register_overrides(perception.registry, person_id),
        detection_period=host.detection_period,
    )
    clock = host.make_circadian_clock()
    circ = host.circadian_runner = CircadianRunner(
        cfg,
        bus,
        runner,
        clock=clock,
        dofs=manifest.dofs,
        body_yaw=gaze_map.body_yaw,
        affect_intensity=lambda: runner.engine.state(time.monotonic()).intensity,
        clips=clips,
        detection_period=host.detection_period,
        engaged=lambda: selector.engaged,
        conversing=lambda: in_conversation(phase, host.conversation, hearing=False),
        media_playing=lambda: (media := host.media) is not None and media.playing(),
    )
    circ.events = host.events
    expression.circadian_factor = circ.amplitude_factor
    # Speaking motion (SPEC 7): reads the speech timeline of the speech output, which is built
    # after assembly (startup), so lazily; ducks the channels of a playing expression.
    speaking = host.speaking = SpeakingRenderer(
        cfg.speech_motion,
        cfg.speech_motion_map,
        manifest.dofs,
        body_yaw=gaze_map.body_yaw,
        max_amplitude=cfg.expression.max_amplitude,
        timeline=lambda: out.timeline if (out := host.speech_output) is not None else None,
        listening=lambda: phase.listening,
        ducked=lambda: ducked_channels(expression, circ),
    )
    speaking.circadian_factor = circ.amplitude_factor
    dance = host.dance = DanceRenderer(
        cfg.dance,
        cfg.dance_motion_map,
        manifest.dofs,
        body_yaw=gaze_map.body_yaw,
        max_amplitude=cfg.expression.max_amplitude,
        beats_per_bar=cfg.music.beats_per_bar,
        beat=dance_beat(host),
        speaking=speech_playing(host),
        yield_fade_s=lambda: speaking.cfg.fade_ms / MS_PER_S,
        speaking_channels=lambda: speaking.channels,
        ducked=lambda: ducked_channels(expression, circ),
    )
    dance.circadian_factor = circ.amplitude_factor
    dance.resting = lambda: circ.enabled and circ.model.state == RESTING
    host.circadian = circ.model if cfg.circadian.enabled else None
    # One lock for the vision pump and the idle light reader: the camera is read by one
    # thread at a time.
    source = LockedSource(host.make_frame_source(session, loop.driver.read_state))
    perception = host.perception = open_perception(
        cfg,
        bus,
        source,
        profile=manifest.robot.profile,
        camera_model=source.camera_model,
        load_stages=lambda c, profile: priority.run_lowered(  # their ONNX Runtime pools, SPEC 13
            priority.VISION_MODELS, host.load_vision_stages, c, profile
        ),
        frame_spec=frame,
    )
    if perception.pipeline is not None:  # light from the frames vision already captures
        perception.pipeline.light_tap = circ.sampler.offer
        perception.pipeline.motion_wanted = circ.wants_scene_motion  # a nap's motion watch
        perception.pipeline.landmarks_wanted = preview_landmarks(stack)
    light_reader = host.light_reader = IdleLightReader(circ.sampler, source)
    host.enrollment = perception.enrollment
    pipeline = perception.pipeline
    appearance = pipeline.appearance_embedder if pipeline is not None else None
    host.autoenroll = open_autoenroll(
        perception.registry,
        appearance,
        cfg.world.autoenroll,
        world=world,
        language=lambda: stack.effective().conversation.language,
    )
    host.catalogue = open_catalogue(
        perception.registry,
        stack.effective,
        embedder=lambda: pipeline.appearance_embedder if pipeline is not None else None,
        world=world,
        purge_candidates=(
            host.autoenroll.purge
            if host.autoenroll
            else (lambda: purge_stored(perception.registry.store))
            if perception.registry is not None
            else None
        ),
    )

    def publish(obs: Observation, joint_state: Any) -> None:
        bus.publish("percept.entity", obs, obs.stamp, joint_state=joint_state)

    # The one router (traits, conversation, speech, route checks) reports to this monitor. A
    # kind: realtime route counts for the network aggregate only through the realtime link,
    # while realtime mode is on (SPEC 12A, Links).
    network = NetworkMonitor(cfg.llm_routes, cfg.connectivity.network, on_change=responder.on_event)
    # Built once: the realtime route and the web UI's key confirmation use the same one.
    realtime_provider = select_provider(cfg, manifest.robot.id, manifest)

    # Trait rating (SPEC 11A, Persona) runs on its own thread; its cache is in the data folder.
    try:
        paths.data_dir(cfg.data_dir)  # created private (0700) when missing, SPEC 12
    except OSError as exc:  # the cache then fails to write and the rating is just not kept
        log.warning("data folder: %s", type(exc).__name__)
    hub = host.router_hub = RouterHub(
        host.make_router(cfg, network), lambda c: host.make_router(c, network)
    )
    # The same registry names the conversation hides from cloud routes (SPEC 8, Pseudonyms)
    # are hidden in the persona prompt of the rating and in the route checks.
    host.name_source = NameSource(
        registry_names(
            perception.registry, lambda: stack.effective().conversation.summary_value_max_chars
        )
    )
    worker = host.traits_worker = TraitsWorker(
        stack,
        None,
        TraitCache(paths.traits_cache_path(cfg.data_dir)),
        None,
        hub=hub,
        names=host.name_source,
    )

    # Spoken yes / no (SPEC 8): a short addressed answer nods or shakes through the renderer,
    # unless the robot is speaking or just asked a question.
    yes_no = host.yes_no = make_yes_no(host, expression, speech, cfg.voice.fastpath)

    # The robot's name: voice.wake_word, else the owner's name in the daemon setup (SPEC 8).
    names = host.names = RobotName(source=loop.driver.robot_name)
    bearing = session.bearing_source(bus) if cfg.voice.enabled else None
    voice_pipeline = (
        build_listener(
            cfg,
            audio,
            speech,
            bus,
            runner.on_event,
            selector,
            world,
            perception.registry,
            bearing,
            lambda u: host.on_utterance(u),
            reference,
            names,
            yes_no,
            on_activity=phase.set_listening,
            doa_available="doa" in manifest.capabilities(),
            motion=loop,
            gaze=gaze_map,
        )
        if bearing is not None
        else None
    )
    if bearing is not None and voice_pipeline is None:
        bearing.close()  # no listener will consume it
    listener = host.voice_listener = voice_pipeline[0] if voice_pipeline else None
    voice_close = voice_pipeline[1] if voice_pipeline else None
    bargein = host.bargein = voice_pipeline[2] if voice_pipeline else None
    if listener is not None:
        listener.events = host.events
        # A turn needs a real voice: the speech detector confirms the chip's direction (SPEC 10);
        # without a listener the new-voice reflex never fires.
        reflexes.vad = listener.hearing
        reflexes.music_calm = lambda stamp: dance_calm(host, stamp)
    if bargein is not None:
        bargein.events = host.events
    if cfg.voice.enabled and listener is None:
        audio.set_voice(False)  # no consumer: the hub must not queue audio for nobody

    def value_cap() -> int:
        return stack.effective().conversation.summary_value_max_chars

    voice_heard = [-math.inf]  # monotonic time of the last utterance, addressed or not (SPEC 7B)
    bus.subscribe("percept.utterance", lambda _msg: voice_heard.__setitem__(0, time.monotonic()))

    # A fist stops the radio (SPEC 5, Hand check; 11, Radio): the player is built at start-up;
    # awake is the sleep gate's own rule, read from the loop (no wait for the app tick).
    fist_stop = FistStop(
        lambda: host.media,
        lambda: not (loop.motors_off and loop.link.online),
        stack.effective,
        lambda player, reason: stop_and_nod(host, player, reason),
    )
    fist_stop.events = host.events
    if perception.pipeline is not None:
        perception.pipeline.hands_wanted = fist_stop.wanted
    bus.subscribe("percept.hand", fist_stop.on_hand)

    return Pipeline(
        imu=imu,
        fist_stop=fist_stop,
        echo_cancelled=ECHO_CANCELLED in manifest.capabilities(),
        voice_heard=voice_heard,
        cue_sounds=cue_sounds,
        realtime_provider=realtime_provider,
        cfg=cfg,
        expression=expression,
        speaking=speaking,
        dance=dance,
        responder=responder,
        loop=loop,
        bus=bus,
        reflexes=reflexes,
        speech=speech,
        audio=audio,
        reflex_audio=reflex_audio,
        reference=reference,
        speaker=speaker,
        runner=runner,
        world=world,
        selector=selector,
        gaze=gaze,
        plugin=plugin,
        scan=scan,
        tracker=tracker,
        clock=clock,
        circ=circ,
        perception=perception,
        light_reader=light_reader,
        publish=publish,
        network=network,
        hub=hub,
        worker=worker,
        yes_no=yes_no,
        names=names,
        listener=listener,
        voice_close=voice_close,
        bargein=bargein,
        conv_speaker=speaker_source(selector, world),
        value_cap=value_cap,
        pitch_dof=gaze_map.head_pitch,
        alone=alone,
        sleep=SleepGate(
            host,
            bus,
            loop,
            perception,
            light_reader,
            listener,
            gaze,
            scan,
            lambda: stack.effective().runtime.pause_when_asleep,
            lambda: host.realtime_route,
            audio=audio if reflex_audio or listener is not None else None,  # as startup starts it
            mic_needed=lambda: mic_needed_asleep(stack.effective()),
        ),
    )
