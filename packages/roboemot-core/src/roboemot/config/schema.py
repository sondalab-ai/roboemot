"""Typed parameter schema for every behaviour and expression setting (SPEC 11A).

Every field carries a default, a unit and a range. Field metadata (``json_schema_extra``):

- ``unit``: physical unit, shown in the generated reference and web UI.
- ``restart``: True when a change needs a process restart instead of hot reload.
- ``conservative``: for safety parameters, which direction is safer at runtime:
  ``"lower"`` (smaller values are safer), ``"higher"``, ``"false"`` / ``"true"`` for booleans
  that are safer off / on. Changes in the other direction need admin approval (stack.py).
- ``opt_in``: privacy options; turning them on needs the admin confirmation.
- ``admin_only``: prompt text, where no direction is safe; any change needs the admin
  confirmation.
- ``advanced``: a tuning field (a timeout, a rate, a threshold, a buffer size); the web UI
  Settings page folds it under "Advanced". Set on a container, it covers every field inside.
"""

from __future__ import annotations

import math
import re
import warnings
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..timezones import zone

ROUTE_NAME = re.compile(r"[A-Za-z0-9_-]+")
ROUTE_NAME_MAX_CHARS = 64
ROUTE_SCHEMES = ("http", "https")  # the OpenAI-compatible client speaks only these (SPEC 8)
GEMINI_SCHEMES = ("wss",)  # a gemini_live route's base_url is its WebSocket URL (SPEC 8)
CONNECT_TIMEOUT_MIN_S = 1.0  # range of the shared and the per-route connect_timeout_s
CONNECT_TIMEOUT_MAX_S = 30.0
DEFAULT_ROUTE_PROTOCOL = "openai_realtime"
# the voice service's /v1/live (SPEC 8): its route is the voice of voice.provider: voice_service
VOICE_SERVICE_PROTOCOL = "voice_service"
# a route's stored certificate (SPEC 8): one PEM certificate; a self-signed one with many names
# stays far below this, and a longer text is refused before it is parsed
CERTIFICATE_MAX_CHARS = 16_384
PEM_CERTIFICATE = re.compile(
    r"-----BEGIN CERTIFICATE-----\r?\n[A-Za-z0-9+/=\r\n]+-----END CERTIFICATE-----"
)


def certificate_fingerprint(pem: str) -> str | None:
    """SHA-256 of a route's stored certificate as capital hex pairs with colons, as
    ``voice_service/tls.py`` writes it and browsers show it; None for no certificate. Only a
    certificate that ``LLMRoute`` accepted is passed here."""
    if not pem.strip():
        return None
    import hashlib  # lazy: keeps the config package light
    import ssl

    digest = hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem.strip())).hexdigest().upper()
    return ":".join(digest[i : i + 2] for i in range(0, len(digest), 2))


def certificate_problem(pem: str) -> str | None:
    """Why ``pem`` is not exactly one certificate that ``ssl`` loads, or None. The answer never
    holds any of the text."""
    if len(pem) > CERTIFICATE_MAX_CHARS:
        return f"is longer than {CERTIFICATE_MAX_CHARS} characters"
    if "PRIVATE KEY" in pem.upper():
        return "holds a private key: store the certificate alone"
    if PEM_CERTIFICATE.fullmatch(pem.strip()) is None:
        # the message never quotes the PEM markers: a log search for them must find no text
        return "must be exactly one PEM certificate and nothing else"
    import ssl  # lazy: keeps the config package light

    try:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.load_verify_locations(cadata=pem.strip())
    except (ssl.SSLError, ValueError):
        return "is not a certificate that ssl can load"
    if ctx.cert_store_stats().get("x509") != 1:
        return "must be exactly one PEM certificate"
    return None


def param(
    default: Any,
    description: str,
    *,
    unit: str | None = None,
    gt: float | None = None,
    ge: float | None = None,
    le: float | None = None,
    restart: bool = False,
    conservative: Literal["lower", "higher", "false", "true"] | None = None,
    opt_in: bool = False,
    admin_only: bool = False,
    advanced: bool = False,
    in_repr: bool = True,
) -> Any:
    extra: dict[str, Any] = {"restart": restart}
    if unit:
        extra["unit"] = unit
    if conservative:
        extra["conservative"] = conservative
    if opt_in:
        extra["opt_in"] = True
    if admin_only:
        extra["admin_only"] = True
    if advanced:
        extra["advanced"] = True
    kwargs: dict[str, Any] = {"description": description, "json_schema_extra": extra}
    if not in_repr:
        kwargs["repr"] = False
    if gt is not None:
        kwargs["gt"] = gt
    if ge is not None:
        kwargs["ge"] = ge
    if le is not None:
        kwargs["le"] = le
    if isinstance(default, (list, dict)):
        return Field(default_factory=lambda d=default: _copy(d), **kwargs)
    return Field(default, **kwargs)


def _copy(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy(v) for v in value]
    return value


class Strict(BaseModel):
    """Base model: unknown keys are rejected (SPEC 11A, Rules: Schema)."""

    model_config = ConfigDict(
        extra="forbid", validate_assignment=True, validate_default=True, frozen=True
    )


# --------------------------------------------------------------------------- affect (SPEC 7)


class LabelRegion(Strict):
    valence: float = param(0.0, "Prototype valence of the label", ge=-1, le=1)
    arousal: float = param(0.0, "Prototype arousal of the label", ge=-1, le=1)


class AffectConfig(Strict):
    update_hz: float = param(
        20.0, "Affect engine update rate", unit="Hz", ge=1, le=200, advanced=True
    )
    half_life_s: float = param(8.0, "Decay half-life toward the baseline", unit="s", ge=0.1, le=600)
    llm_impulse_max: float = param(
        0.3,
        "Max impulse magnitude the LLM may apply per turn",
        ge=0,
        le=1,
        advanced=True,
    )
    event_label_hold_s: float = param(
        3.0,
        "How long an appraisal label overrides the region label",
        unit="s",
        ge=0,
        le=60,
        advanced=True,
    )
    labels: dict[str, LabelRegion] = param(
        {
            "calm": {"valence": 0.2, "arousal": -0.2},
            "joy": {"valence": 0.7, "arousal": 0.5},
            "curiosity": {"valence": 0.3, "arousal": 0.4},
            "surprise": {"valence": 0.0, "arousal": 0.8},
            "sadness": {"valence": -0.6, "arousal": -0.4},
            "fear": {"valence": -0.7, "arousal": 0.7},
            "annoyance": {"valence": -0.5, "arousal": 0.3},
            "sleepy": {"valence": 0.0, "arousal": -0.8},
        },
        "Label prototypes in the valence/arousal plane; the nearest one names the state",
        advanced=True,
    )


APPRAISAL_EVENTS = frozenset(
    {
        "person.known",
        "person.unknown_appears",
        "animal.appears",
        "idle.long",
        "sound.loud",
        "light.on",
        "light.off",
        "circadian.woken_at_night",
        "conversation.unavailable",
        "speech.heard",
        "speech.keyword.stop",
        "speech.keyword.yes",
        "speech.keyword.no",
        "speech.keyword.greeting",
        "speech.name_called",
        "speech.loud",
        "speech.fast",
        "self.soothe",
        "object.shown",
        "imu.picked_up",
        "imu.tilt",
    }
)
# connectivity: link.<name>.lost / .restored (SPEC 12A); the realtime model's tone of voice:
# speech.tone.<label>, one per voice.realtime_route.tone_labels entry (SPEC 7, 8)
TONE_EVENT_PREFIX = "speech.tone."
APPRAISAL_EVENT_PREFIXES = ("link.", TONE_EVENT_PREFIX)
# Link names and states of the connectivity events (SPEC 12A, Links); shared by the health
# monitors that emit them and the settings catalogue that offers them as choices.
LINK_LOST, LINK_RESTORED = "lost", "restored"
LINK_EVENT_STATES = (LINK_LOST, LINK_RESTORED)
REALTIME_LINK = "realtime"  # the realtime speech route's session
ROUTE_LINK_PREFIX = "route."  # a chat route's link: route.<name>


def link_event(name: str, online: bool) -> str:
    """The bus event of link ``name`` going online (``restored``) or offline (``lost``)."""
    return f"link.{name}.{LINK_RESTORED if online else LINK_LOST}"


def rule_identity(event: str, when: Any) -> tuple[str, tuple[tuple[str, Any], ...]]:
    """What makes two appraisal rules the same rule: the event and its normalised ``when``.

    Numbers and booleans compare equal in a ``when`` match (1 == 1.0 == True), so they are
    normalised to float here. Used by the keyed-list merge and by the engine's cooldowns.
    """
    items = (
        (k, float(v) if isinstance(v, (bool, int, float)) else v)
        for k, v in sorted((when or {}).items())
    )
    return event, tuple(items)


class AppraisalRule(Strict):
    event: str = param("", "Bus event name that triggers the rule")
    valence: float = param(0.0, "Valence impulse", ge=-1, le=1)
    arousal: float = param(0.0, "Arousal impulse", ge=-1, le=1)
    label: str | None = param(None, "Label forced for event_label_hold_s, if any")
    when: dict[str, str | bool | float] = param(
        {}, "Payload fields that must equal these values for the rule to fire (empty: always)"
    )
    cooldown_s: float = param(5.0, "Minimum time between two firings", unit="s", ge=0, le=3600)


class AppraisalConfig(Strict):
    idle_after_s: float = param(
        600.0,
        "No face, attention target or recognised person for this long emits idle.long",
        unit="s",
        ge=1,
        le=86400,
    )
    unknown_face_after_s: float = param(
        3.0,
        "A new face track still without an owner after this long emits person.unknown_appears "
        "(the identity decision window, SPEC 5)",
        unit="s",
        ge=0,
        le=60,
    )
    track_lost_s: float = param(
        2.0,
        "A pending unknown face not seen for this long is dropped without an event",
        unit="s",
        ge=0.1,
        le=60,
    )
    track_lost_periods: float = param(
        3.0,
        "A pending unknown face also survives this many face-detection periods at the rate the "
        "governor allows now: the lifetime is the larger of this and track_lost_s, so the "
        "resting vision rate does not drop it between two frames",
        ge=1,
        le=100,
    )
    extra_events: list[str] = param(
        [],
        "Event names emitted by plugins, accepted in rules besides the library's events",
    )
    rules: list[AppraisalRule] = param(
        [
            # Starting points (SPEC 7): an enrolled person gives +0.5/+0.2 and calm, a stranger
            # raises curiosity with almost no valence change.
            {
                "event": "person.known",
                "valence": 0.5,
                "arousal": 0.2,
                "label": "calm",
                "cooldown_s": 60,
            },
            {
                "event": "person.unknown_appears",
                "valence": 0.05,
                "arousal": 0.3,
                "label": "curiosity",
                "cooldown_s": 30,
            },
            {
                "event": "animal.appears",
                "valence": 0.2,
                "arousal": 0.3,
                "label": "curiosity",
                "cooldown_s": 30,
            },
            {"event": "sound.loud", "arousal": 0.6, "label": "surprise", "cooldown_s": 5},
            {"event": "idle.long", "arousal": -0.6, "label": "sleepy", "cooldown_s": 600},
            {"event": "light.on", "arousal": 0.3, "label": "surprise", "cooldown_s": 30},
            # Lights switched off: a mild drift toward sleepy (SPEC 7A, Light sensing).
            {"event": "light.off", "arousal": -0.2, "label": "sleepy", "cooldown_s": 60},
            # Woken in the quiet hours: brief, mild and never a refusal (SPEC 7A, Waking).
            {
                "event": "circadian.woken_at_night",
                "valence": -0.3,
                "arousal": 0.1,
                "cooldown_s": 300,
            },
            # Connectivity (SPEC 12A): subdued while offline, perks up when back.
            {"event": "link.network.lost", "valence": -0.2, "arousal": -0.3, "cooldown_s": 300},
            {
                "event": "link.network.restored",
                "valence": 0.3,
                "arousal": 0.4,
                "label": "joy",
                "cooldown_s": 60,
            },
            {"event": "link.robot.restored", "arousal": 0.3, "label": "surprise", "cooldown_s": 30},
            {
                "event": "conversation.unavailable",
                "valence": -0.1,
                "arousal": 0.1,
                "label": "curiosity",
                "cooldown_s": 10,
            },
            # Speech fast path (SPEC 8 stage 3): keywords spotted on ASR partials and prosody of
            # the finished utterance. Starting points: a greeting or the robot's name is welcome,
            # "stop" and "no" are a mild jolt, a raised or rushed voice raises arousal.
            {"event": "speech.heard", "arousal": 0.05, "cooldown_s": 20},
            {
                "event": "speech.keyword.greeting",
                "valence": 0.3,
                "arousal": 0.3,
                "label": "joy",
                "cooldown_s": 30,
            },
            {
                "event": "speech.name_called",
                "valence": 0.1,
                "arousal": 0.4,
                "label": "curiosity",
                "cooldown_s": 5,
            },
            {
                "event": "speech.keyword.stop",
                "valence": -0.1,
                "arousal": 0.3,
                "label": "surprise",
                "cooldown_s": 3,
            },
            {"event": "speech.keyword.no", "valence": -0.2, "arousal": 0.1, "cooldown_s": 3},
            {"event": "speech.loud", "arousal": 0.15, "cooldown_s": 10},
            {"event": "speech.fast", "arousal": 0.2, "cooldown_s": 10},
            # The user's tone of voice as the realtime model heard it (note_tone, SPEC 8): small
            # nudges toward the person's mood, no label forced.
            {"event": "speech.tone.calm", "valence": 0.05, "arousal": -0.05, "cooldown_s": 10},
            {"event": "speech.tone.happy", "valence": 0.15, "arousal": 0.1, "cooldown_s": 10},
            {"event": "speech.tone.sad", "valence": -0.1, "arousal": -0.1, "cooldown_s": 10},
            {"event": "speech.tone.angry", "valence": -0.1, "arousal": 0.15, "cooldown_s": 10},
            {"event": "speech.tone.anxious", "valence": -0.05, "arousal": 0.1, "cooldown_s": 10},
            # Self-soothing sound (SPEC 7B): one rule per default variant label; the runner
            # already spaces the sounds (soothe.cooldown_s), so the rules have no cooldown.
            {
                "event": "self.soothe",
                "when": {"label": "calm"},
                "valence": 0.1,
                "label": "calm",
                "cooldown_s": 0,
            },
            {
                "event": "self.soothe",
                "when": {"label": "joy"},
                "valence": 0.15,
                "label": "joy",
                "cooldown_s": 0,
            },
            {
                "event": "self.soothe",
                "when": {"label": "curiosity"},
                "valence": 0.1,
                "label": "curiosity",
                "cooldown_s": 0,
            },
            {
                "event": "self.soothe",
                "when": {"label": "sleepy"},
                "valence": 0.1,
                "label": "sleepy",
                "cooldown_s": 0,
            },
            # A person shows the robot something (SPEC 5A, Joint attention): mild curiosity.
            {
                "event": "object.shown",
                "valence": 0.1,
                "arousal": 0.2,
                "label": "curiosity",
                "cooldown_s": 20,
            },
            # IMU (SPEC 7, 12A): lifted is a surprise; a tilt edge is a mild unease. A robot
            # without an IMU never emits these events.
            {"event": "imu.picked_up", "arousal": 0.5, "label": "surprise", "cooldown_s": 10},
            {"event": "imu.tilt", "valence": -0.15, "arousal": 0.1, "cooldown_s": 10},
        ],
        "Event to impulse rules (SPEC 7, Affect state)",
    )

    @model_validator(mode="after")
    def _rules_are_known_and_unique(self) -> AppraisalConfig:
        known = APPRAISAL_EVENTS | set(self.extra_events)
        seen: set[Any] = set()
        for rule in self.rules:
            if rule.event not in known and not rule.event.startswith(APPRAISAL_EVENT_PREFIXES):
                raise ValueError(
                    f"appraisal rule for unknown event {rule.event!r}; the library emits "
                    f"{sorted(APPRAISAL_EVENTS)}, link.* and speech.tone.*; plugin events go in "
                    "appraisal.extra_events"
                )
            ident = rule_identity(rule.event, rule.when)
            if ident in seen:
                raise ValueError(f"two appraisal rules for {rule.event!r} with the same `when`")
            seen.add(ident)
        return self


# --------------------------------------------------------------------------- register (SPEC 7)


class RegisterParams(Strict):
    speech_rate: float = param(1.0, "Speech rate multiplier", ge=0.5, le=1.5, advanced=True)
    pitch_st: float = param(0.0, "Pitch shift", unit="semitones", ge=-6, le=6, advanced=True)
    vocabulary: Literal["simple", "normal", "formal"] = param("normal", "LLM vocabulary level")
    persona_fragment: str = param("Friendly, direct.", "Text added to the LLM system prompt")
    motion_amplitude: float = param(1.0, "Motion amplitude multiplier", ge=0, le=2, advanced=True)
    approach_allowed: bool = param(
        True, "Whether the robot may move toward the person", conservative="false"
    )
    reaction_intensity: Literal["low", "medium", "high"] = param("medium", "Reaction intensity")
    max_reply_sentences: int | None = param(
        None,
        "Reply length cap in sentences for this register; unset uses "
        "conversation.max_reply_sentences",
        ge=1,
        le=20,
        conservative="lower",
        advanced=True,
    )


class RegisterConfig(RegisterParams):
    """The one register the robot uses with everyone (SPEC 7; no age groups, owner decision
    2026-10-23), plus the settings about registers."""

    persona_fragment_max_chars: int = param(
        300,
        "Longest accepted persona_fragment",
        ge=20,
        le=2000,
        advanced=True,
    )

    @property
    def params(self) -> RegisterParams:
        """The register parameters alone, as a person's overrides and the persona shape them."""
        return RegisterParams.model_validate(
            self.model_dump(include=set(RegisterParams.model_fields))
        )

    @model_validator(mode="after")
    def _fragment_fits(self) -> RegisterConfig:
        n = len(self.persona_fragment)
        if n > self.persona_fragment_max_chars:
            raise ValueError(
                f"register.persona_fragment has {n} characters, "
                f"max {self.persona_fragment_max_chars}"
            )
        return self


# --------------------------------------------------------------------------- expression (SPEC 7)

EXPRESSION_MAX_CYCLE_S = 30.0  # one cycle; with repeat <= 20 an expression ends within minutes


class IntensityFactors(Strict):
    low: float = param(0.6, "Amplitude factor of reaction_intensity low", ge=0, le=2)
    medium: float = param(1.0, "Amplitude factor of reaction_intensity medium", ge=0, le=2)
    high: float = param(1.3, "Amplitude factor of reaction_intensity high", ge=0, le=2)


# The situations the robot reacts to in its own words (SPEC 8, Robot expression).
Situation = Literal["didnt_catch", "failed_action", "shown_object", "returning_person"]
SITUATIONS: tuple[str, ...] = get_args(Situation)


class SituationConfig(Strict):
    """One situation of the robot's own reactions (SPEC 8, Robot expression)."""

    enabled: bool = param(True, "React to this situation")
    max_age_s: float = param(
        ...,
        "A reaction not started within this time after its cause is dropped",
        unit="s",
        ge=1,
        le=600,
    )
    cooldown_s: float = param(
        ...,
        "At most one reaction per situation and subject (a station, a category) in this time",
        unit="s",
        ge=0,
        le=86400,
    )
    gesture: str = param(
        "",
        "Gesture of the manifest gesture_map played before the line, and alone while music "
        "plays; empty for none",
    )


class ExpressionReactionsConfig(Strict):
    """The robot's own reactions, worded by the model (SPEC 8, Robot expression)."""

    enabled: bool = param(True, "The robot reacts in its own words to what happens around it")
    model_asks: bool = param(
        True,
        "When speech clearly meant for the robot is unclear, the model asks a short question "
        "instead of ignoring it",
    )
    turn_timeout_s: float = param(
        5.0,
        "A reaction whose reply audio has not started within this time after the route could "
        "take it falls back to the fixed line",
        unit="s",
        ge=1,
        le=30,
    )
    busy_retry_s: float = param(
        1.0,
        "A reaction a person got ahead of waits this long before it tries again (within its "
        "max age)",
        unit="s",
        ge=0.1,
        le=10,
        advanced=True,
    )
    wake_min_sleep_s: float = param(
        1800.0,
        "Only a sleep or night rest at least this long counts as a wake, so a greeting is due; "
        "shorter motor toggles and daemon restarts do not",
        unit="s",
        ge=60,
        le=43200,
    )
    greet_absence_s: float = param(
        1800.0,
        "A known person is greeted again only after being away at least this long while the "
        "robot was awake",
        unit="s",
        ge=60,
        le=86400,
    )
    didnt_catch: SituationConfig = param(
        {"max_age_s": 10, "cooldown_s": 15},
        "Someone spoke to the robot and it did not catch it: it asks again",
    )
    failed_action: SituationConfig = param(
        {"max_age_s": 30, "cooldown_s": 120, "gesture": "puzzled"},
        "A radio station dropped: the robot says so; the cooldown is per station",
    )
    shown_object: SituationConfig = param(
        {"max_age_s": 60, "cooldown_s": 120},
        "Someone shows the robot a thing: it comments on it within max_age_s (60 s by default) "
        "and only while the thing is still shown; the cooldown is per category",
    )
    returning_person: SituationConfig = param(
        {"max_age_s": 30, "cooldown_s": 0},
        "A known person comes back: the robot greets them; per person, greet_absence_s is the "
        "limit",
    )

    def situation(self, name: str) -> SituationConfig:
        """The settings of situation ``name`` (one of ``SITUATIONS``)."""
        if name not in SITUATIONS:
            raise ValueError(f"unknown situation {name!r}")
        return getattr(self, name)


class ExpressionConfig(Strict):
    intensity_factor: IntensityFactors = param(
        {},
        "Reaction intensity (register) as an amplitude factor: starting points to tune",
        advanced=True,
    )
    intensity_floor: float = param(
        0.5,
        "Share of the amplitude kept at affect intensity 0; the amplitude grows linearly to "
        "the full value at intensity 1",
        ge=0,
        le=1,
        advanced=True,
    )
    max_amplitude: float = param(
        2.0,
        "Ceiling of the product register x reaction x persona x circadian x affect factors",
        ge=0,
        le=3,
    )
    min_interval_s: float = param(
        1.0,
        "Minimum time between the starts of two expressions",
        unit="s",
        ge=0,
        le=60,
        advanced=True,
    )
    retrigger_s: float = param(
        30.0,
        "A label that stays held replays its expression at most this often",
        unit="s",
        ge=1,
        le=3600,
        advanced=True,
    )
    retrigger_min_intensity: float = param(
        0.15,
        "A held label replays only while the affect intensity is at least this",
        ge=0,
        le=1,
        advanced=True,
    )
    command_ttl_s: float = param(
        0.25,
        "Lifetime of each expression command in the arbiter: the offset drops to zero by itself "
        "if the app stops feeding it",
        unit="s",
        ge=0.05,
        le=2,
        advanced=True,
    )
    register_hold_s: float = param(
        2.0,
        "A face track not seen for this long leaves the active register set",
        unit="s",
        ge=0.1,
        le=60,
        advanced=True,
    )
    register_hold_periods: float = param(
        3.0,
        "A face track also stays in the active register set for this many face-detection "
        "periods at the rate the governor allows now (the larger of the two applies)",
        ge=1,
        le=100,
        advanced=True,
    )
    reactions: ExpressionReactionsConfig = param(
        {}, "The robot's own reactions in its own words (SPEC 8, Robot expression)"
    )


def check_keyframes(channels: dict[str, list[tuple[float, float]]]) -> None:
    """Raise ValueError unless ``channels`` follow the expression keyframe rules (SPEC 7).

    At least one channel; each has two or more keyframes from t=0 with increasing times, starts
    and ends at offset 0, is at most ``EXPRESSION_MAX_CYCLE_S`` long, and all end together.
    Shared by :class:`ExpressionEntry` and the clip-library loader.
    """
    if not channels:
        raise ValueError("an expression needs at least one channel")
    ends = set()
    for name, frames in channels.items():
        if len(frames) < 2:
            raise ValueError(f"channel {name}: needs at least two keyframes")
        times = [t for t, _ in frames]
        if times[-1] > EXPRESSION_MAX_CYCLE_S:
            raise ValueError(f"channel {name}: longer than {EXPRESSION_MAX_CYCLE_S} s")
        if times[0] != 0 or any(b <= a for a, b in zip(times, times[1:], strict=False)):
            raise ValueError(f"channel {name}: times must start at 0 and increase")
        if frames[0][1] != 0 or frames[-1][1] != 0:
            raise ValueError(f"channel {name}: the first and last offsets must be 0")
        ends.add(times[-1])
    if len(ends) != 1:
        raise ValueError("all channels must end at the same time")


class ClipVariant(Strict):
    """One recorded clip an entry may play, with the intensity band it suits (SPEC 7)."""

    clip: str = param(..., "Name of a clip in the robot's clip library")
    weight: float = param(1.0, "Relative chance among the variants eligible at the start", gt=0)
    min_intensity: float = param(
        0.0, "Lowest affect intensity at which this variant may play", ge=0, le=1
    )
    max_intensity: float = param(
        1.0, "Highest affect intensity at which this variant may play", ge=0, le=1
    )
    gain: float = param(
        1.0,
        "Multiplies the amplitude factor before the expression.max_amplitude cap",
        gt=0,
        le=2,
    )

    @field_validator("weight", "gain", mode="before")
    @classmethod
    def _finite(cls, value: Any) -> Any:
        """Runs before the range check, which would call a NaN "not less than or equal to 2"."""
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("must be a finite number")
        return value

    @model_validator(mode="after")
    def _band(self) -> ClipVariant:
        if self.min_intensity > self.max_intensity:
            raise ValueError("variant min_intensity must not exceed max_intensity")
        return self


class ExpressionEntry(Strict):
    """One affect label rendered as keyframes per channel or as recorded clips (SPEC 7)."""

    channels: dict[str, list[tuple[float, float]]] = param(
        {},
        "Channel name to [t_s, offset_deg] keyframes of one cycle; piecewise-linear in time. "
        "Every channel starts at t=0 and ends at the same time with offset 0",
    )
    variants: list[ClipVariant] = param(
        [],
        "Recorded clips to pick from when the entry starts (instead of channels); the "
        "intensity bands must cover [0, 1]",
    )
    repeat: int = param(1, "How many times the cycle plays back to back (a wiggle)", ge=1, le=20)
    curve: Literal["linear", "minjerk", "ease_in_out"] = param(
        "linear", "Easing between two keyframes"
    )
    additive: Literal[True] = param(
        True, "Layered on top of other motion; only additive expressions exist in M2"
    )

    @model_validator(mode="after")
    def _one_form(self) -> ExpressionEntry:
        if bool(self.channels) == bool(self.variants):
            raise ValueError("an expression needs either channels or variants, exactly one")
        if self.channels:
            check_keyframes(self.channels)
            return self
        clips = [v.clip for v in self.variants]
        if len(set(clips)) != len(clips):
            raise ValueError("variants name a clip more than once")
        if self.repeat != 1 or self.curve != "linear":
            raise ValueError("repeat and curve belong to the clip's keyframes, not to variants")
        reach = 0.0
        for v in sorted(self.variants, key=lambda v: v.min_intensity):
            if v.min_intensity > reach:
                break
            reach = max(reach, v.max_intensity)
        if reach < 1:
            raise ValueError("variant intensity bands must cover [0, 1]")
        return self


# --------------------------------------------------------------------------- circadian (SPEC 7A)


class StateEffects(Strict):
    arousal_baseline: float = param(0.0, "Affect arousal baseline in this state", ge=-1, le=1)
    idle_motion_scale: float = param(1.0, "Idle motion amplitude multiplier", ge=0, le=2)
    speech_rate: float = param(1.0, "Speech rate multiplier", ge=0.5, le=1.5)
    volume_db: float = param(0.0, "Volume offset", unit="dB", ge=-24, le=6)
    vision_rate_scale: float = param(1.0, "Vision rate multiplier", ge=0, le=1)
    idle_period_scale: float = param(
        1.0, "Idle breathing period multiplier (above 1 is slower)", ge=0.5, le=4
    )
    expression_scale: float = param(
        1.0,
        "Amplitude multiplier of affect expressions in this state (the circadian factor)",
        ge=0,
        le=2,
    )
    interest_decay_scale: float = param(
        1.0,
        "Multiplier of the rate at which interest in a shown object fades while the robot looks "
        "at it (above 1: a sleepy robot loses interest sooner)",
        ge=0.1,
        le=5,
    )


class CircadianMotion(Strict):
    """Robot-specific circadian primitives (SPEC 7A, Effects by state); the manifest ships them.

    Offsets in degrees in the file, radians in code. ``yawn`` and ``stretch`` are additive like
    an expression (same shape and rules); ``rest_pose_deg`` is the absolute rest posture.
    """

    yawn: ExpressionEntry | None = param(None, "Drowsy yawn primitive; none: no yawn")
    stretch: ExpressionEntry | None = param(None, "Waking stretch primitive; none: no stretch")
    rest_pose_deg: dict[str, float] = param(
        {}, "Absolute rest posture by channel in degrees (the robot's own resting pose)"
    )


class CircadianConfig(Strict):
    enabled: bool = param(True, "Enable the simulated circadian rhythm")
    period_h: float = param(
        24.0, "Free-running period of process C", unit="h", ge=20, le=28, advanced=True
    )
    peak_hour: float = param(
        15.0,
        "Hour of the day at which alertness (process C) peaks",
        unit="h",
        ge=0,
        le=24,
        advanced=True,
    )
    c_amplitude: float = param(0.5, "Amplitude of process C", ge=0, le=1, advanced=True)
    s_rise_tau_h: float = param(
        18.0, "Sleep pressure rise time constant", unit="h", ge=1, le=72, advanced=True
    )
    s_decay_tau_h: float = param(
        4.0, "Sleep pressure decay time constant", unit="h", ge=0.5, le=24, advanced=True
    )
    max_shift_h_per_day: float = param(
        1.0,
        "Max phase shift caused by light per day",
        unit="h",
        ge=0,
        le=6,
        advanced=True,
    )
    drowsy_threshold: float = param(
        0.55, "Sleepiness above which the robot is drowsy", ge=0, le=1, advanced=True
    )
    resting_threshold: float = param(
        0.75, "Sleepiness above which the robot rests", ge=0, le=1, advanced=True
    )
    hysteresis: float = param(0.05, "Hysteresis on state thresholds", ge=0, le=0.3, advanced=True)
    light_source: Literal["camera", "clock_only"] = param("camera", "Entrainment source")
    idle_sample_interval_s: float = param(
        30.0,
        "Light sampling interval when vision is idle",
        unit="s",
        ge=1,
        le=600,
        advanced=True,
    )
    location: dict[str, float] | None = param(None, "Optional {lat, lon} for clock-only mode")
    quiet_hours: tuple[str, str] = param(("22:30", "07:00"), "Window in which resting is forced")
    quiet_hours_volume_db: float | None = param(
        -18.0,
        "Total volume of every sound in the quiet hours, announcements excepted (SPEC 7A); "
        "null: no night level",
        unit="dB",
        ge=-40,
        le=0,
    )
    quiet_hours_instructions: str = param(
        "whisper, very softly",
        "Delivery text the realtime voice gets in the quiet hours (SPEC 7A, 8); empty: none",
        advanced=True,
    )
    timezone: str | None = param(
        None,
        "IANA timezone of the robot's wall clock for quiet hours and the rhythm (Europe/Rome); "
        "null: the system's local time. Leaves the system clock alone",
    )
    presence_keeps_awake: bool = param(True, "People present and active prevent resting")
    initial_sleep_pressure: float = param(
        0.3, "Process S value at start-up", ge=0, le=1, advanced=True
    )
    wake_hold_s: float = param(
        300.0,
        "How long the wake word keeps a resting robot awake",
        unit="s",
        ge=10,
        le=3600,
        advanced=True,
    )
    nap_after_s: float | None = param(
        1800.0,
        "Day nap: with no face in view and no speech addressed to the robot for this long, the "
        "robot rests until a face, addressed speech or a nap_wake_on_* stimulus wakes it (for "
        "wake_hold_s). A television's speech does not count. Only time outside quiet hours "
        "adds up. null: no naps",
        unit="s",
        ge=300,
        le=86400,
        advanced=True,
    )
    nap_resume_after_s: float = param(
        180.0,
        "After a day nap ended on a nap_wake_on_* stimulus (light, motion, a loud sound) with no "
        "face, addressed speech or conversation since, the robot naps again after this much idle "
        "time from the end of wake_hold_s instead of nap_after_s. Below nap_after_s",
        unit="s",
        ge=60,
        le=3600,
        advanced=True,
    )
    requested_nap_min_s: float = param(
        600.0,
        "A nap the person asked for (the go_to_sleep voice tool): for this long after it starts "
        "only the wake word or a due timer or reminder wakes the robot; a face, speech without "
        "the wake word, light, motion and a loud sound do not. After it, the day-nap rules apply",
        unit="s",
        ge=60,
        le=7200,
        advanced=True,
    )
    nap_wake_on_light: bool = param(
        True,
        "A day nap ends when the confirmed room light rises (dark to dim or bright, dim to "
        "bright); never a night rest",
    )
    nap_wake_on_motion: bool = param(
        True,
        "A day nap ends on motion in front of the camera while the head is still "
        "(vision.scene_motion); never a night rest",
    )
    nap_wake_on_loud: bool = param(
        True,
        "A day nap ends on a loud sound (sound.loud, the reflex engine's loud onset: needs "
        "reflexes.enabled and reflexes.audio.enabled); never a night rest",
    )
    nap_wake_loud_ratio: float = param(
        12.0,
        "A loud sound wakes a day nap only at this level over the room's sound floor or more (the "
        "startle reflex's own bar by default). sound.loud fires from reflexes.audio."
        "loud_event_ratio, which ordinary voices and a television cross",
        unit="ratio",
        ge=1.5,
        le=100,
        advanced=True,
    )
    nap_light_grace_s: float = param(
        300.0,
        "A light rise confirmed this soon after a day nap starts does not wake it: the rest "
        "posture moves the camera, and the new view can read brighter (light.confirm_s later, "
        "or after light.noise_smooth_s when its image noise differs)",
        unit="s",
        ge=0,
        le=1800,
        advanced=True,
    )
    nap_motion_grace_s: float = param(
        10.0,
        "Motion reported this soon after a day nap starts does not wake it: the camera's "
        "auto-exposure may still be settling on the rest posture's view after the head stopped",
        unit="s",
        ge=0,
        le=300,
        advanced=True,
    )
    update_period_s: float = param(
        10.0,
        "Seconds between two model updates (process S, entrainment, state)",
        unit="s",
        ge=0.1,
        le=600,
        advanced=True,
    )
    publish_period_s: float = param(
        60.0,
        "Seconds between two periodic circadian.state messages",
        unit="s",
        ge=1,
        le=3600,
        advanced=True,
    )
    presence_window_s: float = param(
        60.0,
        "People seen, recognised or attended to within this time count as present",
        unit="s",
        ge=1,
        le=3600,
        advanced=True,
    )
    presence_periods: float = param(
        3.0,
        "Presence also lasts this many face-detection periods at the governor's current rate",
        ge=1,
        le=100,
        advanced=True,
    )
    idle_poll_s: float = param(
        1.0,
        "How often the idle light reader checks whether a sample is due",
        unit="s",
        ge=0.05,
        le=60,
        advanced=True,
    )
    command_ttl_s: float = param(
        0.5,
        "Lifetime of the rest posture and the yawn or stretch commands",
        unit="s",
        ge=0.1,
        le=5,
        advanced=True,
    )
    stretch_cooldown_s: float = param(
        600.0,
        "Least time between two waking stretches, so people coming and going at night do not "
        "replay it",
        unit="s",
        ge=0,
        le=86400,
        advanced=True,
    )
    yawn_interval_s: float = param(
        120.0,
        "Mean time between two yawns while drowsy",
        unit="s",
        ge=5,
        le=3600,
        advanced=True,
    )
    yawn_jitter: float = param(
        0.5,
        "Yawn interval jitter as a share of the interval (0: regular)",
        ge=0,
        le=0.9,
        advanced=True,
    )
    hold_max_min: float = param(
        720.0, "Longest hold an app may request", unit="min", ge=1, le=1440, advanced=True
    )
    states: dict[str, StateEffects] = param(
        {
            "awake": {"arousal_baseline": 0.2},
            "drowsy": {
                "arousal_baseline": -0.3,
                "idle_motion_scale": 0.6,
                "idle_period_scale": 1.5,
                "expression_scale": 0.8,
                "speech_rate": 0.9,
                "volume_db": -3.0,
                "vision_rate_scale": 0.5,
                "interest_decay_scale": 1.5,
            },
            "resting": {
                "arousal_baseline": -0.7,
                "idle_motion_scale": 0.0,
                "expression_scale": 0.6,
                "speech_rate": 0.85,
                "volume_db": -6.0,
                "vision_rate_scale": 0.05,
                "interest_decay_scale": 2.5,
            },
        },
        "Effects applied in each circadian state (SPEC 7A, Effects by state)",
        advanced=True,
    )

    @model_validator(mode="after")
    def _check(self) -> CircadianConfig:
        missing = {"awake", "drowsy", "resting"} - set(self.states)
        if missing:
            raise ValueError(f"circadian.states missing {sorted(missing)}")
        if self.resting_threshold <= self.drowsy_threshold:
            raise ValueError("circadian.resting_threshold must exceed drowsy_threshold")
        if self.nap_after_s is not None and self.nap_resume_after_s >= self.nap_after_s:
            raise ValueError("circadian.nap_resume_after_s must be below nap_after_s")
        for t in self.quiet_hours:
            h, _, m = t.partition(":")
            if not (h.isdigit() and m.isdigit() and int(h) < 24 and int(m) < 60):
                raise ValueError(f"circadian.quiet_hours: bad time {t!r}, use HH:MM")
        if self.timezone is not None:
            try:
                zone(self.timezone)
            except ValueError as e:
                raise ValueError(f"circadian.timezone: {e}") from None
        return self


# ---------------------------------------------------------------------- self-soothing (SPEC 7B)

SOOTHE_RANGE_BOUNDS: dict[str, tuple[float, float]] = {
    "tempo_bpm": (20.0, 240.0),
    "pitch_hz": (80.0, 2000.0),
    "length_s": (0.3, 10.0),
}


class SoundShape(Strict):
    """Ranges a self-soothing sound draws its tempo, base pitch and length from (SPEC 7B)."""

    tempo_bpm: tuple[float, float] = param(
        (60.0, 90.0), "Tempo range of the hum (the blirp's pace follows it), [min, max] in bpm"
    )
    pitch_hz: tuple[float, float] = param(
        (220.0, 330.0), "Base pitch range (the tonic of a hum, the centre of a blirp), [min, max]"
    )
    length_s: tuple[float, float] = param(
        (3.0, 6.0), "Length range of the whole sound, [min, max] in seconds"
    )
    gain_db: float = param(
        -24.0, "Peak level of the sound against full scale", unit="dB", ge=-60, le=0
    )

    @field_validator("tempo_bpm", "pitch_hz", "length_s", mode="after")
    @classmethod
    def _range(cls, value: tuple[float, float], info: Any) -> tuple[float, float]:
        low, high = SOOTHE_RANGE_BOUNDS[info.field_name]
        lo, hi = value
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError("range bounds must be finite numbers")
        if lo > hi:
            raise ValueError("range minimum must not exceed its maximum")
        if lo < low or hi > high:
            raise ValueError(f"range must lie within [{low}, {high}]")
        return value


class SootheVariant(Strict):
    """One self-soothing sound with the emotion shown alongside it (SPEC 7B)."""

    label: str = param(..., "Affect label shown with the sound; one of affect.labels")
    sound: Literal["hum", "blirp"] = param(..., "Sound kind: a childish hum or machine blirps")
    weight: float = param(1.0, "Relative chance among the variants eligible at the start", gt=0)
    states: list[Literal["awake", "drowsy"]] = param(
        ["awake", "drowsy"], "Circadian states in which the variant may play (never resting)"
    )
    shape: SoundShape = param({}, "Ranges the sound is drawn from")

    @field_validator("weight", mode="before")
    @classmethod
    def _finite(cls, value: Any) -> Any:
        """Runs before the range check, which would call a NaN "not greater than 0"."""
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("must be a finite number")
        return value

    @field_validator("states", mode="after")
    @classmethod
    def _some_states(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("a variant needs at least one state")
        return value


class SootheConfig(Strict):
    enabled: bool = param(True, "Let the robot comfort itself with a sound while idle")
    interval_s: float = param(
        300.0, "Mean time between two sounds while idle", unit="s", ge=30, le=86400
    )
    jitter: float = param(
        0.5,
        "Interval jitter as a share of the interval (0: regular)",
        ge=0,
        le=0.9,
        advanced=True,
    )
    idle_min_s: float = param(
        120.0,
        "Continuous idle time before the first sound",
        unit="s",
        ge=0,
        le=3600,
        advanced=True,
    )
    cooldown_s: float = param(
        120.0,
        "Least time after a sound that played or was cut",
        unit="s",
        ge=0,
        le=86400,
        advanced=True,
    )
    speech_quiet_s: float = param(
        10.0,
        "A heard voice (a speaker hint or an utterance) keeps the robot from starting or "
        "continuing a sound for this long",
        unit="s",
        ge=0,
        le=600,
        advanced=True,
    )
    rate_hz: int = param(
        16000,
        "Sample rate the sounds are synthesised at",
        unit="Hz",
        ge=8000,
        le=48000,
        advanced=True,
    )
    variants: list[SootheVariant] = param(
        [
            {
                "label": "calm",
                "sound": "hum",
                "weight": 1.0,
                "shape": {
                    "tempo_bpm": (56.0, 76.0),
                    "pitch_hz": (200.0, 300.0),
                    "length_s": (4.0, 7.0),
                    "gain_db": -24.0,
                },
            },
            {
                "label": "joy",
                "sound": "hum",
                "weight": 1.0,
                "shape": {
                    "tempo_bpm": (96.0, 128.0),
                    "pitch_hz": (300.0, 440.0),
                    "length_s": (2.5, 5.0),
                    "gain_db": -24.0,
                },
            },
            {
                "label": "joy",
                "sound": "blirp",
                "weight": 1.0,
                "shape": {
                    "tempo_bpm": (110.0, 160.0),
                    "pitch_hz": (500.0, 900.0),
                    "length_s": (1.0, 2.5),
                    "gain_db": -26.0,
                },
            },
            {
                "label": "curiosity",
                "sound": "blirp",
                "weight": 1.0,
                "shape": {
                    "tempo_bpm": (80.0, 120.0),
                    "pitch_hz": (400.0, 700.0),
                    "length_s": (1.0, 2.5),
                    "gain_db": -26.0,
                },
            },
            {
                "label": "sleepy",
                "sound": "hum",
                "weight": 1.0,
                "states": ["drowsy"],
                "shape": {
                    "tempo_bpm": (44.0, 60.0),
                    "pitch_hz": (160.0, 240.0),
                    "length_s": (4.0, 7.0),
                    "gain_db": -27.0,
                },
            },
        ],
        "Sounds to pick from (weighted random, never the previous one twice in a row)",
        advanced=True,
    )

    @field_validator("variants", mode="after")
    @classmethod
    def _some_variants(cls, value: list[SootheVariant]) -> list[SootheVariant]:
        if not value:
            raise ValueError("soothe.variants needs at least one variant")
        return value


class LightConfig(Strict):
    dark_luma: float = param(0.12, "Normalised luminance below which the room is dark", ge=0, le=1)
    bright_luma: float = param(
        0.35, "Normalised luminance above which the room is bright", ge=0, le=1
    )
    hysteresis: float = param(0.03, "Hysteresis on light levels", ge=0, le=0.2)
    noise_dark_threshold: float = param(
        0.04,
        "Image noise (std of a high-pass) above which a dim image is classed dark when no "
        "exposure metadata exists",
        ge=0,
        le=1,
    )
    calibration_k: float | None = param(None, "Lux calibration constant with exposure metadata")
    sample_interval_s: float = param(
        10.0,
        "At most one vision frame is measured for light per this time",
        unit="s",
        ge=0.5,
        le=600,
    )
    sample_row_step: int = param(
        4,
        "Light is measured on every this-many-th row of the frame, all columns kept (the noise "
        "compares horizontal neighbours): 1 reads every row, 4 costs about a quarter",
        ge=1,
        le=16,
    )
    history_h: float = param(
        24.0, "Hours of one-per-minute light values kept in RAM", unit="h", ge=1, le=72
    )
    confirm_s: float = param(
        60.0,
        "A new light level counts (and fires light.on or light.off) only after the samples have "
        "agreed on it for this long",
        unit="s",
        ge=0,
        le=600,
    )
    noise_smooth_s: float = param(
        120.0,
        "Time constant of the smoothing of the image noise before the dark-noise rule, so one "
        "noisy frame does not decide it",
        unit="s",
        ge=0,
        le=3600,
    )
    noise_hysteresis: float = param(
        0.01,
        "Hysteresis on noise_dark_threshold: a room leaves dark by noise only below the "
        "threshold minus this",
        ge=0,
        le=0.04,
    )
    stale_s: float = param(
        300.0,
        "A light reading older than this is ignored (the clock rules alone)",
        unit="s",
        ge=10,
        le=3600,
    )


# --------------------------------------------------------------------------- motion (SPEC 10)


class ArbiterConfig(Strict):
    loop_hz: float = param(100.0, "Arbiter rate", unit="Hz", ge=10, le=500, restart=True)
    crossfade_ms: float = param(
        150.0, "Cross-fade when the winning source changes", unit="ms", ge=0, le=2000
    )


class IdleConfig(Strict):
    breathing_period_s: float = param(4.0, "Breathing motion period", unit="s", ge=1, le=20)
    breathing_amplitude: float = param(
        0.02, "Breathing amplitude on head pitch", unit="rad", ge=0, le=0.2
    )


class ExternalControlConfig(Strict):
    """Divergence between the pose the loop commands and the pose the robot reports (SPEC 12A):
    the platform dropping our targets (a move of its own is running) or a hand on the head."""

    tolerance_rad: float = param(
        0.15,
        "An angular joint further than this outside the range of the poses commanded within "
        "lag_window_s counts as diverging (tracking lag and sag of our own motion stay under it). "
        "Behind the commands, on the side they came from, is lag however far, until they settle. "
        "Raising it loosens safety: a press on an obstacle under it, toward a target that keeps "
        "moving, is caught by nothing",
        unit="rad", ge=0.01, le=1.0, conservative="lower",
    )  # fmt: skip
    tolerance_m: float = param(
        0.02,
        "The same for translations",
        unit="m", ge=0.002, le=0.1, conservative="lower",
    )  # fmt: skip
    lag_window_s: float = param(
        0.4,
        "The measured pose is compared with the poses commanded this far back, so the "
        "servos' tracking lag is not mistaken for external control. Counted in loop ticks "
        "(lag_window_s x motion.arbiter.loop_hz commands), so late ticks do not shorten it",
        unit="s", ge=0.05, le=2.0,
    )  # fmt: skip
    confirm_s: float = param(
        0.2,
        "Divergence must hold on confirm_s x motion.arbiter.loop_hz new state samples in a row "
        "before the loop yields; a repeated sample does not count, a late tick starts again",
        unit="s", ge=0.02, le=2.0,
    )  # fmt: skip
    late_tick_periods: float = param(
        2.0,
        "A loop tick that comes more than this many periods after the previous one is late "
        "(an overloaded CPU): its sample does not count toward the confirmation (a stall cannot "
        "bridge it), but the count goes on, so a push is still caught under steady overruns",
        unit="periods", ge=1.0, le=10.0,
    )  # fmt: skip
    max_state_age_s: float = param(
        0.8,
        "The oldest a measured state sample may be (a platform's state queue, about 0.67 s on "
        "the reference robot, plus client buffering): a joint where the commands were up to "
        "this long before the lag window, or behind moving commands and moved within this time, "
        "counts as lag. A push against a moving head is caught within about lag_window_s + "
        "max_state_age_s + confirm_s; longer is more tolerant of old state, slower to catch it",
        unit="s", ge=0.0, le=5.0,
    )  # fmt: skip
    solo_groups: list[str] = param(
        [],
        "Manifest groups that yield on their own when only they diverge (a hand on a light "
        "part). Any other divergence yields every group: the platform's own moves (a "
        "go-to-sleep) may show first on any group, and the groups not yet diverging would "
        "otherwise keep streaming targets the platform accepts as its move ends. List a group "
        "only if the platform's moves never move it first",
    )
    recent_events: int = param(
        8,
        "How many recent external-control events the debug report keeps (joint, group, error, "
        "samples, largest tick gap, overruns)",
        ge=1, le=100,
    )  # fmt: skip
    still_band_rad: float = param(
        0.02,
        "While yielding, the pose counts as still while every angular joint stays within this "
        "band of the pose where the stillness count started (wider than encoder jitter)",
        unit="rad", ge=0.002, le=0.5,
    )  # fmt: skip
    still_band_m: float = param(
        0.003,
        "The same for translations",
        unit="m", ge=0.0005, le=0.05,
    )  # fmt: skip
    repeat_margin_s: float = param(
        3.6,
        "Unreachable target: a joint that diverges again, after its unit resumed, within "
        "lag_window_s + max_state_age_s + confirm_s (the time a resumed push takes to be "
        "caught) plus this margin (the travel), stopped where it stopped before with the target "
        "beyond on the same side, repeats its divergence: something it cannot pass (the body) "
        "blocks it",
        unit="s", ge=0.5, le=60.0, conservative="higher",
    )  # fmt: skip
    same_target_rad: float = param(
        0.05,
        "Unreachable target: two angular stops closer than this are the same place; a held "
        "unit takes control back once a held joint's target moves further than this, either "
        "way, or no longer lies beyond the stop",
        unit="rad", ge=0.005, le=0.5, conservative="higher",
    )  # fmt: skip
    same_target_m: float = param(
        0.005,
        "The same for translations",
        unit="m", ge=0.0005, le=0.05, conservative="higher",
    )  # fmt: skip
    unreachable_repeats: int = param(
        1,
        "Unreachable target: after this many repeats in a row the unit holds where it stopped "
        "(it writes that pose once, backed off by still_band_*, then nothing) until a held "
        "joint's target changes, instead of resuming toward it after the grace. A target "
        "beyond the same stop later is held at its first divergence",
        ge=1, le=10, conservative="lower",
    )  # fmt: skip
    steady_offset_rad: float = param(
        0.04,
        "Measured only, never acted on (owner decision 2026-11-06): an angular joint whose "
        "written command and measured pose both stay still for steady_offset_s while further "
        "apart than this is counted in the debug report (motion.steady_offsets), a press under "
        "the tolerance the loop does not stop. Above the steady residual of our own motion (up "
        "to 0.021 rad in the MuJoCo sim; not measured on the robot)",
        unit="rad", ge=0.005, le=1.0,
    )  # fmt: skip
    steady_offset_m: float = param(
        0.005,
        "The same for translations",
        unit="m", ge=0.0005, le=0.1,
    )  # fmt: skip
    steady_offset_s: float = param(
        3.0,
        "How long a steady offset must last before it is counted",
        unit="s", ge=0.2, le=60.0,
    )  # fmt: skip
    hold_back_off_rad: float = param(
        0.01,
        "Unreachable target: the hold pose backs each held angular joint off its stop by this, "
        "away from the target, so no press stays; written through the limiter's rate limits",
        unit="rad", ge=0.001, le=0.05, conservative="lower",
    )  # fmt: skip
    hold_back_off_m: float = param(
        0.001,
        "The same for translations",
        unit="m", ge=0.0001, le=0.005, conservative="lower",
    )  # fmt: skip
    sticky_expiry_s: float = param(
        180.0,
        "Unreachable target: a hold again at a known stop (sticky) takes only a target off the "
        "stop for this long; after it, the next target change of more than same_target_* "
        "releases it too (a hand that held the head through two resumes and let go)",
        unit="s", ge=10.0, le=3600.0, conservative="higher",
    )  # fmt: skip


class JointFaultConfig(Strict):
    """A joint that stays still while its targets move (SPEC 12A): a warning in the web UI only."""

    attempts: int = param(
        3,
        "A joint that stays still through this many targets in a row, each further than "
        "motion.external.tolerance_* from where it stands, is reported as not responding",
        unit="attempts", ge=2, le=20,
    )  # fmt: skip
    min_s: float = param(
        20.0,
        "The failed attempts of a joint must spread over at least this long before it is "
        "reported, so a hand that holds it for a while raises no warning",
        unit="s", ge=1.0, le=600.0,
    )  # fmt: skip
    still_rad: float = param(
        0.03,
        "An angular joint that moves further than this from where it stands is not stuck "
        "(wider than encoder jitter and the play of a blocked joint)",
        unit="rad", ge=0.005, le=0.1,
    )  # fmt: skip
    still_m: float = param(
        0.004,
        "The same for translations",
        unit="m", ge=0.0005, le=0.02,
    )  # fmt: skip
    follow_rad: float = param(
        0.1,
        "A reported angular joint must move further than this toward a changed target to count "
        "as following it",
        unit="rad", ge=0.03, le=0.5,
    )  # fmt: skip
    follow_m: float = param(
        0.01,
        "The same for translations",
        unit="m", ge=0.004, le=0.05,
    )  # fmt: skip
    follow_moves: int = param(
        2,
        "A reported joint must follow this many changed targets before its warning clears",
        unit="moves", ge=1, le=20,
    )  # fmt: skip


class MotionConfig(Strict):
    arbiter: ArbiterConfig = param({}, "Arbiter parameters", advanced=True)
    idle: IdleConfig = param({}, "Idle motion parameters")
    app_tick_hz: float = param(
        20.0,
        "Rate of the app's behaviour tick: affect, idle, circadian, scan, expression and "
        "responder commands are recomputed and fed to the arbiter this often (the arbiter itself "
        "runs at arbiter.loop_hz)",
        unit="Hz", ge=1, le=100, advanced=True,
    )  # fmt: skip
    ramp_app_commands: bool = param(
        True,
        "Ramp each app tick's command over one app tick on the motor loop, so a high acceleration "
        "cap does not turn slow moves into stop and go; delays those moves by at most one app "
        "tick. Reflexes and safety commands are never ramped",
        advanced=True,
    )
    platform_move_grace_s: float = param(
        5.0,
        "After external control of the robot is detected (the platform runs a move of its own, "
        "such as the owner's go-to-sleep, or a hand moves the head), the loop keeps following the "
        "measured pose without writing until the pose has been still this long with the motors "
        "on, then resumes from it. Must exceed the platform's delay between the end of a sleep "
        "move and the motors being switched off (2.0 s on the reference robot, SPEC 4A) plus the "
        "motor status latency (a 1 s status period plus the time to build it, and the state "
        "queue's age), less the min-jerk tail in which the pose already reads as still, so the "
        "motors-off is seen before any target is streamed again (SPEC 12A)",
        unit="s", ge=0, le=30, advanced=True,
    )  # fmt: skip
    external: ExternalControlConfig = param(
        {}, "Detection of external control of the robot", advanced=True
    )
    joint_fault: JointFaultConfig = param(
        {}, "Warning for a joint that does not respond", advanced=True
    )


# --------------------------------------------------------------------------- IMU (SPEC 10, 12)


class ImuConfig(Strict):
    """Tilt and picked-up detection from the robot's IMU (``roboemot.imu``). Off on a robot
    without one (no ``roboemot.imu`` source for its ``robot.id``, or a null IMU). The rest and
    level defaults are the platform maker's measurements; the pick-up defaults were measured on
    the robot."""

    rest_gyro_rad_s: float = param(
        0.007,
        "Gyroscope magnitude at or under which the robot counts as at rest (the measured noise of "
        "a robot at rest), after the head motion RoboEmot commands itself is subtracted",
        unit="rad/s", ge=0, le=0.1, advanced=True,
    )  # fmt: skip
    moving_gyro_rad_s: float = param(
        0.15,
        "Gyroscope magnitude over which the robot counts as moving; between the two thresholds it "
        "keeps its last state",
        unit="rad/s", ge=0.01, le=5, advanced=True,
    )  # fmt: skip
    level_tolerance_deg: float = param(
        5.0,
        "Tilt of the robot's base from vertical up to which it is level; beyond it the robot holds "
        "its pose at safety priority until it is level again",
        unit="deg", ge=0.5, le=45,
    )  # fmt: skip
    pickup_accel_g: float = param(
        0.15,
        "Departure of the accelerometer magnitude from 1 g that, with gyroscope motion over "
        "moving_gyro_rad_s, is a lift signature (default measured on the robot)",
        unit="g", ge=0.01, le=2, advanced=True,
    )  # fmt: skip
    pickup_hold_s: float = param(
        0.15,
        "How long the lift signature must last before the robot counts as picked up (default "
        "measured on the robot)",
        unit="s", ge=0.05, le=10, advanced=True,
    )  # fmt: skip
    putdown_rest_s: float = param(
        2.0,
        "How long the robot must be at rest near 1 g before picked up clears (default measured "
        "on the robot)",
        unit="s", ge=0.1, le=60, advanced=True,
    )  # fmt: skip


# --------------------------------------------------------------------------- reflexes (SPEC 10)

REFLEX_TRIGGERS = ("loud_onset", "new_voice", "proximity", "picked_up")
REFLEX_PRIMITIVES = ("startle", "withdraw", "turn_toward")
# Which primitives a trigger may drive. A turn needs a bearing, so only a voice can drive it; a
# withdraw is the only answer to a close face (never towards it, SPEC 12).
REFLEX_TRIGGER_PRIMITIVES = {
    "loud_onset": ("startle", "withdraw"),
    "new_voice": ("turn_toward",),
    "proximity": ("withdraw",),
    "picked_up": ("startle", "withdraw"),
}
# Threshold range per trigger: onset ratio over the sound floor, silence before a new voice (s),
# face height as a fraction of the frame. picked_up does not read it (the IMU settings decide).
REFLEX_THRESHOLD_RANGE = {
    "loud_onset": (1.5, 100.0),
    "new_voice": (0.2, 600.0),
    "proximity": (0.05, 1.0),
    "picked_up": (0.05, 600.0),
}
REFLEX_DURATION_MS = (100.0, 800.0)  # SPEC 10: a reflex pre-empts lower sources for 100 to 800 ms


# The protective withdraw reflex is frozen at runtime (config/stack.py): its own fields, and the
# shared ``reflexes`` settings the engine reads for it. A new field must be added to one of these
# (or to the explicit "does not affect a withdraw" list in the tests).
WITHDRAW_RULE_FIELDS = (
    "enabled", "trigger", "primitive", "threshold", "amplitude_deg", "cooldown_s",
    "duration_ms",
)  # fmt: skip
WITHDRAW_SHARED_FIELDS = (
    "enabled", "max_amplitude_deg", "max_age_ms", "max_age_vision_ms", "max_future_ms",
    "command_ttl_ms", "attack_fraction", "release_fraction", "proximity_rearm_ratio",
    "motion_eps_deg",
)  # fmt: skip


class ReflexRule(Strict):
    name: str = param("", "Rule name (unique; shown in the debug report)")
    enabled: bool = param(
        True,
        "Whether the rule fires. A runtime override may not enable a rule the approved config "
        "disabled, nor disable a withdraw rule (protective)",
    )
    trigger: Literal["loud_onset", "new_voice", "proximity", "picked_up"] = param(
        "loud_onset",
        "Percept that fires the rule. new_voice needs the voice listener's speech detector "
        "(voice.enabled): with voice off a new_voice rule never fires. picked_up fires when the "
        "IMU sees the robot lifted; a robot without an IMU never fires it",
        advanced=True,
    )
    primitive: Literal["startle", "withdraw", "turn_toward"] = param(
        "startle",
        "Motion played: startle (head back, the robot's startle dofs lifted), withdraw (head back) "
        "or turn_toward (head yaw towards a voice)",
        advanced=True,
    )
    threshold: float = param(
        3.0,
        "Trigger level: loud_onset, RMS ratio over the running floor; new_voice, seconds of "
        "silence before a voice counts as new; proximity, face height as a fraction of the frame. "
        "Runtime overrides may only make a reflex safer: a higher threshold for loud_onset and "
        "new_voice (fires less), a lower one for proximity (the withdraw fires earlier)",
        unit="ratio, s or frame fraction (per trigger)",
        ge=0.05,
        le=600,
        advanced=True,
    )
    amplitude_deg: float = param(
        12.0,
        "Peak head deflection (turn_toward: the most it may turn from where it points)",
        unit="deg",
        ge=0,
        le=90,
        conservative="lower",
        advanced=True,
    )
    cooldown_s: float = param(
        3.0,
        "Minimum time between two firings",
        unit="s",
        ge=0,
        le=600,
        conservative="higher",
        advanced=True,
    )
    duration_ms: float = param(
        400.0,
        "How long the reflex pre-empts lower sources (SPEC 10: 100 to 800 ms)",
        unit="ms",
        ge=REFLEX_DURATION_MS[0],
        le=REFLEX_DURATION_MS[1],
        conservative="lower",
        advanced=True,
    )

    @model_validator(mode="after")
    def _consistent(self) -> ReflexRule:
        if ROUTE_NAME.fullmatch(self.name) is None:
            raise ValueError("a reflex rule needs a name of letters, digits, _ and -")
        if self.primitive not in REFLEX_TRIGGER_PRIMITIVES[self.trigger]:
            raise ValueError(
                f"reflex {self.name!r}: trigger {self.trigger} drives "
                f"{REFLEX_TRIGGER_PRIMITIVES[self.trigger]}, not {self.primitive}"
            )
        lo, hi = REFLEX_THRESHOLD_RANGE[self.trigger]
        if not lo <= self.threshold <= hi:
            raise ValueError(
                f"reflex {self.name!r}: threshold for {self.trigger} must be within {lo} and {hi}"
            )
        return self


class ReflexAudioConfig(Strict):
    enabled: bool = param(
        True,
        "Read the microphone level for loud-onset reflexes",
        restart=True,
        conservative="false",
    )
    poll_hz: float = param(
        50.0, "Audio chunk read rate", unit="Hz", ge=5, le=200, restart=True, advanced=True
    )
    floor_half_life_s: float = param(
        2.0, "How slowly the sound floor rises to a louder room; a shorter half-life makes a "
        "sustained noise stop counting as an onset sooner",
        unit="s", ge=0.1, le=60, conservative="lower", advanced=True,
    )  # fmt: skip
    floor_fall_half_life_s: float = param(
        2.0, "How slowly the sound floor falls to a quieter room. Gradual, so the floor follows "
        "the room's typical level (about its median) instead of its quietest moment; a longer "
        "half-life keeps the floor higher and the onsets rarer",
        unit="s", ge=0.1, le=120, conservative="higher", advanced=True,
    )  # fmt: skip
    min_rms: float = param(
        0.01, "Lowest floor: a quieter room is treated as this level, so a higher value makes "
        "the onsets fire less", unit="full scale", ge=0.0001, le=0.5, conservative="higher",
        advanced=True,
    )  # fmt: skip
    rearm_fraction: float = param(
        0.33, "One startle per loud sound: after a loud-onset rule fires (or its onset is "
        "suppressed) it re-arms only once the level has stayed under this share of its threshold "
        "for rearm_hold_s; a lower share needs a quieter room to re-arm",
        unit="ratio", ge=0.05, le=0.95, conservative="lower", advanced=True,
    )  # fmt: skip
    rearm_hold_s: float = param(
        0.5, "How long the level must stay under rearm_fraction of a loud-onset rule's threshold "
        "before the rule re-arms", unit="s", ge=0, le=10, conservative="higher", advanced=True,
    )  # fmt: skip
    loud_event_ratio: float = param(
        4.0,
        "Level over the floor that publishes sound.loud for the affect engine",
        ge=1.5,
        le=100,
        advanced=True,
    )
    loud_event_refractory_s: float = param(
        1.0,
        "Minimum time between two sound.loud events",
        unit="s",
        ge=0,
        le=60,
        advanced=True,
    )
    level_block_s: float = param(
        1.0,
        "Report only: length of one microphone level block (per-channel and mono dBFS, "
        "channel correlation) in seconds of input audio",
        unit="s",
        ge=0.1,
        le=60,
        restart=True,
        advanced=True,
    )
    level_window: int = param(
        300,
        "Report only: level blocks kept for the report",
        ge=10,
        le=10000,
        restart=True,
        advanced=True,
    )


class ReflexMotionGateConfig(Strict):
    speed_dps: float = param(
        60.0, "The robot does not react to its own motion: no loud onset and no new voice while "
        "any of its angular dofs turns faster than this (commanded, or measured when known). "
        "Above a scan sweep (40 deg/s) and ordinary gaze following, below a reflex (about 120 "
        "to 240 deg/s); a lower value suppresses more",
        unit="deg/s", ge=1, le=720, conservative="lower",
    )  # fmt: skip
    tail_ms: float = param(
        500.0, "The gate stays shut this long after a reflex ends or the motion slows down, "
        "for the motors' and the microphones' own tail; a longer tail suppresses more",
        unit="ms", ge=0, le=5000, conservative="higher",
    )  # fmt: skip
    measured_min_span_ms: float = param(
        20.0, "A measured speed is taken over at least this long (one control period of a 50 Hz "
        "loop), so two jittery readings a few ms apart are not a fast move; a shorter span "
        "suppresses more", unit="ms", ge=1, le=500, conservative="lower",
    )  # fmt: skip


class ReflexConfig(Strict):
    enabled: bool = param(
        True,
        "Run the reflex engine. Off, it stops at once; on after a start with it off, the "
        "loud-onset reflexes need a restart (the microphone is opened at start only for a "
        "consumer)",
        conservative="false",
    )
    max_amplitude_deg: float = param(
        45.0,
        "Ceiling on every rule's amplitude (the manifest limits still apply)",
        unit="deg", ge=0, le=90, conservative="lower", advanced=True,
    )  # fmt: skip
    max_age_ms: float = param(
        150.0,
        "A trigger older than this when the motion loop gets to it is dropped, never played late",
        unit="ms", ge=20, le=2000, conservative="lower", advanced=True,
    )  # fmt: skip
    max_age_vision_ms: float = param(
        250.0,
        "Same for a close-face trigger: the frame stamp is the capture time, so detection time "
        "counts (SPEC 13: vision trigger to reflex motion, 250 ms on cm4)",
        unit="ms", ge=20, le=2000, conservative="lower", advanced=True,
    )  # fmt: skip
    max_future_ms: float = param(
        50.0,
        "A trigger stamped later than now by more than this is dropped (a bad clock); within it "
        "the latency is counted as 0",
        unit="ms", ge=0, le=1000, conservative="lower", advanced=True,
    )  # fmt: skip
    command_ttl_ms: float = param(
        100.0, "A reflex command expires this long after its last tick", unit="ms", ge=20,
        le=1000, conservative="lower", advanced=True,
    )  # fmt: skip
    attack_fraction: float = param(
        0.25, "Share of the duration spent reaching the peak (higher is gentler)", ge=0.05,
        le=0.9, conservative="higher", advanced=True,
    )  # fmt: skip
    release_fraction: float = param(
        0.4,
        "Share of the duration spent returning (startle and withdraw)",
        ge=0.05,
        le=0.9,
        advanced=True,
    )
    startle_lift_ratio: float = param(
        2.0, "Startle lift of the robot's startle dofs per unit of head deflection", ge=0, le=10,
        conservative="lower", advanced=True,
    )  # fmt: skip
    proximity_rearm_ratio: float = param(
        0.8, "A close face re-arms the proximity rule once it falls below this share of the "
        "threshold", ge=0.1, le=1, advanced=True,
    )  # fmt: skip
    motion_eps_deg: float = param(
        0.2, "Pose change that counts as a movement: a smaller reflex is no_motion, and the first "
        "such change ends the motion latency figure", unit="deg", ge=0.01, le=5,
        conservative="higher", advanced=True,
    )  # fmt: skip
    latency_window: int = param(
        200, "Latency samples kept per trigger", ge=10, le=10000, advanced=True
    )
    onset_watch_ratio: float = param(
        2.0,
        "Report only (SPEC 12A): a loud-onset sound that rises above this ratio over the floor "
        "is recorded in the debug report with its peak ratio, fired or not, so the threshold can "
        "be tuned from a real run. A rule with a lower threshold watches from its own threshold",
        unit="ratio", ge=1.5, le=100, advanced=True,
    )  # fmt: skip
    onset_window: int = param(
        500,
        "Onset peaks kept per loud-onset rule for the debug report",
        ge=10,
        le=10000,
        advanced=True,
    )
    voice_vad_window_s: float = param(
        0.3, "A turn needs a real voice: a direction of arrival counts only if the voice "
        "listener's speech detector heard speech within this time before it (or hears it now). "
        "Without a voice listener the new-voice reflex never fires; a shorter window fires less",
        unit="s", ge=0.02, le=3, conservative="lower", advanced=True,
    )  # fmt: skip
    motion_gate: ReflexMotionGateConfig = param(
        {},
        "Own-motion gate for the sound and voice triggers",
        advanced=True,
    )
    audio: ReflexAudioConfig = param({}, "Microphone level source")
    rules: list[ReflexRule] = param(
        [
            {
                "name": "startle-loud",
                "trigger": "loud_onset",
                "primitive": "startle",
                "threshold": 12.0,
                "amplitude_deg": 12,
                "cooldown_s": 10,
                "duration_ms": 400,
            },
            {
                "name": "withdraw-close",
                "trigger": "proximity",
                "primitive": "withdraw",
                "threshold": 0.4,
                "amplitude_deg": 15,
                "cooldown_s": 4,
                "duration_ms": 500,
            },
            {
                "name": "turn-to-voice",
                "trigger": "new_voice",
                "primitive": "turn_toward",
                "threshold": 3.0,
                "amplitude_deg": 40,
                "cooldown_s": 8,
                "duration_ms": 800,
            },
            # Lifted (SPEC 10, IMU): a startle in the range of startle-loud. The threshold is
            # not read for picked_up (the IMU settings decide); the tilt hold (SAFETY) wins.
            {
                "name": "startle-lift",
                "trigger": "picked_up",
                "primitive": "startle",
                "threshold": 3.0,
                "amplitude_deg": 10,
                "cooldown_s": 10,
                "duration_ms": 400,
            },
        ],
        "Reflex rules (SPEC 10)",
    )

    @model_validator(mode="after")
    def _shape_fits(self) -> ReflexConfig:
        if self.attack_fraction + self.release_fraction > 1 - 0.05:
            raise ValueError("attack_fraction + release_fraction must leave a hold of 5%")
        names = [r.name for r in self.rules]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"duplicate reflex rule names: {dupes}")
        return self


# --------------------------------------------------------------------------- safety (SPEC 12)


class SafetyConfig(Strict):
    extra_prompt_rules: list[str] = param(
        [],
        "Rules appended to the system prompt's safety block (SPEC 8); changes need the admin",
        admin_only=True,
    )
    watchdog_ms: float = param(
        200.0,
        "Return home slowly when no command arrives for this long",
        unit="ms",
        ge=20,
        le=2000,
        conservative="lower",
    )
    watchdog_return_factor: float = param(
        0.3, "Speed factor of the watchdog's return to home", ge=0.01, le=1, conservative="lower"
    )
    soft_stop: Literal["hold_position"] = param("hold_position", "Soft stop behaviour")
    hard_stop: Literal["disable_motors"] = param("disable_motors", "Hard stop behaviour")
    unmeasured_dynamics_fallback_vel: float = param(
        0.5,
        "Velocity cap used for manifest dynamics still null (dev only)",
        unit="rad/s",
        ge=0.01,
        le=10,
        conservative="lower",
    )
    unmeasured_dynamics_fallback_acc: float = param(
        2.0,
        "Acceleration cap used for manifest dynamics still null (dev only)",
        unit="rad/s^2",
        ge=0.01,
        le=100,
        conservative="lower",
    )
    unmeasured_dynamics_fallback_lin_vel: float = param(
        0.02,
        "Linear velocity cap for unmeasured translations (dev only)",
        unit="m/s",
        ge=0.001,
        le=1,
        conservative="lower",
    )
    unmeasured_dynamics_fallback_lin_acc: float = param(
        0.1,
        "Linear acceleration cap for unmeasured translations (dev only)",
        unit="m/s^2",
        ge=0.001,
        le=10,
        conservative="lower",
    )
    constraint_margin_deg: float = param(
        3.0,
        "Coupled constraints (head-body yaw) are planned this far inside their limit",
        unit="deg",
        ge=0,
        le=20,
        conservative="higher",
    )
    allow_unmeasured_dynamics: bool = param(
        False,
        "Run with manifest dynamics still null (development only, SPEC 12)",
        conservative="false",
    )


PSEUDONYM_LABEL = "{label}"


class PrivacyConfig(Strict):
    pseudonyms_to_cloud: bool = param(
        False,
        "Send neutral aliases instead of registry names to routes that are not local, and "
        "restore the names in the answer and in tool calls; a remote speech voice still hears the "
        "names it speaks (SPEC 8, 12)",
        conservative="true",
    )
    pseudonym_templates: dict[str, str] = param(
        {"en": "Person-{label}", "it": "Persona-{label}"},
        "Alias per language for pseudonyms_to_cloud; {label} becomes A, B, ... Z, AA, ... and "
        "comes last, after a prefix that ends in punctuation (so the alias is never an ordinary "
        "word). The language is the one of the turn in which a name is first aliased (SPEC 12)",
        admin_only=True,
    )
    realtime_audio: bool = param(
        False,
        "Allow addressed microphone audio to leave the robot to the realtime route. It is the "
        "audio of whoever speaks to the robot, a child included, and the route's server "
        "transcribes it (SPEC 12). Addressed is what the wake gate accepts: the wake word, or "
        "without it (voice.wake_word_policy) anyone speaking while an enrolled person is in "
        "view and follow-ups; the voice-at-face check then rejects a voice that is not at a "
        "visible face, but with it off or no sound direction a television can be addressed",
        opt_in=True,
    )
    realtime_audio_unaddressed: bool = param(
        False,
        "Allow microphone audio the robot has not judged addressed to leave the robot to the "
        "realtime route with server turns (with realtime_audio on too): every speech segment the "
        "robot hears while awake and that passes the listed server_gates streams while it is "
        "heard, whoever speaks and to whomever (a phone call, people talking to each other, a "
        "television), a child included. No setting turns server turns on now: the robot ends "
        "every turn (SPEC 12)",
        opt_in=True,
    )
    realtime_platform_id: bool = param(
        False,
        "Let the platform's session provider send the robot's platform identifier with each "
        "realtime session request (platform mode only). The identifier is stable for the robot, "
        "so the session service can link every session of this robot (SPEC 12)",
        opt_in=True,
    )

    @field_validator("pseudonym_templates")
    @classmethod
    def _templates(cls, value: dict[str, str]) -> dict[str, str]:
        if not value:
            raise ValueError("privacy.pseudonym_templates needs at least one template")
        for lang, template in value.items():
            prefix = template[: -len(PSEUDONYM_LABEL)]
            ok = (
                template.count(PSEUDONYM_LABEL) == 1
                and template.endswith(PSEUDONYM_LABEL)
                and prefix.strip() != ""
                and not (prefix[-1].isalnum() or prefix[-1].isspace() or prefix[-1] == "_")
            )
            if not ok:
                raise ValueError(
                    f"privacy.pseudonym_templates[{lang!r}] must be a non-blank prefix ending in "
                    f"punctuation (for example 'Person-') followed by {PSEUDONYM_LABEL}, and "
                    "nothing else, so an alias can never be an ordinary word"
                )
        return value


# --------------------------------------------------------------------------- identity (SPEC 5, 6)


class IdentityConfig(Strict):
    match_threshold: float = param(0.45, "Cosine similarity threshold", ge=0, le=1)
    margin: float = param(0.1, "Required margin over the second best match", ge=0, le=1)
    votes_required: int = param(3, "Positive evaluations required", ge=1, le=20)
    votes_window: int = param(5, "Evaluations considered", ge=1, le=50)
    enroll_min_embeddings: int = param(5, "Face embeddings required at enrollment", ge=5, le=20)
    max_embeddings_per_person: int = param(
        20, "Cap on stored face embeddings per person, refresh included", ge=5, le=20
    )
    refresh_min_similarity: float = param(
        0.65, "Best similarity needed before a match adds an embedding", ge=0, le=1
    )
    refresh_max_similarity: float = param(
        0.98, "Skip a refresh embedding this close to a stored one", ge=0, le=1
    )
    refresh_min_interval_s: float = param(
        60.0, "Minimum time between refresh embeddings of one person", unit="s", ge=0, le=86400
    )
    last_seen_flush_interval_s: float = param(
        60.0, "Minimum time between disk writes of last_seen updates", unit="s", ge=0, le=86400
    )

    vote_max_age_s: float = param(
        10.0, "Identity votes older than this are ignored", unit="s", ge=1, le=300
    )
    entity_contrary_votes: int = param(
        2,
        "A recognised animal or object track keeps its identity, whatever the vote age, until "
        "this many of its votes since the voting rule last named it (within the last "
        "votes_window) name one other owner; a vote with no match never counts",
        ge=1,
        le=50,
    )

    @model_validator(mode="after")
    def _consistent(self) -> IdentityConfig:
        if self.votes_required > self.votes_window:
            raise ValueError("identity.votes_required must not exceed votes_window")
        if self.entity_contrary_votes > self.votes_window:
            raise ValueError("identity.entity_contrary_votes must not exceed votes_window")
        if self.enroll_min_embeddings > self.max_embeddings_per_person:
            raise ValueError("identity.enroll_min_embeddings exceeds max_embeddings_per_person")
        if self.refresh_min_similarity < self.match_threshold:
            raise ValueError("identity.refresh_min_similarity must be at least match_threshold")
        return self


class EnrollmentConfig(Strict):
    target_samples: int = param(
        10,
        "Face embeddings collected per enrollment session; between "
        "identity.enroll_min_embeddings and identity.max_embeddings_per_person",
        ge=5,
        le=20,
    )
    min_score: float = param(
        0.8, "Detector score a face needs to be used as an enrollment sample", ge=0, le=1
    )
    min_face_px: int = param(
        64,
        "Faces with a shorter box side are not used as enrollment samples",
        unit="px",
        ge=8,
        le=512,
    )
    min_sharpness: float = param(
        25.0,
        "Variance of the Laplacian of the grayscale face crop (area-resized to "
        "sharpness_size_px); blurrier faces are rejected. Not yet tuned on real camera data",
        ge=0,
        le=10000,
    )
    sharpness_size_px: int = param(
        64, "Side of the square the face crop is resized to for the sharpness check", ge=16, le=256
    )
    min_gap_s: float = param(
        0.4, "Minimum time between two samples, so they differ in pose", unit="s", ge=0, le=10
    )
    consistency_min: float = param(
        0.45,
        "Cosine similarity a new sample needs with the mean of the ones collected (the same "
        "value as identity.match_threshold), so two people never mix in one session. Not yet "
        "tuned on real data",
        ge=-1,
        le=1,
    )
    min_pose_spread: float = param(
        0.2,
        "Spread of the nose offset from the eye midline (in inter-eye distances, a yaw proxy "
        "from the face landmarks) the samples must cover, so they show varied angles (SPEC 6); "
        "0 turns the check off. Not yet tuned on real data",
        ge=0,
        le=2,
    )
    centre_weight: float = param(
        0.5,
        "How much a face far from the image centre loses when the largest face is chosen "
        "(0: size only)",
        ge=0,
        le=1,
    )
    timeout_s: float = param(
        120.0, "A session without completion is dropped after this time", unit="s", ge=5, le=3600
    )


ATTENTION_CATEGORIES = (
    "active_speaker",
    "shown_object",
    "enrolled_person",
    "nearest_face",
    "salient_motion",
)


class ShownObjectConfig(Strict):
    """Joint attention (SPEC 5A): an animal or object a person shows the robot. No field is a
    maximum duration: the episode ends when the face's social pull overtakes the interest."""

    region_width_faces: float = param(
        1.5,
        "An animal or object is near a face when its bearing is at most this many face-box "
        "heights to either side of the face",
        ge=0,
        le=10,
    )
    region_above_faces: float = param(
        0.5, "How far above the face centre the region reaches, in face-box heights", ge=0, le=10
    )
    region_below_faces: float = param(
        2.5,
        "How far below the face centre the region reaches, in face-box heights (an object held "
        "in front of the chest)",
        ge=0,
        le=10,
    )
    region_exit_faces: float = param(
        0.5,
        "A shown thing stays with its person until it is this many face-box heights outside the "
        "region on any side (so a thing on the edge does not come and go)",
        ge=0,
        le=10,
    )
    region_grace_s: float = param(
        2.0,
        "A shown thing that leaves the region (or the view) keeps its interest and the movement "
        "already seen for this long; back within it, it is not shown anew",
        unit="s",
        ge=0,
        le=60,
    )
    recent_s: float = param(
        3.0,
        "An object in a person's region is shown when it moved or first appeared within this "
        "time; a look at it starts only then (longer than the object detection period)",
        unit="s",
        ge=0.1,
        le=30,
    )
    show_gain: float = param(
        1.0, "Interest a new thing gets when it is shown (times its novelty)", ge=0, le=10
    )
    move_gain_per_s: float = param(
        0.2,
        "Interest gained per second of movement of a shown thing (times its novelty), before "
        "the diminishing returns",
        unit="1/s",
        ge=0,
        le=10,
    )
    move_habituation_s: float = param(
        6.0,
        "Diminishing returns of movement: the gain per second of movement falls by e for every "
        "this much movement already seen while the thing stays near the person",
        unit="s",
        gt=0,
        le=600,
    )
    familiar_novelty: float = param(
        0.5,
        "Novelty of a known individual (a registry animal or object), against 1 for an unknown one",
        ge=0,
        le=1,
    )
    exposure_half_life_s: float = param(
        600.0,
        "Each showing of a category lowers the novelty of the next one of that category (1 / (1 "
        "+ exposure)); the exposure halves every this much",
        unit="s",
        gt=0,
        le=86400,
    )
    decay_per_s: float = param(
        0.08,
        "Rate at which interest fades while the robot looks at the thing (habituation)",
        unit="1/s",
        ge=0,
        le=10,
    )
    pull_base: float = param(
        0.35,
        "Social pull of the person's face before the robot looks away; the thing holds the gaze "
        "while its interest exceeds the pull",
        ge=0,
        le=10,
    )
    start_margin: float = param(
        0.25,
        "A look at a shown thing starts only when its interest exceeds the pull by this share; "
        "it then lasts while the interest exceeds the pull (so the gaze does not swing back and "
        "forth)",
        ge=0,
        le=5,
    )
    pull_rate_per_s: float = param(
        0.05,
        "Growth of the social pull per second while the robot looks at the shown thing; above 0, "
        "so every look ends (the robot's state does not scale it)",
        unit="1/s",
        gt=0,
        le=10,
    )
    pull_recover_per_s: float = param(
        0.02,
        "Fall of the extra social pull per second while the robot looks at a person",
        unit="1/s",
        ge=0,
        le=10,
    )
    arousal_rise_gain: float = param(
        0.5,
        "Interest gains are multiplied by 1 + this x affect arousal (an aroused robot is more "
        "drawn)",
        ge=0,
        le=1,
    )
    arousal_decay_gain: float = param(
        0.5,
        "Interest decay is multiplied by 1 - this x affect arousal (an aroused robot stays longer)",
        ge=0,
        le=1,
    )
    curiosity_rise_x: float = param(
        1.5, "Interest gain multiplier while the affect label is curiosity", ge=0, le=5
    )
    curiosity_decay_x: float = param(
        0.7, "Interest decay multiplier while the affect label is curiosity", ge=0, le=5
    )
    report_window: int = param(
        100,
        "Episodes whose duration the debug report summarises",
        ge=1,
        le=10000,
        restart=True,
    )


class AttentionConfig(Strict):
    priority_order: list[str] = param(
        ["active_speaker", "shown_object", "enrolled_person", "nearest_face", "salient_motion"],
        "Attention target preference order",
    )
    shown: ShownObjectConfig = param(
        {},
        "Joint attention: interest in a thing a person shows against the face's social pull",
        advanced=True,
    )
    switch_hysteresis_s: float = param(
        1.5,
        "Min time before switching target",
        unit="s",
        ge=0,
        le=30,
        advanced=True,
    )
    stale_s: float = param(
        4.0,
        "An entry not confirmed for this long is no longer a candidate",
        unit="s",
        ge=0.1,
        le=60,
        advanced=True,
    )
    speaker_hold_s: float = param(
        1.5,
        "How long an active-speaker hint stays valid",
        unit="s",
        ge=0.1,
        le=30,
        advanced=True,
    )
    speaker_match_deg: float = param(
        60.0,
        "Angular gate to match a speaker bearing to a person in view: the microphone's sound "
        "direction is coarse, and a wider gate keeps the gaze on the person who speaks instead "
        "of turning to the bare bearing (owner, 2026-11-25)",
        unit="deg",
        ge=0.5,
        le=90,
        advanced=True,
    )
    motion_window_s: float = param(
        0.5,
        "Shortest span of an entry's own observations (capture stamps) over which its bearing "
        "change is measured as motion; the speed holds until the next measurement",
        unit="s",
        ge=0.05,
        le=5,
        advanced=True,
    )
    motion_min_dps: float = param(
        10.0,
        "Angular speed above which an entry counts as moving",
        unit="deg/s",
        ge=0.1,
        le=720,
        advanced=True,
    )
    release_s: float = param(
        3.0,
        "No target for this long hands the head back to idle motion",
        unit="s",
        ge=0,
        le=60,
        advanced=True,
    )
    publish_hz: float = param(
        5.0,
        "Rate of attention.target while the target is unchanged",
        unit="Hz",
        ge=0.1,
        le=50,
        advanced=True,
    )
    publish_move_deg: float = param(
        5.0,
        "Target bearing change that is published at once",
        unit="deg",
        ge=0.1,
        le=90,
        advanced=True,
    )
    follow_gain: float = param(
        4.0,
        "Proportional gain of the gaze towards the target bearing",
        unit="1/s",
        ge=0.1,
        le=50,
        advanced=True,
    )
    max_rate_dps: float = param(
        120.0,
        "Gaze speed cap before the safety limiter",
        unit="deg/s",
        ge=1,
        le=720,
        advanced=True,
    )
    body_follow: Literal["home", "head"] = param(
        "home",
        "Where the body drifts while the head is within the comfort band: home (back to its "
        "front) or head (under the head, so the neck straightens: for a robot whose head range "
        "shrinks when twisted)",
        advanced=True,
    )
    head_yaw_comfort_deg: float = param(
        45.0,
        "Head yaw offset from the body beyond which the body turns too",
        unit="deg",
        ge=0,
        le=180,
        advanced=True,
    )
    object_max_hold_s: float = param(
        30.0,
        "How long attention on an animal or object holds off a due scan; then the sweep runs",
        unit="s",
        ge=1,
        le=600,
        advanced=True,
    )
    habituation_s: float = param(
        20.0,
        "A face that stays still this long stops drawing the gaze until it moves or speaks (a "
        "photo or a poster); no habituation while a conversation is in progress; 0 turns it off",
        unit="s",
        ge=0,
        le=600,
        advanced=True,
    )
    habituation_move_deg: float = param(
        3.0,
        "Bearing change of a face, from where it settled, that counts as a move and ends its "
        "habituation",
        unit="deg",
        ge=0.1,
        le=45,
        advanced=True,
    )
    switch_margin: float = param(
        0.25,
        "Relative advantage a same-category candidate needs to replace the current target",
        ge=0,
        le=5,
        advanced=True,
    )
    rear_band_deg: float = param(
        20.0,
        "Width of the band around straight behind where the gaze keeps its current side",
        unit="deg",
        ge=0,
        le=90,
        advanced=True,
    )
    body_recenter_dps: float = param(
        5.0,
        "Speed at which the body drifts back to home while the head is within comfort",
        unit="deg/s",
        ge=0,
        le=90,
        advanced=True,
    )
    command_ttl_s: float = param(
        0.5,
        "Lifetime of an attention command in the arbiter",
        unit="s",
        ge=0.05,
        le=5,
        advanced=True,
    )

    @field_validator("priority_order")
    @classmethod
    def _known_categories(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("attention.priority_order must name at least one category")
        if unknown := sorted(set(v) - set(ATTENTION_CATEGORIES)):
            raise ValueError(f"attention.priority_order: unknown categories {unknown}")
        if len(set(v)) != len(v):
            raise ValueError("attention.priority_order: duplicate category")
        return v


# --------------------------------------------------------------------------- vision (SPEC 5, 13)


class VisionRates(Strict):
    detection_hz: float = param(8.0, "Face detection rate (cm4: 5 to 10)", unit="Hz", ge=0.1, le=60)
    detection_idle_hz: float = param(
        4.0,
        "Face detection rate while no face is in view, after detection_idle_after_s without a "
        "face track; a detection that finds a face goes back to detection_hz at once. Scaled "
        "like every rate; a value at or above detection_hz has no effect (one rate)",
        unit="Hz",
        ge=0.1,
        le=60,
    )
    detection_active_hz: float = param(
        8.0,
        "Face detection rate while a photo sweep for a room picture runs, so each view gets "
        "frames with their own face run (scaled like every rate; wins over detection_idle_hz)",
        unit="Hz",
        ge=0.1,
        le=60,
    )
    detection_idle_after_s: float = param(
        10.0,
        "Capture time with no face track (confirmed or tentative) before face detection drops "
        "to detection_idle_hz",
        unit="s",
        ge=0,
        le=600,
    )
    embedding_hz: float = param(
        0.5, "Face embedding rate per track after the new-track burst", unit="Hz", ge=0.05, le=30
    )
    appearance_hz: float = param(
        0.5,
        "Highest appearance embedding rate (DINOv2-S) of an animal or object track after the "
        "new-track burst: the shortest gap between two of its embeddings",
        unit="Hz",
        ge=0.05,
        le=30,
    )
    objects_hz: float = param(1.0, "Object detection rate when enabled", unit="Hz", ge=0.1, le=30)
    objects_active_hz: float = param(
        3.0,
        "Object detection rate while a shown object is the attention target, so the gaze can "
        "follow it (scaled like every rate, capped by objects_max_hz)",
        unit="Hz",
        ge=0.1,
        le=30,
    )
    objects_max_hz: float = param(
        5.0,
        "Object detection never runs faster than this: objects_hz and objects_active_hz must not "
        "exceed it",
        unit="Hz",
        ge=0.1,
        le=30,
    )
    object_track_hz: float = param(
        5.0,
        "Rate of the single-object tracker (VitTrack, vision.object_track) that follows the "
        "shown object between object detector runs, scaled like every rate; it runs only "
        "during a look at a shown thing and only on frames the detector does not take",
        unit="Hz",
        ge=0.5,
        le=30,
    )
    camera_hz: float = param(
        30.0,
        "Upper bound on camera reads handed to vision (read when the camera thread starts)",
        unit="Hz",
        ge=1,
        le=120,
        restart=True,
    )
    conversation_scale: float = param(
        0.5,
        "Vision rate multiplier while the robot thinks or speaks (SPEC 5, 8, 13), so the TTS "
        "keeps its CPU; idle keeps 1, an utterance in progress uses listening_scale. It also "
        "divides the new-track burst gaps. At least 0.5, so the 3-of-5 identity decision of a "
        "track that starts while the robot speaks stays inside the 2.5 s budget of SPEC 13, "
        "awake or drowsy, with one missed vote",
        ge=0.5,
        le=1,
    )
    listening_scale: float = param(
        0.5,
        "Vision rate multiplier while an utterance is in progress (from speech start to its "
        "hand-off), so the voice listener keeps up with the microphone on a loaded CPU (SPEC 8, "
        "13); the lower of this and conversation_scale while the robot also thinks or speaks. "
        "Same 0.5 floor and burst-gap rule as conversation_scale. Raised as needed so that "
        "listening_face_detections face detections still fall within the voice-at-face age",
        ge=0.5,
        le=1,
    )
    listening_face_detections: int = param(
        2,
        "While listening, vision runs at least fast enough for this many face detections within "
        "voice.direction.face_max_age_s (else attention.stale_s), the age the voice-at-face "
        "check and the enrolled-in-view rule accept, so one missed detection still leaves a "
        "fresh face; when even the full rate cannot, the listening scale is 1",
        ge=1,
        le=10,
    )

    @model_validator(mode="after")
    def _object_ceiling(self) -> VisionRates:
        """The ceiling holds by construction: scales are at most 1 (SPEC 5, 13)."""
        for name in ("objects_hz", "objects_active_hz"):
            if getattr(self, name) > self.objects_max_hz:
                raise ValueError(
                    f"vision.rates.{name} ({getattr(self, name)} Hz) must not exceed "
                    f"vision.rates.objects_max_hz ({self.objects_max_hz} Hz)"
                )
        return self


class TrackerConfig(Strict):
    high_score: float = param(
        0.6, "Detections at or above this start tracks (the detection score threshold)", ge=0, le=1
    )
    low_score: float = param(
        0.1, "Detections between this and high_score only keep existing tracks", ge=0, le=1
    )
    match_iou: float = param(0.3, "Minimum IoU for the first association", ge=0, le=1)
    low_match_iou: float = param(0.5, "Minimum IoU for the low-score association", ge=0, le=1)
    match_distance_heights: float = param(
        0.6,
        "A high-score detection that fails match_iou may still match a track (same label, height "
        "within match_height_ratio) whose predicted box centre is at most this many of the "
        "track's box heights away; IoU matches go first. A high-score detection this close to a "
        "confirmed track matched in the same update is a duplicate of it and starts no track. 0 "
        "turns both off. Must stay below vision.rebirth_distance_heights",
        ge=0,
        le=2,
    )
    low_match_distance_heights: float = param(
        0.4,
        "The same centre-distance gate for the low-score association (stricter: weaker "
        "evidence); 0 turns it off. Must stay below vision.rebirth_distance_heights",
        ge=0,
        le=2,
    )
    match_height_ratio: float = param(
        1.5,
        "The centre-distance gates and the duplicate rule apply only when the larger of the "
        "detection and track box heights is at most this many times the smaller: a face seen "
        "side-on keeps its size (1.13x on the robot), a smaller face beside or behind it does "
        "not (0.5x), so it starts its own track",
        ge=1,
        le=4,
    )
    confirm_hits: int = param(2, "Matched detections before a track is reported", ge=1, le=10)
    lost_s: float = param(
        1.5, "A track unmatched for this long (capture stamps) is removed", unit="s", ge=0.1, le=60
    )

    @model_validator(mode="after")
    def _ordered(self) -> TrackerConfig:
        if self.low_score > self.high_score:
            raise ValueError("vision.tracker.low_score must not exceed high_score")
        return self


TIMING_WINDOW_MAX_S = 60.0  # vision.timing_window_s upper bound: sizes the timing rings
DINO_PATCH_PX = 14  # DINOv2-S/14 patch side: vision.appearance_input_px is a multiple of it
DINO_INPUT_PX = 224  # the input the shipped embeddings and records were made at
DINO_INPUT_MIN_PX = 112  # 8 x 8 patches, the smallest size offered (smaller ones are untested)


class ObjectGateConfig(Strict):
    """Scene-change gate of the object stage (SPEC 5, 13): object detection runs only when the
    image changed while the head was still, with a floor and a fixed schedule as fallbacks."""

    enabled: bool = param(
        True,
        "On: object detection runs only when the scene changed (head still), once after the "
        "head settles, and at least every max_interval_s, never above vision.rates.objects_hz; "
        "without a head pose, or while an animal, a not yet confirmed or a recently moved track "
        "is live, it keeps that fixed rate; confirmed still objects do not. Animal and object "
        "tracks then live at least max_interval_s plus object_lost_periods detection periods. "
        "Off: always the fixed rate",
    )
    thumb_width_px: int = param(
        80,
        "Width of the grayscale copy the motion test compares",
        unit="px",
        ge=8,
        le=320,
        advanced=True,
    )
    thumb_height_px: int = param(
        60,
        "Height of the grayscale copy the motion test compares",
        unit="px",
        ge=6,
        le=240,
        advanced=True,
    )
    pixel_diff: float = param(
        25.0,
        "A pixel of the grayscale copy changed when its value moved by more than this (0 to 255)",
        ge=1,
        le=255,
        advanced=True,
    )
    changed_share: float = param(
        0.02,
        "The scene changed when more than this share of the copy's pixels changed",
        gt=0,
        le=1,
        advanced=True,
    )
    head_still_deg: float = param(
        3.0,
        "The head is still while its yaw and pitch stay within this of where they settled; above "
        "the idle breathing swing (about 2.3 deg peak to peak), so breathing is not a move",
        unit="deg",
        ge=0.1,
        le=30,
        advanced=True,
    )
    settle_s: float = param(
        1.0,
        "After a head move, object detection runs once when the head has been still this long "
        "(capture time), and the motion test starts again from that view",
        unit="s",
        ge=0,
        le=30,
        advanced=True,
    )
    max_interval_s: float = param(
        10.0,
        "Object detection runs at least this often (capture time) even with no change, so a "
        "still thing that appeared is found",
        unit="s",
        ge=1,
        le=600,
        advanced=True,
    )
    moved_share: float = param(
        0.05,
        "A track moved when its box centre moved by more than this share of the frame width "
        "between its last two hits; a moved track keeps the fixed rate (a small rolling ball "
        "the changed_share test misses)",
        gt=0,
        le=1,
        advanced=True,
    )
    moved_hold_s: float = param(
        3.0,
        "A moved track keeps the fixed rate until its last hit is older than this (capture time)",
        unit="s",
        ge=0,
        le=60,
        advanced=True,
    )


class ObjectCropConfig(Strict):
    """Object detection on a crop around the faces in view (SPEC 5, 13): a held thing is
    larger in the detector input at the same cost per run."""

    enabled: bool = param(
        True,
        "On: while a face is in view, object detection runs on a square crop around the faces "
        "(the shown-object region of attention.shown), and during a look at a shown thing with "
        "no face to crop around (the head looks down at it), on a crop around that thing; with "
        "a full-frame run after a head move, on the gate's floor and at least every "
        "full_interval_s. Off: always the full frame",
    )
    margin_faces: float = param(
        0.5,
        "The crop reaches this many face-box heights beyond the shown-object region on every "
        "side, so a thing whose centre is in the region is not cut by the crop",
        ge=0,
        le=5,
        advanced=True,
    )
    min_side_share: float = param(
        0.4,
        "Smallest crop side, as a share of the frame's shorter side, so a small or far face "
        "does not give a tiny crop",
        gt=0,
        le=1,
        advanced=True,
    )
    full_frame_share: float = param(
        0.5,
        "When the crop would cover more than this share of the frame area, the full frame runs "
        "instead (a close face: a held thing is large anyway)",
        gt=0,
        le=1,
        advanced=True,
    )
    full_interval_s: float = param(
        2.0,
        "While crops run, the full frame still runs at least this often (capture time), so "
        "things away from people are found and keep their tracks; below vision.object_lost_s",
        unit="s",
        ge=0,
        le=60,
        advanced=True,
    )
    edge_margin_share: float = param(
        0.02,
        "A detection within this share of the crop side from a crop edge inside the frame is "
        "cut by the crop and dropped (the full frame finds the whole thing). 0.02 is about 6 "
        "of the detector's 320 input pixels, under one 8 px stride: a cut box ends on the "
        "border or within its regression jitter",
        ge=0,
        le=0.2,
        advanced=True,
    )
    pickup_distance_heights: float = param(
        4.0,
        "On a crop run, a detection that matches no track may take over a track of its class "
        "left outside the crop when their centres are at most this many heights of that track "
        "apart: a thing picked up and shown keeps its track and identity instead of starting a "
        "new one. 0 turns it off",
        ge=0,
        le=20,
        advanced=True,
    )
    shown_margin_heights: float = param(
        1.5,
        "During a look at a shown thing with no face to crop around (the head looks down at "
        "it), the crop is around the object track nearest the frame centre, this many of its "
        "box heights on every side",
        ge=0,
        le=10,
        advanced=True,
    )


class ObjectTrackConfig(Strict):
    """Detect-then-track of the shown object (SPEC 5, 13): a single-object tracker follows it
    between object detector runs; the detector stays the source of truth."""

    enabled: bool = param(
        True,
        "On: during a look at a shown thing, a single-object tracker (VitTrack) follows the "
        "shown track between object detector runs (at vision.rates.object_track_hz), so its "
        "bearing and the world entry stay fresh while the detector misses it. Needs the "
        "vittrack model file (roboemot models fetch); without it the pipeline runs as before "
        "and the debug report says why",
    )
    score_min: float = param(
        0.3,
        "The tracker's own score (0 to 1; about 0.65 on a followed thing, under 0.1 once it is "
        "gone) below which the track is lost and nothing is published from it",
        ge=0,
        le=1,
        advanced=True,
    )
    confirm_max_s: float = param(
        3.0,
        "The tracker follows the shown thing at most this long (capture time) after the last "
        "object detector run that saw it there; then it stops until the detector sees it again",
        unit="s",
        ge=0.2,
        le=30,
        advanced=True,
    )
    reseed_iou: float = param(
        0.5,
        "When the object detector sees the followed track, a tracker box that overlaps the "
        "detector box at least this much (IoU) is confirmed; below it the tracker starts again "
        "on the detector box (it drifted, or the thing moved elsewhere)",
        ge=0,
        le=1,
        advanced=True,
    )
    box_area_ratio_max: float = param(
        4.0,
        "A tracker box whose area is more than this many times, or less than one over this "
        "many times, that of the last detector box it was started on or confirmed by is a "
        "drift (a lost tracker can grow its box to the whole frame at a high score): the "
        "follow ends and the box is never published. So is a box whose centre left the frame",
        ge=1.1,
        le=100,
        advanced=True,
    )


class SceneMotionConfig(Strict):
    """Motion watch of a day nap (SPEC 5, 7A): the object gate's scene-change test on captured
    frames, while the head is still; its thresholds are vision.object_gate's."""

    interval_s: float = param(
        0.5,
        "While a day nap waits for motion, one captured frame per this time (capture time) is "
        "compared with the last still view (the object gate's thumbnail and thresholds)",
        unit="s",
        ge=0.1,
        le=10,
    )
    confirm_samples: int = param(
        2,
        "Motion counts (percept.scene_motion) only when this many samples in a row differ from "
        "the last still view, so one odd frame or an exposure step does not wake the nap",
        ge=1,
        le=10,
    )


class HandsConfig(Strict):
    """The hand check (SPEC 5, 13): MediaPipe palm detector, then the 21-point hand model on the
    best palm, and the fist rule on its points. It runs only while a caller asks for it."""

    enabled: bool = param(
        True,
        "Load the hand models (MediaPipe palm detector and hand model, roboemot models fetch) "
        "at start for the radio's fist stop: they load only when this, tools.radio.enabled and "
        "tools.radio.fist_stop are all on, read at start (turning one on later needs a "
        "restart); otherwise nothing is loaded and the check never runs",
        restart=True,
    )
    rate_hz: float = param(
        2.0,
        "While the hand check is asked for, one captured frame per 1 / this (capture time) goes "
        "to the palm detector, on its own thread; a frame due while a check still runs is "
        "skipped",
        unit="Hz",
        ge=0.2,
        le=10,
        advanced=True,
    )
    palm_score_min: float = param(
        0.5,
        "The hand model runs only on the best palm of a check, and only when its palm detector "
        "score is at least this",
        ge=0,
        le=1,
        advanced=True,
    )
    presence_min: float = param(
        0.8,
        "The hand model's own score that a hand is in its crop: below this the check's result "
        "is unknown, neither fist nor open",
        ge=0,
        le=1,
        advanced=True,
    )
    fist_ratio_max: float = param(
        0.95,
        "Fist rule: a finger (index, middle, ring, little; not the thumb) is curled when its "
        "tip's distance from the wrist is below this times its middle joint's (PIP), on the "
        "hand model's 3D points; all four curled make a fist",
        ge=0.3,
        le=1.5,
        advanced=True,
    )
    open_ratio_min: float = param(
        1.2,
        "Fist rule: four fingers whose tip's distance from the wrist is above this times their "
        "middle joint's (PIP) make an open hand; any other hand (half closed, some fingers "
        "curled) is unknown. Must be above fist_ratio_max",
        ge=0.5,
        le=2.5,
        advanced=True,
    )
    fist_hold_s: float = param(
        1.0,
        "A fist seen on consecutive hand checks for this long (capture time, first fist check "
        "to the current one) makes one fist event (percept.hand); the next needs a check that "
        "is not a fist first",
        unit="s",
        ge=0.2,
        le=10,
    )
    max_gap_s: float = param(
        3.0,
        "Two fist checks further apart than one check period (1 / rate_hz) plus this (capture "
        "time) are not one hold: the run starts again at the later one. The slack covers slow "
        "checks on a busy CPU; a longer gap (the camera paused) breaks the hold",
        unit="s",
        ge=0.5,
        le=60,
        advanced=True,
    )
    preview_slack_s: float = param(
        0.5,
        "The Live video preview's fist box stays for one check period (1 / rate_hz) plus this "
        "after the frame its result came back on, and the preview counts as watched for as "
        "long after its last read (capture time). The slack covers uneven frames and slow "
        "checks, so the box does not blink between results",
        unit="s",
        ge=0,
        le=5,
        advanced=True,
    )
    pose_model: Literal["fp32", "int8"] = param(
        "fp32",
        "Weights of the hand model: fp32 (147 ms of CPU per run on the CM4) or the int8 file "
        "(60 ms, with a large accuracy drop by the model's own notes); the palm detector is "
        "always int8",
        restart=True,
        advanced=True,
    )
    threads: int = param(
        1,
        "CPU threads of each hand model's ONNX Runtime session (palm detector, hand model); "
        "they run beside the face detector on a busy CPU, so one thread by default",
        ge=1,
        le=4,
        restart=True,
        advanced=True,
    )
    spinning: bool = param(
        False,
        "Let the hand models' ONNX Runtime threads spin-wait between operators. Off: they run "
        "beside the face and object detectors, and on four cores spinning pools take cycles "
        "from each other and from audio",
        restart=True,
        advanced=True,
    )

    @model_validator(mode="after")
    def _open_above_fist(self) -> HandsConfig:
        if self.open_ratio_min <= self.fist_ratio_max:
            raise ValueError("vision.hands.open_ratio_min must be above fist_ratio_max")
        return self


class VisionConfig(Strict):
    rates: VisionRates = param(
        {}, "Per-stage target rates, scaled by the circadian state", advanced=True
    )
    tracker: TrackerConfig = param({}, "ByteTrack-class tracker", advanced=True)
    object_gate: ObjectGateConfig = param({}, "Scene-change gate of the object stage (SPEC 5, 13)")
    object_crop: ObjectCropConfig = param(
        {}, "Object detection on a crop around the faces in view (SPEC 5, 13)"
    )
    object_track: ObjectTrackConfig = param(
        {}, "Single-object tracker of the shown thing between object detector runs (SPEC 5, 13)"
    )
    scene_motion: SceneMotionConfig = param(
        {}, "Motion watch of a day nap (SPEC 5, 7A)", advanced=True
    )
    hands: HandsConfig = param({}, "Hand check and fist rule (SPEC 5, 13)")
    threads: int = param(
        2, "CPU threads of the frame-path models", ge=1, le=8, restart=True, advanced=True
    )
    detector_width_px: int = param(
        320,
        "Face detector input width (SPEC 13: 320x240)",
        unit="px",
        ge=64,
        le=1280,
        restart=True,
        advanced=True,
    )
    detector_height_px: int = param(
        240,
        "Face detector input height. With the width it sets the scale of the picture; rows and "
        "columns the picture leaves empty are not run (a 16:9 camera runs at 320x192)",
        unit="px",
        ge=64,
        le=1280,
        restart=True,
        advanced=True,
    )
    face_min_px: int = param(
        24,
        "Faces with a shorter box side are ignored",
        unit="px",
        ge=8,
        le=512,
        advanced=True,
    )
    face_lost_periods: float = param(
        3.0,
        "A face track also survives this many face-detection periods at the rate the governor "
        "allows now: the lifetime is the larger of this and tracker.lost_s, so a slower detector "
        "(conversation, circadian or load scale) does not end tracks between two detections",
        ge=1,
        le=100,
        advanced=True,
    )
    embed_min_face_px: int = param(
        40,
        "Faces with a shorter box side are tracked but not embedded",
        unit="px",
        ge=8,
        le=512,
        advanced=True,
    )
    embedding_burst: int = param(
        5,
        "Face evaluations at the start of a track, before the steady rate; at least the votes "
        "required, so one missed vote still fits the SPEC 13 identity budget of 2.5 s",
        ge=1,
        le=10,
        advanced=True,
    )
    burst_min_gap_s: float = param(
        0.25,
        "Minimum capture-time gap between two burst evaluations",
        unit="s",
        ge=0,
        le=5,
        advanced=True,
    )
    max_embeds_per_frame: int = param(
        2,
        "Cap on face embeddings computed for one frame, to bound its latency",
        ge=1,
        le=16,
        advanced=True,
    )
    facing_window_s: float = param(
        0.5,
        "A face track's head yaw (the facing check of voice.facing, from the detector's "
        "landmarks) is the median of its detections over this capture-time window, so one noisy "
        "frame does not flip it",
        unit="s",
        ge=0,
        le=5,
        advanced=True,
    )
    facing_nose_depth_ratio: float = param(
        0.43,
        "Head yaw model: the nose tip's depth in front of the eye centres over the distance "
        "between the eyes (about 27 mm over 63 mm for an adult, the common 3D face model for "
        "head pose from 2D landmarks). The yaw is atan(offset / ratio), the offset being the "
        "nose tip's distance from the eye midpoint along the eye axis over the eye span, so this "
        "scales every yaw: lower reads larger angles",
        ge=0.1,
        le=1,
        advanced=True,
    )
    facing_min_eye_px: float = param(
        16.0,
        "Faces whose eyes are closer than this on the camera image get no head yaw (the facing "
        "check then has no data for them): one pixel of landmark error moves the yaw by about "
        "8 deg at 16 px and 13 to 20 deg at 8 to 10 px. Camera-frame pixels; the detector runs "
        "at vision.detector_width_px, so a camera wider than that has coarser landmarks",
        unit="px",
        ge=1,
        le=200,
        advanced=True,
    )
    max_entity_embeds_per_frame: int = param(
        1,
        "Cap on animal and object appearance embeddings (DINOv2-S, the costly part of the "
        "object stage) computed for one object frame; separate from max_embeds_per_frame so "
        "entities never take a face's share. Entities are served oldest embedding first",
        ge=1,
        le=16,
        advanced=True,
    )
    entity_embed_min_age_s: float = param(
        3.0,
        "An animal or object track gets its first appearance embedding (DINOv2-S, about 1.1 s "
        "on the CM4) only once this much capture time has passed since its first detection, "
        "so short-lived tracks of a cluttered room cost none; 0 embeds at once",
        unit="s",
        ge=0,
        le=60,
        advanced=True,
    )
    entity_burst_min_gap_s: float = param(
        1.0,
        "Minimum capture-time gap between two burst evaluations of one animal or object track",
        unit="s",
        ge=0,
        le=10,
        advanced=True,
    )
    entity_reembed_floor_s: float = param(
        60.0,
        "An unknown animal or object track whose box keeps its size and shape is embedded "
        "again (DINOv2-S) only after this much capture time; recognised tracks wait "
        "entity_reembed_recognised_s",
        unit="s",
        ge=2,
        le=3600,
        advanced=True,
    )
    entity_reembed_recognised_s: float = param(
        10.0,
        "A recognised animal or object track whose box keeps its size and shape is embedded "
        "again (DINOv2-S, about 1.2 s of CPU on the CM4) only after this much capture time; "
        "a size or shape change or a missed object run makes it due at once; 2 gives about "
        "the old rates.appearance_hz rate",
        unit="s",
        ge=2,
        le=3600,
        advanced=True,
    )
    entity_reembed_size_ratio: float = param(
        1.5,
        "An animal or object track whose box area grew or shrank by this factor since its last "
        "embedding is embedded again (it may look different now)",
        ge=1.05,
        le=10,
        advanced=True,
    )
    entity_reembed_aspect_ratio: float = param(
        1.3,
        "An animal or object track whose box width over height changed by this factor since its "
        "last embedding is embedded again (it turned or changed pose)",
        ge=1.05,
        le=10,
        advanced=True,
    )
    embed_queue_max: int = param(
        4,
        "Animal and object appearance embeddings (DINOv2-S) run on their own thread; at most "
        "this many wait for it, one per track (a newer one of a track replaces it). One more "
        "drops the oldest waiting one, whose track may be queued again on a later object run",
        ge=1,
        le=64,
        advanced=True,
    )
    embed_retry_s: float = param(
        10.0,
        "An animal or object track whose appearance embedding failed on the embed worker (an "
        "empty crop, a backend error) is not queued again for this much capture time, so a "
        "failing box does not fail again at every object run",
        unit="s",
        ge=0,
        le=600,
        advanced=True,
    )
    appearance_spinning: bool = param(
        False,
        "Let the appearance embedder's (DINOv2-S) ONNX Runtime threads spin-wait between "
        "operators. Off: it runs beside the face and object detectors, and on four cores two "
        "spinning pools take cycles from each other and from audio",
        restart=True,
        advanced=True,
    )
    object_spinning: bool = param(
        False,
        "Let the object detector's (NanoDet-Plus-m) ONNX Runtime threads spin-wait between "
        "operators. Off: it runs beside the face detector and the appearance embedder, and on "
        "four cores spinning pools take cycles from each other and from audio",
        restart=True,
        advanced=True,
    )
    appearance_threads: int = param(
        2,
        "CPU threads of the appearance embedder (DINOv2-S), apart from vision.threads: it runs "
        "beside the face and object detectors, so fewer threads leave them more cores while an "
        "embedding runs, at the cost of a longer embedding",
        ge=1,
        le=8,
        restart=True,
        advanced=True,
    )
    appearance_input_px: int = param(
        DINO_INPUT_PX,
        "Side of the square the appearance embedder (DINOv2-S) squashes a box to; a multiple "
        "of its 14 px patch. Smaller is faster (the cost grows with the square of the patch "
        "count) and coarser. Records embedded at one size never match another: a size other "
        "than 224 is a model of its own in the registry, so enrolled animals and objects are "
        "recognised again only after they are embedded at the new size, and the auto-enrollment "
        "candidates collected at another size are deleted at start",
        unit="px",
        ge=DINO_INPUT_MIN_PX,
        le=DINO_INPUT_PX,
        restart=True,
        advanced=True,
    )
    report_window: int = param(
        200,
        "Report only: ended face tracks kept for the lifetime summary",
        ge=10,
        le=10000,
        restart=True,
        advanced=True,
    )
    report_rate_window_s: float = param(
        60.0,
        "Report only: capture-time window of the face track creation rate (per minute), "
        "ending at the last processed frame",
        unit="s",
        ge=10,
        le=3600,
        advanced=True,
    )
    timing_window_s: float = param(
        30.0,
        "Report only: wall-time window of the per-stage timing (runs per second, wall time per "
        "run, CPU share) in the vision debug report",
        unit="s",
        ge=5,
        le=TIMING_WINDOW_MAX_S,
        advanced=True,
    )
    rebirth_window_s: float = param(
        5.0,
        "A face track born at most this long (capture time) after another one expired, near "
        "its last box, counts as a rebirth of it in the tracks report; an animal or object "
        "track born this soon after another one's last sighting, near it, takes its age for "
        "vision.entity_embed_min_age_s",
        unit="s",
        ge=0.1,
        le=60,
        advanced=True,
    )
    rebirth_distance_heights: float = param(
        1.0,
        "Largest distance between the new track's first box centre and the ended track's last "
        "box centre, in heights of the ended box, for a rebirth (the face tracks report, and "
        "the age an animal or object track carries for vision.entity_embed_min_age_s). Must "
        "stay above both vision.tracker distance gates, or an overlapped rebirth could never "
        "be counted",
        ge=0.1,
        le=10,
        advanced=True,
    )
    models_dir: str = param(
        "",
        "Folder with the ONNX model files; empty means models/ in the app data folder (data_dir)",
        restart=True,
        advanced=True,
    )
    objects_enabled: bool = param(
        True,
        "Run the object detector (NanoDet-Plus-m 320, SPEC 5, 13) at vision.rates.objects_hz",
        restart=True,
    )
    object_score_min: float = param(
        0.4,
        "An animal or object detection at or above this score starts a track; it replaces "
        "tracker.high_score for the animal and object tracker",
        ge=0,
        le=1,
        restart=True,
        advanced=True,
    )
    object_low_score: float = param(
        0.2,
        "Animal and object detections below this score are dropped. One between this and "
        "object_score_min only continues a confirmed track matched at the object frame before "
        "(the low-score pass of the tracker): it never starts a track and never confirms one. "
        "Must not exceed object_score_min",
        ge=0,
        le=1,
        restart=True,
        advanced=True,
    )
    object_lost_s: float = param(
        5.0,
        "Shortest time an animal or object track may stay unmatched before it is removed",
        unit="s",
        ge=0.1,
        le=300,
        advanced=True,
    )
    object_lost_periods: float = param(
        3.0,
        "An animal or object track also survives this many object-detection periods, at the "
        "rate the governor currently allows (1 / (objects_hz x scale)): the lifetime is the "
        "larger of this and object_lost_s, so slowing the detector never kills tracks between "
        "two frames",
        ge=1,
        le=100,
        advanced=True,
    )
    object_confirm_hits: int = param(
        2,
        "Matched detections before an animal or object track is reported. 2 at 1 fps means a "
        "thing must be seen in two consecutive object frames: 31% of detections at the default "
        "score are false and mostly do not repeat, at the cost of a 1 s delay and of things "
        "seen once",
        ge=1,
        le=10,
        advanced=True,
    )
    object_match_distance_heights: float = param(
        0.0,
        "Replaces both tracker centre-distance gates (and the duplicate rule) for the animal and "
        "object tracker. Off by default: the gate is in box heights, tuned on faces, and two tall "
        "things side by side (bottles) are about 0.3 heights apart, so the second one would "
        "never start a track",
        ge=0,
        le=2,
        advanced=True,
    )
    object_nms_iou: float = param(
        0.6,
        "Detections of one class overlapping more than this IoU are merged (NanoDet's own value)",
        ge=0.1,
        le=0.95,
        restart=True,
        advanced=True,
    )
    animal_categories: list[str] = param(
        ["bird", "cat", "dog", "horse", "sheep", "cow"],
        "Detector classes (COCO names as in models.yaml) reported as kind animal",
        restart=True,
        advanced=True,
    )
    object_categories: list[str] = param(
        [
            "cup",
            "bottle",
            "chair",
            "couch",
            "potted_plant",
            "tv",
            "laptop",
            "book",
            "remote",
            "cell_phone",
            "bowl",
            "teddy_bear",
        ],
        "Detector classes reported as kind object; a class in neither list is ignored, and so "
        "is person (faces come from the face detector)",
        restart=True,
        advanced=True,
    )
    object_display_names: dict[str, str] = param(
        {"potted_plant": "potted plant", "cell_phone": "cell phone", "teddy_bear": "teddy bear"},
        "Readable category for a detector class in observations, placeholder names and scene "
        "text; a class not listed uses its name with underscores turned into spaces (English "
        "only: localised strings are not provided yet)",
        advanced=True,
    )

    @field_validator("appearance_input_px")
    @classmethod
    def _whole_patches(cls, v: int) -> int:
        if v % DINO_PATCH_PX:
            raise ValueError(f"vision.appearance_input_px must be a multiple of {DINO_PATCH_PX}")
        return v

    @model_validator(mode="after")
    def _disjoint_categories(self) -> VisionConfig:
        both = set(self.animal_categories) & set(self.object_categories)
        if both:
            raise ValueError(f"vision categories are both animal and object: {sorted(both)}")
        return self

    @model_validator(mode="after")
    def _full_frame_within_track_life(self) -> VisionConfig:
        if self.object_crop.full_interval_s >= self.object_lost_s:
            raise ValueError(
                "vision.object_crop.full_interval_s must stay below vision.object_lost_s, or "
                "tracks away from people expire between two full-frame runs"
            )
        return self

    @model_validator(mode="after")
    def _object_scores_ordered(self) -> VisionConfig:
        if self.object_low_score > self.object_score_min:
            raise ValueError("vision.object_low_score must not exceed vision.object_score_min")
        return self

    @model_validator(mode="after")
    def _association_below_rebirth(self) -> VisionConfig:
        gate = max(self.tracker.match_distance_heights, self.tracker.low_match_distance_heights)
        if gate >= self.rebirth_distance_heights:
            raise ValueError(
                "vision.tracker distance gates must stay below vision.rebirth_distance_heights, "
                "or an overlapped rebirth could never be counted"
            )
        return self


# --------------------------------------------------------------------------- world (SPEC 5A)


class WorldHalfLife(Strict):
    person: float = param(120.0, "Confidence half-life of a person entry", unit="s", ge=1, le=86400)
    animal: float = param(
        300.0, "Confidence half-life of an animal entry", unit="s", ge=1, le=86400
    )
    object: float = param(
        1800.0, "Confidence half-life of an object entry", unit="s", ge=1, le=86400
    )


class WorldScanConfig(Strict):
    idle_interval_s: float = param(
        120.0,
        "Idle time before the robot looks around (before the energy trait)",
        unit="s",
        ge=5,
        le=3600,
    )
    jitter_s: float = param(30.0, "Random +- offset on the idle interval", unit="s", ge=0, le=1800)
    target_lost_delay_s: float = param(
        8.0,
        "Time after the person target (or speaker hint) is lost before the robot looks around, "
        "instead of the full idle interval (before the energy trait)",
        unit="s",
        ge=1,
        le=600,
    )
    target_lost_jitter_s: float = param(
        3.0, "Random +- offset on the target-lost delay", unit="s", ge=0, le=300
    )
    dwell_s: float = param(1.0, "Pause at each sweep waypoint", unit="s", ge=0.1, le=30)
    overlap_deg: float = param(
        15.0, "Overlap between the views of neighbouring waypoints", unit="deg", ge=0, le=60
    )
    speed_dps: float = param(
        40.0, "Sweep speed between waypoints, before the safety limiter", unit="deg/s", ge=5, le=360
    )
    min_amplitude: float = param(
        0.3, "Smallest share of the full circle a sweep covers (low energy)", ge=0.1, le=1
    )
    arrive_tol_deg: float = param(
        4.0,
        "A waypoint counts as reached within this distance of the pose",
        unit="deg",
        ge=0.5,
        le=30,
    )
    waypoint_timeout_s: float = param(
        10.0, "Give up on a waypoint the pose does not reach in this time", unit="s", ge=1, le=120
    )
    min_step_ratio: float = param(
        0.5,
        "Smallest waypoint spacing as a share of the camera's field of view",
        ge=0.1,
        le=1,
    )
    command_ttl_s: float = param(
        0.25, "Lifetime of a scan command if it is not renewed", unit="s", ge=0.05, le=2
    )
    glance_hold_s: float = param(
        1.0, "How long a glance holds its bearing", unit="s", ge=0.1, le=10
    )
    glance_cooldown_s: float = param(8.0, "Minimum time between glances", unit="s", ge=0, le=600)
    glance_max_age_s: float = param(
        2.0, "An unexplained bearing older than this is not glanced at", unit="s", ge=0.1, le=60
    )
    doa_poll_hz: float = param(
        5.0, "Sound direction read rate", unit="Hz", ge=0.5, le=50, restart=True
    )
    doa_confidence: float = param(
        0.5, "Confidence of a sound direction observation", ge=0, le=1, restart=True
    )
    alone_after_s: float = param(
        120.0,
        "With no face in view and no sound for this long the robot is alone and holds still: no "
        "sweeps, no glances; breathing and reflexes go on. A face or a sound ends it at once. "
        "Never shorter than circadian.presence_periods face-detection periods",
        unit="s",
        ge=10,
        le=3600,
    )

    @model_validator(mode="after")
    def _jitter_inside_interval(self) -> WorldScanConfig:
        if self.jitter_s >= self.idle_interval_s:
            raise ValueError("jitter_s must be smaller than idle_interval_s")
        if self.target_lost_jitter_s > self.target_lost_delay_s:
            raise ValueError("target_lost_jitter_s must not exceed target_lost_delay_s")
        return self


CATALOGUE_BODY_SLACK = 1024


class WorldAutoenrollConfig(Strict):
    enabled: bool = param(
        True,
        "Auto-enroll recurring unknown animals and objects (SPEC 5A); turning it on again "
        "needs a restart, turning it off deletes the collected candidates",
    )
    kinds: list[Literal["animal", "object"]] = param(
        ["animal", "object"],
        "Kinds that may be auto-enrolled; people never are. The recognition spike advises "
        "animals only (objects separate poorly)",
    )
    min_days: int = param(3, "Distinct days a cluster must be seen on", ge=1, le=60, advanced=True)
    min_sightings: int = param(
        5, "Sightings a cluster needs before it is enrolled", ge=1, le=500, advanced=True
    )
    max_spread: float = param(
        0.25,
        "Cosine distance to the cluster centroid, max over members (DINOv2-S scale)",
        ge=0.01,
        le=1,
        conservative="lower",
        advanced=True,
    )
    join_radius: float = param(
        0.125,
        "Cosine distance from a candidate cluster's centroid within which a sighting joins it; "
        "tighter than max_spread so two look-alikes stay apart",
        ge=0.01,
        le=1,
        conservative="lower",
        advanced=True,
    )
    known_match_threshold: float = param(
        0.875,
        "Cosine similarity to an enrolled animal or object that attaches its identity; keep it "
        "at or above 1 - join_radius, or a look-alike is taken for the enrolled one",
        ge=0.1,
        le=1,
        advanced=True,
    )
    sighting_min_interval_s: float = param(
        300.0,
        "At most one sighting per world entry in this time",
        unit="s",
        ge=1,
        le=86400,
        advanced=True,
    )
    max_clusters: int = param(
        200,
        "Candidate clusters kept; the least recently updated go first",
        ge=1,
        le=5000,
        advanced=True,
    )
    max_members: int = param(
        30,
        "Embeddings kept per candidate cluster (oldest dropped)",
        ge=2,
        le=200,
        advanced=True,
    )
    retention_days: int = param(
        30,
        "A candidate cluster not seen for this long is deleted",
        unit="d",
        ge=1,
        le=365,
        advanced=True,
    )
    persist_interval_s: float = param(
        60.0,
        "Longest time changed candidates stay unwritten",
        unit="s",
        ge=1,
        le=3600,
        advanced=True,
    )
    max_tracked_entries: int = param(
        512,
        "World entries remembered for the sighting throttle",
        ge=8,
        le=10000,
        advanced=True,
    )

    @model_validator(mode="after")
    def _consistent(self) -> WorldAutoenrollConfig:
        if self.join_radius > self.max_spread:
            raise ValueError("join_radius must not exceed max_spread")
        if self.min_sightings > self.max_members:
            raise ValueError(
                "min_sightings must not exceed max_members (sightings are counted "
                "from the retained members)"
            )
        return self


class WorldConfig(Strict):
    camera_fov_h_deg: float = param(
        78.0,
        "Horizontal field of view of the main camera",
        unit="deg",
        ge=10,
        le=360,
        advanced=True,
    )
    camera_fov_v_deg: float = param(
        58.0,
        "Vertical field of view of the main camera",
        unit="deg",
        ge=10,
        le=180,
        advanced=True,
    )
    match_gate_deg: float = param(
        15.0,
        "Angular gate for matching an observation to an entry",
        unit="deg",
        ge=0.5,
        le=90,
        advanced=True,
    )
    facing_history_s: float = param(
        20.0,
        "A person's head yaw readings (voice.facing) are kept this long, so the voice listener "
        "finds the one at an utterance's time even when it runs behind real time (16 s seen on "
        "the robot, 2026-10-30); a listener further behind finds none",
        unit="s",
        ge=1,
        le=120,
        advanced=True,
    )
    tie_tolerance_deg: float = param(
        3.0,
        "Candidates this close to the nearest in angle are ranked by appearance",
        unit="deg",
        ge=0,
        le=90,
        advanced=True,
    )
    range_gate_m: float = param(
        0.5,
        "Range gate, used when both have a distance",
        unit="m",
        ge=0.01,
        le=10,
        advanced=True,
    )
    half_life_s: WorldHalfLife = param({}, "Confidence half-life per kind", advanced=True)
    out_of_view_decay_factor: float = param(
        0.2,
        "Decay rate multiplier for entries outside the sensors' view",
        ge=0.01,
        le=1,
        advanced=True,
    )
    forget_confidence: float = param(
        0.1,
        "Entries below this confidence are removed",
        ge=0.01,
        le=1,
        advanced=True,
    )
    moved_threshold_deg: float = param(
        10.0,
        "Angular shift that publishes world.entity_moved",
        unit="deg",
        ge=0.5,
        le=90,
        advanced=True,
    )
    initial_confidence: float = param(
        0.5,
        "Confidence of a new entry, times the observation confidence",
        ge=0,
        le=1,
        advanced=True,
    )
    confidence_gain: float = param(
        0.3,
        "Share of the missing confidence gained per matching observation",
        ge=0,
        le=1,
        advanced=True,
    )
    position_blend: float = param(
        0.5,
        "Weight of a new observation when updating an entry's position",
        ge=0,
        le=1,
        advanced=True,
    )
    initial_uncertainty_deg: float = param(
        5.0,
        "Angular uncertainty of a new entry",
        unit="deg",
        ge=0,
        le=90,
        advanced=True,
    )
    min_uncertainty_deg: float = param(
        2.0,
        "Floor of an entry's angular uncertainty",
        unit="deg",
        ge=0,
        le=90,
        advanced=True,
    )
    bearing_only_gain_factor: float = param(
        0.3,
        "Share of the confidence gain a bearing-only observation (sound) gets; it does not "
        "mark an entry in view",
        ge=0,
        le=1,
        advanced=True,
    )
    scan: WorldScanConfig = param({}, "Looking around (SPEC 5A, Scanning)", advanced=True)
    autoenroll: WorldAutoenrollConfig = param({}, "Auto-enrollment (SPEC 5A)")

    @model_validator(mode="after")
    def _uncertainty_order(self) -> WorldConfig:
        if self.initial_uncertainty_deg < self.min_uncertainty_deg:
            raise ValueError("initial_uncertainty_deg must be >= min_uncertainty_deg")
        return self


# --------------------------------------------------------------------------- voice (SPEC 8)


class Prosody(Strict):
    rate: float = param(0.0, "Speech rate delta (additive to 1.0)", ge=-1, le=1)
    pitch_st: float = param(0.0, "Pitch delta", unit="semitones", ge=-12, le=12, advanced=True)
    volume_db: float = param(0.0, "Volume delta", unit="dB", ge=-24, le=12)
    variability: float = param(0.0, "Variability delta", ge=-1, le=1, advanced=True)
    pause_scale: float = param(1.0, "Pause length multiplier", ge=0.2, le=4, advanced=True)
    instructions: str = param(
        "", "Delivery instructions for instructable remote TTS", advanced=True
    )
    sounds: list[str] = param([], "Non-verbal sounds allowed in this mood", advanced=True)


class VoiceBase(Strict):
    rate: float = param(1.0, "Base speech rate", ge=0.5, le=1.5)
    pitch_st: float = param(0.0, "Base pitch", unit="semitones", ge=-6, le=6, advanced=True)
    volume_db: float = param(0.0, "Base volume", unit="dB", ge=-24, le=6)
    variability: float = param(
        0.6, "Base variability (maps to Piper noise scales)", ge=0, le=1, advanced=True
    )


class VoiceLimits(Strict):
    rate: tuple[float, float] = param((0.7, 1.3), "Allowed speech rate range")
    pitch_st: tuple[float, float] = param((-4.0, 4.0), "Allowed pitch range")
    volume_db: tuple[float, float] = param((-12.0, 3.0), "Allowed volume range")
    variability: tuple[float, float] = param((0.0, 1.0), "Allowed variability range")


class VoiceVariation(Strict):
    """Within one reply each sentence gets its own rate and pitch offset, drawn from the reply's
    seed and the sentence's index (deterministic, bounded), so a long answer is not monotone."""

    rate: float = param(
        0.05, "Largest rate offset of one sentence, times the expressivity", ge=0, le=0.3
    )
    pitch_st: float = param(
        0.8,
        "Largest pitch offset of one sentence, times the expressivity",
        unit="semitones", ge=0, le=3,
    )  # fmt: skip
    question_pitch_st: float = param(
        1.0,
        "Pitch raise of a sentence that ends in a question mark, times the expressivity (the "
        "DSP pitch shift moves the whole sentence, not only its end)",
        unit="semitones", ge=0, le=4,
    )  # fmt: skip


class VadConfig(Strict):
    threshold: float = param(
        0.5, "Speech probability at or above which a frame counts as speech", ge=0.05, le=0.95
    )
    watch_prob: float = param(
        0.2,
        "Report only: a burst of frames at or above this probability is recorded with its peak "
        "and its longest run above threshold, started or not, so the threshold can be tuned "
        "from a real run. A value above threshold watches from threshold",
        ge=0.01,
        le=0.95,
        restart=True,
    )
    watch_window: int = param(
        500, "Report only: bursts kept for the report", ge=10, le=10000, restart=True
    )
    off_margin: float = param(
        0.15,
        "Hysteresis: once speaking, a frame still counts as speech down to threshold minus this "
        "(at least 0.01), so a dip inside a word does not start the end-silence timer",
        ge=0,
        le=0.5,
    )
    min_speech_ms: float = param(
        200.0,
        "Continuous speech needed before speech_start fires; shorter bursts (clicks, coughs) "
        "are ignored. Rounded up to whole VAD frames",
        unit="ms",
        ge=32,
        le=1000,
    )
    end_silence_ms: float = param(
        500.0,
        "Silence after the last speech frame that ends the utterance. It is the first term of "
        "the end-of-speech to first-audio budget (SPEC 13: 1.5 s typical, 2.0 s limit, measured "
        "from the last speech frame): 500 ms leaves about 1.0 s for ASR final, LLM first "
        "sentence and TTS first chunk, and 2.0 s at the limit. Higher values wait for slower "
        "speakers, such as children, at the cost of latency. Rounded up to whole VAD frames",
        unit="ms",
        ge=100,
        le=3000,
    )
    pre_roll_ms: float = param(
        300.0,
        "Audio kept from before the detected start and handed to the consumer, so the first "
        "syllable is not cut. Rounded up to whole VAD frames",
        unit="ms",
        ge=0,
        le=2000,
    )
    max_utterance_s: float = param(
        20.0,
        "An utterance is cut after this long even if speech continues (bounds RAM and ASR "
        "work); speech that continues starts a new utterance",
        unit="s",
        ge=1,
        le=120,
    )
    threads: int = param(1, "ONNX Runtime threads for the Silero model", ge=1, le=4, restart=True)


class AsrConfig(Strict):
    models: dict[str, str] = param(
        {"it": "vosk-small-it", "en": "vosk-small-en"},
        "Vosk model per ASR language, by name in the voice model manifest. The language of an "
        "utterance is the speaker's registry preference (`preferences.language` of the person "
        "record the robot is attending to) when a model exists for it, else "
        "`conversation.language`, else the first language listed here. All models are loaded "
        "when the voice pipeline starts",
        restart=True,
    )


class KeywordSet(Strict):
    stop: list[str] = param([], "Phrases that mean stop (what you are doing)", advanced=True)
    yes: list[str] = param(
        [],
        "Phrases that mean yes: the robot nods (voice.fastpath.answer_window_s says when it does "
        "not). Accents are ignored, so Italian `sì` would also match the pronoun `si` "
        "(`si chiama Luca`) and is not in the defaults",
        advanced=True,
    )
    no: list[str] = param([], "Phrases that mean no: the robot shakes its head", advanced=True)
    greeting: list[str] = param([], "Greeting phrases", advanced=True)
    media: list[str] = param(
        [],
        "Words that name the robot's music (`musica`, `radio`): with a stop phrase or a "
        "media_stop verb in the server's words of a wake over the radio they stop it even when "
        "the name is not confirmed (tools.radio.stop_without_name). Whole words, no stemming: "
        "list the inflections you want. Only the utterance's language's list counts; a "
        "language overridden without it has none, so the stop without the name is off there",
        advanced=True,
    )
    media_stop: list[str] = param(
        [],
        "Verbs that stop the robot's music (`spegni`, `stoppa`, `turn off`), on top of the stop "
        "phrases, for the stop without the name over the radio "
        "(tools.radio.stop_without_name): only with a media word. Not a keyword of their own "
        "(no event, not in the grammar pass). Whole words, no stemming: list the inflections "
        "you want. Only the utterance's language's list counts; a language overridden "
        "without it falls back to its stop phrases",
        advanced=True,
    )
    wake_phrases: list[str] = param(
        [],
        "Phrases that wake the robot when they occur anywhere in the final text. Use words the "
        "recognizer's vocabulary has: a robot's own name can be out of vocabulary in the small "
        "Vosk models, so the default phrases are built from common words (`ehi robot`, "
        "`hey robot`)",
    )
    name_aliases: list[str] = param(
        [],
        "Spellings the recognizer produces for the robot's own name (`voice.default_name`) in this "
        "language, supplied by the robot manifest (SPEC 4A); none in the core defaults. They "
        "apply only when the robot has no name or its name starts with the first word of "
        "`voice.default_name`; a robot renamed to something else ignores them. They emit "
        "speech.name_called and count as the wake word when they open the final text (alone or "
        "after one `name_lead_ins` phrase or greeting) or in a short final text "
        "(voice.fastpath.alias_wake_max_words), because an alias can be a real word",
    )
    name_wake_templates: list[str] = param(
        [],
        "Wake phrases built around the robot's name, each with exactly one `{name}` placeholder "
        "(`ciao {name}`), rendered with the robot's name (`voice.wake_word`, or the one the "
        "platform reports) and with each of `voice.extra_names`, for a name whose words are all "
        "in this language's recognizer vocabulary; a phrase already among `wake_phrases` counts "
        "once. Without such a name only `wake_phrases` wake the robot in this language. A "
        "template word out of that vocabulary (a model without `hey`, say) leaves the "
        "phrase out of the local grammar pass only: the server's transcript still matches it. "
        "The bare name is a name alias too: it wakes when it opens the final text or in a short "
        "final text",
        advanced=True,
    )
    name_lead_ins: list[str] = param(
        [],
        "Words that may come before the robot's name (or one of `voice.extra_names`) when the "
        "name opens the final text (`ok Neve, ...`, `senti Neve, ...`, `hey robot, ...`): the "
        "name then wakes the robot at any length. At "
        "most one of these phrases, or one `greeting`, before the name. Keep articles and common "
        "sentence openers out: `la neve ...` must not wake the robot",
        advanced=True,
    )

    @field_validator("name_wake_templates")
    @classmethod
    def _templates_have_the_name(cls, v: list[str]) -> list[str]:
        for t in v:
            if t.count("{name}") != 1:
                raise ValueError(f"name_wake_templates: {t!r} needs exactly one {{name}}")
        return v


class FastpathConfig(Strict):
    addressed_window_s: float = param(
        15.0,
        "After an utterance that needed the wake word and was addressed, the next utterance that "
        "starts within this long after its last speech is addressed too, without the wake word "
        "(when both speakers are known people they must be the same person)",
        unit="s", ge=1, le=600,
    )  # fmt: skip
    window_max_s: float = param(
        120.0,
        "The addressed window never reaches further than this from the wake word that opened "
        "it, however many follow-ups extend it",
        unit="s", ge=1, le=3600,
    )  # fmt: skip
    alias_wake_max_words: int = param(
        4,
        "The robot's name or a name alias that does not open the final text counts as the wake "
        "word only in a final text of at most this many words (opening it, it wakes at any "
        "length)",
        ge=1,
        le=20,
    )
    server_name_max_edits: int = param(
        1,
        "While the robot's radio can be heard, a wake must be confirmed by the realtime route's "
        "transcript (SPEC 8, Radio playback). A word there counts as the robot's name when, "
        "reading i as e and u as o, it differs from the name only by this many inserted or "
        "dropped vowels (a swapped vowel counts two; consonants must match): 1 takes `Nivea` "
        "and `Nieve` for `Neve`, never `nave` or `nove`. 0 = the exact name only. Never used "
        "for the local recognizer",
        unit="vowels", ge=0, le=4, advanced=True,
    )  # fmt: skip
    server_name_min_letters: int = param(
        4,
        "A word of the robot's name shorter than this many letters must be spelled exactly in "
        "the transcript that confirms a wake over the radio (server_name_max_edits does not "
        "apply)",
        unit="letters", ge=1, le=20, advanced=True,
    )  # fmt: skip
    answer_window_s: float = param(
        6.0,
        "A yes or no heard within this long after the robot finished a sentence that ended in a "
        "question mark is the answer to it: no nod or shake (the reply goes to the conversation "
        "as usual; also none while the robot speaks). A later sentence that is not a question ends "
        "the window. 0 = only while the "
        "question is still playing",
        unit="s", ge=0, le=60,
    )  # fmt: skip
    gesture_max_words: int = param(
        3,
        "A yes or no nods or shakes the head only when the final text of an addressed utterance "
        "has at most this many words and holds exactly one of the two (`yes, but...` or "
        "`non è certo` are sentences, not answers); the speech.keyword events are not affected",
        ge=1,
        le=20,
    )
    doa_max_age_ms: float = param(
        1500.0,
        "A sound direction reading older than this does not point the head at the speaker "
        "(voice.direction.doa_max_age_ms is the stricter age for the voice-at-face check)",
        unit="ms", ge=0, le=10000,
    )  # fmt: skip
    loud_db: float = param(
        -18.0,
        "Speech louder than this RMS level (dBFS, over the speech frames of the utterance) emits "
        "speech.loud",
        unit="dB", ge=-60, le=0,
    )  # fmt: skip
    fast_words_per_s: float = param(
        4.5,
        "Speech faster than this emits speech.fast (needs min_words_for_rate words)",
        unit="Hz", ge=1, le=10,
    )  # fmt: skip
    min_words_for_rate: int = param(
        4, "Fewer words than this give no speaking rate (too short to measure)", ge=2, le=50
    )
    frame_ms: float = param(40.0, "Frame length of the prosody analysis", unit="ms", ge=10, le=100)
    active_floor_db: float = param(
        -55.0,
        "Frames quieter than this RMS level (dBFS) are not analysed for pitch",
        unit="dB", ge=-90, le=-20,
    )  # fmt: skip
    pitch_min_hz: float = param(70.0, "Lowest pitch looked for", unit="Hz", ge=40, le=200)
    pitch_max_hz: float = param(400.0, "Highest pitch looked for", unit="Hz", ge=150, le=800)
    voiced_threshold: float = param(
        0.45,
        "Normalised autocorrelation peak needed to call a frame voiced and take its pitch",
        ge=0.1, le=0.95,
    )  # fmt: skip


VOICE_NAME = re.compile(r"[A-Za-z0-9._-]+")


class PiperConfig(Strict):
    """The Piper backend runs as one persistent subprocess per voice (SPEC 8, TTS backends)."""

    python: str = param(
        "",
        "Absolute path of the Piper virtualenv's interpreter (piper-tts is GPL-3.0 and runs in "
        "its own process); empty means piper-venv/bin/python in the app data folder, where the "
        "installer puts it. It is executed, so a change needs the admin PIN",
        restart=True, admin_only=True,
    )  # fmt: skip
    chunk_ms: float = param(
        200.0,
        "Audio the worker sends per message; a cancel abandons what is still unsent",
        unit="ms", ge=20, le=2000, restart=True,
    )  # fmt: skip
    startup_timeout_s: float = param(
        60.0,
        "Time a worker gets to load its voice and report its sample rate",
        unit="s", ge=1, le=600,
    )  # fmt: skip
    request_timeout_s: float = param(
        20.0,
        "Longest wait for the worker's next message while a sentence is synthesised",
        unit="s", ge=0.5, le=120,
    )  # fmt: skip
    restart_backoff_s: tuple[float, float] = param(
        (0.5, 30.0),
        "First and longest wait before a crashed worker is started again (doubles each time)",
    )
    intra_op_threads: int = param(
        2,
        "ONNX Runtime threads the worker uses inside one operator; 0 keeps the runtime default "
        "(one per core). On the CM4, 2 measured the best real-time factor (SPEC 13)",
        ge=0, le=16, restart=True,
    )  # fmt: skip
    inter_op_threads: int = param(
        1,
        "ONNX Runtime threads the worker uses across operators (only used in the runtime's "
        "parallel execution mode, not the default sequential one); 0 keeps the runtime default",
        ge=0, le=16, restart=True,
    )  # fmt: skip

    @field_validator("python")
    @classmethod
    def _absolute_interpreter(cls, v: str) -> str:
        if v and not v.startswith("/"):
            raise ValueError("voice.piper.python must be an absolute path (or empty)")
        return v


class OpenAISpeechConfig(Strict):
    """The remote speech backend follows the LLM routes' rules (SPEC 8, TTS backends)."""

    route: str = param(
        "",
        "Name of the llm_routes entry whose base_url, key and timeouts the speech requests "
        "use; empty disables the backend",
        restart=True,
    )
    model: str = param("gpt-4o-mini-tts", "Speech model sent to /audio/speech", restart=True)
    voice: str = param("marin", "Provider voice name", restart=True)
    instructable: bool = param(
        True,
        "The model takes `instructions` (mood as natural language)",
        restart=True,
        advanced=True,
    )


class BargeInDuckConfig(Strict):
    """Ducking: the robot lowers its voice while barge-in may be hearing the user (SPEC 8)."""

    enabled: bool = param(
        True,
        "A frame that starts counting towards a barge-in cut-off (main or onset path, after the "
        "echo guard) lowers the robot's voice to gain; only the cut-off stops it. Audio already "
        "handed to the robot's player keeps its volume",
    )
    gain: float = param(
        0.25,
        "Amplitude factor of the robot's voice while ducked (0.25 is about -12 dB)",
        ge=0.0, le=1.0,
    )  # fmt: skip
    attack_ms: float = param(
        10.0,
        "Ramp from full gain down to gain, so the step does not click (never 0: a hard step "
        "clicks)",
        unit="ms", ge=1, le=100,
    )  # fmt: skip
    release_ms: float = param(
        64.0,
        "Non-candidate audio after the last candidate frame before the voice comes back; "
        "rounded up to whole VAD frames, so the floor is one frame (512 samples at 16 kHz, "
        "32 ms): anything lower would round up to it anyway",
        unit="ms", ge=32, le=1000,
    )  # fmt: skip
    ramp_ms: float = param(
        50.0,
        "Ramp from gain back up to full gain after a release (never 0: a hard step clicks)",
        unit="ms", ge=1, le=500,
    )  # fmt: skip
    max_episode_s: float = param(
        3.0,
        "Safety cap: a duck episode with no candidate frame for this long releases (with the "
        "ramp) on its own, in case barge-in stops getting frames with an episode open; counted "
        "as capped. Longer than any hesitant phrase that never reaches the cut-off",
        unit="s", ge=0.5, le=30,
    )  # fmt: skip
    confirm_ms: float = param(
        1500.0,
        "With server turns: how long the duck waits for the server's VAD "
        "to confirm the person's speech (input_audio_buffer.speech_started) once a barge-in "
        "opened a stream during the robot's speech. No confirmation by then restores the voice "
        "and ends that stream (a false barge-in). Counted from the local cut-off point. It bounds "
        "the audio that leaves unconfirmed (the robot's ducked voice included), so a change needs "
        "the admin",
        unit="ms", ge=300, le=5000, admin_only=True,
    )  # fmt: skip


class BargeInConfig(Strict):
    enabled: bool = param(
        True,
        "User speech while the robot talks stops its speech and cancels the answer in flight "
        "(SPEC 8 stage 8). Off: the robot is deaf to speech while it speaks, except for the "
        "stop keyword when keyword_enabled",
    )
    threshold: float = param(
        0.8,
        "Speech probability a frame needs to count towards a barge-in: stricter than "
        "voice.vad.threshold, because the robot's own voice is speech to the VAD",
        ge=0.05, le=0.99, advanced=True,
    )  # fmt: skip
    min_speech_ms: float = param(
        96.0,
        "Continuous user speech needed before the robot is cut off. The onset-to-stop latency "
        "(SPEC 13) adds this plus up to one microphone chunk to sustain_ms; rounded up "
        "to whole VAD frames",
        unit="ms", ge=32, le=150, advanced=True,
    )  # fmt: skip
    sustain_ms: float = param(
        1000.0,
        "How long the person must keep talking, from the speech onset, before the robot is cut "
        "off; until then its voice only ducks, so a short phrase does not end the answer. The "
        "stop keyword does not wait. 0: cut off at min_speech_ms",
        unit="ms", ge=0, le=5000, advanced=True,
    )  # fmt: skip
    sustain_gap_ms: float = param(
        300.0,
        "A pause of this length ends the hold of sustain_ms and the answer plays on at full gain",
        unit="ms", ge=32, le=2000, advanced=True,
    )  # fmt: skip
    onset_enabled: bool = param(
        True,
        "Second, faster path to a barge-in for words that start with a fricative (English "
        '"stop": a 130 ms /s/ that the VAD scores at 0.4 to 0.7 until the vowel): a run of '
        "frames that are fricative-like (mostly high-frequency energy) and scored at or above "
        "onset_threshold, or at or above threshold, lasting onset_min_speech_ms cuts the robot "
        "off without waiting for threshold. Counted from the first sound, so SPEC 13 (200 ms) "
        "holds for every language",
        advanced=True,
    )
    onset_threshold: float = param(
        0.4,
        "Speech probability a frame needs to count towards the onset path (at most threshold). "
        "Measured on the M3 clips: the /s/ of English \"stop\" scores 0.35 to 0.9; clicks, "
        "coughs, claps and white noise score under 0.25",
        ge=0.05, le=0.99, advanced=True,
    )  # fmt: skip
    onset_hf_cutoff_hz: float = param(
        2000.0,
        "Frequency above which energy counts as high-frequency for the onset path's "
        "fricative test",
        unit="Hz", ge=500, le=7000, advanced=True,
    )  # fmt: skip
    onset_hf_min_ratio: float = param(
        0.7,
        "Share of a frame's energy above onset_hf_cutoff_hz that a frame scored between "
        "onset_threshold and threshold needs to count on the onset path: /s/ reads 0.84 to "
        "1.0, voiced speech 0 to 0.1. Keeps quiet voiced sounds on the stricter path",
        ge=0.0, le=1.0, advanced=True,
    )  # fmt: skip
    onset_min_level_db: float = param(
        -46.0,
        "Level (RMS, dBFS) a frame scored between onset_threshold and threshold needs on the "
        "onset path: the echo of the robot's own \"s\" at a low echo gain sits near the "
        "microphone noise floor, where no correlation can tell it from a user. A user's /s/ "
        "reads -40 to -29 dBFS",
        unit="dB", ge=-80, le=-20, advanced=True,
    )  # fmt: skip
    onset_min_speech_ms: float = param(
        64.0,
        "Continuous onset-path frames needed before the cut; rounded up to whole VAD frames. The "
        "stop follows within one microphone chunk of this. Like min_speech_ms it adds directly to "
        "the onset-to-stop latency: keep it at or below min_speech_ms, or the onset path is "
        "never the faster one",
        unit="ms", ge=32, le=150, advanced=True,
    )  # fmt: skip
    onset_echo_corr_max: float = param(
        0.4,
        "Echo guard of the onset path (at most echo_corr_max): stricter because a frame the VAD "
        "scores under threshold is weaker evidence than one it scores over it. A fricative-like "
        "frame must pass it in the full band and in the band above onset_hf_cutoff_hz, where "
        "its evidence is and the robot's low-frequency voice does not hide a user's /s/",
        ge=0.1, le=1.0, advanced=True,
    )  # fmt: skip
    echo_corr_max: float = param(
        0.6,
        "Residual-echo guard for robots without hardware AEC: a stretch of microphone audio "
        "whose normalised cross-correlation with what the speaker played (best lag within "
        "echo_max_lag_ms) is above this is the robot's own voice, not a barge-in. User speech "
        "mixed with echo correlates less the louder it is: it must carry roughly "
        "(1/corr^2 - 1) times the echo's power to get through. 1 turns the guard off",
        ge=0.1, le=1.0, advanced=True,
    )  # fmt: skip
    echo_max_lag_ms: float = param(
        300.0,
        "How far back in what was played the echo check looks for a match (speaker to microphone "
        "delay, room and device latency)",
        unit="ms", ge=0, le=1000, advanced=True,
    )  # fmt: skip
    echo_window_ms: float = param(
        128.0,
        "Length of microphone audio each echo check compares with the played reference",
        unit="ms", ge=32, le=1000, advanced=True,
    )  # fmt: skip
    echo_reference_s: float = param(
        2.0,
        "How much of the played audio the speaker keeps for the echo check (at least "
        "echo_max_lag_ms plus echo_window_ms)",
        unit="s", ge=0.5, le=10, restart=True, advanced=True,
    )  # fmt: skip
    pre_roll_ms: float = param(
        64.0,
        "Audio from before the detected onset handed to the listener with the barge-in, so the "
        "first syllable is not lost. Kept short: before the onset the robot's own voice is "
        "still in the microphone",
        unit="ms", ge=0, le=500, advanced=True,
    )  # fmt: skip
    keyword_enabled: bool = param(
        True,
        "While the robot speaks, run the stop keywords (voice.keywords.<language>.stop) on a "
        "recognizer fed with candidate speech frames, so stop is heard even when the barge-in "
        "threshold is not met (SPEC 7A: the stop keyword is always active)",
        advanced=True,
    )
    keyword_threshold: float = param(
        0.5, "Speech probability a frame needs to be fed to the keyword recognizer",
        ge=0.05, le=0.99, advanced=True,
    )  # fmt: skip
    keyword_echo_corr_max: float = param(
        0.8,
        "Echo guard of the keyword path: looser than echo_corr_max so a quiet or mixed stop is "
        "heard, strict enough that the robot saying a stop word does not stop itself",
        ge=0.1, le=1.0, advanced=True,
    )  # fmt: skip
    keyword_window_s: float = param(
        2.0,
        "The keyword recognizer listens at most this long after the first candidate frame",
        unit="s", ge=0.2, le=10, advanced=True,
    )  # fmt: skip
    keyword_hold_ms: float = param(
        400.0,
        "The keyword recognizer stops after this much audio without a candidate frame",
        unit="ms", ge=64, le=2000, advanced=True,
    )  # fmt: skip
    recent_triggers: int = param(
        20,
        "Report only (SPEC 12A): how many recent barge-in trigger records the debug report keeps "
        "(bargein.recent: path, outcome, levels, echo, motion at the trigger; numbers and short "
        "labels only)",
        ge=1, le=200, advanced=True,
    )  # fmt: skip
    moving_min_speed_dps: float = param(
        5.0,
        "Report only (SPEC 12A): a trigger record marks the robot as moving when moving_group "
        "turned at least this fast at the first candidate frame (measured when two fresh poses "
        "are known, else commanded), or when it yielded to external control",
        unit="deg/s", ge=0.1, le=720, advanced=True,
    )  # fmt: skip
    moving_group: str | None = param(
        "head",
        "Report only (SPEC 12A): the manifest pose group whose speed decides a trigger record's "
        "moving (the one that carries the microphones and turns toward faces); null: the "
        "fastest group",
        advanced=True,
    )
    duck: BargeInDuckConfig = param(
        {},
        "Ducking: a lower voice while a barge-in is a candidate, not yet confirmed",
        advanced=True,
    )

    @model_validator(mode="after")
    def _onset_is_not_stricter_than_the_main_path(self) -> BargeInConfig:
        if self.onset_threshold > self.threshold:
            raise ValueError("barge_in.onset_threshold must not exceed threshold")
        if self.onset_echo_corr_max > self.echo_corr_max:
            raise ValueError("barge_in.onset_echo_corr_max must not exceed echo_corr_max")
        return self

    @model_validator(mode="after")
    def _reference_covers_the_check(self) -> BargeInConfig:
        need = (self.echo_max_lag_ms + self.echo_window_ms) / 1000.0
        if self.echo_reference_s < need:
            raise ValueError(
                "barge_in.echo_reference_s must cover echo_max_lag_ms + echo_window_ms"
            )
        return self


class GrammarConfig(Strict):
    """The grammar pass of wake and keyword spotting (SPEC 8 stage 3)."""

    enabled: bool = param(
        True,
        "At the end of each utterance, decode its audio a second time with a recognizer limited "
        "to a grammar: the voice.keywords phrases of its language (wake phrases, name templates "
        "rendered with the robot's name, the name and its aliases, stop, yes, no, greetings), the "
        "words of the free-text result as competitors, and the unknown-word filler. A phrase "
        "it hears confidently counts like one found in the final text (it only adds: the "
        "free-text match stays). Phrases with a word missing from the recognizer vocabulary are "
        "left out and counted in the debug report",
    )
    wake_min_word_conf: float = param(
        0.9,
        "A wake phrase, the robot's name or a name alias heard by the grammar pass counts only "
        "when every one of its words has at least this recognizer confidence",
        ge=0, le=1, advanced=True,
    )  # fmt: skip
    keyword_min_word_conf: float = param(
        0.9,
        "A stop, yes, no or greeting phrase heard by the grammar pass counts only when every one "
        "of its words has at least this recognizer confidence",
        ge=0, le=1, advanced=True,
    )  # fmt: skip
    rescue_wake: bool = param(
        True,
        "Let the grammar pass add a wake phrase, the robot's name or a name alias the free text "
        "missed. Only when the free text holds none of the phrase's words (it lost them, rather "
        "than heard them next to another word: `i robot` is not `ehi robot`) and its words are "
        "adjacent in the audio (max_word_gap_s). Off: the pass adds stop, yes, no and greetings "
        "only",
        advanced=True,
    )
    max_word_gap_s: float = param(
        0.15,
        "Consecutive words of a phrase heard by the grammar pass must be at most this far apart "
        "in the audio (Vosk word timings), so `hello [to the] robot` with the middle words lost "
        "is not `hello robot`",
        unit="s", ge=0, le=2, advanced=True,
    )  # fmt: skip
    name_first_max_start_s: float = param(
        1.5,
        "A name the grammar pass rescues counts as opening the utterance (it then wakes the robot "
        "at any length) only when it starts at most this long after the start of the decoded "
        "audio, which begins with the pre-roll (voice.vad.pre_roll_ms). This leaves room for "
        "one short lead-in word (`ok`, `senti`) and no long pause before the name",
        unit="s", gt=0, le=10, advanced=True,
    )  # fmt: skip
    max_competitor_words: int = param(
        64,
        "Most distinct free-text words added to the grammar as competitors; an utterance with "
        "more gets no grammar pass (counted), since cutting the list would leave part of the "
        "audio to the keywords alone. Without competitors the small Italian model forces "
        "ordinary speech onto the keywords (its unknown-word filler is weak), so an utterance "
        "without a usable free-text word gets no pass either",
        ge=8, le=512, advanced=True,
    )  # fmt: skip
    max_audio_s: float = param(
        8.0,
        "Longest utterance the grammar pass decodes (pre-roll to the last speech frame); a longer "
        "one gets no pass (counted). The pass runs off the listener thread, but the hand-off to "
        "the conversation waits for it (at most handoff_timeout_s), so this bounds the work and "
        "the latency it adds",
        unit="s", ge=1, le=60, advanced=True,
    )  # fmt: skip
    handoff_timeout_s: float = param(
        1.0,
        "Longest the hand-off of an utterance to the conversation waits for its grammar pass, "
        "which runs on its own thread while the listener keeps reading the microphone; past it "
        "the utterance goes on with the keywords of its free text only (counted as a timeout). "
        "Above the slowest pass measured on the CM4 under load (0.76 s, SPEC 13)",
        unit="s", ge=0.1, le=10, advanced=True,
    )  # fmt: skip


class ListenerConfig(Strict):
    """Real-time budget and report of the voice listener (SPEC 8, 13)."""

    budget_share: float = param(
        0.5,
        "Report only: the listener's work per second of audio (voice activity detection, "
        "recognizer, barge-in check, waiting for a grammar pass, the hand-off; wall time on its "
        "thread) should stay below this share of "
        "the audio time, so a loaded CPU still leaves it room to keep up; the debug report "
        "flags a report window over it (over_budget). At 1 or more the microphone queue grows "
        "and audio is dropped (SPEC 13)",
        ge=0.05, le=1,
    )  # fmt: skip
    report_window_s: float = param(
        60.0,
        "Report only: seconds of audio per window of the listener's cost and lag figures in the "
        "debug report (the last full window is shown next to the totals since start)",
        unit="s", ge=5, le=3600,
    )  # fmt: skip


MUSIC_TEMPO_BOUNDS_BPM = (30.0, 300.0)
MUSIC_BANDS_MAX = 8
SECONDS_PER_MINUTE = 60.0


class MusicClassifierConfig(Strict):
    """A pretrained audio classifier that decides whether music plays (SPEC 8, 12A)."""

    enabled: bool = param(
        True,
        "Score the audio the listener hears for music and speech with a small pretrained model",
        restart=True,
    )
    interval_s: float = param(
        2.0,
        "Time between two classifier runs",
        unit="s",
        ge=1,
        le=60,
        restart=True,
        advanced=True,
    )
    threads: int = param(
        1, "CPU threads of the classifier", ge=1, le=4, restart=True, advanced=True
    )
    decides: bool = param(
        True,
        "The classifier decides whether music plays and the beat detector only gives the tempo. "
        "Off, or without the model, the beat detector decides alone",
        advanced=True,
    )
    start_score: float = param(
        0.5,
        "Least music score for a classifier run to count toward starting music",
        ge=0,
        le=1,
        advanced=True,
    )
    keep_score: float = param(
        0.3,
        "Least music score for a classifier run to keep music playing; lower than start_score, "
        "since a confirmed song only needs to stay",
        ge=0,
        le=1,
        advanced=True,
    )
    start_runs: int = param(
        3,
        "Runs of the last window_runs that must reach start_score to start music",
        ge=1,
        le=30,
        advanced=True,
    )
    window_runs: int = param(
        5, "Classifier runs looked at to start music", ge=1, le=30, advanced=True
    )

    @model_validator(mode="after")
    def _consistent(self) -> MusicClassifierConfig:
        if self.start_runs > self.window_runs:
            raise ValueError("music.classifier.start_runs must not exceed window_runs")
        if self.keep_score > self.start_score:
            raise ValueError("music.classifier.keep_score must not exceed start_score")
        return self


class MusicConfig(Strict):
    """Music in the room, from the audio the listener hears (SPEC 8): onset envelope per band,
    tempo by autocorrelation, beat phase by a comb, a confirm and release rule."""

    enabled: bool = param(
        True, "Detect music in the room; while it plays every utterance needs the wake word"
    )
    classifier: MusicClassifierConfig = param(
        {}, "A pretrained audio classifier that decides whether music plays"
    )
    hop_ms: float = param(
        32.0,
        "Length of one analysis hop (one band-energy value per band and hop)",
        unit="ms", ge=8, le=128, advanced=True,
    )  # fmt: skip
    fft_ms: float = param(
        64.0,
        "Length of the analysis window of one hop; longer than hop_ms overlaps the windows, so "
        "a beat that falls between two hops still counts",
        unit="ms", ge=8, le=256, advanced=True,
    )  # fmt: skip
    detrend_s: float = param(
        0.5,
        "The moving average of this length is removed from the onset envelope before the tempo "
        "estimate, so a dense sound keeps only the rises above its own level. 0 removes nothing",
        unit="s", ge=0, le=5, advanced=True,
    )  # fmt: skip
    smooth_radius_hops: int = param(
        1,
        "Hops on each side of a triangular smoothing of the onset envelope, so a beat that "
        "spreads over two hops still lines up. 0 smooths nothing",
        ge=0, le=8, advanced=True,
    )  # fmt: skip
    batch_ms: float = param(
        256.0,
        "Audio collected before its hops are analysed together. Longer costs less CPU (most of "
        "the cost is per analysis call) and delays the music state by at most this. 0 analyses "
        "every chunk",
        unit="ms", ge=0, le=1000, advanced=True,
    )  # fmt: skip
    bands_hz: list[tuple[float, float]] = param(
        [
            (30.0, 60.0),
            (60.0, 120.0),
            (120.0, 230.0),
            (230.0, 460.0),
            (460.0, 900.0),
            (900.0, 1800.0),
            (1800.0, 3500.0),
            (3500.0, 7000.0),
        ],
        "Frequency bands [low, high) whose energy rises make the onset envelope, each counted "
        "alike; the top edge must stay under half the sample rate",
        unit="Hz",
        advanced=True,
    )
    window_s: float = param(
        6.0,
        "Onset envelope kept for the tempo estimate; must hold two periods of the slowest tempo",
        unit="s", ge=1, le=30, advanced=True,
    )  # fmt: skip
    estimate_interval_s: float = param(
        1.0,
        "Time between two tempo estimates",
        unit="s",
        ge=0.1,
        le=10,
        advanced=True,
    )
    min_level_db: float = param(
        -50.0,
        "Least mean level over the last estimate interval for audio to count as heard (below "
        "it a band's energy rises are ignored and no estimate runs)",
        unit="dBFS", ge=-100, le=0, advanced=True,
    )  # fmt: skip
    tempo_bpm: tuple[float, float] = param(
        (60.0, 180.0),
        "Tempo range searched, [min, max] in beats per minute, within 30 to 300",
        unit="bpm",
        advanced=True,
    )
    prior_bpm: tuple[float, float] = param(
        (100.0, 130.0),
        "Preferred tempo range against octave errors, within tempo_bpm: a tempo found at twice "
        "or half a tempo in this range, with that tempo periodic enough on its own, is folded "
        "into it",
        unit="bpm",
        advanced=True,
    )
    min_periodicity: float = param(
        0.5,
        "Least normalised autocorrelation of the onset envelope at the tempo",
        ge=0, le=1, advanced=True,
    )  # fmt: skip
    keep_periodicity: float = param(
        0.3,
        "While music plays, an estimate with at least this normalised autocorrelation keeps it "
        "playing, unless someone is speaking; lower than min_periodicity, since a confirmed song "
        "only needs to stay",
        ge=0, le=1, advanced=True,
    )  # fmt: skip
    min_band_periodicity: float = param(
        0.25,
        "Least normalised autocorrelation of one band's own onset envelope at the tempo for the "
        "band to count as carrying the beat; lower than min_periodicity, since speech or noise in "
        "a band dilutes its beat",
        ge=0, le=1, advanced=True,
    )  # fmt: skip
    tempo_tolerance: float = param(
        0.04,
        "Largest relative change of the tempo between two estimates for it to count as stable",
        ge=0.005, le=0.5, advanced=True,
    )  # fmt: skip
    min_active_share: float = param(
        0.5,
        "Least share of the envelope window whose level was above min_level_db",
        ge=0, le=1, advanced=True,
    )  # fmt: skip
    min_band_onset_share: float = param(
        0.1,
        "Least mean onset strength of a band, as a share of the strongest band's, for the band "
        "to count as carrying the beat: a nearly empty band can look periodic by chance",
        ge=0, le=1, advanced=True,
    )  # fmt: skip
    min_bands_active: int = param(
        4,
        "Least bands that carry the beat on their own; a ticking clock is one narrow band",
        ge=1, le=MUSIC_BANDS_MAX, advanced=True,
    )  # fmt: skip
    confirm_s: float = param(
        3.0,
        "Least time from the start of the evidence (back-dated) to the confirmation; every "
        "estimate since held and the tempo stayed stable",
        unit="s", ge=0.5, le=60, advanced=True,
    )  # fmt: skip
    release_s: float = param(
        8.0,
        "Music ends after this much heard audio with no estimate holding (blind time does not "
        "count), so a quiet bar or a pause between songs keeps it",
        unit="s", ge=0, le=120, advanced=True,
    )  # fmt: skip
    max_gap_s: float = param(
        1.0,
        "A hole in the audio (the robot speaking, a lost stretch) longer than this clears the "
        "onset envelope; state, tempo and phase keep running",
        unit="s", ge=0.05, le=30, advanced=True,
    )  # fmt: skip
    blind_hold_s: float = param(
        30.0,
        "While nothing is heard (the robot speaks) music stays on for at most this long after "
        "the last heard audio",
        unit="s", ge=0, le=600, advanced=True,
    )  # fmt: skip
    history_s: float = param(
        60.0,
        "Music intervals kept to answer whether music played during an utterance",
        unit="s", ge=5, le=3600, advanced=True,
    )  # fmt: skip
    beats_per_bar: int = param(
        4, "Beats in one bar, for the dance's bar grid", ge=1, le=16, advanced=True
    )

    @field_validator("bands_hz", mode="after")
    @classmethod
    def _bands(cls, value: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if not value or len(value) > MUSIC_BANDS_MAX:
            raise ValueError(f"music.bands_hz needs 1 to {MUSIC_BANDS_MAX} bands")
        for lo, hi in value:
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0 or lo >= hi:
                raise ValueError("each music band is [low, high) with 0 <= low < high, finite")
        return value

    @field_validator("tempo_bpm", "prior_bpm", mode="after")
    @classmethod
    def _tempo_range(cls, value: tuple[float, float]) -> tuple[float, float]:
        low, high = MUSIC_TEMPO_BOUNDS_BPM
        lo, hi = value
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
            raise ValueError("a tempo range is [min, max] with min < max, finite")
        if lo < low or hi > high:
            raise ValueError(f"a tempo range must lie within [{low}, {high}] bpm")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> MusicConfig:
        if self.fft_ms < self.hop_ms:
            raise ValueError("music.fft_ms must not be shorter than music.hop_ms")
        if self.min_bands_active > len(self.bands_hz):
            raise ValueError("music.min_bands_active must not exceed the number of bands")
        if self.prior_bpm[0] < self.tempo_bpm[0] or self.prior_bpm[1] > self.tempo_bpm[1]:
            raise ValueError("music.prior_bpm must lie within music.tempo_bpm")
        slowest_period_s = SECONDS_PER_MINUTE / self.tempo_bpm[0]
        if self.window_s < 2 * slowest_period_s:
            raise ValueError("music.window_s must hold two periods of the slowest tempo")
        return self


class VoiceDirectionConfig(Strict):
    """Voice-at-face gate: without the wake word, answer only a voice that comes from a visible
    face (SPEC 8 stage 2, 5A)."""

    enabled: bool = param(
        True,
        "An utterance that would be addressed without the wake word (policy never, an enrolled "
        "person in view, or a follow-up in the open window) is addressed only when its sound "
        "direction matched a visible face during the utterance; otherwise it needs the wake "
        "word. An utterance with the wake word always passes. Off: no check (music and TV in "
        "the room can be answered)",
    )
    tolerance_deg: float = param(
        25.0,
        "A sound direction reading matches a face when it is at most this far from the face's "
        "azimuth (both in the robot base frame, head turn compensated). Covers the microphone "
        "array's direction error and the face position's own error, with margin to sound "
        "coming from 60 deg off any face",
        unit="deg", ge=1, le=90, advanced=True,
    )  # fmt: skip
    min_match_share: float = param(
        0.5,
        "Share of the utterance's sound direction readings that must match a face. Every reading "
        "counts, however few: a reading off every face is evidence against the utterance",
        ge=0, le=1, advanced=True,
    )  # fmt: skip
    min_doa_readings: int = param(
        1,
        "Fewest sound direction readings the utterance needs to be judged on them; with fewer, "
        "the check runs degraded (degraded_rule) and is counted by reason",
        ge=1, le=100, advanced=True,
    )  # fmt: skip
    doa_max_age_ms: float = param(
        500.0,
        "A sound direction reading further than this from the audio sample's time does not count "
        "for the check (a robot's source may read only a few times a second, and only while its "
        "own detector hears speech). Stricter than voice.fastpath.doa_max_age_ms, which only "
        "turns the head",
        unit="ms", ge=0, le=5000, advanced=True,
    )  # fmt: skip
    face_max_age_s: float | None = param(
        None,
        "A person counts as visible when the camera saw them (the vision source reports faces) "
        "at most this long before the audio sample. Empty: follow attention.stale_s, the age the "
        "wake-word policy uses for 'in view', so the two never disagree (face detection runs "
        "slower under load, at night and while the robot speaks)",
        unit="s", ge=0, le=10, advanced=True,
    )  # fmt: skip
    degraded_rule: Literal["auto", "engaged", "reject"] = param(
        "auto",
        "Without enough sound direction readings: engaged = addressed when attention is on a "
        "visible person for degraded_engaged_share of the samples; reject = the wake word is "
        "needed; auto = reject when the robot measures sound direction and gave none (its "
        "detector did not take the sound for speech: music, TV, or a quiet voice, which then "
        "repeats with the wake word), engaged when the robot has no sound direction or muted "
        "it itself (its own voice and echo, a barge-in)",
        advanced=True,
    )
    degraded_engaged_share: float = param(
        0.5,
        "Degraded, engaged rule: share of the utterance's samples during which attention must be "
        "on a visible person",
        ge=0, le=1, advanced=True,
    )  # fmt: skip


class VoiceFacingConfig(Strict):
    """Facing check: without the wake word, answer only a face that looks at the robot (SPEC 8
    stage 2). Part of the voice-at-face check (voice.direction), off when that is off."""

    enabled: bool = param(
        False,
        "An utterance that would be addressed without the wake word is addressed only when the "
        "face its voice came from (or, degraded, the face attention is on) looked at the robot "
        "for min_share of its samples; otherwise it needs the wake word. A person watching a "
        "screen near the robot looks at the screen, not at the robot. Needs voice.direction "
        "(on with it off is rejected). Off: the voice-at-face check alone. Library default off; "
        "the installer's --cloud-voice profile turns it on",
    )
    max_yaw_deg: float = param(
        30.0,
        "A face looks at the robot when its head yaw (from the face detector's landmarks, "
        "relative to the line to the camera) is at most this. On the robot (2026-11-02, owner "
        "40 cm away, a video playing) the owner looking at the robot read about 17 to 23 deg "
        "and the owner watching the video 47 to 73 deg; at 20 the owner was rejected too. The "
        "estimate is rough (one head shape for every face): lower values reject the owner, "
        "higher ones let a watched screen through",
        unit="deg", ge=1, le=90, advanced=True,
    )  # fmt: skip
    min_share: float = param(
        0.5,
        "Share of the utterance's samples with a head yaw for the checked face (yaw_max_age_ms) "
        "in which it must look at the robot",
        ge=0, le=1, advanced=True,
    )  # fmt: skip
    yaw_max_age_ms: float = param(
        1000.0,
        "A sample takes the checked face's head yaw measured nearest its time, at most this far "
        "from it on either side (the world keeps world.facing_history_s of them per person). "
        "At the default vision.rates face detection runs at 4 Hz while the robot speaks or "
        "listens, so this spans several detections. No yaw in any sample: the utterance is "
        "rejected (a visible face with no yaw is not one looking at the robot)",
        unit="ms", ge=0, le=10000, advanced=True,
    )  # fmt: skip
    cpu_max_percent: float = param(
        90.0,
        "When the whole CPU stays busier than this for cpu_hold_s, face detection runs late and "
        "the yaw is not trusted (counted cpu_high): a voice heard at a face is decided by the "
        "voice-at-face check alone, and a degraded one (muted, no_source) is rejected",
        unit="%", ge=1, le=100, advanced=True,
    )  # fmt: skip
    cpu_hold_s: float = param(
        10.0,
        "How long the CPU must stay above cpu_max_percent before cpu_high; one sample at or "
        "below it ends it, and so does a gap longer than this between two samples (the stretch "
        "restarts at the later one)",
        unit="s", ge=0, le=600, advanced=True,
    )  # fmt: skip
    cpu_sample_s: float = param(
        1.0,
        "Shortest time between two CPU usage samples, taken only while an utterance is heard; a "
        "sample covers the whole time since the previous one",
        unit="s", ge=0.1, le=60, advanced=True,
    )  # fmt: skip
    report_checks: int = param(
        10,
        "How many of the latest facing checks the debug report keeps with their numbers (the "
        "face used, its yaw and eye span, the sound bearing, the head and body yaw); counts "
        "and the yaw summary are kept regardless",
        ge=1, le=64, advanced=True,
    )  # fmt: skip


# ------------------------------------------------------------------- realtime route (SPEC 8)


TONE_LABELS_MAX = 12  # voice.realtime_route.tone_labels: the note_tone enum stays short
TONE_LABEL_MAX_CHARS = 24
TONE_LABEL = re.compile(rf"[a-z][a-z_]{{0,{TONE_LABEL_MAX_CHARS - 1}}}")
# voice.realtime_route.transcription_language_tags: a lowercase language code and its BCP-47
# tag (a language, then up to LANGUAGE_SUBTAGS_MAX subtags such as a region or a script)
LANGUAGE_CODE_MIN_CHARS = 2
LANGUAGE_CODE_MAX_CHARS = 3
LANGUAGE_SUBTAG_MIN_CHARS = 2
LANGUAGE_SUBTAG_MAX_CHARS = 8
LANGUAGE_SUBTAGS_MAX = 2
_LANGUAGE = rf"[a-z]{{{LANGUAGE_CODE_MIN_CHARS},{LANGUAGE_CODE_MAX_CHARS}}}"
LANGUAGE_CODE = re.compile(_LANGUAGE)
LANGUAGE_TAG = re.compile(
    rf"{_LANGUAGE}(-[A-Za-z0-9]{{{LANGUAGE_SUBTAG_MIN_CHARS},{LANGUAGE_SUBTAG_MAX_CHARS}}})"
    rf"{{0,{LANGUAGE_SUBTAGS_MAX}}}"
)


class RetryConfig(Strict):
    """A realtime reply lost before the robot spoke (SPEC 8, Realtime speech route): the turn
    asks again, and saved clips of the cloud voice fill the wait."""

    enabled: bool = param(
        True,
        "Ask the realtime route again when its reply is lost before the robot spoke a word",
    )
    max_retries: int = param(
        2,
        "Attempts after the first at a reply lost before any of it played; past them the "
        "robot apologises, or its local voice answers",
        ge=0,
        le=3,
    )
    total_budget_s: float = param(
        15.0,
        "Time from a reply's first loss within which a retry must start; a retry that cannot "
        "start in time is skipped",
        unit="s",
        ge=1,
        le=60,
    )
    reconnect_wait_s: float = param(
        5.0,
        "Longest wait for the session to come back before a retry; past it the attempt fails",
        unit="s",
        ge=0.5,
        le=30,
        advanced=True,
    )
    filler_after_s: float = param(
        2.5,
        "Wait for an utterance's transcript, or for a turn's first reply audio, before the "
        "robot plays its thinking clip (once)",
        unit="s",
        ge=0.5,
        le=10,
    )
    announce_first_retry: bool = param(
        True,
        "Play the retrying clip before the first retry, so the person knows the robot is still "
        "on it",
    )
    clip_record_attempts: int = param(
        3,
        "Attempts per clip per day at recording it in the cloud voice; past them the clip "
        "stays missing until the next day",
        ge=1,
        le=20,
        advanced=True,
    )
    retrying_lines: dict[str, str] = param(
        {"it": "Un attimo, riprovo.", "en": "One moment, let me try again."},
        "Spoken per language, from a saved clip of the cloud voice, before the first retry",
        advanced=True,
    )
    sorry_lines: dict[str, str] = param(
        {
            "it": "Scusa, ho perso la connessione. Puoi ripetere?",
            "en": "Sorry, I lost the connection. Can you say it again?",
        },
        "Spoken per language when every retry failed and no backup answered: a saved clip of "
        "the cloud voice, or the local voice",
        advanced=True,
    )
    thinking_lines: dict[str, str] = param(
        {"it": "Fammi pensare…", "en": "Let me think…"},
        "Spoken per language, from a saved clip of the cloud voice, while a slow transcript or "
        "first reply is awaited",
        advanced=True,
    )


class RealtimeRouteConfig(Strict):
    """The realtime speech route's client (SPEC 8, Realtime speech route): how the robot talks
    to the ``kind: realtime`` route the cloud voice provider names (``voice.provider``,
    ``voice.route``), and the client's transport limits. The robot ends every turn: the
    server-turn tuning below applies only to server turns, which no setting turns on."""

    server_gates: list[Literal["music", "other_speaker", "at_face", "facing"]] = param(
        ["music"],
        "With server turns, the local checks that decide whether a speech segment streams at "
        "all, before any of its audio leaves; none is checked again later. Nothing streams "
        "while the robot sleeps, whatever this says. music: not while music plays; "
        "other_speaker: not another known person right after the one heard last "
        "(voice.fastpath.addressed_window_s); at_face: the voice comes from a visible face; "
        "facing: that face looks at the robot (voice.facing). A listed gate whose detector is "
        "off (music.enabled, voice.direction.enabled, voice.facing.enabled) keeps every "
        "segment local. An empty list streams every segment the VAD hears while awake. A "
        "change needs the admin",
        admin_only=True,
        advanced=True,
    )
    server_gate_hold_ms: float = param(
        300.0,
        "With server turns and at_face or facing in server_gates: speech held on the robot "
        "before those checks decide, so the voice direction has samples; the held audio then "
        "streams at once. The other gates decide at the speech start",
        unit="ms",
        ge=0,
        le=2000,
        advanced=True,
    )
    transcript_timeout_s: float = param(
        9.0,
        "Longest wait for the server's transcript of an utterance's audio; past it the robot "
        "shows the did-not-get-it cue and the utterance is not answered (its local decode "
        "still feeds keywords)",
        unit="s",
        ge=0.5,
        le=15,
    )
    connect_wait_reserve_s: float = param(
        2.0,
        "Time an utterance's audio waiting for a session to come up keeps for the server's "
        "transcript: once less than this is left of transcript_timeout_s, it stops waiting and "
        "the robot's own recognizer gives the words, so the utterance is still answered",
        unit="s",
        ge=0,
        le=15,
        advanced=True,
    )
    server_silence_ms: float = param(
        600.0,
        "Silence that ends a turn for the server's VAD. At least voice.vad.end_silence_ms, so "
        "the server never splits an utterance the robot heard as one",
        unit="ms",
        ge=64,
        le=3000,
        advanced=True,
    )
    close_silence_ms: float = param(
        900.0,
        "Silence sent after an utterance's audio, in the same burst, so the server's VAD ends "
        "the turn at once. More than server_silence_ms; it costs upload, not wall time",
        unit="ms",
        ge=100,
        le=5000,
        advanced=True,
    )
    server_answer_wait_s: float = param(
        5.0,
        "With server turns, how long the server's own answer to a stream is waited for once "
        "the server ended its turn (or the stream ended or was cut): the robot's own requests "
        "wait meanwhile, and a streamed utterance whose transcript came but no answer gets the "
        "did-not-get-it cue this long after its transcript. The robot's requests wait at "
        "most the route's stall_timeout_s: when that is shorter and the server may still "
        "answer, the session is reset instead of sending",
        unit="s",
        ge=1,
        le=30,
        advanced=True,
    )
    local_decode_timeout_s: float = param(
        10.0,
        "Longest wait for the local decode of an utterance that skipped Vosk and still needs a "
        "local final (a voice-at-face reject, no transcript from the server, a refused burst); "
        "it runs off the listener thread. Past it the utterance is dropped (counted)",
        unit="s",
        ge=1,
        le=60,
        advanced=True,
    )
    wake_decode_max_s: float = param(
        3.0,
        "The local decode of a voice-at-face reject only looks for the wake word, which is short "
        "and comes first: it decodes the first this-many seconds of speech (the pre-roll before "
        "them), counted decodes_capped. On the robot (2026-11-02, a video playing) whole decodes "
        "cost 460 to 710 ms per audio second and 27 of 36 timed out. An utterance the wake word "
        "addresses still sends, or is decoded, whole",
        unit="s",
        ge=0.5,
        le=30,
        advanced=True,
    )
    transcript_max_items: int = param(
        8,
        "Most server items one utterance's audio may produce; past it the transcript is "
        "dropped (and the items deleted): a server cannot grow the robot's state without bound",
        ge=1,
        le=64,
        advanced=True,
    )
    transcript_max_chars: int = param(
        2000,
        "Longest server transcript of one utterance; past it the transcript is dropped (and "
        "its items deleted)",
        ge=100,
        le=20000,
        advanced=True,
    )
    daily_upload_budget_s: float = param(
        1800.0,
        "Microphone audio (the closing silence included) the robot may send per day; past it "
        "utterances go as text",
        unit="s",
        ge=0,
        le=86400,
    )
    voice: str = param("", "Server voice name; empty uses the server's default")
    transcription_language: str = param(
        "",
        "Language the server transcribes an utterance's audio in (session.update "
        "audio.input.transcription.language, sent with the utterance's audio only). Empty (the "
        "default): the route always sends conversation.language. It does not follow a speaker's "
        "preferences.language, which the local Vosk recognizer uses per speaker",
        advanced=True,
    )
    transcription_model: str = param(
        "",
        "Model the server transcribes an utterance's audio with (session.update "
        "audio.input.transcription.model, sent with the utterance's audio only); empty leaves it "
        "out, so the server's default applies. Sent as given, not validated",
        advanced=True,
    )
    transcription_name_hint: bool = param(
        True,
        "Send the robot's name (the wake word's name: voice.wake_word, else the platform's) as "
        "the server's transcription hint (session.update audio.input.transcription.prompt, sent "
        "with the utterance's audio only), so the server's speech recognition writes the name "
        "and not a phrase it knows. No name, no hint. Decided at each connect: a name that "
        "arrives later applies from the next one. A server that refuses the hint gets the update "
        "again without it, and that endpoint gets no hint until the switch or the transcription "
        "model changes",
        advanced=True,
    )
    transcription_language_hint: bool = param(
        True,
        "On a gemini_live route, send the transcription language (transcription_language, else "
        "conversation.language) as a BCP-47 hint in the setup (inputAudioTranscription."
        "languageCodes, with the utterance's audio only), so Gemini does not guess the language "
        "of what it hears. A language without a code in transcription_language_tags sends none. "
        "A setup the server closes before it is ready is sent again at once without the hint. "
        "After "
        "transcription_language_refusals such connects in a row, the route, model and code get "
        "no hint until this switch or the codes change, or a restart. The openai_realtime route "
        "always sends the language",
        advanced=True,
    )
    transcription_language_tags: dict[str, str] = param(
        {"it": "it-IT", "en": "en-US"},
        "BCP-47 code per conversation language for transcription_language_hint",
        advanced=True,
    )
    transcription_language_refusals: int = param(
        2,
        "Connects in a row whose setup with the transcription language was closed before it was "
        "ready while the same setup without it came up, before a gemini_live route stops sending "
        "the language; a connect that comes up with it starts the count again",
        ge=1,
        le=10,
        advanced=True,
    )
    prebuffer_ms: float = param(
        200.0,
        "Reply audio held before playback starts, against network jitter",
        unit="ms",
        ge=0,
        le=2000,
        advanced=True,
    )
    mood_instructions: bool = param(
        True,
        "Add the mood's voice instructions to each request (shapes the wording; the server's "
        "voice ignores rate, pitch and pauses)",
        advanced=True,
    )
    skip_tool: bool = param(
        False,
        "Offer the server's LLM the ignore_utterance tool, with the instruction to call it and "
        "say nothing for speech not meant for the robot (a phone call, people talking to each "
        "other, a video, TV or radio). A skipped utterance gets no answer and its items are "
        "deleted; its audio still reached the server",
    )
    tone_tool: bool = param(
        False,
        "Offer the server's LLM the note_tone tool, with the instruction to call it once per "
        "user utterance, beside the spoken reply, with the tone of voice it heard (one of "
        "tone_labels). Each tone becomes the appraisal event speech.tone.<label>; only the label "
        "is kept, never the audio or the words",
        advanced=True,
    )
    tone_labels: list[str] = param(
        ["calm", "happy", "sad", "angry", "anxious"],
        "The tones note_tone may report (its enum); each is the event speech.tone.<label> for "
        "the appraisal rules (a label without a rule emits an event that changes nothing). "
        "One to 12 labels of lowercase letters and underscores",
        advanced=True,
    )
    conversation_span_s: float = param(
        30.0,
        "With skip_tool: a conversation with the robot counts as in progress while its last "
        "spoken answer ended at most this long ago (or a confirmation waits, or the wake word "
        "or the name was heard). Otherwise each turn's instructions carry the strict start "
        "rule: only words clearly meant for the robot are answered",
        unit="s",
        ge=1,
        le=600,
        advanced=True,
    )

    connect_timeout_s: float = param(
        5.0,
        "Longest the session allocation, the WebSocket handshake and the session.updated reply "
        "may take together before the route counts as failed",
        unit="s",
        ge=CONNECT_TIMEOUT_MIN_S,
        le=CONNECT_TIMEOUT_MAX_S,
        advanced=True,
    )
    send_timeout_s: float = param(
        5.0,
        "A send stuck this long aborts the socket; also the keepalive ping interval and timeout",
        unit="s",
        ge=1,
        le=30,
        advanced=True,
    )
    max_message_bytes: int = param(
        1_048_576,
        "Largest server message accepted; a bigger one closes the socket",
        unit="bytes",
        ge=65_536,
        le=16_777_216,
        advanced=True,
    )
    idle_close_min_age_s: float = param(
        60.0,
        "A gemini_live session its server closes with code 1008 after living at least this long, "
        "with nothing running on it, was closed for being idle: no loss, reconnected at the next "
        "speech start or turn. A younger one, or another code, is a loss (backoff)",
        unit="s",
        ge=1,
        le=3600,
        advanced=True,
    )
    refusals_to_report: int = param(
        3,
        "Consecutive connects a gemini_live server refuses with code 1008 before the route report"
        "s server_refused (key, quota or access); the retry backoff still applies",
        ge=1,
        le=20,
        advanced=True,
    )
    check_usage_wait_s: float = param(
        12.0,
        "The longest the realtime check of a gemini_live route waits after its answer for the "
        "server's late token count; without it the estimate stays charged",
        unit="s",
        ge=0.5,
        le=60,
        advanced=True,
    )
    preview_max_bytes: int = param(
        1_048_576,
        "The most reply audio one voice preview in the web UI may hold (PCM16, about 21 s at "
        "24 kHz); a longer reply fails the preview",
        unit="bytes",
        ge=65_536,
        le=16_777_216,
        conservative="lower",
        advanced=True,
    )
    preview_reply_margin_s: float = param(
        0.5,
        "How much sooner than the web request's wait a voice preview itself gives up, so the "
        "page gets the preview's own failure code",
        unit="s",
        ge=0.1,
        le=5,
        advanced=True,
    )
    preview_min_interval_s: float = param(
        3.0,
        "Shortest time between two voice previews of one route in the web UI; one sooner is "
        "refused (preview_rate) before anything is sent",
        unit="s",
        ge=0,
        le=600,
        conservative="higher",
        advanced=True,
    )
    retry: RetryConfig = param(
        {},
        "Retry of a realtime reply lost before the robot spoke, and the clips that fill the wait",
    )

    @field_validator("tone_labels")
    @classmethod
    def _tone_labels_are_event_names(cls, labels: list[str]) -> list[str]:
        if not 1 <= len(labels) <= TONE_LABELS_MAX:
            raise ValueError(f"voice.realtime_route.tone_labels needs 1 to {TONE_LABELS_MAX}")
        if len(set(labels)) != len(labels):
            raise ValueError("voice.realtime_route.tone_labels repeats a label")
        bad = [label for label in labels if not TONE_LABEL.fullmatch(label)]
        if bad:
            raise ValueError(
                "voice.realtime_route.tone_labels: a label is lowercase letters and underscores, "
                f"at most {TONE_LABEL_MAX_CHARS} characters: {bad}"
            )
        return labels

    @field_validator("transcription_language_tags")
    @classmethod
    def _language_tags_are_bcp47(cls, tags: dict[str, str]) -> dict[str, str]:
        bad = [
            code
            for code, tag in tags.items()
            if not LANGUAGE_CODE.fullmatch(code) or not LANGUAGE_TAG.fullmatch(tag)
        ]
        if bad:
            raise ValueError(
                "voice.realtime_route.transcription_language_tags: a key is a lowercase language "
                f"code (it) and its value a BCP-47 code (it-IT): {bad}"
            )
        return tags

    @field_validator("server_gates")
    @classmethod
    def _gates_once(cls, gates: list[str]) -> list[str]:
        if len(set(gates)) != len(gates):
            raise ValueError("voice.realtime_route.server_gates repeats a gate")
        return gates

    @model_validator(mode="after")
    def _close_after_server_silence(self) -> RealtimeRouteConfig:
        if self.close_silence_ms <= self.server_silence_ms:
            raise ValueError(
                "voice.realtime_route.close_silence_ms must exceed server_silence_ms, so the "
                "server's VAD ends the turn within the burst"
            )
        return self

    @model_validator(mode="after")
    def _filler_before_transcript_timeout(self) -> RealtimeRouteConfig:
        """The thinking clip must be able to play while a transcript is still awaited; with
        the retry off no clip is recorded or played, so the pair is not checked."""
        if self.retry.enabled and self.retry.filler_after_s >= self.transcript_timeout_s:
            raise ValueError(
                "voice.realtime_route.retry.filler_after_s must be less than "
                "transcript_timeout_s, so the thinking clip plays while the transcript is awaited"
            )
        return self


class CueConfig(Strict):
    """Non-verbal cues: a gesture of the manifest's ``gesture_map`` plus a short sound of the
    robot's cue library (SPEC 8, Non-verbal cues)."""

    enabled: bool = param(
        True,
        "Show the non-verbal cues: listening while an utterance's audio waits for the realtime "
        "route, and the offline, did-not-get-it and fallback cues where no voice can speak",
    )
    listening_onset_s: float = param(
        0.3,
        "Delay from the moment an utterance's audio leaves the robot to the listening gesture; "
        "an answer that starts sooner shows none",
        unit="s",
        ge=0,
        le=3,
        advanced=True,
    )
    listening_hold_max_s: float = param(
        10.0,
        "Longest the listening gesture is held without an answer, whatever else happens",
        unit="s",
        ge=1,
        le=60,
        advanced=True,
    )
    listening_sound: bool = param(
        True,
        "Play the robot's listening blip once when the listening gesture shows: a very short, "
        "quiet sound saying the voice was heard. It plays beside the speech queue and is not "
        "robot speech (it never holds an utterance's audio back, never triggers a barge-in and "
        "never delays the answer); it is dropped when the speaker is busy and must be shorter "
        "than voice.vad.min_speech_ms",
    )
    volume_db: float = param(
        -6.0,
        "Level of a cue sound against its recorded level (the circadian offset adds to it)",
        unit="dB",
        ge=-40,
        le=0,
    )


class VoiceConfig(Strict):
    enabled: bool = param(
        False,
        "Run the voice pipeline: the microphone hub keeps every audio chunk for it and the "
        "speaker is created (SPEC 8)",
        restart=True,
    )
    provider: Literal["local", "cloud", "voice_service"] = param(
        "local",
        "How the robot speaks. local: voice.backend on the robot; cloud: the realtime route "
        "named by voice.route, which sends the utterance's audio while privacy.realtime_audio "
        "allows it; voice_service: the RoboEmot voice service route named by voice.route, which "
        "hears every segment the server gates let through and ends the turns itself, only while "
        "privacy.realtime_audio and privacy.realtime_audio_unaddressed are both on. It never "
        "turns on a privacy opt-in. A change needs a restart",
        restart=True,
    )
    route: str = param(
        "",
        "Name of the llm_routes entry (kind: realtime) the voice speaks through: a route of "
        "protocol voice_service for voice.provider voice_service, any other realtime route for "
        "cloud; a save that names a route of the wrong protocol is refused, empty is always "
        "accepted. Not used when voice.provider is local. A change needs a restart",
        restart=True,
    )
    echo_tail_ms: float = param(
        300.0,
        "The robot counts as speaking this long after its playback ends: the startle reflex and "
        "the sound-direction source ignore the microphones meanwhile (room echo, mic latency)",
        unit="ms", ge=0, le=2000, conservative="higher", advanced=True,
    )  # fmt: skip
    sample_rate_hz: int = param(
        16000, "Rate of the audio frames the microphone hub hands to the voice pipeline",
        unit="Hz", ge=8000, le=48000, restart=True, advanced=True,
    )  # fmt: skip
    capture_queue_s: float = param(
        10.0,
        "Audio the hub keeps for a slow voice consumer; beyond it the oldest chunks are dropped "
        "and counted",
        unit="s", ge=0.5, le=120, restart=True, advanced=True,
    )  # fmt: skip
    playback_chunk_ms: float = param(
        100.0,
        "Size of each piece pushed to the speaker; a barge-in abandons the pieces not yet pushed",
        unit="ms", ge=10, le=1000, restart=True, advanced=True,
    )  # fmt: skip
    playback_lead_ms: float = param(
        200.0,
        "Audio a pacing speaker hands its player ahead of playback; the rest waits and is handed "
        "over as the player drains, so barge-in ducking reaches it and a stop flushes less. "
        "Read by speakers that pace (the robot plugin's); 0 hands everything over at once. Too "
        "low and a late pacer lets the player run dry (counted as underruns)",
        unit="ms", ge=0, le=2000, restart=True, advanced=True,
    )  # fmt: skip
    backend: Literal["piper", "openai_speech"] = param(
        "piper",
        "TTS backend of the local voice provider; Piper speaks when openai_speech cannot. The "
        "cloud voice provider uses no local speech synthesis",
        restart=True,
    )
    voices: dict[str, str] = param(
        {"it": "it_IT-paola-medium", "en": "en_US-amy-medium"}, "Voice per language", restart=True
    )
    base: VoiceBase = param({}, "Base delivery")
    expressivity: float = param(
        0.7, "0 flat delivery, 1 full mood modulation", ge=0, le=1, advanced=True
    )
    mood_source: Literal["auto", "fixed", "llm_tagged"] = param("auto", "Where mood comes from")
    fixed_mood: str | None = param(None, "Mood used when mood_source is fixed", advanced=True)
    llm_tag_max_deviation: float = param(
        0.3,
        "Max distance of an LLM mood tag from the affect state",
        ge=0,
        le=2,
        advanced=True,
    )
    intensity_exponent: float = param(
        0.5,
        "Mood weight = intensity ** exponent x expressivity: below 1 a mid-intensity mood is "
        "heard (affect intensity, the distance from the baseline, decays and is expected to stay "
        "low), 1 is linear; 0 stays 0",
        ge=0.1, le=2, advanced=True,
    )  # fmt: skip
    moods: dict[str, Prosody] = param(
        {
            "calm": {
                "rate": -0.06,
                "pitch_st": -0.5,
                "volume_db": -1,
                "variability": -0.1,
                "pause_scale": 1.2,
                "instructions": "calm, warm, unhurried",
            },
            "joy": {
                "rate": 0.15,
                "pitch_st": 2.5,
                "volume_db": 1.5,
                "variability": 0.25,
                "pause_scale": 0.8,
                "instructions": "bright, warm, smiling",
                "sounds": ["giggle"],
            },
            "curiosity": {
                "rate": 0.10,
                "pitch_st": 1.5,
                "variability": 0.15,
                "pause_scale": 1.05,
                "instructions": "intrigued, rising intonation",
            },
            "surprise": {
                "rate": 0.20,
                "pitch_st": 3,
                "volume_db": 2,
                "variability": 0.35,
                "pause_scale": 0.75,
                "instructions": "astonished, quick, wide-eyed",
            },
            "sadness": {
                "rate": -0.18,
                "pitch_st": -2.5,
                "volume_db": -3,
                "variability": -0.25,
                "pause_scale": 1.4,
                "instructions": "soft, slow, a little down",
            },
            "fear": {
                "rate": 0.15,
                "pitch_st": 1,
                "volume_db": -3,
                "variability": 0.2,
                "pause_scale": 0.8,
                "instructions": "tense, hushed, quick",
            },
            "annoyance": {
                "rate": 0.06,
                "pitch_st": -1,
                "volume_db": 2,
                "variability": -0.2,
                "pause_scale": 0.7,
                "instructions": "firm, clipped, a little curt",
            },
            "sleepy": {
                "rate": -0.25,
                "pitch_st": -1,
                "volume_db": -6,
                "variability": -0.2,
                "pause_scale": 1.6,
                "instructions": "drowsy, quiet, near a whisper",
                "sounds": ["yawn"],
            },
        },
        "Per-mood prosody deltas, at full weight; one per affect label",
    )
    variation: VoiceVariation = param(
        {},
        "Sentence-to-sentence variation within one reply, and the raise of a question",
        advanced=True,
    )
    limits: VoiceLimits = param({}, "Clamp for the final delivery", advanced=True)
    sentence_max_chars: int = param(
        220,
        "Longest text one TTS request carries; a longer sentence is cut at a comma or a space",
        unit="chars", ge=40, le=2000, advanced=True,
    )  # fmt: skip
    sentence_pause_ms: float = param(
        150.0,
        "Silence between two sentences of one answer, before the mood's pause_scale",
        unit="ms", ge=0, le=2000, advanced=True,
    )  # fmt: skip
    queue_max_sentences: int = param(
        32,
        "Sentences waiting for synthesis; a further one is dropped",
        ge=1,
        le=256,
        advanced=True,
    )
    report_window: int = param(
        200,
        "Report only: TTS chunks kept for the real-time factor summary (synthesis time over "
        "audio duration)",
        ge=10,
        le=10000,
        restart=True,
        advanced=True,
    )
    piper: PiperConfig = param({}, "Piper subprocess backend", restart=True, advanced=True)
    openai_speech: OpenAISpeechConfig = param({}, "Remote speech backend")
    piper_noise_scale: tuple[float, float] = param(
        (0.33, 1.0),
        "Piper noise_scale mapped from variability 0..1",
        advanced=True,
    )
    piper_noise_w_scale: tuple[float, float] = param(
        (0.4, 1.2),
        "Piper noise_w_scale mapped from variability 0..1",
        advanced=True,
    )
    pitch_shift_backend: Literal["none", "dsp"] = param(
        "dsp",
        "How pitch is applied on backends without native pitch (Piper)",
        advanced=True,
    )
    wake_word: str | None = param(
        None,
        "The robot's name, for the prompt and wake detection. Unset (null): the name the robot "
        "platform reports (the name its owner gave it, when the platform has one); a robot with "
        "none is nameless and wakes on "
        "`voice.keywords.<language>.wake_phrases` only. A value set here always wins. The name "
        "can come from outside the robot (the owner's phone): the prompt and the spoken lines "
        "only get a sanitised form. The bare name emits speech.name_called wherever it occurs in "
        "a text. It wakes the robot when it opens the final text (alone or after one "
        "`name_lead_ins` phrase or greeting), at any length; elsewhere only in a short final (a "
        "name that is also a word, like `Neve`, is not a wake word in the middle of a long "
        "sentence). Wake detection with a name "
        "needs the name's words in the recognizer vocabulary of the language (checked when the "
        "recognizer loads, logged when not); a name that is out of vocabulary in the small Vosk "
        "models relies on `wake_phrases` and `name_aliases`",
        admin_only=True,
    )
    default_name: str = param(
        "",
        "The robot's own name, set by the robot manifest (SPEC 4A), empty in the core defaults. It "
        "is never the name shown or spoken; it only decides when the manifest's "
        "`name_aliases` apply (no name, or a name starting with its first word). Sanitised and "
        "capped like the other names (`voice.name_max_chars`)",
        advanced=True,
    )
    extra_names: list[str] = param(
        ["robot"],
        "Names the robot answers to on par with its own name (owner decision 2026-11-18), in "
        "every language and wake rule: the bare name in a short final, opening the final text "
        "(alone or after one `name_lead_ins` phrase or greeting), rendered in "
        "`name_wake_templates`, speech.name_called. Over the robot's audible radio one alone does "
        "not wake the robot nor confirm a wake (a lyric can say it); a rendered template still "
        "does. The system prompt tells the model it answers to them. Sanitised "
        "and capped like the robot's name (`voice.name_max_chars`); a name whose words are "
        "missing from a language's recognizer vocabulary is skipped there and counted with the "
        "wake phrases out of vocabulary. Empty: only the robot's own name",
        admin_only=True,
    )
    extra_names_max: int = param(
        4,
        "At most this many `extra_names`: each is one more name line entry in the system prompt "
        "and one more set of wake phrases per language",
        ge=0,
        le=16,
        advanced=True,
    )
    name_max_chars: int = param(
        32,
        "The robot's name and its `extra_names` are cut to this many characters (after "
        "dropping everything but letters, digits, spaces and `'.-`) in the system prompt and the "
        "spoken lines",
        ge=1,
        le=100,
        advanced=True,
    )
    name_poll_interval_s: float = param(
        5.0,
        "While the platform has not reported a name, how often it is asked again (the platform's "
        "status can arrive after the app starts)",
        unit="s",
        ge=0.5,
        le=300,
        advanced=True,
    )
    wake_word_policy: Literal["always", "never", "unless_enrolled_in_view"] = param(
        "unless_enrolled_in_view",
        "When the wake word is required: always; never; or unless an enrolled person is in view. "
        "With unless_enrolled_in_view, anyone speaking while an enrolled person is in view is "
        "addressed without the wake word, and a stranger alone must say it. Without the wake "
        "word, voice.direction then asks that the voice come from a visible face (music and TV "
        "need the wake word)",
    )
    asr: AsrConfig = param({}, "Speech recognition (SPEC 8 stage 3)", advanced=True)
    keywords: dict[str, KeywordSet] = param(
        {
            "it": {
                "stop": ["stop", "fermati", "ferma", "basta", "fermo"],
                "yes": ["certo", "esatto"],
                "no": ["no"],
                "greeting": ["ciao", "buongiorno", "buonasera", "salve"],
                "media": [
                    "musica",
                    "radio",
                    "canzone",
                    "canzoni",
                    "brano",
                    "musichetta",
                    "stazione",
                    "radiolina",
                ],
                "media_stop": [
                    "ferma",
                    "fermare",
                    "fermi",
                    "fermala",
                    "fermalo",
                    "stoppa",
                    "stoppare",
                    "spegni",
                    "spegnere",
                    "spegnila",
                    "basta",
                    "smettila",
                    "togli",
                    "zitta",
                ],
                "wake_phrases": ["ehi robot", "ciao robot"],
                "name_wake_templates": ["ciao {name}", "ehi {name}", "hey {name}"],
                "name_lead_ins": ["ok", "okay", "senti", "scusa", "ascolta", "hey"],
            },
            "en": {
                "stop": ["stop", "halt", "enough"],
                "yes": ["yes", "yeah", "yep"],
                "no": ["no"],
                "greeting": ["hello", "hi", "hey", "good morning", "good evening"],
                "media": ["music", "radio", "song", "songs", "tune"],
                "media_stop": [
                    "stop",
                    "turn off",
                    "switch off",
                    "shut off",
                    "kill",
                    "halt",
                    "enough",
                ],
                "wake_phrases": ["hey robot", "hello robot"],
                "name_wake_templates": ["hey {name}", "hello {name}"],
                "name_lead_ins": ["ok", "okay", "listen", "excuse me"],
            },
        },
        "Fast-path keyword lists per language, matched on whole words in the ASR partials "
        "(case and accents ignored; a phrase may have several words; no stemming, so list "
        "inflections you want). The grammar pass (voice.grammar) also listens for them at the "
        "end of an utterance: there accents count, and a phrase with a word missing from the "
        "recognizer vocabulary is left out",
    )
    fastpath: FastpathConfig = param(
        {}, "Speech fast path: keywords, wake word window, prosody", advanced=True
    )
    grammar: GrammarConfig = param(
        {}, "Grammar pass: wake phrases and keywords heard by a grammar recognizer (SPEC 8)"
    )
    direction: VoiceDirectionConfig = param(
        {}, "Without the wake word, answer only a voice from a visible face (SPEC 8, 5A)"
    )
    facing: VoiceFacingConfig = param(
        {}, "Without the wake word, answer only a face that looks at the robot (SPEC 8)"
    )

    @model_validator(mode="after")
    def _facing_needs_direction(self) -> VoiceConfig:
        if self.facing.enabled and not self.direction.enabled:
            raise ValueError(
                "voice.facing.enabled needs voice.direction.enabled: the facing check judges "
                "the face the voice-at-face check matched"
            )
        return self

    barge_in: BargeInConfig = param({}, "Barge-in: user speech over the robot's voice (SPEC 8)")

    @model_validator(mode="after")
    def _extra_names_are_bounded(self) -> VoiceConfig:
        if len(self.extra_names) > self.extra_names_max:
            raise ValueError(
                f"voice.extra_names has {len(self.extra_names)} names, more than "
                f"voice.extra_names_max ({self.extra_names_max})"
            )
        return self

    @field_validator("voices")
    @classmethod
    def _voice_names(cls, v: dict[str, str]) -> dict[str, str]:
        bad = [n for n in v.values() if not VOICE_NAME.fullmatch(n) or ".." in n]
        if bad:
            raise ValueError(f"voice names may use letters, digits, '.', '_' and '-' only: {bad}")
        return v

    vad: VadConfig = param(
        {}, "Voice activity detection and endpointing (SPEC 8 stage 2)", advanced=True
    )
    listener: ListenerConfig = param(
        {},
        "Real-time budget and cost report of the voice listener (SPEC 8, 13)",
        advanced=True,
    )
    models_dir: str = param(
        "",
        "Folder with the voice models (Silero VAD, Vosk, Piper); empty means voice-models/ in "
        "the app data folder (data_dir)",
        restart=True,
        advanced=True,
    )
    realtime_route: RealtimeRouteConfig = param(
        {}, "Realtime speech route client: connect, send and size limits (SPEC 8)"
    )
    cues: CueConfig = param(
        {}, "Non-verbal cues: listening, offline, did not get it, fallback (SPEC 8)"
    )


SPEECH_MOTION_PRESETS = ("subtle", "natural", "lively")
SPEECH_MOOD_GAIN_MAX = 3.0  # range of one speech_motion.mood_gain value


class SpeechMotionLevel(Strict):
    """One liveliness preset of the speaking motion (SPEC 7, Speaking motion): the peak of each
    role in degrees, before the register, circadian and arousal factors."""

    beat_deg: float = param(
        1.5, "Peak dip of the beat on stressed stretches of speech", unit="deg", ge=0, le=10
    )
    phrase_nod_deg: float = param(
        3.0, "Peak of the nod in the pause after a phrase or a statement", unit="deg", ge=0, le=15
    )
    nod_share: float = param(
        0.5,
        "Share of the phrase ends and statement ends that get a nod (seeded per reply and phrase, "
        "so the same reply moves the same way)",
        ge=0,
        le=1,
    )
    question_tilt_deg: float = param(
        5.0,
        "Peak of the tilt at the end of a question, held into the listening window",
        unit="deg",
        ge=0,
        le=15,
    )
    accent_deg: float = param(
        6.0, "Peak of the accent flick on emphasis peaks (0: off)", unit="deg", ge=0, le=20
    )
    emphasis_min_interval_s: float = param(
        1.2,
        "At most one accent per this interval (the timeline's emphasis_floor_interval_s is the "
        "floor: a smaller value here changes nothing)",
        unit="s",
        ge=0.1,
        le=10,
    )
    breath_deg: float = param(
        1.5, "Peak of the inhale lift before each sentence", unit="deg", ge=0, le=10
    )
    sway_deg: float = param(
        0.0,
        "Peak of the very slow drift that changes side at each phrase (0: off)",
        unit="deg",
        ge=0,
        le=5,
    )
    arousal_gain: float = param(
        0.5,
        "The amplitude is multiplied by (1 + arousal_gain x affect arousal)",
        ge=0,
        le=2,
    )


class SpeechMotionLevels(Strict):
    """The three presets; ``speech_motion.liveliness`` picks one, every row stays tunable."""

    subtle: SpeechMotionLevel = param(
        {
            "beat_deg": 1.0,
            "phrase_nod_deg": 2.0,
            "nod_share": 0.3,
            "question_tilt_deg": 3.0,
            "accent_deg": 0.0,
            "emphasis_min_interval_s": 2.0,
            "breath_deg": 1.0,
            "sway_deg": 0.0,
            "arousal_gain": 0.3,
        },
        "Small and sparse",
    )
    natural: SpeechMotionLevel = param({}, "The middle preset")
    lively: SpeechMotionLevel = param(
        {
            "beat_deg": 2.5,
            "phrase_nod_deg": 5.0,
            "nod_share": 0.7,
            "question_tilt_deg": 7.0,
            "accent_deg": 10.0,
            "emphasis_min_interval_s": 0.8,
            "breath_deg": 2.0,
            "sway_deg": 1.5,
            "arousal_gain": 0.8,
        },
        "Larger and more frequent; clipped by the limiter's dev fallback dynamics until the "
        "robot's dynamics are measured, so it then looks much like natural",
    )


class SpeechTiltEntry(ExpressionEntry):
    """The question tilt: an expression entry that stops at ``hold_at_s`` until it is released."""

    hold_at_s: float = param(
        0.0,
        "Time in the keyframes where the tilt holds until the listener hears an utterance, "
        "speech_motion.question_hold_s passes or a barge-in",
        unit="s",
        ge=0,
        le=EXPRESSION_MAX_CYCLE_S,
    )

    @model_validator(mode="after")
    def _hold_inside(self) -> SpeechTiltEntry:
        end = max(frames[-1][0] for frames in self.channels.values())
        if not 0 < self.hold_at_s < end:
            raise ValueError(f"hold_at_s must lie inside the keyframes (0 to {end} s, exclusive)")
        return self


class SpeechMotionMap(Strict):
    """The robot's speaking motion channels and shapes (SPEC 4A, 7); the robot manifest ships it.

    ``beat`` and ``sway`` map a channel to a sign. The gestures are expression entries whose
    keyframes give the shape only: they are scaled so that their largest offset equals the
    preset's degrees. Empty: the layer does not move anything.
    """

    beat: dict[str, Literal[-1, 1]] = param(
        {}, "Channel to sign of the beat (the sign that dips the head)"
    )
    sway: dict[str, Literal[-1, 1]] = param({}, "Channel to sign of the slow sway")
    phrase_nod: ExpressionEntry | None = param(None, "Shape of the phrase nod")
    question_tilt: SpeechTiltEntry | None = param(None, "Shape of the question tilt")
    accent: ExpressionEntry | None = param(None, "Shape of the accent flick")
    breath: ExpressionEntry | None = param(None, "Shape of the inhale lift before a sentence")

    def channels(self) -> dict[str, list[str]]:
        """Every channel named, by role."""
        out = {"beat": list(self.beat), "sway": list(self.sway)}
        for role in ("phrase_nod", "question_tilt", "accent", "breath"):
            entry = getattr(self, role)
            out[role] = list(entry.channels) if entry is not None else []
        return out


class DanceMove(Strict):
    """A channel of one dance move: a wave of this size, cycles per beat and phase."""

    deg: float = param(
        ...,
        "Peak offset of the wave (the sign sets the direction on the beat)",
        unit="deg",
        ge=-90,
        le=90,
    )
    cycles: float = param(1.0, "Full cycles of the wave per beat; a multiple of 0.5", ge=0.5, le=4)
    phase: float = param(0.0, "Start of the wave as a share of its cycle", ge=0, le=1)

    @model_validator(mode="after")
    def _whole_half_cycles(self) -> DanceMove:
        if (2 * self.cycles) % 1:
            raise ValueError("cycles must be a multiple of 0.5, so a move loops without a step")
        return self


class DanceMotionMap(Strict):
    """The robot's dance channels and accent shape (SPEC 4A, 7); the robot manifest ships it.

    ``bob`` and ``sway`` map a channel to a sign. ``accent`` is an expression entry whose
    keyframes give the shape only: it is scaled so that its largest offset is ``accent_deg``.
    Empty: the layer does not move anything.
    """

    bob: dict[str, Literal[-1, 1]] = param(
        {}, "Channel to sign of the dip on the beat (the sign that dips the head)"
    )
    sway: dict[str, Literal[-1, 1]] = param({}, "Channel to sign of the side-to-side sway per bar")
    accent: ExpressionEntry | None = param(None, "Shape of the accent flick on a sound's onset")
    moves: dict[str, dict[str, DanceMove]] = param(
        {}, "Named moves for room music: channel to wave. The dance plays them in order"
    )

    def channels(self) -> dict[str, list[str]]:
        """Every channel named, by role."""
        accent = list(self.accent.channels) if self.accent is not None else []
        moves = sorted({name for move in self.moves.values() for name in move})
        return {"bob": list(self.bob), "sway": list(self.sway), "accent": accent, "moves": moves}


class DanceConfig(Strict):
    """Dance motion: small moves locked to a beat (SPEC 7, Dance motion)."""

    enabled: bool = param(True, "Dance to the beat of the robot's own sounds and of room music")
    bob_deg: float = param(
        3.0,
        "Size of the dip on the beat before the scaling factors",
        unit="deg",
        ge=0,
        le=15,
        advanced=True,
    )
    sway_deg: float = param(
        2.0,
        "Size of the sway to each side before the scaling factors",
        unit="deg",
        ge=0,
        le=15,
        advanced=True,
    )
    accent_deg: float = param(
        5.0,
        "Size of the accent flick before the scaling factors",
        unit="deg",
        ge=0,
        le=30,
        advanced=True,
    )
    min_half_s: float = param(
        0.5,
        "Least time of one half of a move; a tempo too fast for it moves on every second, "
        "then every fourth beat",
        unit="s",
        ge=0.1,
        le=3,
        advanced=True,
    )
    fold_margin: float = param(
        0.1,
        "How far a shorter fold must clear the least half time before the moves switch to it "
        "(share); a tempo that jitters around a threshold keeps its fold",
        ge=0,
        le=0.5,
        advanced=True,
    )
    phase_correction_beats_per_s: float = param(
        0.5,
        "Fastest correction of a move toward the beat grid when the grid or the source changes",
        unit="beats/s",
        ge=0.05,
        le=4,
        advanced=True,
    )
    lead_ms: float = param(
        200.0,
        "How far the moves run ahead of the beat, to cover the command to motion delay "
        "(negative: behind it); tuned on the robot",
        unit="ms",
        ge=-500,
        le=1000,
        advanced=True,
    )
    arousal_gain: float = param(
        0.5,
        "How much arousal raises the amplitude: 1 + gain x arousal",
        ge=0,
        le=2,
        advanced=True,
    )
    speaking_gain: float = param(
        0.3,
        "Share of the amplitude kept while the robot speaks",
        ge=0,
        le=1,
        advanced=True,
    )
    min_strength: float = param(
        0.7,
        "Least beat strength for confirmed room music: a lower detector confidence moves as "
        "much as this; 0 lets the confidence scale the moves all the way down",
        ge=0,
        le=1,
        advanced=True,
    )
    moves_enabled: bool = param(
        True, "Dance room music with the manifest's moves, one per beat, instead of bob and sway"
    )
    free_move: str = param(
        "sway",
        "The manifest move played to music with no readable beat; without that move the robot "
        "plays bob and sway",
        advanced=True,
    )
    free_bpm: float = param(
        60.0,
        "Tempo of the free move, for music with no readable beat; not locked to the music",
        unit="bpm",
        ge=30,
        le=120,
        advanced=True,
    )
    free_strength: float = param(
        0.6,
        "Share of the free move's size, for music with no readable beat",
        ge=0,
        le=1,
        advanced=True,
    )
    move_bars: int = param(
        2, "Bars each move lasts before the next one", ge=1, le=16, advanced=True
    )
    move_min_half_s: float = param(
        0.2,
        "Least time of one half of a dance move; a tempo too fast for it moves on every second, "
        "then every fourth beat",
        unit="s",
        ge=0.1,
        le=1,
        advanced=True,
    )
    move_blend_beats: float = param(
        1.0,
        "Beats over which one move blends into the next",
        ge=0,
        le=8,
        advanced=True,
    )
    calm_other_moves: bool = param(
        True,
        "While room music plays: no startle at a loud sound, no glance or sweep, and fewer "
        "changes of the person looked at, so that the dance can be seen",
    )
    calm_switch_hold_s: float = param(
        6.0,
        "While room music plays and calm_other_moves is on: least time on a target before "
        "attention changes it; an active speaker still wins at once",
        unit="s",
        ge=0,
        le=60,
        advanced=True,
    )
    accent_min_interval_s: float = param(
        1.0,
        "Least time between two accent flicks",
        unit="s",
        ge=0.1,
        le=30,
        advanced=True,
    )
    fade_in_s: float = param(
        2.0,
        "The dance fades in over this once the beat is there",
        unit="s",
        ge=0.1,
        le=10,
        advanced=True,
    )
    fade_out_s: float = param(
        1.0,
        "The dance fades out over this when the beat goes",
        unit="s",
        ge=0.1,
        le=10,
        advanced=True,
    )
    command_ttl_s: float = param(
        0.25,
        "Lifetime of each dance command in the arbiter: the offset drops to zero by itself if "
        "the app stops feeding it",
        unit="s",
        ge=0.05,
        le=2,
        advanced=True,
    )


class SpeechMotionConfig(Strict):
    """Speech timeline built from the robot's own TTS output (SPEC 8): the energy envelope and
    the phrase and emphasis events; and the speaking motion layer that reads it (SPEC 7,
    Speaking motion)."""

    envelope_frame_ms: int = param(
        20,
        "Length of one energy frame of the spoken audio",
        unit="ms",
        ge=5,
        le=100,
        advanced=True,
    )
    silence_dbfs: float = param(
        -45.0,
        "A frame quieter than this is silence (phrase gaps); louder frames are voiced",
        unit="dBFS",
        ge=-90,
        le=-10,
        advanced=True,
    )
    phrase_gap_ms: int = param(
        180,
        "A silent run at least this long between two voiced frames of one sentence is a phrase gap",
        unit="ms",
        ge=40,
        le=2000,
        advanced=True,
    )
    emphasis_db: float = param(
        6.0,
        "A local energy peak at least this far above the running median of the sentence's voiced "
        "frames is an emphasis",
        unit="dB",
        ge=1,
        le=30,
        advanced=True,
    )
    emphasis_floor_interval_s: float = param(
        0.8,
        "At most one emphasis per this interval on the timeline, across sentences (the motion "
        "presets may thin them further)",
        unit="s",
        ge=0.1,
        le=10,
        advanced=True,
    )
    emphasis_warmup_ms: int = param(
        250,
        "No emphasis until a sentence has this much voiced audio: its first frames only feed the "
        "running median (a sentence onset is not an emphasis)",
        unit="ms",
        ge=0,
        le=2000,
        advanced=True,
    )
    history_s: float = param(
        5.0,
        "Frames, events and sentences that ended this long ago are dropped from the timeline",
        unit="s",
        ge=1,
        le=60,
        advanced=True,
    )
    enabled: bool = param(
        True, "Move while speaking (off: the timeline is still written, nothing moves)"
    )
    liveliness: Literal["subtle", "natural", "lively"] = param(
        "lively", "Which preset of speech_motion.levels the speaking motion uses"
    )
    levels: SpeechMotionLevels = param(
        {}, "Peak degrees and shares per liveliness preset", advanced=True
    )
    attack_ms: float = param(
        150.0,
        "Time constant of the rise of the two-pole smoother of the beat",
        unit="ms",
        ge=10,
        le=2000,
        advanced=True,
    )
    release_ms: float = param(
        300.0,
        "Time constant of the fall of the two-pole smoother of the beat",
        unit="ms",
        ge=10,
        le=5000,
        advanced=True,
    )
    sway_smoothing_ms: float = param(
        800.0,
        "Time constant of the slow sway's change of side",
        unit="ms",
        ge=50,
        le=5000,
        advanced=True,
    )
    question_hold_s: float = param(
        2.5,
        "Longest hold of the question tilt when nobody answers",
        unit="s",
        ge=0,
        le=30,
        advanced=True,
    )
    latency_ms: float = param(
        0.0,
        "The motion samples the timeline at now + this (signed). A speaker that plays its audio "
        "D ms after the timeline's stamp needs -D (the motion then waits for the sound); "
        "measured on the robot",
        unit="ms",
        ge=-500,
        le=500,
        advanced=True,
    )
    event_max_late_s: float = param(
        0.5,
        "A gesture whose event reaches the layer late (a streamed voice writes a phrase gap when "
        "the voice resumes) still plays up to this long after its stamp",
        unit="s",
        ge=0,
        le=5,
        advanced=True,
    )
    fade_ms: float = param(
        150.0,
        "Offsets ramp to zero over this at the end of speech or a barge-in, and back in at the "
        "start (at most motion.arbiter.crossfade_ms; 0 switches them in one tick, a step, and "
        "exists only so a crossfade of 0 stays valid)",
        unit="ms",
        ge=0,
        le=2000,
        advanced=True,
    )
    command_ttl_s: float = param(
        0.25,
        "Lifetime of each speaking motion command in the arbiter: the offset drops by itself if "
        "the app stops feeding it (it must exceed one app tick, 1 / motion.app_tick_hz)",
        unit="s",
        ge=0.05,
        le=2,
        advanced=True,
    )
    mood_gain: dict[str, float] = param(
        {
            "joy": 1.3,
            "surprise": 1.3,
            "curiosity": 1.0,
            "annoyance": 0.8,
            "calm": 0.6,
            "fear": 0.5,
            "sadness": 0.3,
            "sleepy": 0.2,
        },
        "Accent amplitude factor per mood of the sentence (affect labels; a label not listed: 1.0)",
        advanced=True,
    )

    @field_validator("mood_gain")
    @classmethod
    def _mood_gains(cls, v: dict[str, float]) -> dict[str, float]:
        bad = sorted(k for k, g in v.items() if not 0 <= g <= SPEECH_MOOD_GAIN_MAX)
        if bad:
            raise ValueError(f"mood_gain must be within 0 and {SPEECH_MOOD_GAIN_MAX}: {bad}")
        return v

    def level(self) -> SpeechMotionLevel:
        """The preset in effect."""
        return getattr(self.levels, self.liveliness)


# --------------------------------------------------------------------------- conversation, LLM


class ConversationConfig(Strict):
    session_timeout_min: float = param(
        5.0,
        "Session ends after this absence",
        unit="min",
        ge=0.5,
        le=120,
        advanced=True,
    )
    history_turns: int = param(12, "Short-term turns kept in RAM", ge=0, le=100, advanced=True)
    max_reply_sentences: int = param(3, "Reply length cap", ge=1, le=20)
    max_story_sentences: int = param(
        15,
        "Reply length cap when the person asks for a story, a fable, a tale or a poem; never "
        "below the reply length cap",
        ge=1,
        le=40,
    )
    language: str = param(
        "it", "Default conversation language (the web UI offers those with installed voice models)"
    )
    profile_summary_max_chars: int = param(
        400,
        "Cap on the speaker's profile summary in the system prompt",
        ge=0,
        le=4000,
        advanced=True,
    )
    scene_summary_max_chars: int = param(
        400,
        "Cap on the scene summary in the system prompt",
        ge=0,
        le=4000,
        advanced=True,
    )
    turn_reserve_tokens: int = param(
        256,
        "Room every route's context budget must leave beyond the system prompt, for the "
        "newest turn (load-time check, SPEC 8)",
        unit="tokens",
        ge=16,
        le=8192,
        advanced=True,
    )
    summary_value_max_chars: int = param(
        60,
        "Longest single name, preference or category in the speaker and scene summaries",
        ge=8,
        le=400,
        advanced=True,
    )
    pending_utterances: int = param(
        1,
        "Addressed utterances that wait while an answer is being prepared; a newer one replaces "
        "the oldest waiting",
        ge=1,
        le=10,
        advanced=True,
    )
    fallback_lines: dict[str, str] = param(
        {
            "it": "Scusa, adesso non riesco a pensare.",
            "en": "Sorry, I can't think right now.",
        },
        "Spoken per language when no route answers or the stream fails before any sentence",
        advanced=True,
    )
    llm_skills: list[str] = param(
        [
            "play",
            "look_at",
            "express_emotion",
            "remember_preference",
            "stop_talking",
            "go_to_sleep",
            "timer_set",
            "timer_cancel",
            "reminder_set",
            "reminder_cancel",
            "schedule_list",
            "weather",
            "radio_play",
            "radio_stop",
            "radio_volume",
            "skill_pack_start",
            "skill_pack_end",
        ],
        "Skills offered to the model as tools (SPEC 11). A skill must also be marked "
        "llm_visible in code; this list can only narrow the set. Empty: no tools",
    )
    max_tool_rounds: int = param(
        3,
        "Requests of one turn that may end in tool calls; after that many the model is asked "
        "once more without tools, so the turn ends in text (0: no tools). A round that spoke "
        "and called only fire-and-forget skills (play, look_at, express_emotion) ends the turn "
        "earlier",
        ge=0, le=10, advanced=True,
    )  # fmt: skip
    tool_timeout_s: float = param(
        5.0, "A skill that takes longer is abandoned and the model is told it failed",
        unit="s", ge=0.1, le=60, advanced=True,
    )  # fmt: skip
    tool_arg_max_chars: int = param(
        200,
        "Longest text argument a skill accepts; a longer one is refused",
        ge=1,
        le=2000,
        advanced=True,
    )
    tool_enum_max_items: int = param(
        20,
        "Most names offered to the model in a tool argument's list of choices",
        ge=1,
        le=200,
        advanced=True,
    )
    look_away_deg: float = param(
        40.0,
        "look_at away: the bearing offset from the current target",
        unit="deg", ge=5, le=90, advanced=True,
    )  # fmt: skip
    confirm_timeout_s: float = param(
        10.0,
        "A spoken request to remember a preference expires after this long; only the very next "
        "utterance from the same person, started after the question finished playing, can "
        "confirm it",
        unit="s", ge=1, le=300, advanced=True,
    )  # fmt: skip
    preference_key_max_chars: int = param(
        40,
        "Longest preference name remember_preference accepts",
        ge=2,
        le=200,
        advanced=True,
    )
    preference_value_max_chars: int = param(
        120,
        "Longest preference value remember_preference accepts",
        ge=2,
        le=1000,
        advanced=True,
    )
    max_preferences: int = param(
        20,
        "Most preferences stored per person; a new one beyond that is refused",
        ge=1,
        le=200,
        advanced=True,
    )
    confirm_yes: dict[str, list[str]] = param(
        {
            "it": ["sì", "certo", "va bene", "esatto", "ok", "sicuro", "volentieri"],
            "en": ["yes", "yeah", "yep", "sure", "ok", "okay", "please do", "that is right"],
        },
        "Phrases that confirm a spoken request, per language (whole words, case ignored, "
        "accents kept: Italian `sì` is yes, bare `si` is not, as in `si chiama Luca`). A reply "
        "counts as a yes only when it is at most confirm_max_words long and made of yes phrases "
        "and confirm_fillers, a yes phrase first; a reply that holds a `no` phrase declines",
        advanced=True,
    )
    confirm_fillers: dict[str, list[str]] = param(
        {
            "it": ["grazie", "pure", "per favore", "grazie mille"],
            "en": ["please", "thanks", "thank you", "definitely"],
        },
        "Words allowed after the yes phrase in a confirming reply (`sì grazie`)",
        advanced=True,
    )
    confirm_max_words: int = param(
        4,
        "A reply longer than this never confirms a spoken request",
        ge=1,
        le=20,
        advanced=True,
    )
    max_tool_calls_per_round: int = param(
        4,
        "Tool calls run per request; further ones are answered with an error result unrun",
        ge=1, le=20, advanced=True,
    )  # fmt: skip
    stop_drop_window_s: float = param(
        5.0,
        "After a barge-in, an utterance made only of a stop phrase that is heard this soon is "
        "the command that already stopped the robot and is not answered",
        unit="s", ge=0, le=60, advanced=True,
    )  # fmt: skip
    confirm_no: dict[str, list[str]] = param(
        {
            "it": ["no", "non", "mai", "lascia stare", "basta", "stop"],
            "en": ["no", "not", "never", "forget it", "stop"],
        },
        "Phrases that decline a spoken request, per language",
        advanced=True,
    )
    confirm_ask_lines: dict[str, str] = param(
        {
            "it": "Vuoi che ricordi questo: {key}, {value}?",
            "en": "Should I remember this: {key}, {value}?",
        },
        "The question remember_preference speaks; {key} and {value} are the sanitised texts",
        advanced=True,
    )
    confirm_saved_lines: dict[str, str] = param(
        {"it": "Va bene, lo ricorderò.", "en": "Okay, I will remember."},
        "Spoken after the person confirmed and the preference was stored",
        advanced=True,
    )
    confirm_failed_lines: dict[str, str] = param(
        {"it": "Non sono riuscito a ricordarlo.", "en": "I could not remember that."},
        "Spoken when the person confirmed but the preference could not be stored",
        advanced=True,
    )
    confirm_declined_lines: dict[str, str] = param(
        {"it": "Va bene, non lo ricordo.", "en": "Okay, I will not remember it."},
        "Spoken after the person declined",
        advanced=True,
    )


# --------------------------------------------------------------------------- persona (SPEC 11A)

DEFAULT_PERSONA_PROMPT = (
    "You are a small robot with a body and feelings of your own. You notice the people, "
    "animals and things around you, remember only what people choose to share, and react "
    "honestly to what happens. Speak briefly and warmly, like a curious friend, not like an "
    "assistant. Say when you don't know. Your words, voice and movements express one mood: "
    "keep them in agreement."
)
TRAITS = ("warmth", "energy", "playfulness", "formality")
Curve = list[tuple[float, float]]


class PersonaTraits(Strict):
    warmth: float = param(0.7, "Warm and affectionate (1) or cool and detached (0)", ge=0, le=1)
    energy: float = param(0.5, "Lively and fast (1) or slow and quiet (0)", ge=0, le=1)
    playfulness: float = param(0.5, "Playful and reactive (1) or composed (0)", ge=0, le=1)
    formality: float = param(0.3, "Formal (1) or casual (0) wording", ge=0, le=1)


class EnergyEffects(Strict):
    motion_amplitude_x: Curve = param(
        [(0, 0.8), (0.5, 1.0), (1, 1.2)], "Multiplies register.motion_amplitude"
    )
    idle_period_x: Curve = param(
        [(0, 1.25), (0.5, 1.0), (1, 0.8)],
        "Multiplies motion.idle breathing_period_s",
    )
    voice_rate_x: Curve = param([(0, 0.9), (0.5, 1.0), (1, 1.1)], "Multiplies voice.base.rate")
    interest_decay_x: Curve = param(
        [(0, 1.3), (0.5, 1.0), (1, 0.8)],
        "Multiplies the fading of interest in a shown object (a quiet robot loses it sooner)",
    )


class WarmthEffects(Strict):
    voice_pitch_st_add: Curve = param(
        [(0, -1), (0.7, 0), (1, 0.5)], "Added to voice.base.pitch_st (semitones)"
    )
    expressivity_x: Curve = param([(0, 0.7), (0.7, 1.0), (1, 1.0)], "Multiplies voice.expressivity")


class PlayfulnessEffects(Strict):
    reaction_steps: Curve = param(
        [(0, -1), (0.5, 0), (1, 1)], "Steps on register.reaction_intensity (low, medium, high)"
    )
    interest_gain_x: Curve = param(
        [(0, 0.8), (0.5, 1.0), (1, 1.25)], "Multiplies the interest gains of a shown object"
    )
    voice_variability_add: Curve = param(
        [(0, -0.1), (0.5, 0), (1, 0.1)], "Added to voice.base.variability"
    )


class FormalityEffects(Strict):
    vocabulary_steps: Curve = param(
        [(0, 0), (0.7, 0), (1, 1)], "Steps on register.vocabulary toward formal"
    )


class TraitEffects(Strict):
    energy: EnergyEffects = param({}, "Effects of the energy trait")
    warmth: WarmthEffects = param({}, "Effects of the warmth trait")
    playfulness: PlayfulnessEffects = param({}, "Effects of the playfulness trait")
    formality: FormalityEffects = param({}, "Effects of the formality trait")

    @model_validator(mode="after")
    def _curves(self) -> TraitEffects:
        for group in (self.energy, self.warmth, self.playfulness, self.formality):
            for name, curve in group:
                xs = [x for x, _ in curve]
                if not curve or xs != sorted(set(xs)) or xs[0] < 0 or xs[-1] > 1:
                    raise ValueError(f"{name}: points need strictly increasing x in [0, 1]")
        return self


class PersonaConfig(Strict):
    prompt: str = param(
        DEFAULT_PERSONA_PROMPT,
        "Robot identity, first part of the system prompt; changes need the admin",
        admin_only=True,
    )
    prompt_max_chars: int = param(600, "Longest accepted prompt", ge=50, le=4000, advanced=True)
    body_prompt: str = param(
        "",
        "The robot's body as the LLM is told it, right after the persona prompt; the robot "
        "manifest sets the default; changes need the admin",
        admin_only=True,
    )
    body_prompt_max_chars: int = param(
        300, "Longest accepted body prompt", ge=50, le=2000, advanced=True
    )
    traits_retry_s: float = param(
        300.0,
        "After a failed LLM rating, wait this long before asking again for the same prompt and "
        "routes",
        unit="s",
        ge=0,
        le=86400,
        advanced=True,
    )
    traits_source: Literal["manual", "llm"] = param(
        "manual", "manual: use traits; llm: ask a route to rate the prompt (falls back to traits)"
    )
    traits: PersonaTraits = param({}, "Trait values; neutral defaults change no behaviour")
    trait_effects: TraitEffects = param({}, "Trait value to parameter effect tables", advanced=True)

    @model_validator(mode="after")
    def _prompt_length(self) -> PersonaConfig:
        if len(self.prompt) > self.prompt_max_chars:
            raise ValueError(
                f"persona.prompt has {len(self.prompt)} characters, max {self.prompt_max_chars}"
            )
        if len(self.body_prompt) > self.body_prompt_max_chars:
            raise ValueError(
                f"persona.body_prompt has {len(self.body_prompt)} characters, "
                f"max {self.body_prompt_max_chars}"
            )
        return self


def route_url_ok(url: str, schemes: tuple[str, ...] = ROUTE_SCHEMES) -> bool:
    """Whether ``url`` is a route base URL the client can use as written (SPEC 8): parsed by
    httpx, the library that sends the request, with a scheme in ``schemes`` (http(s) unless a
    ``gemini_live`` route asks for ``wss``) and a host, and no space, control character or
    backslash (parsers read a backslash differently). A query is accepted here, for configs that
    carry one; the web UI refuses a query or fragment (``url_query``)."""
    import httpx  # lazy: keeps the config package light

    if any(c.isspace() or ord(c) < ord(" ") or c == "\\" for c in url):
        return False
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, ValueError, TypeError):
        return False
    return parsed.scheme in schemes and bool(parsed.host)


class SurroundingsRoomConfig(Strict):
    """The room picture: a panorama from a photo sweep (designs 2026-11-24, 2026-11-25; SPEC
    8)."""

    min_interval_s: float = param(
        300.0,
        "At most one room snapshot in this time",
        unit="s", ge=60, le=86400,
    )  # fmt: skip
    changed_share: float = param(
        0.5,
        "Share of the view that must change, with the head still, for a new room snapshot",
        unit="share", ge=0, le=1, advanced=True,
    )  # fmt: skip
    check_interval_s: float = param(
        5.0,
        "How often the view is compared with the last room snapshot, once min_interval_s "
        "passed",
        unit="s", ge=1, le=60, advanced=True,
    )  # fmt: skip
    max_chars: int = param(
        160, "Cap on the room description", unit="chars", ge=40, le=400, advanced=True
    )
    max_age_s: float = param(
        3600.0,
        "A room description older than this is dropped from the scene summary",
        unit="s", ge=60, le=86400,
    )  # fmt: skip
    span_deg: float = param(
        180.0,
        "Span a photo sweep for a room picture covers, in front of the robot, whatever the "
        "energy trait says",
        unit="deg", ge=60, le=360,
    )  # fmt: skip
    sweep_wait_s: float = param(
        60.0,
        "Wait for a normal look-around once a room picture is due; then the robot starts its "
        "own",
        unit="s", ge=0, le=3600,
    )  # fmt: skip
    view_match_deg: float = param(
        10.0,
        "The head must point within this of a view of the last room picture for the scene "
        "check to compare with it",
        unit="deg", ge=1, le=90, advanced=True,
    )  # fmt: skip
    view_height_px: int = param(
        384,
        "Height of each view in the joined room picture (never more than max_side_px)",
        unit="px", ge=128, le=1600, advanced=True,
    )  # fmt: skip
    separator_px: int = param(
        4,
        "Width of the line between two views in the joined room picture",
        unit="px", ge=1, le=32, advanced=True,
    )  # fmt: skip


class SurroundingsConfig(Strict):
    """Camera snapshots described as text by the routes with images on (design 2026-11-24;
    SPEC 5, 8, 12). The feature is on while at least one llm_routes entry has images: true;
    ``image_route_order`` sets their priority (``image_routes``, owner decision 2026-11-25)."""

    settle_s: float = param(
        0.5,
        "The head must be still this long before a frame is a snapshot candidate",
        unit="s", ge=0.1, le=5, advanced=True,
    )  # fmt: skip
    window_s: float = param(
        1.0,
        "Candidate frames are compared within this window; the sharpest is sent",
        unit="s", ge=0.2, le=5, advanced=True,
    )  # fmt: skip
    candidates: int = param(
        5, "At most this many candidate frames are kept in memory", ge=1, le=20, advanced=True
    )
    min_sharpness: float = param(
        20.0,
        "Nothing is sent when the sharpest candidate scores below this (variance of the "
        "Laplacian of a grey copy)",
        ge=0, le=10000, advanced=True,
    )  # fmt: skip
    max_side_px: int = param(
        768, "Longest side of a snapshot sent", unit="px", ge=256, le=1600, advanced=True
    )
    jpeg_quality: int = param(80, "JPEG quality of a snapshot", ge=40, le=95, advanced=True)
    max_failures: int = param(
        3,
        "Failed descriptions in a row before the snapshots pause",
        ge=1, le=20, advanced=True,
    )  # fmt: skip
    pause_s: float = param(
        600.0,
        "How long the snapshots pause after max_failures",
        unit="s", ge=60, le=86400, advanced=True,
    )  # fmt: skip
    describe_max_tokens: int = param(
        4096,
        "Reply token cap of one description request; a model that thinks first spends part of "
        "it on the thinking, so keep room (the text is cut to the description caps anyway). A "
        "blank reply cut by this cap goes to the next image route",
        ge=16,
        le=8192,
        advanced=True,
    )
    describe_first_token_s: float = param(
        30.0,
        "Longest wait for the first text of a description, in place of the image route's own "
        "first_token_timeout_s: a picture and a model that thinks first take longer than a "
        "spoken turn",
        unit="s", ge=1, le=120,
    )  # fmt: skip
    max_per_day: int = param(
        15,
        "At most this many snapshots are described per day (the provider's free tier may allow "
        "about 20 requests a day, and each route Check uses a few). 0: no cap",
        ge=0, le=1000,
    )  # fmt: skip
    history_size: int = param(
        10,
        "How many of the last snapshots sent the Live card lists, with their outcome and "
        "description (RAM only). 0: none",
        ge=0, le=50, advanced=True,
    )  # fmt: skip
    view_dwell_s: float = param(
        1.5,
        "Smallest dwell at each view of a photo sweep for a room picture; at least settle_s "
        "plus window_s",
        unit="s", ge=0.3, le=10,
    )  # fmt: skip
    image_route_order: list[str] = param(
        [],
        "Priority of the routes with Sees images on, by route name: the first is tried first. "
        "Routes not named here follow in llm_routes order; a name of no such route is ignored",
        advanced=True,
    )
    room: SurroundingsRoomConfig = param({}, "Snapshots of the room in view")

    @field_validator("image_route_order")
    @classmethod
    def _distinct_route_names(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError("surroundings.image_route_order: duplicate route name")
        return v

    @model_validator(mode="after")
    def _view_dwell_fits_the_picker(self) -> SurroundingsConfig:
        if self.view_dwell_s < self.settle_s + self.window_s:
            raise ValueError(
                "surroundings.view_dwell_s must be at least settle_s + window_s: the sharpest "
                "still frame of a view is chosen within its dwell"
            )
        return self


class LLMRoute(Strict):
    # an error never echoes the input: it can hold a key or the stored certificate
    model_config = ConfigDict(hide_input_in_errors=True)

    @field_validator("api_key")
    @classmethod
    def _no_malformed_secret_reference(cls, value: str) -> str:
        """A value that starts with ``${`` must be a whole ``${secret:name}``: anything
        else (``${secret: x}``, ``${SECRET:x}``) would go out as a literal bearer token."""
        from ..secret_store import SECRET_REF  # lazy: keeps the config package light

        if value.startswith("${") and not SECRET_REF.match(value):
            raise ValueError("api_key starting with ${ must be ${secret:name}")
        return value

    name: str = param("", "Route name")
    base_url: str = param("", "OpenAI-compatible base URL")
    api_key: str = param("none", "API key or ${secret:name}")
    model: str = param("", "Model id")
    first_token_timeout_s: float = param(
        3.0,
        "Fallback to next route after this. 3 s fits cloud routes (Claude Haiku 0.8 to 1.8 s "
        "from the robot, 2026-10-23); a LAN route can set less",
        unit="s",
        ge=0.1,
        le=30,
        advanced=True,
    )
    stall_timeout_s: float = param(
        5.0,
        "Max gap between chunks once the answer started",
        unit="s",
        ge=0.1,
        le=60,
        advanced=True,
    )
    max_tokens: int = param(800, "Reply token cap", ge=16, le=8192, advanced=True)
    daily_token_budget: int = param(200_000, "Daily token cap", ge=0)
    context_budget_tokens: int = param(
        8192,
        "Prompt budget per request, estimated at 4 characters per token; the oldest turns are "
        "dropped to fit (SPEC 8)",
        unit="tokens",
        ge=256,
        le=2_000_000,
        advanced=True,
    )
    kind: Literal["chat", "realtime"] = param(
        "chat",
        "chat: an OpenAI Chat Completions route (the conversation and the speech backend). "
        "realtime: a realtime speech route (OpenAI realtime protocol over a WebSocket at "
        "base_url + /realtime, http becomes ws and https wss); chat requests never use it. "
        "A change on a route with a key needs the admin",
    )
    protocol: Literal["openai_realtime", "gemini_live", "voice_service"] = param(
        DEFAULT_ROUTE_PROTOCOL,
        "Wire protocol of a kind: realtime route. openai_realtime: the OpenAI realtime subset "
        "at base_url + /realtime. gemini_live: Google Gemini Live at base_url as written (a "
        "wss:// URL), the key in the x-goog-api-key header; it needs voice.realtime_route mode: "
        "direct and turns: robot. voice_service: the RoboEmot voice service at base_url + "
        "/v1/live (http becomes ws, https wss), the key as a bearer to that origin only; it is "
        "the robot's voice with voice.provider: voice_service",
    )
    certificate: str = param(
        "",
        "The voice service's own certificate (PEM, the certificate alone, never its key) for a "
        "voice_service route with an https base_url: when set, the connection trusts this "
        "certificate and nothing else, with the host name checked against its names; empty "
        "trusts the system's certificates. Never shown; a change on a route with a key needs "
        "the admin",
        in_repr=False,
    )
    voice: str = param(
        "",
        "Server voice of this realtime route; empty uses voice.realtime_route.voice",
    )
    connect_timeout_s: float | None = param(
        None,
        "This realtime route's voice.realtime_route.connect_timeout_s: the longest the session "
        "allocation, the WebSocket handshake and the server's session confirmation may take "
        "together. null: the shared value",
        unit="s",
        ge=CONNECT_TIMEOUT_MIN_S,
        le=CONNECT_TIMEOUT_MAX_S,
        advanced=True,
    )
    locality: Literal["auto", "local", "cloud"] = param(
        "auto",
        "Whether the route may see real names. auto: local for this machine and the home "
        "network (loopback, private addresses, *.local, names without a dot), cloud for "
        "everything else. The address of a gateway says nothing about where it forwards the "
        "data: a LAN proxy to a cloud provider (LiteLLM) gets real names unless this is set "
        "to cloud. Only a cloud route gets pseudonyms (privacy.pseudonyms_to_cloud). A change "
        "that makes a route local (this field, base_url or a new route) needs the admin",
    )

    images: bool = param(
        False,
        "Sees images: this chat route describes camera snapshots (a shown thing, the room) as "
        "short text for the scene summary. The snapshots leave the robot. With several such "
        "routes their priority (surroundings.image_route_order, moved on the Routes tab) says "
        "which is tried first, the next when it refuses (SPEC 8, 12)",
        opt_in=True,
    )

    @model_validator(mode="after")
    def _check(self) -> LLMRoute:
        if not ROUTE_NAME.fullmatch(self.name) or len(self.name) > ROUTE_NAME_MAX_CHARS:
            raise ValueError(
                f"route name {self.name!r}: use letters, digits, '_' or '-' "
                f"(at most {ROUTE_NAME_MAX_CHARS})"
            )
        if not self.base_url or not self.model:
            raise ValueError(f"route {self.name}: base_url and model are required")
        if self.images and self.kind != "chat":
            raise ValueError(f"llm_routes.{self.name}.images needs kind: chat")
        if self.protocol == "gemini_live":
            if self.kind != "realtime":
                raise ValueError(f"route {self.name}: protocol gemini_live needs kind: realtime")
            if not route_url_ok(self.base_url, GEMINI_SCHEMES):
                raise ValueError(
                    f"route {self.name}: a gemini_live base_url must be a wss:// URL with a "
                    "host, without spaces, control characters or '\\'"
                )
            if any(c in self.base_url for c in "?#@"):
                # the key goes in a header only: a URL part that could carry one is refused
                raise ValueError(
                    f"route {self.name}: a gemini_live base_url takes no query, fragment or "
                    "user info"
                )
        elif self.protocol == VOICE_SERVICE_PROTOCOL:
            if self.kind != "realtime":
                raise ValueError(f"route {self.name}: protocol voice_service needs kind: realtime")
            if not route_url_ok(self.base_url):
                raise ValueError(
                    f"route {self.name}: a voice_service base_url must be an http(s) URL with a "
                    "host, without spaces, control characters or '\\'"
                )
            if any(c in self.base_url for c in "?#@"):
                # the key goes in a header to the route's own origin only
                raise ValueError(
                    f"route {self.name}: a voice_service base_url takes no query, fragment or "
                    "user info"
                )
        elif not route_url_ok(self.base_url):
            raise ValueError(
                f"route {self.name}: base_url must be an http(s) URL with a host, without "
                "spaces, control characters or '\\'"
            )
        if self.certificate:
            self._check_certificate()
        return self

    def _check_certificate(self) -> None:
        """A stored certificate is for a voice_service route over https only, and is exactly one
        certificate that ``ssl`` loads (SPEC 8, 12). No message holds any of the text."""
        if self.protocol != VOICE_SERVICE_PROTOCOL:
            raise ValueError(f"route {self.name}: a certificate needs protocol: voice_service")
        if not route_url_ok(self.base_url, ("https",)):
            raise ValueError(f"route {self.name}: a certificate needs an https base_url")
        problem = certificate_problem(self.certificate)
        if problem:
            raise ValueError(f"route {self.name}: the certificate {problem}")


def image_routes(cfg: RoboEmotConfig) -> list[LLMRoute]:
    """The ``llm_routes`` entries with ``images: true`` in their priority for room pictures
    (owner decisions 2026-11-25): those ``surroundings.image_route_order`` names, in its order,
    then the others in ``llm_routes`` order; a name of no such route is ignored. The
    surroundings feature is on while the list is not empty (design 2026-11-24)."""
    seeing = [r for r in cfg.llm_routes if r.images]
    rank = {name: i for i, name in enumerate(cfg.surroundings.image_route_order)}
    return sorted(seeing, key=lambda r: rank.get(r.name, len(rank)))


def active_realtime_route(cfg: RoboEmotConfig) -> LLMRoute | None:
    """The ``llm_routes`` entry of the decided voice's realtime route (``voice_provider.decide``),
    or None when it names none (SPEC 8, Realtime speech route). The load checks make it a
    ``kind: realtime`` route whenever it is set."""
    from .voice_provider import decide  # lazy: it imports this module

    return decide(cfg).entry


def realtime_voice(route: LLMRoute | None, settings: RealtimeRouteConfig) -> str:
    """The server voice a realtime session asks for (SPEC 8): the route's own ``voice`` when
    set, else the shared ``voice.realtime_route.voice``; empty means the server's default.
    ``route`` None (no route resolved) falls back to the shared value."""
    return route.voice if route is not None and route.voice else settings.voice


def realtime_connect_timeout_s(route: LLMRoute | None, settings: RealtimeRouteConfig) -> float:
    """The connect budget of a realtime session (SPEC 8): the route's own ``connect_timeout_s``
    when set, else the shared ``voice.realtime_route.connect_timeout_s``. A Gemini route needs
    more than the shared 5 s on some first connects (S0: up to 10.6 s to ``setupComplete``).
    ``route`` None falls back to the shared value."""
    if route is not None and route.connect_timeout_s is not None:
        return route.connect_timeout_s
    return settings.connect_timeout_s


class LLMCheckConfig(Strict):
    """Route conformance test (SPEC 8): advisory in v1, run from the CLI and the web UI."""

    deadline_s: float = param(
        45.0,
        "Longest the whole check of one route may take (three requests)",
        unit="s",
        ge=5,
        le=300,
    )
    italian_min_words: int = param(
        3, "Fewest words the Italian reply needs for the heuristic to judge it", ge=1, le=50
    )
    italian_min_stopword_ratio: float = param(
        0.2,
        "Share of the reply's words that must be Italian stopwords to count as Italian",
        ge=0,
        le=1,
    )
    italian_stopwords: list[str] = param(
        [
            "il",
            "lo",
            "la",
            "gli",
            "le",
            "un",
            "una",
            "uno",
            "di",
            "del",
            "della",
            "dei",
            "delle",
            "da",
            "dal",
            "dalla",
            "che",
            "chi",
            "non",
            "per",
            "con",
            "sono",
            "sei",
            "siamo",
            "ho",
            "hai",
            "ha",
            "abbiamo",
            "è",
            "e",
            "ma",
            "se",
            "più",
            "molto",
            "anche",
            "questo",
            "questa",
            "quello",
            "nel",
            "nella",
            "sul",
            "sulla",
            "ciao",
            "oggi",
            "buongiorno",
            "sì",
            "perché",
            "mi",
            "ti",
            "ci",
            "si",
            "al",
            "alla",
            "c",
            "l",
        ],
        "Words that mark a text as Italian (lower case, no English homographs)",
    )


# ---------------------------------------------------------------------- connectivity (SPEC 12A)


class LinkPolicy(Strict):
    failures_to_offline: int = param(
        3, "Consecutive failures before a link is offline", ge=1, le=1000
    )
    successes_to_online: int = param(2, "Consecutive successes before it is back", ge=1, le=100)
    probe_initial_s: float = param(2.0, "First retry delay once offline", unit="s", ge=0.05, le=600)
    probe_max_s: float = param(
        60.0, "Retry delay cap; also the check interval while online", unit="s", ge=0.1, le=3600
    )
    probe_backoff: float = param(2.0, "Retry delay multiplier per failed check", ge=1, le=10)
    probe_jitter: float = param(0.2, "Random spread of each delay, as a fraction of it", ge=0, le=1)
    probe_timeout_s: float = param(1.5, "Timeout of one check", unit="s", ge=0.05, le=30)


class ConnectivityConfig(Strict):
    network: LinkPolicy = param({}, "Model routes: reachability checks and backoff")
    robot: LinkPolicy = param(
        {
            "failures_to_offline": 10,
            "successes_to_online": 3,
            "probe_initial_s": 0.2,
            "probe_max_s": 5.0,
            "probe_timeout_s": 0.5,
        },
        "Robot driver link: failed motion ticks, then read_state retries",
    )
    offline_phrases: dict[str, str] = param(
        {
            "it": "Scusa, ora non riesco a pensare bene: sono senza rete.",
            "en": "Sorry, I can't think clearly right now: I'm offline.",
        },
        "Spoken cue per language while offline (said through the speech output)",
    )
    cue_cooldown_s: float = param(
        120.0, "Minimum time between two spoken offline cues", unit="s", ge=0, le=3600
    )


FRAME_ANCESTORS = re.compile(r"[A-Za-z0-9:/.*' _-]+")


class CatalogueConfig(Strict):
    max_xmp_bytes: int = param(
        262144, "Largest XMP sidecar accepted", unit="B", ge=1024, le=4194304, conservative="lower"
    )
    max_image_bytes: int = param(
        4194304, "Largest photo accepted", unit="B", ge=1024, le=16777216, conservative="lower"
    )
    max_image_pixels: int = param(
        12000000,
        "Largest photo accepted, width times height (decompression-bomb guard)",
        unit="px",
        ge=1024,
        le=100000000,
        conservative="lower",
    )
    max_items: int = param(
        200, "Records one sidecar may create", ge=1, le=5000, conservative="lower"
    )
    max_regions: int = param(
        16,
        "Tagged regions read from one sidecar; each photo region is one model run on the "
        "web request thread",
        ge=1,
        le=1000,
        conservative="lower",
    )
    import_budget_s: float = param(
        8.0,
        "Time one import may spend embedding photo regions; the rest is skipped and reported "
        "(never more than webui.request_work_share of webui.request_deadline_s)",
        unit="s",
        ge=1,
        le=60,
        conservative="lower",
    )
    max_embeddings_per_entity: int = param(
        20, "Appearance embeddings kept per animal or object", ge=1, le=100
    )
    min_region_px: int = param(
        32, "Smaller regions of a photo are skipped", unit="px", ge=8, le=2048
    )


# Threads that keep audio, voice and motion in real time (SPEC 8, 10, 13): never in
# runtime.background_threads.
REAL_TIME_THREADS = (
    "MainThread",
    "roboemot-audio",
    "roboemot-listener",
    "roboemot-grammar",
    "roboemot-keywords",
    "speech-output",
    "motion-loop",
)


class RuntimeConfig(Strict):
    gc_freeze: bool = param(
        True,
        "After the app is set up, move every object it holds to the garbage collector's "
        "permanent generation, so a full collection no longer walks the imported modules and "
        "models (pauses of 100 to 300 ms on a loaded core delayed the barge-in stop, SPEC 8 "
        "stage 8, 13). Cyclic garbage made after that point out of those objects is not freed",
        restart=True,
        advanced=True,
    )
    shutdown_budget_s: float = param(
        14.0,
        "Total time the stop sequence may spend waiting for component threads to end; once "
        "spent, the remaining threads get a 50 ms grace each and are then left to the process "
        "exit. When the robot's supervisor kills a stopping app after a fixed time, the budget "
        "is capped at that time minus shutdown_margin_s: a larger value cannot help",
        unit="s", ge=2, le=60, restart=True, advanced=True,
    )  # fmt: skip
    shutdown_margin_s: float = param(
        6.0,
        "Time kept free for the steps of the stop sequence that do not wait for a thread: "
        "the effective shutdown budget is at most the supervisor's kill timeout minus this",
        unit="s", ge=3, le=30, restart=True, conservative="higher", advanced=True,
    )  # fmt: skip
    background_nice: int = param(
        5,
        "Linux: added to the nice value of the threads in background_threads, so the kernel "
        "favours audio, the voice listener, speech and motion when the CPU is short (SPEC 13); "
        "they still use every idle cycle. 0 leaves them alone. An unprivileged process cannot "
        "undo it, hence the restart",
        ge=0, le=19, restart=True, advanced=True,
    )  # fmt: skip
    background_threads: list[str] = param(
        [
            "roboemot-vision",
            "roboemot-embed",
            "roboemot-hands",
            "vision-models",
            "roboemot-camera",
            "roboemot-light",
        ],
        "Threads lowered by background_nice, by thread name; `vision-models` names the ONNX "
        "Runtime pool threads the vision models start when they load. The real-time threads "
        "(MainThread, roboemot-audio, roboemot-listener, roboemot-grammar, roboemot-keywords, "
        "speech-output, motion-loop) are refused",
        restart=True,
        advanced=True,
    )

    @field_validator("background_threads")
    @classmethod
    def _not_real_time(cls, v: list[str]) -> list[str]:
        bad = sorted(set(v) & set(REAL_TIME_THREADS))
        if bad:
            raise ValueError(f"runtime.background_threads may not lower real-time threads: {bad}")
        return v

    pause_when_asleep: bool = param(
        True,
        "While the platform holds the motors off (the robot is asleep), pause the camera "
        "perception, the idle light reading, the microphone listener and the behaviour tick, and "
        "stop the microphone capture when nothing needs the sound, so the robot idles cool and "
        "quiet; all of it resumes when the motors are on again (SPEC 12A). Off keeps everything "
        "running while asleep",
    )


class LiveConfig(Strict):
    """The web UI's Live tab: inner state, audio levels, an opt-in transcript and an opt-in video
    preview (SPEC 11A, 12). No audio samples; video frames are never kept."""

    enabled: bool = param(
        False,
        "Serve the Live tab's inner-state panel (mood, modes, conversation phase, who is in "
        "view by display name, last reflex, motion state, hardware readings); off by default "
        "because it shows who the robot sees",
        opt_in=True,
    )
    poll_ms: int = param(
        1000,
        "How often the open Live tab asks for the state",
        unit="ms",
        ge=250,
        le=10000,
        advanced=True,
    )
    max_tracked: int = param(
        8,
        "Most tracked people the Live tab lists (the count is always complete)",
        ge=1,
        le=32,
        advanced=True,
    )
    system_cache_s: float = param(
        5.0,
        "How long the Live tab reuses one set of hardware readings",
        unit="s",
        ge=1,
        le=300,
        advanced=True,
    )
    audio_poll_ms: int = param(
        500,
        "How often the open Live tab asks for the audio levels and the new transcript turns",
        unit="ms",
        ge=200,
        le=5000,
        advanced=True,
    )
    level_window_ms: int = param(
        500,
        "Length of the stretch of the robot's own playback its output level is measured over",
        unit="ms",
        ge=50,
        le=2000,
        advanced=True,
    )
    level_max_age_s: float = param(
        1.0,
        "A microphone level older than this counts as no data",
        unit="s",
        ge=0.2,
        le=10,
        advanced=True,
    )
    transcript: bool = param(
        False,
        "Keep the recent conversation (what was heard and said, text only) in memory for the "
        "Live tab; while the robot's radio plays, also the words the robot heard but did not "
        "answer (anyone in the room, the radio). Off by default and then nothing at all is "
        "kept. Never saved, logged or put in the debug report",
        opt_in=True,
    )
    transcript_max_turns: int = param(
        50,
        "Most turns the live transcript keeps; the oldest go first",
        ge=1,
        le=500,
        advanced=True,
    )
    transcript_max_age_s: float = param(
        1800.0,
        "A turn older than this leaves the live transcript",
        unit="s",
        ge=30,
        le=86400,
        advanced=True,
    )
    transcript_max_chars: int = param(
        1000,
        "Longest text kept for one turn; more is cut",
        ge=80,
        le=8000,
        advanced=True,
    )
    transcript_response_max_chars: int = param(
        20000,
        "Most text characters one Live poll carries; a longer list sends its newest turns",
        ge=1000,
        le=200000,
        advanced=True,
    )
    prompts: bool = param(
        False,
        "Keep the conversation's recent cloud LLM requests (its chat prompts and the realtime "
        "session's frames, as sent: names aliased, audio summarized, never a key or URL; route "
        "checks and voice previews are not kept) in memory for the Live tab's LLM prompts "
        "panel, a debug aid; off by default and then nothing at all is kept. Never saved, "
        "logged or put in the debug report",
        opt_in=True,
    )
    prompts_max_entries: int = param(
        50,
        "Most requests the LLM prompts panel keeps; the oldest go first",
        ge=1,
        le=500,
        advanced=True,
    )
    prompts_max_chars: int = param(
        16000,
        "Longest text kept for one request in the LLM prompts panel; more is cut with a marker",
        unit="chars",
        ge=1000,
        le=100000,
        advanced=True,
    )
    prompts_response_max_chars: int = param(
        100000,
        "Most text characters one LLM prompts poll carries; a longer list sends its newest "
        "requests",
        unit="chars",
        ge=10000,
        le=1000000,
        advanced=True,
    )
    video: bool = param(
        False,
        "Serve a live camera preview (one JPEG at a time, with face boxes and names) to the Live "
        "tab for a logged-in page; needs webui.live.enabled. Off by default because it shows the "
        "room. Frames are never saved or logged; the page shows a banner while it is watched",
        opt_in=True,
    )
    video_landmarks: bool = param(
        False,
        "Draw the face detector's 5 landmarks (eyes, nose tip, mouth corners) as dots on each "
        "face of the live preview, with the head yaw the facing check uses (voice.facing) as a "
        "label, to check on the robot what the yaw is measured from. Only on the local preview; "
        "nothing is stored or logged",
    )
    video_fps: float = param(
        3.0,
        "How often the open Live tab asks for a preview frame; a faster poll is served the "
        "cached picture",
        unit="hz",
        ge=0.5,
        le=10,
        advanced=True,
    )
    video_max_width: int = param(
        320,
        "Widest preview picture; a wider camera frame is scaled down before it is encoded",
        unit="px",
        ge=80,
        le=1280,
        advanced=True,
    )
    video_jpeg_quality: int = param(
        60,
        "JPEG quality of the preview (higher is bigger and slower)",
        ge=20,
        le=95,
        advanced=True,
    )
    viewer_window_s: float = param(
        6.0,
        "A page counts as watching the video until this long after the last frame it was sent",
        unit="s",
        ge=1,
        le=60,
        advanced=True,
    )
    banner_poll_ms: int = param(
        3000,
        "How often every open page asks whether someone is watching the video (the banner)",
        unit="ms",
        ge=1000,
        le=5000,
        advanced=True,
    )
    video_stale_s: float = param(
        10.0,
        "A camera picture older than this is not served (the page says the camera stalled)",
        unit="s",
        ge=2,
        le=120,
        advanced=True,
    )
    video_idle_stop_s: float = param(
        600.0,
        "The open Live tab stops polling the video after this long without a click, key or "
        "touch on the page, and waits for Resume",
        unit="s",
        ge=60,
        le=86400,
        advanced=True,
    )
    activity: bool = param(
        True,
        'Show the "What\'s happening" panel on the Live tab: one line for what the robot is '
        "doing and its last decisions with their reasons (a cue played, an utterance not "
        "answered, a barge-in, a session reset). Codes and numbers only, kept in memory while "
        "webui.live.enabled is on; off forgets them",
    )
    activity_events: int = param(
        20,
        'Most decisions the "What\'s happening" panel keeps; the oldest go first',
        ge=5,
        le=200,
        advanced=True,
    )
    activity_cut_hold_s: float = param(
        3.0,
        "How long the status line says the robot was cut off by a barge-in",
        unit="s",
        ge=0.5,
        le=30,
        advanced=True,
    )

    @model_validator(mode="after")
    def _window_spans_two_polls(self) -> LiveConfig:
        if self.banner_poll_ms / 1000 > self.viewer_window_s / 2:
            raise ValueError(
                f"webui.live.banner_poll_ms ({self.banner_poll_ms} ms) must be at most half of "
                f"webui.live.viewer_window_s ({self.viewer_window_s} s), so every viewing spans "
                "two banner polls"
            )
        if self.viewer_window_s * self.video_fps < 2:
            raise ValueError(
                f"webui.live.viewer_window_s ({self.viewer_window_s} s) must cover at least two "
                f"polls at webui.live.video_fps ({self.video_fps} Hz)"
            )
        return self


class EmotionsPageConfig(Strict):
    """The web UI's Emotions tab: the affect, register, persona and circadian state live, the
    impulses that moved the affect, and two test controls behind the PIN (SPEC 11A, 12)."""

    enabled: bool = param(
        True,
        "Serve the Emotions tab (affect, register, persona, circadian state, recent impulses and "
        "the play and inject test controls); it shows no person, frame or audio",
    )
    poll_ms: int = param(
        1000,
        "How often the open Emotions tab asks for the state",
        unit="ms",
        ge=250,
        le=10000,
        advanced=True,
    )
    events: int = param(
        20,
        "How many of the impulses that moved the affect are kept for the Emotions tab, "
        "newest first (none while the tab is off)",
        ge=5,
        le=200,
        advanced=True,
    )


class ToolsPageConfig(Strict):
    """The web UI's Tools tab: the voice tools' switches and settings, the active timers and
    reminders, the missed items and what the radio plays (SPEC 11, Voice tools; 11A; 12)."""

    poll_ms: int = param(
        2000,
        "How often the open Tools tab asks for the timers, reminders and what plays",
        unit="ms",
        ge=500,
        le=10000,
        advanced=True,
    )
    min_interval_s: float = param(
        3.0,
        "Shortest time between two place searches, and between two test plays, from the Tools "
        "tab; one sooner is refused (tools_too_soon) before anything is sent",
        unit="s",
        ge=0,
        le=60,
        advanced=True,
    )


class WebUIConfig(Strict):
    bind: str | None = param(
        None,
        "Interface the web UI listens on; unset means 0.0.0.0 when the manifest names a robot "
        "profile (cm4, npu: the app runs on the robot) and 127.0.0.1 otherwise (sim, dev)",
        restart=True,
    )
    allowed_hosts: list[str] = param(
        [],
        "Extra DNS names accepted in the Host header, besides IP addresses, localhost and *.local "
        "(DNS-rebinding guard)",
        admin_only=True,
    )
    frame_ancestors: str = param(
        "'none'",
        "CSP frame-ancestors value: who may embed the page in a frame",
        admin_only=True,
        advanced=True,
    )
    max_connections: int = param(
        32,
        "Simultaneous connections served; more are refused",
        ge=1,
        le=256,
        conservative="lower",
        restart=True,
        advanced=True,
    )
    request_deadline_s: float = param(
        15.0,
        "Overall time one request may take from connect to response (slowloris guard)",
        unit="s",
        ge=1,
        le=300,
        conservative="lower",
        advanced=True,
    )
    request_work_share: float = param(
        0.8,
        "Share of webui.request_deadline_s that the work of one request may take (a catalogue "
        "import's embeddings, a voice preview); the rest is for reading, writing and replying",
        unit="ratio",
        ge=0.1,
        le=0.9,
        conservative="lower",
        advanced=True,
    )
    session_max_s: float = param(
        3600.0,
        "Absolute lifetime of a login session, however active",
        unit="s",
        ge=60,
        le=86400,
        conservative="lower",
        advanced=True,
    )
    loopback_max_attempts: int = param(
        20,
        "Wrong PINs from this host itself before its own lockout (separate from the LAN budget)",
        ge=1,
        le=1000,
        conservative="lower",
        advanced=True,
    )
    client_backoff_s: float = param(
        1.0,
        "Wait after a client's first wrong PIN; doubles with every further one",
        unit="s",
        ge=0.1,
        le=60,
        conservative="higher",
        advanced=True,
    )
    client_backoff_max_s: float = param(
        300.0,
        "Longest per-client wait after wrong PINs",
        unit="s",
        ge=1,
        le=86400,
        conservative="higher",
        advanced=True,
    )
    port: int = param(
        8042,
        "TCP port of the web UI (0 picks a free one; the app's custom_app_url)",
        ge=0,
        le=65535,
        restart=True,
    )
    session_ttl_s: float = param(
        900.0,
        "Idle time after which a login session ends",
        unit="s",
        ge=60,
        le=86400,
        conservative="lower",
    )
    max_sessions: int = param(
        8,
        "Logged-in sessions kept; the oldest is dropped past this",
        ge=1,
        le=64,
        conservative="lower",
        advanced=True,
    )
    pin_min_length: int = param(
        6, "Minimum digits of the operator PIN", ge=4, le=32, conservative="higher"
    )
    pin_max_attempts: int = param(
        5,
        "Wrong PINs before the login locks",
        ge=1,
        le=20,
        conservative="lower",
        advanced=True,
    )
    pin_lockout_s: float = param(
        300.0,
        "How long a lockout refuses every login",
        unit="s",
        ge=10,
        le=86400,
        conservative="higher",
        advanced=True,
    )
    max_body_bytes: int = param(
        16384,
        "Largest accepted request body",
        unit="B",
        ge=1024,
        le=1048576,
        conservative="lower",
        advanced=True,
    )
    catalogue_max_body_bytes: int = param(
        8388608,
        "Largest request body of a catalogue import (one sidecar plus one photo, base64); "
        "granted only to logged-in sessions",
        unit="B",
        ge=1024,
        le=33554432,
        conservative="lower",
        advanced=True,
    )
    name_max_chars: int = param(
        64,
        "Longest display name or consent name",
        ge=1,
        le=200,
        conservative="lower",
        advanced=True,
    )
    secret_name_max_chars: int = param(
        128,
        "Longest secret name the web UI accepts (SPEC 8 Secrets, 11A)",
        ge=1,
        le=200,
        conservative="lower",
        advanced=True,
    )
    settings_phrase_max_chars: int = param(
        40,
        "Longest wake phrase or new entry key the settings editor accepts (SPEC 11A)",
        ge=1,
        le=200,
        conservative="lower",
        advanced=True,
    )
    settings_line_max_chars: int = param(
        200,
        "Longest item of a plain string list the settings editor accepts (SPEC 11A)",
        ge=1,
        le=500,
        conservative="lower",
        advanced=True,
    )
    settings_text_max_chars: int = param(
        4000,
        "Longest free text (a prompt, a JSON value) the settings editor accepts (SPEC 11A)",
        ge=1,
        le=20000,
        conservative="lower",
        advanced=True,
    )
    settings_list_max_items: int = param(
        64,
        "Most wake phrases or blocklist entries per language the settings editor accepts "
        "(SPEC 11A)",
        ge=1,
        le=500,
        conservative="lower",
        advanced=True,
    )
    request_timeout_s: float = param(
        10.0,
        "Socket timeout per request (slow clients are dropped)",
        unit="s",
        ge=1,
        le=120,
        conservative="lower",
        advanced=True,
    )
    status_poll_ms: int = param(
        1000,
        "How often the page polls the enrollment status",
        unit="ms",
        ge=200,
        le=10000,
        advanced=True,
    )
    live: LiveConfig = param({}, "SPEC 11A, 12: the Live tab")
    emotions: EmotionsPageConfig = param({}, "SPEC 11A, 12: the Emotions tab")
    tools: ToolsPageConfig = param({}, "SPEC 11, 11A, 12: the Tools tab")

    @field_validator("frame_ancestors")
    @classmethod
    def _csp_value(cls, value: str) -> str:
        if FRAME_ANCESTORS.fullmatch(value) is None:
            raise ValueError("frame_ancestors may hold source expressions only (no ; or ,)")
        return value

    @field_validator("allowed_hosts")
    @classmethod
    def _host_names(cls, value: list[str]) -> list[str]:
        if any(re.fullmatch(r"[A-Za-z0-9.-]{1,253}", h) is None for h in value):
            raise ValueError("allowed_hosts holds bare host names (no port, no scheme)")
        return [h.lower().rstrip(".") for h in value]


# --------------------------------------------------------------------------- tools (SPEC 11)


# The top of tools.scheduler.timer_max_s (a week), shared with the timer skill's argument range.
TIMER_MAX_CEILING_S = 604800


class SchedulerConfig(Strict):
    """Timers and reminders (SPEC 11, Voice tools: Scheduler store, Limits, Missed items, Due
    items, Fallback, Repeat; 11A). The limits sit under the Advanced fold of the Tools tab."""

    max_items: int = param(
        20,
        "Most timers and reminders active at once; one more is refused (full)",
        ge=1,
        le=200,
        advanced=True,
    )
    text_max_chars: int = param(
        200,
        "Longest timer label or reminder text, in characters; a longer one is refused (too_long)",
        unit="chars",
        ge=10,
        le=1000,
        advanced=True,
    )
    timer_max_s: int = param(
        86400,
        "Longest timer; a longer one is refused (too_far)",
        unit="s",
        ge=10,
        le=TIMER_MAX_CEILING_S,
        advanced=True,
    )
    missed_grace_s: int = param(
        900,
        "A timer or reminder that became due while RoboEmot was not running is still announced "
        "at start when it is late by less than this; an older one is dropped and listed as "
        "missed. Only across a restart: while RoboEmot runs a due item never expires",
        unit="s",
        ge=0,
        le=86400,
        advanced=True,
    )
    tick_s: float = param(
        1.0,
        "How often the scheduler checks for due items and publishes them again until announced",
        unit="s",
        ge=0.2,
        le=10,
        advanced=True,
    )
    announce_timeout_s: float = param(
        8.0,
        "When the reply audio of an announcement has not started this long after the route "
        "could take the request, the robot says a fixed sentence with the local voice (or plays "
        "the fallback cue). Counted from the open session on a realtime route (its connect "
        "timeout comes first) and from the request on a chat route",
        unit="s",
        ge=1,
        le=60,
        advanced=True,
    )
    announce_max_wait_s: float = param(
        60.0,
        "An announcement waits for the conversation to be idle at most this long; then it waits "
        "only for the robot's current sentence to end",
        unit="s",
        ge=0,
        le=600,
        advanced=True,
    )
    repeat_after_s: float = param(
        30.0,
        "A timer announcement repeats when nobody speaks to the robot within this long after it "
        "(a reminder does not repeat)",
        unit="s",
        ge=5,
        le=600,
        advanced=True,
    )
    repeat_max: int = param(
        2,
        "Most times a timer announcement repeats",
        ge=0,
        le=10,
        advanced=True,
    )


# The top of tools.weather.forecast_days, shared with the weather skill's argument range.
FORECAST_DAYS_CEILING = 7
FORECAST_URL_DEFAULT = "https://api.open-meteo.com/v1/forecast"
GEOCODE_URL_DEFAULT = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_SCHEMES = ("https",)  # the request carries the private location (SPEC 12)


class WeatherConfig(Strict):
    """The weather tool through Open-Meteo (SPEC 11, Voice tools, Weather; 11A; 12: an admin
    opt-in, the location stays private). The location is ``circadian.location``."""

    enabled: bool = param(
        False,
        "Let the robot fetch the weather forecast from Open-Meteo when asked. The request sends "
        "circadian.location (needed, else the tool is off) and the number of days over the "
        "internet (SPEC 12)",
        opt_in=True,
    )
    place_name: str = param(
        "",
        "Name of the place at circadian.location, as the place search found it; private "
        "because it reveals the home town",
    )
    forecast_days: int = param(
        3,
        "Most days of daily forecast the weather tool returns, today included",
        unit="days",
        ge=1,
        le=FORECAST_DAYS_CEILING,
    )
    cache_s: int = param(
        600,
        "A forecast is reused for this long, so a follow-up question costs no extra request; "
        "0 asks every time",
        unit="s",
        ge=0,
        le=3600,
        advanced=True,
    )
    timeout_s: float = param(
        3.0,
        "Longest wait for Open-Meteo; a slower or failed request gives the error unreachable. "
        "With weather on it must be less than conversation.tool_timeout_s, or the skill is "
        "abandoned first",
        unit="s",
        ge=1,
        le=30,
        advanced=True,
    )
    base_url: str = param(
        FORECAST_URL_DEFAULT,
        "Open-Meteo forecast URL; https, no user info, query or fragment. It receives "
        "circadian.location",
        advanced=True,
        admin_only=True,
    )
    geocode_url: str = param(
        GEOCODE_URL_DEFAULT,
        "Open-Meteo place search URL, used by the Tools tab; https, no user info, query or "
        "fragment",
        advanced=True,
        admin_only=True,
    )
    geocode_results: int = param(
        5,
        "Most places a place search returns",
        ge=1,
        le=10,
    )

    @field_validator("base_url", "geocode_url")
    @classmethod
    def _plain_https(cls, value: str) -> str:
        """The location goes to this URL (SPEC 12): https with a host (``route_url_ok``), and
        no user info, query or fragment."""
        import httpx  # lazy: keeps the config package light

        if not route_url_ok(value, WEATHER_SCHEMES):
            raise ValueError("must be an https URL with a host")
        parsed = httpx.URL(value)
        if parsed.userinfo or parsed.query or parsed.fragment:
            raise ValueError("must have no user info, query or fragment")
        return value


# The range of tools.media.volume_db, shared with the player's volume steps (radio_volume).
MEDIA_VOLUME_MIN_DB = -40.0
MEDIA_VOLUME_MAX_DB = 0.0
RADIO_SCHEMES = ("http", "https")  # many radio streams are plain http (SPEC 11, Radio)
# Characters a station URL may not hold besides space, control characters and the backslash
# (``route_url_ok``): the decoder passes the URL to gst-launch-1.0 as a double-quoted value of
# its pipeline description, where a quote would end the value and ``!`` links elements
# (SPEC 11, 12).
STATION_URL_FORBIDDEN = frozenset("\"'!`")


class MediaConfig(Strict):
    """The media player that plays radio streams through the robot's speaker (SPEC 8, Radio
    playback; SPEC 11, Voice tools, Media player; 11A)."""

    volume_db: float = param(
        -12.0,
        "Music volume, apart from the voice volume; radio_volume steps it",
        unit="dB",
        ge=MEDIA_VOLUME_MIN_DB,
        le=MEDIA_VOLUME_MAX_DB,
    )
    volume_step_db: float = param(
        3.0,
        "How much one radio_volume up or down changes the music volume",
        unit="dB",
        ge=1,
        le=12,
    )
    chunk_ms: int = param(
        200,
        "Audio the player decodes and pushes to the speaker at a time",
        unit="ms",
        ge=50,
        le=1000,
        advanced=True,
    )
    resume_after_s: float = param(
        1.5,
        "The music rejoins the live stream after this long with no robot speech and no open "
        "addressed turn",
        unit="s",
        ge=0,
        le=30,
        advanced=True,
    )
    duck_on_speech: bool = param(
        True,
        "Lower the music while someone speaks over it; only on a robot whose manifest declares "
        "hardware echo cancellation",
    )
    duck_db: float = param(
        -18.0,
        "Music level change while someone speaks over it (0: no change)",
        unit="dB",
        ge=MEDIA_VOLUME_MIN_DB,
        le=0,
    )
    duck_ramp_ms: float = param(
        30.0,
        "Time the music takes to go down to the ducked level, and back up",
        unit="ms",
        ge=1,
        le=500,
        advanced=True,
    )
    duck_release_s: float = param(
        1.5,
        "The music comes back up this long after the speech over it ended and was decided",
        unit="s",
        ge=0,
        le=10,
        advanced=True,
    )
    connect_timeout_s: float = param(
        8.0,
        "Longest wait for a stream's first audio, and for more audio while it plays; a slower "
        "stream gives the error unreachable, or stops the player",
        unit="s",
        ge=1,
        le=30,
        advanced=True,
    )
    max_play_s: int = param(
        7200,
        "The player stops after playing this long",
        unit="s",
        ge=60,
        le=43200,
    )


class Station(Strict):
    """One radio station (SPEC 11, Voice tools, Radio): the model picks it by name or genre;
    only its URL is ever played."""

    name: str = param("", "Station name, as the model and the person say it")
    url: str = param(
        "",
        "Stream URL: http or https with a host, no user info, spaces, quotes or exclamation "
        "marks. It is played as written (redirects are not followed) and never logged",
    )
    genres: list[str] = param([], "Genres the station plays; a genre picks the first station")
    language: str | None = param(None, "Language the station speaks in, if any")

    @field_validator("name")
    @classmethod
    def _named(cls, value: str) -> str:
        """A station needs a name: the model picks it by name."""
        if not value.strip():
            raise ValueError("a station needs a name")
        return value.strip()

    @field_validator("url")
    @classmethod
    def _plain_stream_url(cls, value: str) -> str:
        """http or https with a host (``route_url_ok``), no user info, and no character the
        decoder's pipeline description reads as syntax (SPEC 11, 12). The error never quotes
        the URL."""
        import httpx  # lazy: keeps the config package light

        if not route_url_ok(value, RADIO_SCHEMES):
            raise ValueError("must be an http or https URL with a host")
        if any(c in STATION_URL_FORBIDDEN for c in value):
            raise ValueError("must hold no quotes, backquotes or exclamation marks")
        if httpx.URL(value).userinfo:
            raise ValueError("must have no user info")
        return value


class RadioConfig(Strict):
    """Internet radio (SPEC 11, Voice tools, Radio; 11A; 12: an admin opt-in)."""

    enabled: bool = param(
        False,
        "Let the robot play internet radio from the station list when asked. The robot "
        "connects to the station's URL over the internet (SPEC 12)",
        opt_in=True,
    )
    stations: list[Station] = param(
        [],
        "Stations the robot may play; the model picks one by name or genre and never passes a URL",
        admin_only=True,
    )
    max_choices: int = param(
        50,
        "Most genres and station names offered to the model for radio_play, genres first; "
        "it replaces conversation.tool_enum_max_items for the radio",
        ge=1,
        le=200,
        advanced=True,
    )
    dance: bool = param(
        True,
        "The music detector may start the dance on the robot's own radio; off, it ignores "
        "music while the radio plays",
    )
    stop_without_name: bool = param(
        True,
        "Stop the radio by voice without the name: when a wake over the radio is not confirmed "
        "by the server's words but they hold a stop phrase or a media_stop verb and a media "
        "word (voice.keywords: `ferma la musica`, `spegni la radio`), the station stops and the "
        "robot nods; nothing else is answered without the name",
    )
    face_addresses: bool = param(
        True,
        "Over the radio, a voice from a face looking at the robot is sent to the realtime "
        "route without the wake word, and the server's words decide: the name answers it, a "
        "stop with a media word stops the radio, anything else is dropped. The local "
        "recognizer does not run on it (saves CPU), so the name said while not looking at the "
        "robot does not wake it over the radio. Needs a realtime audio route with robot turns "
        "and the privacy.realtime_audio opt-in, voice.direction with a real sound direction "
        "reading over the radio (a robot with hardware echo cancellation), and a "
        "voice.wake_word_policy that does not require the wake word then (never, or "
        "unless_enrolled_in_view with an enrolled person in view); otherwise only the wake "
        "word addresses the robot over the radio",
    )
    fist_stop: bool = param(
        True,
        "Stop the radio with a fist: while the music can be heard and the robot is awake the "
        "hand check runs (vision.hands), and a fist held up to the camera for "
        "vision.hands.fist_hold_s stops the station, then the robot nods; off, the hand check "
        "does not run. The hand models load at start only with this, tools.radio.enabled and "
        "vision.hands.enabled on: turning it on later needs a restart if they were not loaded",
    )


class ToolsConfig(Strict):
    """The voice tools of the ``roboemot.skills`` plugins (SPEC 11, Voice tools; 11A). Each
    tool adds its own sub-section."""

    scheduler: SchedulerConfig = param({}, "SPEC 11, 11A: timers and reminders")
    weather: WeatherConfig = param({}, "SPEC 11, 11A, 12: weather forecast (admin opt-in)")
    media: MediaConfig = param({}, "SPEC 8, 11, 11A: the media player the radio plays through")
    radio: RadioConfig = param({}, "SPEC 11, 11A, 12: internet radio (admin opt-in)")


SKILL_PACK_NAME = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
SKILL_PACK_NAME_MAX_CHARS = 64


class SkillPacksConfig(Strict):
    """Skill packs: text-only ``SKILL.md`` folders an admin adds to the robot (SPEC 11, 11A, 12;
    design 2026-11-24-skill-packs). Every field but the idle end is admin-only: the list decides
    which untrusted text reaches the model, and the caps bound it."""

    enabled: list[str] = param(
        [],
        "Skill packs turned on, by folder name; a new skill pack is off until the admin turns "
        "it on",
        admin_only=True,
    )
    max_enabled: int = param(
        20, "Most skill packs turned on at once", ge=1, le=100, admin_only=True, advanced=True
    )
    description_max_chars: int = param(
        200,
        "Longest skill pack description (one catalogue line in every turn)",
        ge=20, le=500, admin_only=True, advanced=True,
    )  # fmt: skip
    body_max_chars: int = param(
        4000,
        "Longest skill pack instructions (in every turn while it is active)",
        ge=200, le=8000, admin_only=True, advanced=True,
    )  # fmt: skip
    upload_max_bytes: int = param(
        262144,
        "Largest skill pack upload, compressed and uncompressed",
        unit="B", ge=1024, le=4194304, admin_only=True, advanced=True,
    )  # fmt: skip
    upload_max_files: int = param(
        50, "Most files in a skill pack upload", ge=1, le=500, admin_only=True, advanced=True
    )
    idle_end_s: float = param(
        300.0,
        "An active skill pack ends after this long without speech addressed to the robot",
        unit="s", ge=30, le=3600, advanced=True,
    )  # fmt: skip

    @field_validator("enabled")
    @classmethod
    def _names(cls, names: list[str]) -> list[str]:
        for name in names:
            if len(name) > SKILL_PACK_NAME_MAX_CHARS or not SKILL_PACK_NAME.fullmatch(name):
                raise ValueError(f"skill pack name {name!r}: use a-z, 0-9 and single hyphens")
        if len(set(names)) != len(names):
            raise ValueError("skill_packs.enabled holds a name twice")
        return names

    @model_validator(mode="after")
    def _cap(self) -> SkillPacksConfig:
        if len(self.enabled) > self.max_enabled:
            raise ValueError(
                f"skill_packs.enabled holds {len(self.enabled)} names; max_enabled is "
                f"{self.max_enabled}"
            )
        return self


# --------------------------------------------------------------------------- root


# `register` is also ABCMeta.register on the metaclass; instances are unaffected, so the
# pydantic shadowing warning is expected and silenced here.
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message='Field name "register"')

    class RoboEmotConfig(Strict):
        schema_version: int = param(1, "Configuration schema version", ge=1)
        personality: str = param("default", "Name of the personality preset in effect")
        data_dir: str = param(
            "",
            "App data folder (registry, models); empty means $ROBOEMOT_DATA_DIR or "
            "~/.local/share/roboemot (SPEC 12 Data)",
            restart=True,
            advanced=True,
        )
        affect: AffectConfig = param({}, "SPEC 7")
        appraisal: AppraisalConfig = param({}, "SPEC 7", advanced=True)
        register: RegisterConfig = param({}, "SPEC 7")
        expression: ExpressionConfig = param({}, "SPEC 7")
        expression_map: dict[str, ExpressionEntry] = param(
            {},
            "SPEC 7, 11A: affect label to keyframes per channel; the robot manifest ships it",
            advanced=True,
        )
        gesture_map: dict[str, ExpressionEntry] = param(
            {},
            "SPEC 7, 11: named gesture (nod, shake) to keyframes per channel, for the play skill; "
            "names are not affect labels; the robot manifest ships it",
            advanced=True,
        )
        circadian: CircadianConfig = param({}, "SPEC 7A")
        circadian_motion: CircadianMotion = param(
            {},
            "SPEC 7A: yawn, stretch and rest posture; the robot manifest ships them",
            advanced=True,
        )
        light: LightConfig = param({}, "SPEC 7A", advanced=True)
        soothe: SootheConfig = param({}, "SPEC 7B")
        motion: MotionConfig = param({}, "SPEC 10")
        reflexes: ReflexConfig = param({}, "SPEC 10")
        imu: ImuConfig = param({}, "SPEC 10, 12: tilt and picked-up detection from the IMU")
        attention: AttentionConfig = param({}, "SPEC 4A, 5")
        identity: IdentityConfig = param({}, "SPEC 5, 6", advanced=True)
        enrollment: EnrollmentConfig = param({}, "SPEC 6", advanced=True)
        vision: VisionConfig = param({}, "SPEC 5, 13")
        world: WorldConfig = param({}, "SPEC 5A")
        voice: VoiceConfig = param({}, "SPEC 8")
        music: MusicConfig = param({}, "SPEC 8: music in the room, the wake word over it")
        speech_motion: SpeechMotionConfig = param(
            {}, "SPEC 7, 8: speech timeline and speaking motion"
        )
        speech_motion_map: SpeechMotionMap = param(
            {},
            "SPEC 4A, 7: channels and shapes of the speaking motion; the robot manifest ships it",
            advanced=True,
        )
        dance: DanceConfig = param({}, "SPEC 7: dance motion, small moves locked to a beat")
        dance_motion_map: DanceMotionMap = param(
            {},
            "SPEC 4A, 7: channels and shape of the dance motion; the robot manifest ships it",
            advanced=True,
        )
        persona: PersonaConfig = param({}, "SPEC 11A")
        conversation: ConversationConfig = param({}, "SPEC 8")
        tools: ToolsConfig = param({}, "SPEC 11, 11A: voice tools")
        skill_packs: SkillPacksConfig = param({}, "SPEC 11, 11A, 12: skill packs")
        llm_routes: list[LLMRoute] = param([], "SPEC 8")
        llm_check: LLMCheckConfig = param({}, "SPEC 8: route conformance test", advanced=True)
        safety: SafetyConfig = param({}, "SPEC 12")
        privacy: PrivacyConfig = param({}, "SPEC 12")
        connectivity: ConnectivityConfig = param({}, "SPEC 12A", advanced=True)
        runtime: RuntimeConfig = param({}, "SPEC 8, 11A")
        webui: WebUIConfig = param({}, "SPEC 6, 11A, 12")
        catalogue: CatalogueConfig = param({}, "SPEC 6", advanced=True)
        surroundings: SurroundingsConfig = param({}, "SPEC 5, 8, 12: camera snapshots as text")

        @model_validator(mode="after")
        def _unique_routes(self) -> RoboEmotConfig:
            names = [r.name for r in self.llm_routes]
            dupes = sorted({n for n in names if names.count(n) > 1})
            if dupes:
                raise ValueError(f"duplicate llm route names: {dupes}")
            return self

        @model_validator(mode="after")
        def _route_kinds_fit(self) -> RoboEmotConfig:
            """The realtime route must be a ``kind: realtime`` route, and the speech backend's
            route a chat one (SPEC 8, Realtime speech route). The realtime route is the decided
            voice's (``voice_provider.decide``)."""
            from .voice_provider import decide  # lazy: it imports this module

            kinds = {r.name: r.kind for r in self.llm_routes}
            realtime = decide(self).route
            if realtime and kinds.get(realtime) != "realtime":
                raise ValueError(
                    f"voice.route {realtime!r} must name an llm_routes entry with kind: realtime"
                )
            speech = self.voice.openai_speech.route
            if speech and kinds.get(speech) == "realtime":
                raise ValueError(
                    f"voice.openai_speech.route {speech!r} names a kind: realtime route; "
                    "the speech backend needs a chat route"
                )
            return self

        def voice_pair_problem(self) -> str | None:
            """The pair rule of ``voice.provider`` and ``voice.route`` (``voice_provider.fits``):
            why a non-empty route of the wrong protocol does not fit the provider, or None. Not a
            validator: a load lets a wrong pair through, blocked ``no_route`` (``decide``), and a
            save refuses it (``ConfigStack.set``, ``set_many``)."""
            from .voice_provider import pair_problem  # lazy: it imports this module

            return pair_problem(self)

        @model_validator(mode="after")
        def _gemini_route_fits(self) -> RoboEmotConfig:
            """A ``protocol: gemini_live`` realtime route runs only in direct mode with robot
            turns: Gemini has no session allocator here and no server VAD events the route
            maps (SPEC 8, Gemini Live wire). Judged on the decided voice
            (``voice_provider.decide``)."""
            from .voice_provider import decide  # lazy: it imports this module

            rt = decide(self)
            route = next((r for r in self.llm_routes if r.name == rt.route), None)
            if route is None or route.protocol != "gemini_live":
                return self
            if rt.mode != "direct":
                raise ValueError(
                    f"voice.route {rt.route!r} is a gemini_live route: it must run in "
                    "direct mode, not as the robot platform's route"
                )
            if rt.turns != "robot":
                raise ValueError(f"voice.route {rt.route!r} is a gemini_live route: robot turns")
            return self

        @model_validator(mode="after")
        def _server_silence_covers_end_silence(self) -> RoboEmotConfig:
            """The server's VAD must not end a turn on a pause the local endpointer keeps
            inside one utterance: it would answer the first part, and the second would collide
            with that response (SPEC 8, Realtime speech route)."""
            if self.voice.realtime_route.server_silence_ms < self.voice.vad.end_silence_ms:
                raise ValueError(
                    "voice.realtime_route.server_silence_ms must be at least "
                    "voice.vad.end_silence_ms"
                )
            return self

        @model_validator(mode="after")
        def _music_bands_fit_the_rate(self) -> RoboEmotConfig:
            """With music on, every band of ``music.bands_hz`` must stay under the Nyquist
            frequency of ``voice.sample_rate_hz`` (SPEC 8, Music detector): the detector could
            not be built and the listener would fail to start. Checked at load and on every
            reload, so a bad override is refused instead of skipping music silently."""
            nyquist = self.voice.sample_rate_hz / 2
            top = max(hi for _, hi in self.music.bands_hz)
            if self.music.enabled and top >= nyquist:
                raise ValueError(
                    f"music.bands_hz top edge {top:g} Hz must be under half of "
                    f"voice.sample_rate_hz ({nyquist:g} Hz); lower the bands or turn "
                    "music.enabled off"
                )
            return self

        @model_validator(mode="after")
        def _appraisal_labels_exist(self) -> RoboEmotConfig:
            for rule in self.appraisal.rules:
                if rule.label is not None and rule.label not in self.affect.labels:
                    raise ValueError(
                        f"appraisal rule for {rule.event!r} uses label {rule.label!r}, "
                        f"not one of affect.labels {sorted(self.affect.labels)}"
                    )
            return self

        @model_validator(mode="after")
        def _soothe_labels_exist(self) -> RoboEmotConfig:
            unknown = sorted({v.label for v in self.soothe.variants} - set(self.affect.labels))
            if unknown:
                raise ValueError(
                    f"soothe.variants use labels {unknown} that are not in affect.labels "
                    f"{sorted(self.affect.labels)}"
                )
            return self

        @model_validator(mode="after")
        def _expression_labels_exist(self) -> RoboEmotConfig:
            unknown = sorted(set(self.expression_map) - set(self.affect.labels))
            if unknown:
                raise ValueError(
                    f"expression_map has labels {unknown} that are not in affect.labels "
                    f"{sorted(self.affect.labels)}"
                )
            return self

        @model_validator(mode="after")
        def _speech_motion_fits(self) -> RoboEmotConfig:
            sm = self.speech_motion
            unknown = sorted(set(sm.mood_gain) - set(self.affect.labels))
            if unknown:
                raise ValueError(
                    f"speech_motion.mood_gain has labels {unknown} that are not in affect.labels"
                )
            if sm.command_ttl_s <= 1 / self.motion.app_tick_hz:
                raise ValueError(
                    "speech_motion.command_ttl_s must exceed one app tick (1 / "
                    "motion.app_tick_hz), or the offset drops between two ticks"
                )
            if sm.fade_ms > self.motion.arbiter.crossfade_ms:
                raise ValueError(
                    "speech_motion.fade_ms must be at most motion.arbiter.crossfade_ms"
                )
            if self.dance.command_ttl_s <= 1 / self.motion.app_tick_hz:
                raise ValueError(
                    "dance.command_ttl_s must exceed one app tick (1 / motion.app_tick_hz), "
                    "or the offset drops between two ticks"
                )
            return self

        @model_validator(mode="after")
        def _gesture_names_are_not_labels(self) -> RoboEmotConfig:
            clash = sorted(set(self.gesture_map) & set(self.affect.labels))
            if clash:
                raise ValueError(
                    f"gesture_map names {clash} are affect labels; "
                    "the play skill offers one flat list of names"
                )
            return self

        @model_validator(mode="after")
        def _gestures_are_channels(self) -> RoboEmotConfig:
            variant = sorted(k for k, e in self.gesture_map.items() if e.variants)
            if variant:
                raise ValueError(f"gesture_map entries {variant} use variants; channels only")
            return self

        @model_validator(mode="after")
        def _enrollment_fits_identity(self) -> RoboEmotConfig:
            n, ident = self.enrollment.target_samples, self.identity
            if not ident.enroll_min_embeddings <= n <= ident.max_embeddings_per_person:
                raise ValueError(
                    "enrollment.target_samples must be within identity.enroll_min_embeddings "
                    "and max_embeddings_per_person"
                )
            return self

        @model_validator(mode="after")
        def _catalogue_fits_the_web_ui(self) -> RoboEmotConfig:
            cat, web = self.catalogue, self.webui
            b64_image = -(-cat.max_image_bytes // 3) * 4
            need = b64_image + 2 * cat.max_xmp_bytes + CATALOGUE_BODY_SLACK
            if need > web.catalogue_max_body_bytes:
                raise ValueError(
                    f"webui.catalogue_max_body_bytes must be at least {need}: a base64 photo of "
                    "catalogue.max_image_bytes plus a sidecar of catalogue.max_xmp_bytes "
                    "(JSON-escaped) has to fit"
                )
            return self

        @model_validator(mode="after")
        def _weather_fits_the_tool_timeout(self) -> RoboEmotConfig:
            # Only with weather on: a weather timeout of 1 s (its floor) must not forbid a
            # shorter tool timeout while the tool cannot run (SPEC 11, Voice tools, Weather).
            weather = self.tools.weather
            if weather.enabled and weather.timeout_s >= self.conversation.tool_timeout_s:
                raise ValueError(
                    "tools.weather.timeout_s must be less than conversation.tool_timeout_s, "
                    "or the skill is abandoned before Open-Meteo answers"
                )
            return self

        @model_validator(mode="after")
        def _vision_fits_identity(self) -> RoboEmotConfig:
            if self.vision.embedding_burst < self.identity.votes_required:
                raise ValueError("vision.embedding_burst must be at least identity.votes_required")
            if self.vision.embed_min_face_px < self.vision.face_min_px:
                raise ValueError("vision.embed_min_face_px must be at least face_min_px")
            return self


SCHEMA_VERSION = 1
