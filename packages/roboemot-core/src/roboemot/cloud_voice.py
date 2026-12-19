"""The cloud-voice profile (SPEC 4A, Installer; SPEC 8, Realtime speech route; SPEC 11A): the
platform's realtime route, the keys the installer writes into ``app.yaml``
(``cloud_voice_config``) and the keys of the platform's choice in the web UI's voice switch
(``cloud_voice_profile``). A light module with no installer dependency."""

from __future__ import annotations

from dataclasses import dataclass

ROUTES_KEY = "llm_routes"  # a list keyed by route name: merged per entry, never whole
CLOUD_PROVIDER = "cloud"  # the voice.provider value (config.voice_provider.CLOUD)


@dataclass(frozen=True)
class CloudVoiceRoute:
    """The realtime speech route a platform offers for the cloud-voice profile (SPEC 4A,
    Installer; SPEC 8, Realtime speech route): the ``llm_routes`` entry (``name``, ``kind``,
    ``base_url``, ``model``; its key is ``${secret:<secret>}`` from the secret store), the
    ``voice.realtime_route.mode`` it needs, ``provider``, who receives the audio, as the
    opt-in question names it, and the transcript timeout that suits that server."""

    name: str
    kind: str
    base_url: str
    secret: str
    model: str
    mode: str
    provider: str
    transcript_timeout_s: float  # voice.realtime_route.transcript_timeout_s the profile writes

    def entry(self) -> dict[str, str]:
        """The ``llm_routes`` entry as the installer writes it into ``app.yaml``."""
        return {
            "name": self.name,
            "kind": self.kind,
            "base_url": self.base_url,
            "api_key": f"${{secret:{self.secret}}}",
            "model": self.model,
        }


def _common_keys(route: CloudVoiceRoute) -> dict[tuple[str, ...], object]:
    """The keys ``cloud_voice_config`` and ``cloud_voice_profile`` share: the skip tool and the
    tone tool; the platform's transcript timeout; the admin opt-in ``privacy.realtime_audio``;
    wake policy ``never`` with the voice-at-face and facing checks (facing needs direction). The
    one cloud-voice consent also covers audio the robot did not judge addressed
    (``privacy.realtime_audio_unaddressed``, owner decision 2026-11-05)."""
    rt = ("voice", "realtime_route")
    return {
        (*rt, "skip_tool"): True,
        (*rt, "tone_tool"): True,
        (*rt, "transcript_timeout_s"): route.transcript_timeout_s,
        ("privacy", "realtime_audio"): True,
        ("privacy", "realtime_audio_unaddressed"): True,
        ("voice", "wake_word_policy"): "never",
        ("voice", "direction", "enabled"): True,
        ("voice", "facing", "enabled"): True,
    }


def cloud_voice_config(route: CloudVoiceRoute) -> dict[tuple[str, ...], object]:
    """The keys the installer sets in ``app.yaml`` (SPEC 4A, Installer; SPEC 8, 12): the
    platform's route entry, the voice provider ``cloud`` through that route, and the common keys.
    The old keys the provider decides (the realtime route's switch, name, mode and input, the
    local backends) are not written: ``config.voice_provider`` gives them their values, the
    platform's from ``cloud_voice_profile``."""
    return {
        (ROUTES_KEY, route.name): route.entry(),
        ("voice", "provider"): CLOUD_PROVIDER,
        ("voice", "route"): route.name,
        **_common_keys(route),
    }


def cloud_voice_profile(route: CloudVoiceRoute) -> dict[str, object]:
    """The platform route's keys by dotted path, as the settings plugin's ``voice_profile`` gives
    them to the web UI's voice switch and to ``config.voice_provider``: the realtime route on
    through ``route`` in its mode, with the utterance's audio as its input, no local voice, and
    the common keys. ``voice.realtime_route.turns`` is not the profile's."""
    rt = "voice.realtime_route"
    return {
        f"{rt}.enabled": True,
        f"{rt}.route": route.name,
        f"{rt}.mode": route.mode,
        f"{rt}.input": "audio",
        "voice.backend": "none",
        "voice.fallback_backend": "none",
        **{".".join(path): value for path, value in _common_keys(route).items()},
    }
