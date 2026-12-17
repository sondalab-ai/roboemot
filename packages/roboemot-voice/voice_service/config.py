"""Settings, read once from environment variables. README.md lists them all."""

import json
import os
from dataclasses import dataclass, field

ENGINE = os.getenv("TTS_ENGINE", "higgs")
# Languages Kitten-ASR's docs call usable, each with one of Kitten-TTS 2's voices.
KITTEN_VOICES = {
    "English": "Dante", "Italian": "Italian", "Spanish": "Spanish", "French": "French",
    "German": "German", "Portuguese": "Portuguese", "Russian": "Russian",
    "Dutch": "DutchWeatherPresenter", "Polish": "PolishNewsAnchor",
}
VOICES = KITTEN_VOICES if ENGINE == "kitten" else dict.fromkeys(KITTEN_VOICES, "Female")


def _voices():
    voices = {**VOICES, **json.loads(os.getenv("VOICES_JSON", "{}"))}
    if unknown := set(voices) - set(VOICES):
        raise ValueError(f"VOICES_JSON has unsupported languages: {sorted(unknown)}")
    return voices


@dataclass(frozen=True)
class Settings:
    host: str = os.getenv("HOST", "127.0.0.1")
    port: int = int(os.getenv("PORT", "8100"))
    api_key: str = os.getenv("VOICE_API_KEY", "")
    # HTTPS with your own certificate, or with one made here when HTTPS=1. See HTTPS in README.md.
    tls_cert: str = os.getenv("TLS_CERT", "")
    tls_key: str = os.getenv("TLS_KEY", "")
    https: bool = os.getenv("HTTPS", "").strip().lower() in ("1", "true", "yes", "on") or bool(os.getenv("TLS_CERT"))
    tls_folder: str = os.getenv("TLS_FOLDER", "tls")  # where the self-made one is kept

    llm_url: str = os.getenv("LLM_URL", "http://127.0.0.1:8888/v1").rstrip("/")
    llm_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "default")
    llm_timeout: float = float(os.getenv("LLM_TIMEOUT", "30"))
    # Extra request fields, e.g. {"chat_template_kwargs": {"enable_thinking": false}}
    llm_extra: dict = field(default_factory=lambda: json.loads(os.getenv("LLM_EXTRA_JSON", "{}")))
    persona: str = os.getenv("PERSONA", "You are a warm, helpful voice assistant.")

    # The helper that finds facts with registered skills and tools. Empty: the same model as above. See research/tools-and-layers.md.
    info_llm_url: str = os.getenv("INFO_LLM_URL", "").rstrip("/")
    info_llm_key: str = os.getenv("INFO_LLM_API_KEY", "")
    info_llm_model: str = os.getenv("INFO_LLM_MODEL", "")
    info_llm_extra: dict | None = field(default_factory=lambda: json.loads(os.environ["INFO_LLM_EXTRA_JSON"])
                                        if "INFO_LLM_EXTRA_JSON" in os.environ else None)
    info_tools: str = os.getenv("INFO_TOOLS", "native")  # or "text", for servers without tool calls
    # Tool results straight to the voice, without the helper writing them up: auto (when no skill has documents), on or off
    info_direct_results: str = os.getenv("INFO_DIRECT_RESULTS", "auto")
    # Tools the service runs itself, in every conversation (see voice_service/builtins.py): clock, calculator. Empty: none, and
    # without a registered context the voice's prompt is then the same as before 1.15.
    built_in_tools: str = os.getenv("BUILT_IN_TOOLS", "clock,calculator")
    # Where a program may send its own helper's requests (helper_model): comma-separated patterns, * as wildcard. Empty: nowhere.
    helper_model_urls: str = os.getenv("HELPER_MODEL_URLS", "https://*")
    max_context_chars: int = int(os.getenv("MAX_CONTEXT_CHARS", "16000"))
    tool_timeout: float = float(os.getenv("TOOL_TIMEOUT", "20"))
    max_tool_rounds: int = int(os.getenv("MAX_TOOL_ROUNDS", "4"))

    # Written by the dashboard. Once it exists it wins over PERSONA, VOICES_JSON and MAX_TAKES.
    profile_file: str = os.getenv("PROFILE_FILE", "profile.json")

    tts_engine: str = ENGINE  # or "kitten"
    tts_model: str = os.getenv("TTS_MODEL", "KittenML/kitten-tts-2")  # only for TTS_ENGINE=kitten
    asr_model: str = os.getenv("ASR_MODEL", "KittenML/kitten-asr-small-enhanced")
    device: str | None = os.getenv("DEVICE") or None
    voices: dict = field(default_factory=_voices)
    max_takes: int = int(os.getenv("MAX_TAKES", "2"))

    max_upload_bytes: int = int(float(os.getenv("MAX_UPLOAD_MB", "20")) * 1024 * 1024)
    max_audio_seconds: float = float(os.getenv("MAX_AUDIO_SECONDS", "60"))
    max_pending: int = int(os.getenv("MAX_PENDING", "4"))
    max_live: int = int(os.getenv("MAX_LIVE", "8"))

    session_turns: int = int(os.getenv("SESSION_TURNS", "10"))
    session_minutes: float = float(os.getenv("SESSION_MINUTES", "30"))
    max_sessions: int = int(os.getenv("MAX_SESSIONS", "1000"))

    @property
    def built_in_groups(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(g.strip().lower() for g in self.built_in_tools.split(",") if g.strip()))

    def check(self):
        if self.tts_engine not in ("higgs", "kitten"):
            raise SystemExit("TTS_ENGINE must be higgs or kitten.")
        if self.host not in ("127.0.0.1", "localhost", "::1") and not self.api_key:
            raise SystemExit("Set VOICE_API_KEY before listening on a network address (HOST).")
        if unknown := set(self.built_in_groups) - {"clock", "calculator"}:
            raise SystemExit(f"BUILT_IN_TOOLS: unknown {', '.join(sorted(unknown))}. Use clock, calculator or nothing.")
        if self.info_tools not in ("native", "text"):
            raise SystemExit("INFO_TOOLS must be native or text.")
        if self.info_direct_results not in ("auto", "on", "off"):
            raise SystemExit("INFO_DIRECT_RESULTS must be auto, on or off.")
        if bool(self.tls_cert) != bool(self.tls_key):
            raise SystemExit("Set both TLS_CERT and TLS_KEY, or neither.")
        for path in filter(None, (self.tls_cert, self.tls_key)):
            if not os.path.isfile(path):
                raise SystemExit(f"{path} does not exist (TLS_CERT or TLS_KEY).")
