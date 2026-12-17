"""Talks to the language model's server: Unsloth Studio, or any OpenAI-compatible one."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from sondalab_palette.term import TermError

STUDIO_URL = "http://127.0.0.1:8888"
MODEL = "unsloth/gemma-4-26B-A4B-it-qat-GGUF"
VARIANT = "UD-Q4_K_XL"
CONTEXT = 8192
ALL = 99
# A Mac shares one memory between CPU and GPU, so moving parts of the model to RAM gains nothing there.
EXPERTS_IN_RAM = 0 if platform.system() == "Darwin" else ALL
# Extra fields the voice service sends with every request. Sampling values are Google's for Gemma 4.
EXTRA = {"enable_thinking": False, "temperature": 1.0, "top_p": 0.95, "top_k": 64}
# How different servers are told not to think first, which costs time and can use up the whole reply.
NO_THINKING = ({"enable_thinking": False}, {"chat_template_kwargs": {"enable_thinking": False}}, {"reasoning_effort": "none"})
SMALL = "KittenML/kitten-asr-small-enhanced"
MEDIUM = "KittenML/kitten-asr-medium-enhanced"
# GPU memory the voice service reaches through a long conversation with Higgs speaking, by speech recogniser (measured).
SPEECH_NEEDS_MB = {SMALL: 8000, MEDIUM: 10500}
MODEL_NEEDS_MB = 2500  # the recommended model with its experts in RAM, as Studio loads it
SPARE_MB = 700  # the desktop and small apps
HEARING = {"fast": SMALL, "accurate": MEDIUM}


@dataclass
class Setup:
    name: str
    about: str
    asr: str
    gpu_layers: int


def _setups() -> list[Setup]:
    return [Setup("Accurate and quick", "best hearing, language model on the GPU", MEDIUM, ALL),
            Setup("Quick replies", "language model on the GPU, hears a little less well", SMALL, ALL),
            Setup("Accurate hearing", "about four times fewer misheard words, language model in RAM, "
                  "first words about half a second later", MEDIUM, 0),
            Setup("Light", "small speech recogniser, language model in RAM", SMALL, 0)]


def _fits(s: Setup, total_mb: int) -> bool:
    return SPEECH_NEEDS_MB[s.asr] + (MODEL_NEEDS_MB if s.gpu_layers else 0) <= total_mb - SPARE_MB


def setups(total_mb: int | None) -> list[Setup]:
    """Ways to share the GPU that fit a card of this size, the suggested one first, at most two.
    Without an NVIDIA card (a Mac, or no GPU) the language model keeps all its layers on the GPU, as before."""
    every = _setups()
    if total_mb is None:
        return [every[1]]
    return [s for s in every if _fits(s, total_mb)][:2] or [every[3]]


def setup_for(asr: str, total_mb: int | None) -> Setup:
    """The quickest way to run with this speech recogniser that fits the card."""
    named = [s for s in _setups() if s.asr == asr] or [Setup("Own speech recogniser", asr, asr, ALL)]
    if total_mb is None:
        return named[0]
    asr_needs = SPEECH_NEEDS_MB.get(asr, SPEECH_NEEDS_MB[MEDIUM])
    return named[0] if asr_needs + MODEL_NEEDS_MB <= total_mb - SPARE_MB else Setup(named[-1].name, named[-1].about, asr, 0)


class BadKey(TermError):
    pass


class Unreachable(TermError):
    pass


class Busy(TermError):
    pass


class EmptyReply(TermError):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # a redirect would carry the key to another address


def clean_url(text: str) -> str:
    """Check an address that was typed in. Raises ValueError with what is wrong."""
    text = text.strip().rstrip("/")
    if "://" not in text:
        text = "http://" + text
    parts = urllib.parse.urlsplit(text)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.query:
        raise ValueError("Use an address like http://127.0.0.1:8888")
    parts.port  # raises ValueError when it is not a number
    return text


def call(method: str, url: str, key: str = "", body: dict | None = None, timeout: float = 30):
    local = urllib.parse.urlsplit(url).hostname in ("127.0.0.1", "localhost", "::1")
    handlers = [_NoRedirect] + ([urllib.request.ProxyHandler({})] if local else [])
    request = urllib.request.Request(url, method=method, headers={"Accept": "application/json"})
    if key:
        request.add_header("Authorization", f"Bearer {key}")
    if body is not None:
        request.add_header("Content-Type", "application/json")
        request.data = json.dumps(body).encode()
    path = urllib.parse.urlsplit(url).path
    try:
        with urllib.request.build_opener(*handlers).open(request, timeout=timeout) as response:
            answer = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise BadKey("The server refused the API key", f"{path} answered HTTP {exc.code}") from None
        detail = exc.read(300).decode(errors="replace").strip()
        if exc.code == 409:
            raise Busy("The language model server is busy", f"{path} answered HTTP 409. {detail}") from None
        raise TermError("The language model server failed", f"{path} answered HTTP {exc.code}. {detail}") from None
    except ValueError:
        raise TermError("The server sent no JSON", f"{url} is probably not a language model server") from None
    except OSError as exc:
        reason = getattr(exc, "reason", exc)
        raise Unreachable(f"Could not reach {url}", str(reason) or type(exc).__name__) from None
    # Studio reports a slow call that failed as HTTP 200, with the error in the body.
    if isinstance(answer, dict):
        for name in ("_deferred_error", "error", "detail"):
            if answer.get(name):
                raise TermError("The language model server failed", f"{path}: {json.dumps(answer[name])[:300]}")
    return answer


def models(url: str, key: str) -> list[str]:
    """Names of the models an OpenAI-compatible server offers. Loaded ones first, where it says so."""
    answer = call("GET", f"{url}/models", key)
    found = [m for m in (answer.get("data") if isinstance(answer, dict) else None) or [] if m.get("id")]
    return [m["id"] for m in sorted(found, key=lambda m: not m.get("loaded"))]


def try_reply(url: str, key: str, model: str, extra: dict) -> str:
    """Ask for one reply, so a wrong setting shows up now and not in the first conversation."""
    answer = call("POST", f"{url}/chat/completions", key, timeout=180, body={
        "model": model, "stream": False, "max_tokens": 200, **extra,
        "messages": [
            {"role": "system", "content": 'Answer with one JSON object and nothing else: '
                                          '{"emotion": "tender", "text": "<one short sentence in Italian>"}'},
            {"role": "user", "content": "Oggi ho perso il lavoro."}]})
    try:
        text = answer["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        text = None
    if not text or not str(text).strip():
        raise EmptyReply("The language model sent an empty reply", "it probably thinks first and uses up the whole reply",
                         "turn thinking off in the server, or with LLM_EXTRA_JSON")
    return str(text).strip()


def settings_that_reply(url: str, key: str, model: str) -> dict:
    """The extra request fields this server needs for a reply: none, or one that turns thinking off."""
    try:
        try_reply(url, key, model, {})
        return {}
    except EmptyReply as exc:
        empty = exc
    for extra in NO_THINKING:
        try:
            try_reply(url, key, model, extra)
            return extra
        except TermError:
            continue  # this server does not know that field, or ignores it
    raise empty


def free_gpu_mb() -> int | None:
    return _gpu_mb("free")


def total_gpu_mb() -> int | None:
    return _gpu_mb("total")


def _gpu_mb(what: str) -> int | None:
    if not (tool := shutil.which("nvidia-smi")):
        return None
    try:
        text = subprocess.run([tool, f"--query-gpu=memory.{what}", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=20).stdout
        return int(text.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class Studio:
    def __init__(self, url: str, key: str, gpu_layers: int | None = ALL):
        """gpu_layers None accepts the model with all layers on the GPU or none, for checking only."""
        self.url, self.key, self.gpu_layers = url, key, gpu_layers
        self.status = {}

    def refresh(self) -> dict:
        self.status = call("GET", f"{self.url}/api/inference/status", self.key)
        if not isinstance(self.status, dict) or "active_model" not in self.status:
            raise Unreachable(f"Could not find Unsloth Studio at {self.url}", "something else answers there")
        return self.status

    @property
    def loaded(self) -> str:
        return f"{self.status.get('model_identifier') or self.status.get('active_model') or ''}"

    def ready(self) -> bool:
        s = self.status
        return bool(
            s.get("model_identifier") == MODEL and s.get("gguf_variant") == VARIANT
            and s.get("is_vision") and not s.get("disable_vision")
            and s.get("gpu_memory_mode") == "manual"
            and (s.get("gpu_layers") == self.gpu_layers or self.gpu_layers is None and s.get("gpu_layers") in (0, ALL))
            and (s.get("n_cpu_moe") or 0) >= min(EXPERTS_IN_RAM, int(s.get("n_moe_layers") or 0))
            and s.get("context_length") == CONTEXT)

    def downloaded(self) -> bool:
        # Only a complete copy counts: loading a missing model would start a 14 GB download.
        cached = call("GET", f"{self.url}/api/hub/cached-gguf", self.key, timeout=120).get("cached") or []
        return any(c.get("repo_id") == MODEL and not c.get("partial") for c in cached)

    def unload(self):
        """Make room. Studio refuses while it is still answering a chat, so nothing is cut off."""
        try:
            call("POST", f"{self.url}/api/inference/unload", self.key, {"model_path": self.status.get("active_model")}, timeout=300)
        except Busy as exc:
            raise TermError("Studio is still using its model", exc.why, "wait for the chat to finish, then start again") from None
        self.refresh()

    def load(self):
        """Load the recommended model. Studio does this only when nothing is loaded, see unload()."""
        call("POST", f"{self.url}/api/inference/load", self.key, timeout=1200, body={
            "model_path": MODEL,
            "gguf_variant": VARIANT,
            "max_seq_length": CONTEXT,
            "gpu_memory_mode": "manual",
            "gpu_layers": self.gpu_layers,
            "n_cpu_moe": EXPERTS_IN_RAM,
            "disable_vision": False,  # keep image input, for other uses of the model
            "llama_extra_args": ["--no-mmproj-offload"],  # image part in RAM, to leave room for speech
            "speculative_type": "off",  # no helper model, for the same reason
            "n_parallel": 1,  # one reply at a time, with the whole context
            "require_idle": True,  # never push out a model that someone loaded in the meantime
        })
        for _ in range(10):
            self.refresh()
            if self.ready():
                return
            time.sleep(1)
        raise TermError("Studio loaded the model with other settings",
                        f"it reports {self.loaded} {self.status.get('gguf_variant')}, GPU layers "
                        f"{self.status.get('gpu_layers')}, context {self.status.get('context_length')}")
