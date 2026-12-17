"""Listening with Kitten-ASR, speaking with Higgs, and checking the result. One thread speaks and one listens: see app.py."""

import re
import threading
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

from .audio import SAMPLE_RATE
from .gpu import memory

GOOD_MATCH = 0.85   # share of words that must survive the round trip
MIN_MATCH = 0.5     # below this the audio is wrong, not just imperfect
SOUND_HEARD_AS = {"laugh": {"laugh", "chuckle"}, "sigh": {"sigh", "breath"},
                  "sniff": {"sniff", "sob", "sigh", "breath"}}


class EngineError(RuntimeError):
    """The voice engine could not speak."""


class SpeechError(RuntimeError):
    pass


@dataclass(frozen=True)
class Heard:
    text: str
    language: str
    emotions: list[str]
    delivery: list[str]
    sounds: list[str]


# Languages Kitten-TTS names its voices after. Any other voice is an English one.
VOICE_PREFIXES = ("Arabic", "Chinese", "Dutch", "French", "German", "Hindi", "Indonesian", "Italian",
                  "Japanese", "Korean", "Polish", "Portuguese", "Russian", "Spanish", "Turkish")


def voices_by_language(names, languages) -> dict[str, list[str]]:
    if not any(n.startswith(VOICE_PREFIXES) for n in names):
        return {language: sorted(names) for language in languages}  # these speak every language
    return {language: sorted(n for n in names if (not n.startswith(VOICE_PREFIXES) if language == "English"
                                                  else n.startswith(language)))
            for language in languages}


def _unique(values):
    return list(dict.fromkeys(v.lower() for v in values if v))


def similarity(a: str, b: str) -> float:
    a, b = (re.findall(r"\w+", t.lower()) for t in (a, b))
    return SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


def plausible(text: str, seconds: float) -> bool:
    """Whether this text takes about this long to say. Speech that went wrong usually runs on or breaks off."""
    return len(text) / 24 < seconds < len(text) / 8 + 1.8


class Speech:
    def __init__(self, settings):
        from kittenml import KittenASR

        self.s = settings
        if settings.tts_engine == "kitten":
            from .kitten import Kitten as Voice
        else:
            from .higgs import Higgs as Voice
        self.ears = threading.Lock()  # for people who talk, and for checking speech
        self.waiting = 0              # people who want to be heard now
        self.asr = KittenASR(settings.asr_model, device=settings.device)
        self.voice = Voice(settings)
        self.rate = self.voice.rate
        self.voices = list(self.voice.voices)
        if missing := set(settings.voices.values()) - set(self.voices):
            self.close()
            raise SystemExit(f"Unknown voices in VOICES_JSON: {sorted(missing)}")

    def close(self):
        self.voice.close()

    def gpu(self) -> dict | None:
        """GPU memory in bytes, counting every app that uses it. None without an NVIDIA GPU."""
        import torch
        if not torch.cuda.is_available() or str(self.s.device or "cuda").startswith("cpu"):
            return None
        free, total = memory()
        return {"name": torch.cuda.get_device_name(), "free": free, "total": total,
                "speech": torch.cuda.memory_reserved() + self.voice.memory}

    def place(self) -> str:
        """Where the models run, in words."""
        if gpu := self.gpu():
            return gpu["name"]
        if self.voice.backend in ("mlx", "metal"):
            return "this Mac: speaking on the GPU, listening on the CPU"
        return "the CPU"

    def hear(self, samples: np.ndarray, rate: int, language: str | None) -> Heard:
        """Listen to a person, who goes before any checking."""
        self.waiting += 1
        try:
            return self.listen(samples, rate, language)
        finally:
            self.waiting -= 1

    def listen(self, samples: np.ndarray, rate: int = SAMPLE_RATE, language: str | None = None) -> Heard:
        import torch
        with self.ears:
            r = self.asr.transcribe_detailed((samples, rate), language=language)[0]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()  # give spare memory back: a 12 GB card has little to share
        return Heard(r.text.strip(), (r.language or "").split(",")[0].strip(),
                     _unique(s["tag"] for s in r.emotions), _unique(s["tag"] for s in r.delivery),
                     _unique(w.get("nv-event") for w in r.word_annotations))

    def thinking(self, language: str, profile, words: bool, avoid: str = ""):
        """(name, audio) of a short sound for while the answer is being made, or None."""
        return self.voice.thinking(language, profile.voices[language], profile.samples, words, avoid)

    def sent(self, reply, profile) -> str:
        """The text the voice engine gets for this passage, with its tags."""
        return self.voice.markup(reply.emotion, reply.text, profile.delivery, profile.energy)

    def speak(self, reply, language: str, profile, hurry: bool = False, check: bool | None = True) -> tuple[np.ndarray, int, float | None]:
        """Return (audio, takes used, word match). Retries when words or the sound are missing.

        In a hurry, because someone is listening and would hear a gap, only wrong words are worth a retry.
        With `check` None, a person who talks meanwhile goes first. Without `check` nobody listens to it first, unless it is oddly short or long. The word match is then None."""
        best = None
        for take in range(1, profile.max_takes + 1):
            try:
                audio = self.voice.generate(reply.emotion, reply.text, language, profile.voices[language],
                                            profile.delivery, profile.energy, profile.samples)
            except EngineError as exc:
                raise SpeechError(str(exc)) from exc
            if (not check if check is not None else self.waiting) and plausible(reply.plain, len(audio) / self.rate):
                return audio, take, None
            heard = self.listen(audio, self.rate, language)
            match = similarity(reply.plain, heard.text)
            sound_ok = not reply.sound or bool(SOUND_HEARD_AS[reply.sound] & set(heard.sounds))
            score = match + (0.1 if sound_ok else 0)
            if best is None or score > best[0]:
                best = (score, audio, match)
            if match >= GOOD_MATCH and sound_ok or hurry and match >= MIN_MATCH:
                break
        if best[2] < MIN_MATCH:
            raise SpeechError("The generated speech did not match the reply.")
        return best[1], take, best[2]
