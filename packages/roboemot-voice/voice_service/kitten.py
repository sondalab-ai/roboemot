"""Kitten-TTS 2, kept as another way to speak. Not used unless TTS_ENGINE=kitten."""

import re

from .audio import shape
from .brain import EMOTIONS

# It knows ten emotions. The others become the nearest one.
TONES = {"amused": "joyful", "proud": "joyful", "relieved": "tender", "calm": "mundane", "longing": "sad",
         "ashamed": "sad", "scared": "nervous", "awed": "surprised", "confused": "nervous", "bitter": "stern",
         "disgusted": "angry", "whispering": "tender", "shouting": "excited"}
SOUNDS = ("laugh", "sigh")  # the ones it renders often enough

# Kitten's own tone tag hardly changes the sound, so the voice is shaped to match the tone:
# pitch in semitones, pace in percent, volume in dB. Mundane is the voice as it is.
SHAPES = {"joyful": (1.1, 5, 1), "excited": (1.7, 11, 2), "tender": (-0.5, -7, -2), "contemplative": (-0.6, -9, -1),
          "sad": (-1.3, -13, -3), "nervous": (0.9, 8, -1), "surprised": (1.6, 3, 1), "stern": (-1.1, -5, 1),
          "angry": (0.7, 7, 3)}
STRENGTH = {"stable": 0, "expressive": 1, "dramatic": 1.7}


def shaping(emotion: str, delivery: str, energy: int) -> tuple[float, float, float]:
    """Pitch, pace and volume for a passage, from its tone and from how energetic the character is."""
    strength = STRENGTH[delivery]
    pitch, pace, gain = (strength * part for part in SHAPES.get(emotion, (0, 0, 0)))
    return pitch + 0.25 * energy, 1 + (pace + 3 * energy) / 100, gain


def place_sound(text: str) -> str:
    """Move a sound between the first two sentences: elsewhere Kitten usually skips it."""
    found = re.search(r"<[a-z]+>", text)
    if not found:
        return text
    words = " ".join((text[:found.start()] + " " + text[found.end():]).split())
    words = re.sub(r"\s+([,.!?;:])", r"\1", words)
    first = re.search(r"[.!?]+\s+(?=\S)", words)
    return f"{words[:first.end()]}{found.group()} {words[first.end():]}" if first else text


class Kitten:
    memory = 0  # counted by PyTorch

    def __init__(self, settings):
        from kittenml import KittenTTS
        from kittenml.kittentts2.text import EXPRESSION_TAGS, VOCAL_EVENT_TAGS

        # Kitten reads unknown tags aloud, so refuse to start with one.
        if unknown := ({TONES.get(e, e) for e in EMOTIONS} - EXPRESSION_TAGS) | (set(SOUNDS) - VOCAL_EVENT_TAGS):
            raise SystemExit(f"Tags that Kitten-TTS does not support: {sorted(unknown)}")
        # "auto" uses the GPU of an Apple Silicon Mac through MLX, and PyTorch everywhere else.
        self.tts = KittenTTS(settings.tts_model, device=settings.device, backend="auto")
        self.backend = getattr(self.tts, "backend", None)
        self.rate, self.voices = self.tts.sample_rate, list(self.tts.available_voices)

    def close(self):
        pass

    def alive(self) -> bool:
        return True

    def thinking(self, *_):
        return None  # these sounds exist only for the voices of Higgs

    def markup(self, emotion: str, text: str, delivery: str, energy: int) -> str:
        text = text.replace("*", "")  # it cannot stress a word
        text = place_sound(re.sub(r"<([a-z]+)>", lambda m: m[0] if m[1] in SOUNDS else "", text))
        return f"[{TONES.get(emotion, emotion)}] {text}"

    def generate(self, emotion: str, text: str, language: str, voice: str, delivery: str, energy: int,
                 samples: str = "generated"):  # only Higgs imitates samples
        samples = self.tts.generate(self.markup(emotion, text, delivery, energy), voice=voice,
                                    preset="stable" if delivery == "stable" else "expressive",
                                    normalize=language == "English")  # its normaliser only knows English
        pitch, pace, gain = shaping(TONES.get(emotion, emotion), delivery, energy)
        return samples if (pitch, pace, gain) == (0, 1, 0) else shape(samples, self.rate, pitch, pace, gain)
