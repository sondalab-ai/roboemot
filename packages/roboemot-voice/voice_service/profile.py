"""The character of the voice: who it is, its attitude and its voices. Saved to a file, applied live."""

import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .brain import EMOTIONS

OLD_EMOTIONS = {"joyful", "excited", "tender", "contemplative", "sad", "nervous", "surprised", "stern", "angry", "mundane"}
Trait = Field(0, ge=-2, le=2)  # 0 adds nothing to the prompt


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    format: Literal[2] = 2  # of the saved file
    name: str = Field("", max_length=40)
    persona: str = Field("", max_length=4000)
    length: Literal["short", "medium", "long"] = "medium"
    long_answers: bool = True  # stories and explanations may go past `length`

    warmth: int = Trait
    energy: int = Trait
    humour: int = Trait
    directness: int = Trait
    formality: int = Trait
    mood: Literal["respond", "mirror", "steady"] = "respond"
    emotions: list[str] = list(EMOTIONS)
    sounds: bool = True
    stress: bool = True  # of single words
    feel: bool = True    # first note, unheard, how the person feels. Takes a second longer
    quick: bool = True   # a short reaction first, and a thinking sound when even that takes a moment

    voices: dict[str, str]
    samples: Literal["generated", "human"] = "generated"  # what Higgs imitates
    delivery: Literal["stable", "expressive", "dramatic"] = "expressive"
    max_takes: int = Field(2, ge=1, le=5)

    @field_validator("emotions")
    @classmethod
    def known_emotions(cls, value):
        if unknown := set(value) - set(EMOTIONS):
            raise ValueError(f"unknown emotions: {sorted(unknown)}")
        # Mundane is the fallback for anything else, so it is always available.
        return [e for e in EMOTIONS if e in value or e == "mundane"]


class ProfileStore:
    """Holds the profile in use. Without a saved file, the environment variables decide."""

    def __init__(self, settings):
        self.path = Path(settings.profile_file).resolve()
        self.defaults = Profile(persona=settings.persona, voices=settings.voices,
                                max_takes=settings.max_takes)
        self.current, self.saved = self.defaults, False
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text("utf-8"))
                if data.get("format", 1) < 2 and set(data.get("emotions", ())) == OLD_EMOTIONS:
                    data["emotions"] = list(EMOTIONS)  # it allowed every tone there was, so also the new ones
                data["format"] = 2
                data["voices"] = {**self.defaults.voices, **data.get("voices", {})}
                self.current = Profile(**{**self.defaults.model_dump(), **data})
                self.check(self.current)
                self.saved = True
            except (OSError, ValueError, TypeError, AttributeError, ValidationError) as exc:
                raise SystemExit(f"{self.path} is not a valid profile. Fix or delete it.\n{exc}") from exc

    def check(self, profile, available=None):
        if set(profile.voices) != set(self.defaults.voices):
            raise ValueError(f"voices needs exactly these languages: {', '.join(sorted(self.defaults.voices))}")
        if available is not None and (unknown := set(profile.voices.values()) - set(available)):
            raise ValueError(f"unknown voices: {', '.join(sorted(unknown))}")

    def fit(self, available):
        """Replace saved voices that the voice engine does not have, for example after changing engines."""
        voices = {language: voice if voice in available else self.defaults.voices[language]
                  for language, voice in self.current.voices.items()}
        self.current = self.current.model_copy(update={"voices": voices})

    def save(self, profile):
        # Written next to the file and then swapped in, so a crash cannot leave half a profile.
        draft = self.path.with_name(self.path.name + ".tmp")
        draft.write_text(json.dumps(profile.model_dump(), ensure_ascii=False, indent=2) + "\n", "utf-8")
        os.replace(draft, self.path)
        self.current, self.saved = profile, True

    def reset(self):
        self.path.unlink(missing_ok=True)
        self.current, self.saved = self.defaults, False
