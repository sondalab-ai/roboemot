"""Higgs TTS 3, which does the speaking. It runs in audio.cpp, a separate program that this starts and stops.

The weights are for research and personal use. A commercial product or service needs a licence from Boson AI.
"""

import hashlib
import io
import json
import logging
import os
import platform
import random
import re
import shutil
import socket
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path

import httpx
import soundfile as sf

from .brain import EMOTIONS, SOUNDS, one_sound
from .gpu import memory
from .speech import EngineError

log = logging.getLogger("voice_service")

# Both are pinned. The checksums are the ones GitHub publishes for these files.
MODEL = ("audio-cpp/audio.cpp-gguf", "Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-q8_0.gguf",
         "d10b30545a7488e023baf7e34833c26a431734d7")
RELEASE = "v0.9.6-unsloth.1"
DOWNLOAD = f"https://github.com/unslothai/audio.cpp/releases/download/{RELEASE}/audio-{RELEASE}-bin-"
BUILDS = {
    ("Windows", "AMD64", "13"): ("windows-x64-cuda13.zip", "8f69122ae731352f308e8a6f03eb958a4a9e2434c27506d5db74da6e4e1e7c32"),
    ("Windows", "AMD64", "12"): ("windows-x64-cuda12.zip", "8623622242dd96002aa241180c533223f39da3627c75a92b1d32bd6c0ea6cde8"),
    ("Linux", "x86_64", "13"): ("ubuntu-x64-cuda13.tar.gz", "65d132395d4ab02c65f88344cd366c24efdc13b651315abf695edaf960e3786b"),
    ("Linux", "x86_64", "12"): ("ubuntu-x64-cuda12.tar.gz", "75816f72c16c6c65627edd38d1d2bc8fefb4619cc253a33b946c786b28eddaf6"),
    ("Darwin", "arm64", "metal"): ("macos-arm64-metal.tar.gz", "d7087ba9b135f5272745db750090a8dfea6afb6aa6c53c583af7a54310c709c8"),
}
INSTEAD = "Set TTS_ENGINE=kitten to speak with Kitten-TTS 2."

# A tag makes the voice sing less, above all where a phrase ends. So the tones that the recording carries well by
# itself have none, see MOODS.
TONES = {
    "joyful": "", "tender": "", "calm": "", "contemplative": "", "relieved": "", "sad": "", "nervous": "",
    "mundane": "",
    "excited": "<|emotion:enthusiasm|>", "amused": "<|emotion:amusement|>",
    "proud": "<|emotion:pride|>",
    "longing": "<|emotion:longing|>", "ashamed": "<|emotion:shame|>",
    "scared": "<|emotion:fear|><|prosody:expressive_high|>", "surprised": "<|emotion:surprise|>",
    "awed": "<|emotion:awe|>", "confused": "<|emotion:confusion|>", "stern": "<|emotion:determination|>",
    "angry": "<|emotion:anger|>", "bitter": "<|emotion:bitterness|>", "disgusted": "<|emotion:disgust|>",
    "whispering": "<|style:whispering|>", "shouting": "<|style:shouting|>",
}
# Higgs wants the sound spelled out after its tag. These spellings come out as sounds, not as words.
NOISES = {"laugh": "<|sfx:laughter|>Hehe,", "sigh": "<|sfx:sigh|>Haah,", "sniff": "<|sfx:sniff|>Sff,"}
# With no words after them it often leaves these out. A laugh works anywhere.
LAST = re.compile(r"\s*(<(?:sigh|sniff)>)(\W*)$")
# Without punctuation before a sound, it sometimes stops there and leaves out the rest.
RUN_ON = re.compile(r"(?<=[\w*\"'\u00bb\u201d])\s+(?=<(?:laugh|sigh|sniff)>\s*(\w?))")
SENTENCE_END = re.compile(r"[.!?\u2026]+[\"'\u00bb\u201d]*\s+(?=\S)")
# Higgs imitates a recording, and copies its mood as well. So each voice has one recording
# per mood and language. In another language the voice would drift, up to a man turning into a woman.
VOICES = ("Female", "Male")
MOODS = {
    "happy": ("joyful", "amused", "proud"),  # a smile, as in a conversation
    "bright": ("excited", "surprised", "awed"),  # an outburst
    "warm": ("tender", "relieved", "calm", "contemplative", "mundane", "whispering"),
    "sad": ("sad", "ashamed", "longing"),
    "angry": ("angry", "bitter", "disgusted", "stern", "shouting"),
    "afraid": ("scared", "nervous", "confused"),
}
MOOD_OF = {tone: mood for mood, tones in MOODS.items() for tone in tones}
RECORDINGS = Path(__file__).with_name("voices")  # transcripts are in voices.json
HUMAN = RECORDINGS / "human"  # real people, where there are good recordings. See CREDITS.md there
THINKING = RECORDINGS / "thinking"  # short sounds for while it thinks, made in advance: <samples>-<voice>-<kind>-<language>
DELIVERY = {"stable": "<|prosody:expressive_low|>", "expressive": "", "dramatic": "<|prosody:expressive_high|>"}
# There is no tag for stressing a word. A short break and capitals make it higher, louder and longer.
STRESSED = re.compile(r"(^|[^\w\s]\s*|\s+)\*([^*]+)\*")
PACE = {-2: "<|prosody:speed_slow|>", 2: "<|prosody:speed_fast|>"}
assert set(TONES) == set(MOOD_OF) == set(EMOTIONS) and set(NOISES) == set(SOUNDS)

# The sampling of the model's authors. With audio.cpp's narrower defaults one clip in ten never ended.
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 50}
FRAMES = 25          # audio tokens per second
START_WITHIN = 180   # seconds
RATE = 24000

# Runs the engine and stops it when this service ends, however it ends: the pipe then closes by itself.
KEEPER = ("import os, subprocess, sys, threading\n"
          "p = subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL)\n"
          "def follow():\n"
          "    while os.read(0, 1):\n"
          "        pass\n"
          "    p.kill()\n"
          "threading.Thread(target=follow, daemon=True).start()\n"
          "os._exit(p.wait() & 255)\n")


def place_sound(text: str) -> str:
    """Move a sigh or a sniff from the end to just before the last sentence."""
    found = LAST.search(text)
    if not found or not (words := text[:found.start()]):
        return text
    if words[-1].isalnum():
        words += found[2].strip()
    ends = [m.end() for m in SENTENCE_END.finditer(words)]
    at = ends[-1] if ends else 0
    return f"{words[:at]}{found[1]} {words[at:]}"


def _build(device: str | None) -> tuple[str, str, str]:
    """(file, checksum, backend) for this computer."""
    import torch
    if not str(device or "").startswith("cpu"):
        if torch.cuda.is_available() and torch.version.cuda:
            kind, backend = torch.version.cuda.split(".")[0], "cuda"
        else:
            kind = backend = "metal"
        if build := BUILDS.get((platform.system(), platform.machine(), kind)):
            return *build, backend
    raise EngineError("Higgs needs an NVIDIA graphics card on Windows or Linux, or a Mac with Apple Silicon.")


def _engine(name: str, checksum: str) -> Path:
    """The audio.cpp program, downloaded once."""
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "roboemot-extra"
    home = cache / f"audio.cpp-{RELEASE}-{name.split('.')[0]}"
    exe = "audiocpp_server.exe" if os.name == "nt" else "audiocpp_server"
    if found := next(home.rglob(exe), None):
        return found
    log.info("downloading the voice engine")
    cache.mkdir(parents=True, exist_ok=True)
    # Unpacked next to its place and then moved there, so a broken download is never mistaken for a good one.
    with tempfile.TemporaryDirectory(dir=cache, prefix="unpack-") as folder:
        archive, digest = Path(folder) / name, hashlib.sha256()
        with httpx.stream("GET", DOWNLOAD + name, follow_redirects=True, timeout=60) as response, archive.open("wb") as out:
            response.raise_for_status()
            for part in response.iter_bytes(1 << 20):
                digest.update(part)
                out.write(part)
        if digest.hexdigest() != checksum:
            raise EngineError("The voice engine did not arrive intact. Start the service again.")
        unpacked = Path(folder) / "engine"
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(unpacked)
        else:
            with tarfile.open(archive) as t:
                t.extractall(unpacked, filter="data")
        shutil.rmtree(home, ignore_errors=True)
        unpacked.rename(home)
    return next(home.rglob(exe))


def _libraries() -> list[str]:
    """Where PyTorch keeps the CUDA libraries, which the engine needs too."""
    packages = Path(sysconfig.get_path("purelib"))
    return [str(p) for p in (packages / "torch" / "lib", *packages.glob("nvidia/**/lib")) if p.is_dir()]


class Higgs:
    """Speaks with two voices, a female and a male one, in every language."""

    rate = RATE
    memory = 0  # on the GPU, in bytes

    def __init__(self, settings):
        from huggingface_hub import hf_hub_download
        try:
            name, checksum, self.backend = _build(settings.device)
            self.program = _engine(name, checksum)
            repo, file, revision = MODEL
            log.info("getting the voice model, 5 GB the first time")
            self.model = hf_hub_download(repo, file, revision=revision)
        except EngineError as exc:
            raise SystemExit(f"{exc} {INSTEAD}") from exc
        except (httpx.HTTPError, OSError) as exc:
            raise SystemExit(f"The voice model could not be downloaded: {exc}. Check the connection and free disk space.") from exc
        self.voices = VOICES
        self.transcripts, self.human = (json.loads((folder / "voices.json").read_text("utf-8")) for folder in (RECORDINGS, HUMAN))
        self.process, self.port = None, 0
        self.http = httpx.Client(timeout=httpx.Timeout(120, connect=5), trust_env=False)
        self.folder = tempfile.TemporaryDirectory(prefix="higgs-", ignore_cleanup_errors=True)
        before = self._gpu_free()
        try:
            self.start()
            # The first reply would otherwise take ten seconds longer.
            self.generate("calm", "Hello.", "English", VOICES[0], "expressive", 0)
        except EngineError as exc:
            self.close()
            raise SystemExit(f"Higgs could not start: {exc} {INSTEAD}") from exc
        self.memory = max(0, before - self._gpu_free())

    def _gpu_free(self) -> int:
        return memory()[0] if self.backend == "cuda" else 0

    def start(self):
        self.stop()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        folder = Path(self.folder.name)
        (folder / "server.json").write_text(json.dumps({
            "host": "127.0.0.1", "port": self.port, "backend": self.backend, "threads": 4, "lazy_load": False,
            "models": [{"id": "higgs", "family": "higgs_audio_tts", "path": self.model, "task": "clon", "mode": "offline",
                        "session_options": {"higgs_audio_tts.reference_cache_slots": "10"}}]}), "utf-8")
        search = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        paths = [str(self.program.parent), *_libraries(), os.environ.get(search, "")]
        # In its own group, so that ctrl-c reaches this service only, which may still need to finish a sentence.
        apart = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True})
        with (folder / "engine.log").open("wb") as out:
            self.process = subprocess.Popen(
                [sys.executable, "-c", KEEPER, str(self.program), "--config", str(folder / "server.json"), "--no-ui"],
                stdin=subprocess.PIPE, stdout=out, stderr=subprocess.STDOUT, cwd=folder,
                env={**os.environ, search: os.pathsep.join(filter(None, paths))}, **apart)
        end = time.monotonic() + START_WITHIN
        while time.monotonic() < end and self.alive():
            try:
                if self.http.get(f"http://127.0.0.1:{self.port}/health", timeout=2).status_code == 200:
                    return
            except httpx.TransportError:
                time.sleep(0.2)
        text = (folder / "engine.log").read_text("utf-8", "replace").split("\n")
        why = next((line.strip() for line in reversed(text) if line.strip()), "no reason given")
        self.stop()
        raise EngineError(f"{why[:300].rstrip('.')}.")

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def stop(self):
        if self.process:
            self.process.stdin.close()
            try:
                self.process.wait(15)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.process = None

    def close(self):
        self.stop()
        self.http.close()
        self.folder.cleanup()

    def _ask(self, body: dict):
        """One request. Starts the engine again, once, if it has died."""
        for last in (False, True):
            try:
                if not self.alive():
                    raise httpx.ConnectError("not running")
                return self.http.post(f"http://127.0.0.1:{self.port}/v1/audio/speech", json=body)
            except httpx.TransportError as exc:
                if last:
                    raise EngineError("The voice engine stopped working. Restart the service.") from exc
                log.warning("the voice engine stopped (%s), starting it again", type(exc).__name__)
                self.start()

    def markup(self, emotion: str, text: str, delivery: str, energy: int) -> str:
        text = one_sound(place_sound(text))
        text = RUN_ON.sub(lambda m: ". " if m[1].isupper() else ", ", text)
        for name, noise in NOISES.items():
            text = text.replace(f"<{name}>", noise)
        # After punctuation there is a break already.
        text = STRESSED.sub(lambda m: f"{m[1]}{'... ' if m[1].isspace() else ''}{m[2].upper()}", text).replace("*", "")
        extra = DELIVERY[delivery]
        tone = TONES[emotion]
        return f"{tone}{'' if extra in tone else extra}{PACE.get(energy, '')}{text}"

    def recording(self, emotion: str, language: str, voice: str, samples: str = "generated") -> tuple[str, str]:
        """(file, transcript) of the voice in this language, in the mood of this tone."""
        name = f"{voice}-{MOOD_OF[emotion]}-{language}".lower()
        if samples == "human" and name in self.human:
            return str(HUMAN / f"{name}.wav"), self.human[name]
        return str(RECORDINGS / f"{name}.wav"), self.transcripts[name]

    def thinking(self, language: str, voice: str, samples: str, words: bool, avoid: str = ""):
        """(name, audio) of a short "mmh", or with `words` also something like "let me think". None without one."""
        kinds = ["hum1", "hum2", *(["word1", "word2"] if words else [])]
        for source in (samples, "generated") if f"{voice}-warm-{language}".lower() not in self.human else (samples,):
            found = [f for k in kinds if (f := THINKING / f"{source}-{voice}-{k}-{language}.wav".lower()).exists()]
            if found:
                file = random.choice([f for f in found if f.stem != avoid] or found)
                return file.stem, sf.read(file, dtype="float32")[0]
        return None

    def generate(self, emotion: str, text: str, language: str, voice: str, delivery: str, energy: int,
                 samples: str = "generated"):
        clip, transcript = self.recording(emotion, language, voice, samples)
        limit = int((len(text) / 8 + 4) * FRAMES)  # speech takes about 14 characters a second, slow speech 9
        body = {"model": "higgs", "input": self.markup(emotion, text, delivery, energy), "voice_ref": clip,
                "reference_text": transcript, "options": {**SAMPLING, "max_tokens": limit}}
        for _ in range(3):  # now and then it does not find the end of a sentence
            response = self._ask(body)
            if response.status_code == 200:
                samples, rate = sf.read(io.BytesIO(response.content), dtype="float32", always_2d=True)
                if rate != RATE or not len(samples):
                    raise EngineError("The voice engine returned unusable audio.")
                return samples.mean(1)
            if "max_tokens" not in response.text:
                # Its message may quote the text, so only the code goes into the log.
                raise EngineError(f"The voice engine answered HTTP {response.status_code}.")
        raise EngineError("The voice engine could not finish the sentence.")
