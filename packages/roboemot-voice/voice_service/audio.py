"""Decode whatever audio a client sends, and encode the reply."""

import io
from fractions import Fraction

import av
import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
MIN_SECONDS = 0.3
USUAL_VOLUME = -21  # dB, of the voices
# Plain audio containers only. Playlist formats (HLS, concat) can make FFmpeg open
# other files or URLs, so they are refused by name and by the empty protocol list.
FORMATS = ("wav", "mp3", "flac", "ogg", "mov", "matroska", "aac")


class BadAudio(ValueError):
    pass


class AudioTooLong(ValueError):
    pass


def _container_format(data: bytes) -> str:
    """Pick the demuxer from the file signature, never from FFmpeg's own guessing."""
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    if data[:4] == b"fLaC":
        return "flac"
    if data[:4] == b"OggS":
        return "ogg"
    if data[4:8] == b"ftyp":
        return "mov"
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return "matroska"
    if data[:3] == b"ID3":
        return "mp3"
    if len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0:
        return "aac" if data[1] & 0x06 == 0 else "mp3"
    raise BadAudio("Unrecognised audio. Send WAV, MP3, FLAC, OGG/Opus, WebM, M4A or AAC.")


def decode(data: bytes, max_seconds: float) -> np.ndarray:
    """Return mono 16 kHz float32. Stops as soon as the limit is passed."""
    limit, total, parts = int(max_seconds * SAMPLE_RATE), 0, []
    name = _container_format(data)
    try:
        with av.open(io.BytesIO(data), format=name, options={"protocol_whitelist": "none"}) as box:
            if not box.streams.audio:
                raise BadAudio("The file has no audio track.")
            resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)

            def frames():
                for frame in box.decode(audio=0):
                    yield from resampler.resample(frame)
                yield from resampler.resample(None)

            for frame in frames():
                part = frame.to_ndarray().reshape(-1)
                parts.append(part)
                total += part.size
                if total > limit:
                    raise AudioTooLong(f"Audio is longer than {max_seconds:g} seconds.")
    except av.error.FFmpegError as exc:
        raise BadAudio("The audio could not be decoded.") from exc
    if total < MIN_SECONDS * SAMPLE_RATE:
        raise BadAudio("The audio is too short.")
    return np.concatenate(parts).astype(np.float32)


def resample(samples: np.ndarray, rate: int, wanted: int) -> np.ndarray:
    if rate == wanted:
        return samples
    resampler = av.AudioResampler(format="flt", layout="mono", rate=wanted)
    frame = av.AudioFrame.from_ndarray(samples.astype(np.float32).reshape(1, -1), format="flt", layout="mono")
    frame.sample_rate = rate
    return np.concatenate([part.to_ndarray().reshape(-1) for given in (frame, None) for part in resampler.resample(given)])


def shape(samples: np.ndarray, rate: int, pitch: float, speed: float, gain: float) -> np.ndarray:
    """Change the pitch (semitones), the pace (1 = as it was) and the volume (dB) of speech."""
    shift = 2 ** (pitch / 12)
    graph = av.filter.Graph()
    chain = [graph.add_abuffer(format="flt", sample_rate=rate, layout="mono", time_base=Fraction(1, rate)),
             # Playing it faster raises the pitch, and atempo then puts the pace right without touching it.
             graph.add("asetrate", str(round(rate * shift))), graph.add("aresample", str(rate)),
             graph.add("atempo", f"{speed / shift:.4f}"), graph.add("aformat", "sample_fmts=flt:channel_layouts=mono"),
             graph.add("abuffersink")]
    graph.link_nodes(*chain).configure()
    frame = av.AudioFrame.from_ndarray(samples.astype(np.float32).reshape(1, -1), format="flt", layout="mono")
    frame.sample_rate, frame.time_base, frame.pts = rate, Fraction(1, rate), 0
    chain[0].push(frame)
    chain[0].push(None)
    parts = []
    while True:
        try:
            parts.append(chain[-1].pull().to_ndarray().reshape(-1))
        except (av.error.BlockingIOError, av.error.EOFError):
            break
    if not parts:  # too short to work on
        return samples
    out = np.concatenate(parts) * 10 ** (gain / 20)
    return out * min(1, 0.97 / max(float(np.abs(out).max()), 1e-6))  # louder, but never clipped


def join_ready(samples: np.ndarray, rate: int, pause: float = 0) -> np.ndarray:
    """Make speech fit between other speech: no silence of its own at the ends, a similar volume, and `pause` seconds first."""
    window = max(1, rate // 100)
    before = np.zeros(int(pause * rate), np.float32)
    level = np.sqrt(np.convolve(samples ** 2, np.ones(window) / window, "same"))
    loud = np.flatnonzero(level > max(level.max() * 0.006, 1e-4))  # 44 dB under the peak, so soft endings stay
    if not loud.size:
        return np.concatenate([before, samples])
    start, end = max(0, loud[0] - int(0.03 * rate)), min(len(samples), loud[-1] + int(0.1 * rate))
    voice = samples[start:end].astype(np.float32)
    # Halfway to the usual volume: whispers stay soft and shouts loud, without jumps in between.
    volume = 20 * np.log10(np.sqrt((voice ** 2).mean()) + 1e-9)
    voice *= min(10 ** (np.clip((USUAL_VOLUME - volume) / 2, -3, 3) / 20), 0.97 / max(float(np.abs(voice).max()), 1e-6))
    for part, seconds in ((voice, 0.01), (voice[::-1], 0.08)):
        n = min(int(seconds * rate), len(voice) // 2)
        part[:n] *= np.sin(np.linspace(0, np.pi / 2, n, dtype=np.float32))
    return np.concatenate([before, voice])


def encode_wav(samples: np.ndarray, rate: int) -> bytes:
    out = io.BytesIO()
    sf.write(out, samples, rate, format="WAV", subtype="PCM_16")
    return out.getvalue()
