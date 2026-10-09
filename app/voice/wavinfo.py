"""Read and measure WAV files with the standard library only (no numpy), so the checks run in
any environment and in the tests.

Reads PCM 16 / 24 / 32-bit and 32-bit float, also inside WAVE_FORMAT_EXTENSIBLE. Every threshold
used for a warning is a parameter: the defaults are heuristics, not measured facts.
"""

import array
import math
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PCM, FLOAT, EXTENSIBLE = 1, 3, 0xFFFE
FRAME_MS = 20

# Lao U+0E80-0EFF, Thai U+0E00-0E7F (the same ranges as the chat's language check, C1).
LAO = (0x0E80, 0x0EFF)
THAI = (0x0E00, 0x0E7F)


class WavError(ValueError):
    """The file is not a WAV this module can read; `code` says why."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


@dataclass
class Wav:
    rate: int
    channels: int
    bits: int
    fmt: str  # "pcm" | "float"
    samples: list[float]  # mono: the mean of the channels, in [-1, 1]
    peak_per_channel: list[float] = field(default_factory=list)


def _chunks(data: bytes):
    pos = 12
    while pos + 8 <= len(data):
        cid, size = data[pos : pos + 4], struct.unpack_from("<I", data, pos + 4)[0]
        yield cid, data[pos + 8 : pos + 8 + size]
        pos += 8 + size + (size & 1)  # chunks are padded to an even size


def _decode(raw: bytes, bits: int, fmt: str) -> list[float]:
    if fmt == "float":
        if bits != 32:
            raise WavError("UNSUPPORTED_FORMAT", f"float{bits}")
        a = array.array("f")
        a.frombytes(raw[: len(raw) - len(raw) % 4])
        if sys.byteorder == "big":
            a.byteswap()
        return list(a)
    if bits == 16:
        a = array.array("h")
        a.frombytes(raw[: len(raw) - len(raw) % 2])
        if sys.byteorder == "big":
            a.byteswap()
        return [s / 32768 for s in a]
    if bits == 32:
        a = array.array("i")
        a.frombytes(raw[: len(raw) - len(raw) % 4])
        if sys.byteorder == "big":
            a.byteswap()
        return [s / 2147483648 for s in a]
    if bits == 24:
        n = len(raw) // 3
        return [int.from_bytes(raw[i * 3 : i * 3 + 3], "little", signed=True) / 8388608 for i in range(n)]
    raise WavError("UNSUPPORTED_FORMAT", f"pcm{bits}")


def read_wav(path: Path) -> Wav:
    data = Path(path).read_bytes()
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise WavError("NOT_WAV", str(path))
    fmt_chunk = raw = None
    for cid, body in _chunks(data):
        if cid == b"fmt ":
            fmt_chunk = body
        elif cid == b"data":
            raw = body
    if fmt_chunk is None or raw is None or len(fmt_chunk) < 16:
        raise WavError("NOT_WAV", "missing fmt or data chunk")
    tag, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", fmt_chunk)
    if tag == EXTENSIBLE and len(fmt_chunk) >= 26:
        tag = struct.unpack_from("<H", fmt_chunk, 24)[0]  # first two bytes of the sub-format GUID
    if tag not in (PCM, FLOAT) or channels < 1:
        raise WavError("UNSUPPORTED_FORMAT", f"format tag {tag}")
    fmt = "float" if tag == FLOAT else "pcm"
    flat = _decode(raw, bits, fmt)
    frames = len(flat) // channels
    peaks = [max((abs(flat[i]) for i in range(c, frames * channels, channels)), default=0.0) for c in range(channels)]
    if channels == 1:
        mono = flat[:frames]
    else:
        mono = [sum(flat[i * channels : (i + 1) * channels]) / channels for i in range(frames)]
    return Wav(rate=rate, channels=channels, bits=bits, fmt=fmt, samples=mono, peak_per_channel=peaks)


def write_wav16(path: Path, samples: Any, rate: int) -> None:
    """Float samples in [-1, 1] (a list or a numpy array) to 16-bit mono PCM."""
    try:
        import numpy as np

        pcm = (np.clip(np.asarray(samples, dtype="float32").reshape(-1), -1.0, 1.0) * 32767).astype("<i2").tobytes()
    except ImportError:
        a = array.array("h", (int(max(-1.0, min(1.0, float(s))) * 32767) for s in samples))
        if sys.byteorder == "big":
            a.byteswap()
        pcm = a.tobytes()
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(pcm),
        b"WAVE",
        b"fmt ",
        16,
        PCM,
        1,
        rate,
        rate * 2,
        2,
        16,
        b"data",
        len(pcm),
    )
    Path(path).write_bytes(header + pcm)


def dbfs(x: float) -> float | None:
    return round(20 * math.log10(x), 1) if x > 0 else None


def _rms(xs: list[float]) -> float:
    return math.sqrt(sum(s * s for s in xs) / len(xs)) if xs else 0.0


def frame_db(samples: list[float], rate: int, frame_ms: int = FRAME_MS) -> list[float]:
    n = max(1, rate * frame_ms // 1000)
    out = []
    for i in range(0, len(samples) - n + 1, n):
        r = _rms(samples[i : i + n])
        out.append(20 * math.log10(r) if r > 0 else -120.0)
    return out


@dataclass
class Limits:
    """Warning thresholds. All heuristics with conservative defaults; change them freely."""

    speech_dbfs: float = -40.0  # a 20 ms frame louder than this counts as speech
    clip_level: float = 0.999  # |sample| at or above this counts as clipped
    quiet_peak_dbfs: float = -20.0  # peak below this: too quiet
    noisy_floor_dbfs: float = -50.0  # edge silence louder than this: noisy room or hum
    min_edge_ms: int = 200  # need this much silence at the edges to measure the noise floor
    long_silence_s: float = 2.0  # leading or trailing silence longer than this
    spike_db: float = 15.0  # a 20 ms frame this much louder than the median speech frame: a sudden noise
    min_rate: int = 16000
    min_s: float | None = None  # length range, from the engine's documentation when known
    max_s: float | None = None


def analyse(wav: Wav, limits: Limits | None = None) -> dict[str, Any]:
    lim = limits or Limits()
    s = wav.samples
    duration = len(s) / wav.rate if wav.rate else 0.0
    peak = max((abs(x) for x in s), default=0.0)
    clipped = sum(1 for x in s if abs(x) >= lim.clip_level)
    frames = frame_db(s, wav.rate)
    loud = [i for i, d in enumerate(frames) if d > lim.speech_dbfs]
    if loud:
        lead_frames, trail_frames = loud[0], len(frames) - 1 - loud[-1]
    else:
        lead_frames = trail_frames = len(frames)
    n = max(1, wav.rate * FRAME_MS // 1000)
    lead, trail = s[: lead_frames * n], s[len(s) - trail_frames * n :] if trail_frames else []
    edge = lead + trail if loud else s
    edge_ms = len(edge) * 1000 // wav.rate if wav.rate else 0
    noise = dbfs(_rms(edge)) if edge_ms >= lim.min_edge_ms else None
    speech = [x for i in loud for x in s[i * n : (i + 1) * n]]
    median = sorted(frames[i] for i in loud)[len(loud) // 2] if loud else None
    spikes = [i for i in loud if frames[i] - median > lim.spike_db] if median is not None else []
    speech_db = dbfs(_rms(speech))
    report: dict[str, Any] = {
        "duration_s": round(duration, 2),
        "sample_rate": wav.rate,
        "channels": wav.channels,
        "bits": wav.bits,
        "format": wav.fmt,
        "peak_dbfs": dbfs(peak),
        "peak_dbfs_per_channel": [dbfs(p) for p in wav.peak_per_channel],
        "clipped_samples": clipped,
        "speech_rms_dbfs": speech_db,
        "noise_floor_dbfs": noise,
        "speech_minus_noise_db": round(speech_db - noise, 1) if speech_db is not None and noise is not None else None,
        "leading_silence_s": round(lead_frames * FRAME_MS / 1000, 2),
        "trailing_silence_s": round(trail_frames * FRAME_MS / 1000, 2),
        "sudden_noises_at_s": [round(i * FRAME_MS / 1000, 2) for i in spikes][:20],
        "limits": lim.__dict__,
    }
    warnings = []
    if wav.channels != 1:
        warnings.append("NOT_MONO")
    if wav.fmt != "pcm" or wav.bits not in (16, 24):
        warnings.append("NOT_PCM_16_OR_24")
    if wav.rate < lim.min_rate:
        warnings.append("LOW_SAMPLE_RATE")
    if not loud:
        warnings.append("NO_SPEECH")
    if clipped:
        warnings.append("CLIPPED")
    if peak and (dbfs(peak) or -120) < lim.quiet_peak_dbfs:
        warnings.append("TOO_QUIET")
    if loud and noise is None:
        warnings.append("NO_EDGE_SILENCE")
    if noise is not None and noise > lim.noisy_floor_dbfs:
        warnings.append("NOISY")
    if loud and max(report["leading_silence_s"], report["trailing_silence_s"]) > lim.long_silence_s:
        warnings.append("LONG_SILENCE")
    if spikes:
        warnings.append("SUDDEN_NOISE")
    if lim.min_s is not None and duration < lim.min_s:
        warnings.append("TOO_SHORT")
    if lim.max_s is not None and duration > lim.max_s:
        warnings.append("TOO_LONG")
    report["warnings"] = warnings
    return report


def script_counts(text: str) -> dict[str, int]:
    """Characters (code points, vowel and tone marks included) per script.
    Latin-script languages are not told apart (only "latin")."""
    counts = {"lo": 0, "th": 0, "latin": 0, "other": 0}
    for ch in text:
        o = ord(ch)
        if LAO[0] <= o <= LAO[1]:
            counts["lo"] += 1
        elif THAI[0] <= o <= THAI[1]:
            counts["th"] += 1
        elif ch.isascii() and ch.isalpha():
            counts["latin"] += 1
        elif ch.isalpha():
            counts["other"] += 1
    return counts


def read_lines(path: Path) -> list[str]:
    """A sentence list: UTF-8, one sentence per line; blank lines and lines starting with # are skipped."""
    text = Path(path).read_text(encoding="utf-8-sig")
    return [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
