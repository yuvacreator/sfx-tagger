"""Acoustic feature extraction and rule-based SFX classification."""

from __future__ import annotations

import math
import subprocess
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

SAMPLE_RATE = 16000
AUDIO_EXTENSIONS = {".wav", ".mp3", ".aac", ".m4a", ".flac", ".ogg", ".opus"}


@dataclass(frozen=True)
class SFXAnalysis:
    """Measured acoustic properties and editorial tags for one SFX file."""

    path: str
    filename: str
    duration_sec: float
    peak_db: float
    rms_db: float
    crest_factor_db: float
    peak_offset_ms: int
    peak_position_ratio: float
    attack_ms: int
    spectral_centroid_hz: float
    zero_crossing_rate: float
    category: str
    brightness: str
    intensity: str
    tags: List[str]

    def to_dict(self) -> dict:
        return asdict(self)


def load_mono_pcm(path: Path, sample_rate: int = SAMPLE_RATE) -> Tuple[np.ndarray, int]:
    """Load an audio file as normalized mono float32 samples in [-1.0, 1.0].

    Uses ffmpeg so all common formats (.wav, .mp3, .m4a, .aac, .ogg, .flac) work
    uniformly; falls back to stdlib wave for 16-bit PCM WAV if ffmpeg is absent.
    """
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=True)
        samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        return samples, sample_rate
    except FileNotFoundError:
        if path.suffix.lower() != ".wav":
            raise RuntimeError("ffmpeg is required to decode non-WAV audio files")
        return _load_wav_stdlib(path)
    except subprocess.CalledProcessError as exc:
        err = exc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed decoding {path}: {err}") from exc


def _load_wav_stdlib(path: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sr = wf.getframerate()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sampwidth != 2:
        raise RuntimeError(f"Unsupported WAV sample width without ffmpeg: {sampwidth * 8}-bit")
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, sr


def _db(value: float, floor_db: float = -96.0) -> float:
    if value <= 1e-12:
        return floor_db
    return max(floor_db, 20.0 * math.log10(value))


def _compute_envelope(samples: np.ndarray, sr: int, hop_ms: int = 10) -> Tuple[np.ndarray, int]:
    hop = max(1, int(sr * hop_ms / 1000))
    n_frames = max(1, len(samples) // hop)
    trimmed = samples[: n_frames * hop]
    if len(trimmed) == 0:
        return np.zeros(1, dtype=np.float32), hop
    frames = trimmed.reshape(n_frames, hop)
    rms_env = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    return rms_env, hop


def _compute_spectral_centroid(samples: np.ndarray, sr: int) -> float:
    if len(samples) < 64:
        return 0.0
    window = np.hanning(len(samples))
    spectrum = np.abs(np.fft.rfft(samples * window))
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)
    mag_sum = float(np.sum(spectrum))
    if mag_sum <= 1e-12:
        return 0.0
    return float(np.sum(freqs * spectrum) / mag_sum)


def _classify_sfx(
    duration_sec: float,
    crest_db: float,
    peak_ratio: float,
    attack_ms: int,
    centroid_hz: float,
    zcr: float,
) -> Tuple[str, str, str, List[str]]:
    """Map acoustic physics to video-editing category, brightness, intensity, and tags."""
    if centroid_hz < 1200:
        brightness = "dark"
    elif centroid_hz < 3200:
        brightness = "mid"
    else:
        brightness = "crisp"

    if crest_db >= 14.0:
        intensity = "punchy"
    elif crest_db >= 8.0:
        intensity = "balanced"
    else:
        intensity = "smooth"

    if duration_sec <= 0.45 and crest_db >= 10.0 and attack_ms <= 60:
        category = "ui_pop" if centroid_hz >= 1400 else "impact"
    elif peak_ratio >= 0.68 and duration_sec >= 0.8 and attack_ms >= 250:
        category = "riser"
    elif duration_sec >= 3.5 and crest_db < 10.0:
        category = "ambience"
    elif peak_ratio <= 0.30 and attack_ms <= 120 and crest_db >= 11.0:
        category = "impact"
    elif zcr >= 0.22 and crest_db >= 9.0 and duration_sec <= 1.8:
        category = "glitch" if attack_ms <= 50 and crest_db >= 13.0 else "whoosh"
    elif 0.20 <= peak_ratio <= 0.72 and duration_sec <= 2.5:
        category = "whoosh"
    else:
        category = "ambience" if duration_sec >= 2.5 else "whoosh"

    tags = [category, brightness, intensity]
    if duration_sec <= 0.6:
        tags.append("short")
    elif duration_sec <= 1.8:
        tags.append("medium")
    else:
        tags.append("long")

    if zcr >= 0.20:
        tags.append("airy")
    if centroid_hz < 900:
        tags.append("sub-bass")

    # Deduplicate while preserving order.
    seen = set()
    unique_tags = [t for t in tags if not (t in seen or seen.add(t))]
    return category, brightness, intensity, unique_tags


def analyze_file(path: Path) -> SFXAnalysis:
    """Analyze an SFX audio file and return measured properties and tags."""
    resolved = path.resolve()
    samples, sr = load_mono_pcm(resolved)
    if len(samples) == 0:
        raise RuntimeError(f"Audio file is empty: {resolved}")

    duration_sec = round(len(samples) / sr, 3)
    peak_amp = float(np.max(np.abs(samples)))
    rms_amp = float(np.sqrt(np.mean(samples ** 2) + 1e-12))
    peak_db = round(_db(peak_amp), 2)
    rms_db = round(_db(rms_amp), 2)
    crest_db = round(peak_db - rms_db, 2)

    env, hop = _compute_envelope(samples, sr, hop_ms=10)
    peak_frame = int(np.argmax(env))
    peak_offset_ms = int(round((peak_frame * hop / sr) * 1000))
    total_ms = max(1.0, duration_sec * 1000.0)
    peak_ratio = round(min(1.0, peak_offset_ms / total_ms), 3)

    env_max = float(env[peak_frame]) if len(env) > 0 else 0.0
    if env_max > 1e-9:
        start_frames = np.where(env[: peak_frame + 1] >= 0.10 * env_max)[0]
        high_frames = np.where(env[: peak_frame + 1] >= 0.90 * env_max)[0]
        t_start = int(start_frames[0]) if len(start_frames) else 0
        t_high = int(high_frames[0]) if len(high_frames) else peak_frame
        attack_ms = int(round(max(0, t_high - t_start) * hop / sr * 1000))
    else:
        attack_ms = 0

    centroid_hz = round(_compute_spectral_centroid(samples, sr), 1)
    zcr = round(float(np.mean(np.abs(np.diff(np.signbit(samples))))), 4)

    category, brightness, intensity, tags = _classify_sfx(
        duration_sec=duration_sec,
        crest_db=crest_db,
        peak_ratio=peak_ratio,
        attack_ms=attack_ms,
        centroid_hz=centroid_hz,
        zcr=zcr,
    )

    return SFXAnalysis(
        path=str(resolved),
        filename=resolved.name,
        duration_sec=duration_sec,
        peak_db=peak_db,
        rms_db=rms_db,
        crest_factor_db=crest_db,
        peak_offset_ms=peak_offset_ms,
        peak_position_ratio=peak_ratio,
        attack_ms=attack_ms,
        spectral_centroid_hz=centroid_hz,
        zero_crossing_rate=zcr,
        category=category,
        brightness=brightness,
        intensity=intensity,
        tags=tags,
    )
