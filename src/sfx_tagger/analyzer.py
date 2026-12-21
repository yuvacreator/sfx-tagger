"""Acoustic feature extraction, active-window trimming, and SFX classification."""

from __future__ import annotations

import math
import subprocess
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Tuple

import hashlib

import numpy as np

SAMPLE_RATE = 16000
AUDIO_EXTENSIONS = {".wav", ".mp3", ".aac", ".m4a", ".flac", ".ogg", ".opus", ".wma", ".aiff", ".aif"}


@dataclass(frozen=True)
class SFXAnalysis:
    """Measured acoustic properties and editorial tags for one SFX file."""

    path: str
    filename: str
    duration_sec: float
    active_start_ms: int
    active_end_ms: int
    active_duration_sec: float
    peak_db: float
    rms_db: float
    crest_factor_db: float
    peak_offset_ms: int
    active_peak_offset_ms: int
    peak_position_ratio: float
    attack_ms: int
    spectral_centroid_hz: float
    spectral_bandwidth_hz: float
    zero_crossing_rate: float
    is_synthetic_tone: bool
    category: str
    brightness: str
    intensity: str
    tags: List[str]
    audio_id: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def load_mono_pcm(path: Path, sample_rate: int = SAMPLE_RATE) -> Tuple[np.ndarray, int]:
    """Load an audio file as normalized mono float32 samples in [-1.0, 1.0]."""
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


def _find_active_bounds(env: np.ndarray, hop: int, sr: int, total_samples: int) -> Tuple[int, int, int, int]:
    """Locate active non-silent audio bounds relative to envelope peak (-34 dB gate)."""
    env_max = float(np.max(env)) if len(env) else 0.0
    if env_max <= 1e-7:
        return 0, len(env) - 1, 0, int(round(total_samples / sr * 1000))
    gate = env_max * 0.02  # ~ -34 dB relative to peak
    active_idx = np.where(env >= gate)[0]
    if len(active_idx) == 0:
        return 0, len(env) - 1, 0, int(round(total_samples / sr * 1000))
    start_f = int(active_idx[0])
    end_f = int(active_idx[-1])
    start_ms = int(round(start_f * hop / sr * 1000))
    end_ms = int(round(min(total_samples / sr * 1000, (end_f + 1) * hop / sr * 1000)))
    return start_f, end_f, start_ms, max(start_ms + 10, end_ms)


def _spectral_stats(samples: np.ndarray, sr: int) -> Tuple[float, float]:
    if len(samples) < 64:
        return 0.0, 0.0
    window = np.hanning(len(samples))
    spectrum = np.abs(np.fft.rfft(samples * window))
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)
    mag_sum = float(np.sum(spectrum))
    if mag_sum <= 1e-12:
        return 0.0, 0.0
    centroid = float(np.sum(freqs * spectrum) / mag_sum)
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * spectrum) / mag_sum))
    return centroid, bandwidth


def _classify_sfx(
    active_dur_sec: float,
    crest_db: float,
    peak_ratio: float,
    attack_ms: int,
    centroid_hz: float,
    bandwidth_hz: float,
    zcr: float,
    tail_ratio: float,
) -> Tuple[str, str, str, bool, List[str]]:
    """Map active-window physics to editorial category, brightness, intensity, and tags."""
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

    # Narrowband pure-tone heuristic flags synthetic sine beeps vs rich broadband foley.
    is_synthetic = bandwidth_hz < 320.0 and active_dur_sec < 2.0

    if active_dur_sec <= 0.45 and attack_ms <= 70 and crest_db >= 9.0:
        category = "ui_pop" if centroid_hz >= 1350 else "impact"
    elif peak_ratio >= 0.62 and active_dur_sec >= 0.75 and attack_ms >= 220:
        category = "riser"
    elif active_dur_sec >= 3.2 and crest_db < 9.5 and tail_ratio > 0.45:
        category = "ambience"
    elif peak_ratio <= 0.35 and attack_ms <= 140 and crest_db >= 10.5:
        # Even with a long reverb tail, a sharp front transient is an impact or cut.
        category = "cut" if centroid_hz >= 2600 and zcr >= 0.18 else "impact"
    elif zcr >= 0.22 and attack_ms <= 60 and crest_db >= 12.0 and active_dur_sec <= 1.6:
        category = "glitch"
    elif 0.18 <= peak_ratio <= 0.78 and active_dur_sec <= 2.8:
        category = "cut" if centroid_hz >= 3000 and zcr >= 0.20 else "whoosh"
    else:
        category = "ambience" if active_dur_sec >= 3.0 else "whoosh"

    tags = [category, brightness, intensity]
    if active_dur_sec <= 0.6:
        tags.append("short")
    elif active_dur_sec <= 1.8:
        tags.append("medium")
    else:
        tags.append("long")

    if zcr >= 0.20:
        tags.append("airy")
    if centroid_hz < 900:
        tags.append("sub-bass")
    if is_synthetic:
        tags.append("synthetic-tone")
    else:
        tags.append("foley-rich")

    seen = set()
    unique_tags = [t for t in tags if not (t in seen or seen.add(t))]
    return category, brightness, intensity, is_synthetic, unique_tags


def analyze_file(path: Path) -> SFXAnalysis:
    """Analyze an SFX audio file using active-window trimming and return metadata."""
    resolved = path.resolve()
    samples, sr = load_mono_pcm(resolved)
    if len(samples) == 0:
        raise RuntimeError(f"Audio file is empty: {resolved}")

    duration_sec = round(len(samples) / sr, 3)
    env, hop = _compute_envelope(samples, sr, hop_ms=10)
    start_f, end_f, active_start_ms, active_end_ms = _find_active_bounds(env, hop, sr, len(samples))

    s_idx = min(len(samples) - 1, start_f * hop)
    e_idx = min(len(samples), max(s_idx + 64, (end_f + 1) * hop))
    active_samples = samples[s_idx:e_idx]
    active_env = env[start_f : end_f + 1]
    active_dur_sec = round(max(0.01, (active_end_ms - active_start_ms) / 1000.0), 3)

    peak_amp = float(np.max(np.abs(active_samples)))
    rms_amp = float(np.sqrt(np.mean(active_samples ** 2) + 1e-12))
    peak_db = round(_db(peak_amp), 2)
    rms_db = round(_db(rms_amp), 2)
    crest_db = round(peak_db - rms_db, 2)

    local_peak_f = int(np.argmax(active_env)) if len(active_env) else 0
    active_peak_offset_ms = int(round((local_peak_f * hop / sr) * 1000))
    peak_offset_ms = active_start_ms + active_peak_offset_ms
    peak_ratio = round(min(1.0, active_peak_offset_ms / max(1.0, active_dur_sec * 1000.0)), 3)

    env_max = float(active_env[local_peak_f]) if len(active_env) else 0.0
    if env_max > 1e-9:
        start_frames = np.where(active_env[: local_peak_f + 1] >= 0.10 * env_max)[0]
        high_frames = np.where(active_env[: local_peak_f + 1] >= 0.90 * env_max)[0]
        t_start = int(start_frames[0]) if len(start_frames) else 0
        t_high = int(high_frames[0]) if len(high_frames) else local_peak_f
        attack_ms = int(round(max(0, t_high - t_start) * hop / sr * 1000))
        tail_frames = active_env[local_peak_f:]
        tail_ratio = float(np.mean(tail_frames >= 0.15 * env_max)) if len(tail_frames) else 0.0
    else:
        attack_ms = 0
        tail_ratio = 0.0

    centroid_hz, bandwidth_hz = _spectral_stats(active_samples, sr)
    centroid_hz = round(centroid_hz, 1)
    bandwidth_hz = round(bandwidth_hz, 1)
    zcr = round(float(np.mean(np.abs(np.diff(np.signbit(active_samples))))), 4)

    category, brightness, intensity, is_synthetic, tags = _classify_sfx(
        active_dur_sec=active_dur_sec,
        crest_db=crest_db,
        peak_ratio=peak_ratio,
        attack_ms=attack_ms,
        centroid_hz=centroid_hz,
        bandwidth_hz=bandwidth_hz,
        zcr=zcr,
        tail_ratio=tail_ratio,
    )

    return SFXAnalysis(
        path=str(resolved),
        filename=resolved.name,
        duration_sec=duration_sec,
        active_start_ms=active_start_ms,
        active_end_ms=active_end_ms,
        active_duration_sec=active_dur_sec,
        peak_db=peak_db,
        rms_db=rms_db,
        crest_factor_db=crest_db,
        peak_offset_ms=peak_offset_ms,
        active_peak_offset_ms=active_peak_offset_ms,
        peak_position_ratio=peak_ratio,
        attack_ms=attack_ms,
        spectral_centroid_hz=centroid_hz,
        spectral_bandwidth_hz=bandwidth_hz,
        zero_crossing_rate=zcr,
        is_synthetic_tone=is_synthetic,
        category=category,
        brightness=brightness,
        intensity=intensity,
        audio_id=hashlib.sha256(samples.tobytes()).hexdigest(),
        tags=tags,
    )
