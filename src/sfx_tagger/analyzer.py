"""Acoustic feature extraction, padded active-window trimming, UCS mapping, and mel fingerprinting."""

from __future__ import annotations

import hashlib
import math
import re
import subprocess
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

SAMPLE_RATE = 16000
AUDIO_EXTENSIONS = {".wav", ".mp3", ".aac", ".m4a", ".flac", ".ogg", ".opus", ".wma", ".aiff", ".aif"}

# Universal Category System (UCS) CatID mapping for industry interoperability.
UCS_MAP = {
    "whoosh": "WHSH",
    "cut": "SWSHCut",
    "impact": "IMPT",
    "riser": "DSGNRsr",
    "ui_pop": "UI",
    "glitch": "DSGNGlt",
    "ambience": "AMB",
}


@dataclass(frozen=True)
class SFXAnalysis:
    """Measured acoustic properties, UCS metadata, perceptual fingerprint, and editorial tags."""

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
    sub_ratio: float
    zero_crossing_rate: float
    is_synthetic_tone: bool
    category: str
    ucs_cat_id: str
    ucs_suggested_name: str
    brightness: str
    intensity: str
    fingerprint: List[float]
    tags: List[str]
    audio_id: str = ""
    onset_ms: int | None = None
    swell_ms: int | None = None
    tail_ms: int = 0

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
    n_frames, remainder = divmod(len(samples), hop)
    frames = samples[: n_frames * hop].reshape(n_frames, hop)
    rms_env = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    if remainder:
        rms_env = np.append(rms_env, np.sqrt(np.mean(samples[-remainder:] ** 2) + 1e-12))
    return rms_env, hop


def _find_active_bounds(
    env: np.ndarray,
    hop: int,
    sr: int,
    total_samples: int,
    pre_pad_ms: int = 40,
    post_pad_ms: int = 100,
) -> Tuple[int, int, int, int]:
    """Locate active audio bounds using a -42 dB gate with safety pre/tail padding."""
    total_ms = int(round(total_samples / sr * 1000))
    env_max = float(np.max(env)) if len(env) else 0.0
    if env_max <= 1e-7:
        return 0, max(0, len(env) - 1), 0, max(1, total_ms)

    gate = env_max * 0.008  # ~ -42 dB relative to peak (preserves natural tails)
    active_idx = np.where(env >= gate)[0]
    if len(active_idx) == 0:
        return 0, max(0, len(env) - 1), 0, max(1, total_ms)

    hop_ms = hop / sr * 1000.0
    raw_start_f = int(active_idx[0])
    raw_end_f = int(active_idx[-1])

    start_ms = max(0, int(round(raw_start_f * hop_ms)) - pre_pad_ms)
    end_ms = min(total_ms, int(round((raw_end_f + 1) * hop_ms)) + post_pad_ms)
    end_ms = max(start_ms + 1, end_ms)
    return raw_start_f, raw_end_f, start_ms, end_ms


def _spectral_stats(samples: np.ndarray, sr: int) -> Tuple[float, float, float]:
    """Return (centroid_hz, bandwidth_hz, sub_ratio < 200 Hz)."""
    if len(samples) < 64:
        return 0.0, 0.0, 0.0
    window = np.hanning(len(samples))
    spectrum = np.abs(np.fft.rfft(samples * window))
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)
    mag_sum = float(np.sum(spectrum))
    if mag_sum <= 1e-12:
        return 0.0, 0.0, 0.0
    centroid = float(np.sum(freqs * spectrum) / mag_sum)
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * spectrum) / mag_sum))
    power = spectrum ** 2
    power_sum = float(np.sum(power))
    sub_ratio = float(np.sum(power[freqs < 200.0]) / power_sum) if power_sum > 1e-12 else 0.0
    return centroid, bandwidth, sub_ratio


def compute_fingerprint(samples: np.ndarray, sr: int, n_bands: int = 16) -> List[float]:
    """Compute a normalized 16-band log-frequency energy fingerprint for offline similarity search."""
    if len(samples) < 64:
        return [0.0] * n_bands
    window = np.hanning(len(samples))
    power = np.abs(np.fft.rfft(samples * window)) ** 2
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)
    edges = np.geomspace(40.0, max(100.0, sr / 2.0), n_bands + 1)
    bands = []
    for i in range(n_bands):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        val = float(np.mean(power[mask])) if np.any(mask) else 0.0
        bands.append(math.log1p(val * 100.0))
    vec = np.asarray(bands, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-9:
        vec /= norm
    return [round(float(x), 4) for x in vec]


def _make_ucs_name(cat_id: str, stem: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9]+", " ", stem).strip().title().replace(" ", "")
    if not clean:
        clean = "Sound"
    return f"{cat_id}_{clean}_FX.wav"


def _classify_sfx(
    core_dur_sec: float,
    crest_db: float,
    peak_ratio: float,
    attack_ms: int,
    centroid_hz: float,
    bandwidth_hz: float,
    sub_ratio: float,
    zcr: float,
    tail_ratio: float,
) -> Tuple[str, str, str, bool, List[str]]:
    """Map core active-window acoustics to editorial category, brightness, intensity, and tags."""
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
    is_synthetic = bandwidth_hz < 320.0 and core_dur_sec < 2.0

    # Order matters: sharp tiny clicks first, heavy sub impacts before generic whooshes.
    if core_dur_sec <= 0.14 and attack_ms <= 45 and sub_ratio < 0.35:
        category = "ui_pop"
    elif peak_ratio >= 0.60 and core_dur_sec >= 0.70 and attack_ms >= 200:
        category = "riser"
    elif core_dur_sec <= 0.45 and attack_ms <= 70 and crest_db >= 9.0:
        if sub_ratio >= 0.38:
            category = "impact"
        elif zcr >= 0.18 and centroid_hz >= 1400 and core_dur_sec >= 0.15:
            category = "whoosh"
        else:
            category = "ui_pop" if centroid_hz >= 1300 else "impact"
    elif sub_ratio >= 0.42 and peak_ratio <= 0.45 and crest_db >= 9.0:
        # Deep cinematic boom/slam even when followed by a long reverb tail.
        category = "impact"
    elif core_dur_sec >= 3.2 and crest_db < 9.5 and tail_ratio > 0.45:
        category = "ambience"
    elif peak_ratio <= 0.35 and attack_ms <= 140 and crest_db >= 10.5:
        category = "cut" if centroid_hz >= 2600 and zcr >= 0.18 else "impact"
    elif zcr >= 0.22 and attack_ms <= 60 and crest_db >= 12.0 and core_dur_sec <= 1.6:
        category = "glitch"
    elif 0.15 <= peak_ratio <= 0.80 and core_dur_sec <= 2.8:
        category = "cut" if centroid_hz >= 3000 and zcr >= 0.20 else "whoosh"
    else:
        category = "ambience" if core_dur_sec >= 3.0 else "whoosh"

    tags = [category, UCS_MAP.get(category, "DSGN"), brightness, intensity]
    if core_dur_sec <= 0.6:
        tags.append("short")
    elif core_dur_sec <= 1.8:
        tags.append("medium")
    else:
        tags.append("long")

    if zcr >= 0.20:
        tags.append("airy")
    if centroid_hz < 900 or sub_ratio >= 0.45:
        tags.append("sub-bass")
    tags.append("synthetic-tone" if is_synthetic else "foley-rich")

    seen = set()
    unique_tags = [t for t in tags if not (t in seen or seen.add(t))]
    return category, brightness, intensity, is_synthetic, unique_tags


def analyze_file(path: Path) -> SFXAnalysis:
    """Analyze an SFX audio file with padded active-window trimming, UCS, and mel fingerprint."""
    resolved = path.resolve()
    samples, sr = load_mono_pcm(resolved)
    if len(samples) == 0:
        raise RuntimeError(f"Audio file is empty: {resolved}")

    duration_sec = round(len(samples) / sr, 3)
    env, hop = _compute_envelope(samples, sr, hop_ms=10)
    raw_start_f, raw_end_f, active_start_ms, active_end_ms = _find_active_bounds(env, hop, sr, len(samples))

    # Core unpadded segment drives accurate classification metrics.
    c_start = min(len(samples) - 1, raw_start_f * hop)
    c_end = min(len(samples), max(c_start + 64, (raw_end_f + 1) * hop))
    core_samples = samples[c_start:c_end]
    core_env = env[raw_start_f : raw_end_f + 1]
    core_dur_sec = max(0.01, (c_end - c_start) / sr)

    # Padded bounds drive playback trim so tails/attacks are never clipped.
    active_dur_sec = round((active_end_ms - active_start_ms) / 1000.0, 3)

    peak_amp = float(np.max(np.abs(core_samples)))
    rms_amp = float(np.sqrt(np.mean(core_samples ** 2) + 1e-12))
    peak_db = round(_db(peak_amp), 2)
    rms_db = round(_db(rms_amp), 2)
    crest_db = round(peak_db - rms_db, 2)

    local_peak_f = int(np.argmax(core_env)) if len(core_env) else 0
    peak_frame = core_samples[local_peak_f * hop : (local_peak_f + 1) * hop]
    peak_sample = local_peak_f * hop + int(np.argmax(np.abs(peak_frame)))
    core_peak_ms = round(peak_sample / sr * 1000)
    peak_offset_ms = min(active_end_ms - 1, round((c_start + peak_sample) / sr * 1000))
    active_peak_offset_ms = max(0, peak_offset_ms - active_start_ms)
    peak_ratio = round(min(1.0, core_peak_ms / max(1.0, core_dur_sec * 1000.0)), 3)

    onset_ms = None
    env_max = float(core_env[local_peak_f]) if len(core_env) else 0.0
    if env_max > 1e-9:
        start_frames = np.where(core_env[: local_peak_f + 1] >= 0.10 * env_max)[0]
        high_frames = np.where(core_env[: local_peak_f + 1] >= 0.90 * env_max)[0]
        t_start = int(start_frames[0]) if len(start_frames) else 0
        onset_frame = core_samples[t_start * hop : (t_start + 1) * hop]
        crossing = np.flatnonzero(np.abs(onset_frame) >= 0.1 * peak_amp)
        onset_sample = t_start * hop + (int(crossing[0]) if crossing.size else 0)
        onset_ms = min(peak_offset_ms, round((c_start + onset_sample) / sr * 1000))
        t_high = int(high_frames[0]) if len(high_frames) else local_peak_f
        attack_ms = int(round(max(0, t_high - t_start) * hop / sr * 1000))
        tail_frames = core_env[local_peak_f:]
        tail_ratio = float(np.mean(tail_frames >= 0.15 * env_max)) if len(tail_frames) else 0.0
        swell_ms = int(round(max(0, peak_offset_ms - onset_ms))) if onset_ms is not None else 0
        tail_ms = int(round(max(0, active_end_ms - peak_offset_ms)))
    else:
        attack_ms = 0
        tail_ratio = 0.0
        swell_ms = 0
        tail_ms = 0

    centroid_hz, bandwidth_hz, sub_ratio = _spectral_stats(core_samples, sr)
    centroid_hz = round(centroid_hz, 1)
    bandwidth_hz = round(bandwidth_hz, 1)
    sub_ratio = round(sub_ratio, 3)
    zcr = round(float(np.mean(np.diff(np.signbit(core_samples)))), 4) if len(core_samples) > 1 else 0.0
    fingerprint = compute_fingerprint(core_samples, sr, n_bands=16)

    category, brightness, intensity, is_synthetic, tags = _classify_sfx(
        core_dur_sec=core_dur_sec,
        crest_db=crest_db,
        peak_ratio=peak_ratio,
        attack_ms=attack_ms,
        centroid_hz=centroid_hz,
        bandwidth_hz=bandwidth_hz,
        sub_ratio=sub_ratio,
        zcr=zcr,
        tail_ratio=tail_ratio,
    )
    ucs_cat_id = UCS_MAP.get(category, "DSGN")
    ucs_suggested_name = _make_ucs_name(ucs_cat_id, resolved.stem)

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
        sub_ratio=sub_ratio,
        zero_crossing_rate=zcr,
        is_synthetic_tone=is_synthetic,
        category=category,
        ucs_cat_id=ucs_cat_id,
        ucs_suggested_name=ucs_suggested_name,
        brightness=brightness,
        intensity=intensity,
        fingerprint=fingerprint,
        audio_id=hashlib.sha256(samples.tobytes()).hexdigest(),
        tags=tags,
        onset_ms=onset_ms,
        swell_ms=swell_ms,
        tail_ms=tail_ms,
    )
