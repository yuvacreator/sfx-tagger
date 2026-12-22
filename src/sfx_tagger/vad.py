"""Local Speech-Band Voice Activity Detection (VAD) for dialogue-aware mixing."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SAMPLE_RATE = 16000


def _load_audio_mono(media_path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=True)
    except subprocess.CalledProcessError:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype="<f4").copy()


def detect_speech_segments(
    media_path: Path,
    frame_ms: int = 30,
    min_segment_ms: int = 180,
    merge_gap_ms: int = 240,
) -> Dict:
    """Detect probable speech segments from mixed or dialogue audio.

    Distinguishes voice from silence and steady tonal/music beds using:
    - Speech-band energy ratio (300–3400 Hz vs full band)
    - RMS energy above adaptive noise floor
    - Spectral flatness ceiling (rejects pure broadband noise) & modulation variance
      (human speech fluctuates faster than sustained pads/music).
    """
    samples = _load_audio_mono(media_path, SAMPLE_RATE)
    if samples.size == 0:
        return {"has_speech": False, "speech_ratio": 0.0, "segments": []}

    hop = max(1, int(SAMPLE_RATE * frame_ms / 1000))
    n_frames = samples.size // hop
    if n_frames == 0:
        return {"has_speech": False, "speech_ratio": 0.0, "segments": []}

    frames = samples[: n_frames * hop].reshape(n_frames, hop)
    window = np.hanning(hop).astype(np.float32)
    freqs = np.fft.rfftfreq(hop, d=1.0 / SAMPLE_RATE)
    speech_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    low_mask = freqs < 200.0

    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    max_rms = float(np.max(rms))
    if max_rms < 1e-4:
        return {"has_speech": False, "speech_ratio": 0.0, "segments": []}

    energy_gate = max(1e-3, max_rms * 0.06)
    is_voice = np.zeros(n_frames, dtype=bool)
    spec_bands = []

    for i in range(n_frames):
        if rms[i] < energy_gate:
            spec_bands.append(0.0)
            continue
        mag = np.abs(np.fft.rfft(frames[i] * window)) + 1e-12
        pwr = mag ** 2
        total_p = float(np.sum(pwr))
        speech_ratio = float(np.sum(pwr[speech_mask]) / total_p)
        low_ratio = float(np.sum(pwr[low_mask]) / total_p)
        # Spectral flatness distinguishes speech harmonics from steady hiss/noise.
        geo = float(np.exp(np.mean(np.log(mag[speech_mask]))))
        arith = float(np.mean(mag[speech_mask]))
        flatness = geo / max(arith, 1e-12)
        spec_bands.append(speech_ratio)
        if speech_ratio >= 0.48 and low_ratio <= 0.42 and 0.02 <= flatness <= 0.58:
            is_voice[i] = True

    # Reject constant stationary tones (e.g. sine test tone / steady drone) with near-zero envelope modulation.
    active_rms = rms[is_voice]
    if active_rms.size >= 8:
        cv = float(np.std(active_rms) / max(float(np.mean(active_rms)), 1e-9))
        if cv < 0.06:
            return {"has_speech": False, "speech_ratio": 0.0, "segments": [], "reason": "stationary_tone"}

    raw_segments: List[Tuple[int, int]] = []
    start = None
    for i, flag in enumerate(is_voice):
        if flag and start is None:
            start = i * frame_ms
        elif not flag and start is not None:
            raw_segments.append((start, i * frame_ms))
            start = None
    if start is not None:
        raw_segments.append((start, n_frames * frame_ms))

    # Merge tiny gaps and drop micro-blips.
    merged: List[List[int]] = []
    for s, e in raw_segments:
        if merged and s - merged[-1][1] <= merge_gap_ms:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    cleaned = [{"start_ms": s, "end_ms": e} for s, e in merged if (e - s) >= min_segment_ms]
    speech_ms = sum(seg["end_ms"] - seg["start_ms"] for seg in cleaned)
    total_ms = max(1, n_frames * frame_ms)
    ratio = round(speech_ms / total_ms, 3)
    return {
        "has_speech": bool(cleaned) and ratio >= 0.03,
        "speech_ratio": ratio,
        "segments": cleaned,
    }


def speech_envelope_filter_expr(segments: List[Dict], duck_db: float = -4.0) -> str:
    """Build an FFmpeg volume enable expression that softly ducks SFX only during speech."""
    if not segments:
        return ""
    terms = [f"between(t,{seg['start_ms']/1000:.3f},{seg['end_ms']/1000:.3f})" for seg in segments]
    expr = "+".join(terms)
    gain = round(10 ** (duck_db / 20.0), 5)
    return f"volume='{gain}':eval=frame:enable='{expr}'"
