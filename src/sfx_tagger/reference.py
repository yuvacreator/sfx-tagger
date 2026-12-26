"""Statistical reference-track style extractor (never copies source audio)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

from .analyzer import load_mono_pcm


def extract_reference_profile(reference_path: Path) -> Dict:
    """Extract statistical pacing, dynamics, and spectral balance from a reference mix.

    Does NOT copy or sample any audio from the reference. Warns when continuous
    dialogue or dense music may lower event-spacing confidence.
    """
    samples, sr = load_mono_pcm(reference_path, sample_rate=16000)
    if samples.size == 0:
        raise RuntimeError(f"Reference audio is empty: {reference_path}")

    dur_sec = max(0.05, samples.size / float(sr))
    hop = int(sr * 0.02)  # 20ms frames
    n_frames = max(1, samples.size // hop)
    frames = np.pad(samples, (0, max(0, hop - samples.size)))[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    max_rms = float(np.max(rms))
    mean_rms = float(np.mean(rms))
    crest_db = round(20.0 * float(np.log10(max(max_rms, 1e-9) / max(mean_rms, 1e-9))), 2)

    # Onset flux peaks approximate event density
    flux = np.maximum(0.0, np.diff(rms))
    thresh = float(np.median(flux) + 2.5 * np.std(flux)) if flux.size else 0.0
    events = []
    min_gap_frames = int(0.25 / 0.02)
    last_f = -min_gap_frames
    for i, val in enumerate(flux):
        if val >= max(thresh, 0.005) and (i - last_f) >= min_gap_frames:
            events.append(i * 0.02)
            last_f = i

    density_per_min = round(len(events) / (dur_sec / 60.0), 2)
    median_spacing_sec = round(float(np.median(np.diff(events))), 3) if len(events) >= 2 else round(dur_sec, 3)

    # Global spectral balance
    window = np.hanning(samples.size)
    spec = np.abs(np.fft.rfft(samples * window))
    freqs = np.fft.rfftfreq(samples.size, d=1.0 / sr)
    mag_sum = float(np.sum(spec))
    centroid_hz = round(float(np.sum(freqs * spec) / max(mag_sum, 1e-12)), 1)

    low_share = float(np.sum((spec[freqs < 250]) ** 2) / max(float(np.sum(spec ** 2)), 1e-12))
    mid_share = float(np.sum((spec[(freqs >= 250) & (freqs < 4000)]) ** 2) / max(float(np.sum(spec ** 2)), 1e-12))
    high_share = float(np.sum((spec[freqs >= 4000]) ** 2) / max(float(np.sum(spec ** 2)), 1e-12))

    # Warn if dense bed/speech masks isolated SFX separation
    active_ratio = float(np.mean(rms > max_rms * 0.12))
    confidence = "high" if active_ratio < 0.45 else "medium" if active_ratio < 0.72 else "low"
    warnings = []
    if confidence == "low":
        warnings.append("Reference appears dense (continuous music or speech); event spacing estimates are approximate.")

    suggested_density = "rich" if density_per_min >= 28 else "normal" if density_per_min >= 12 else "restrained"

    return {
        "duration_sec": round(dur_sec, 3),
        "estimated_events": len(events),
        "event_density_per_min": density_per_min,
        "median_spacing_sec": median_spacing_sec,
        "crest_db": crest_db,
        "spectral_centroid_hz": centroid_hz,
        "band_balance": {
            "low_under_250hz": round(low_share, 3),
            "mid_250_4000hz": round(mid_share, 3),
            "high_over_4000hz": round(high_share, 3),
        },
        "suggested_density": suggested_density,
        "confidence": confidence,
        "warnings": warnings,
    }
