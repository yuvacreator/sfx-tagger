"""Strict decoded broadcast QA (LUFS, true peak dBTP, clipping, mono corr, 1-frame sync) & doctor."""

from __future__ import annotations

import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .ai_tagger import is_ai_available

REQUIRED_FFMPEG_FILTERS = (
    "adelay",
    "atrim",
    "aresample",
    "amix",
    "ebur128",
    "sidechaincompress",
    "alimiter",
    "equalizer",
    "afade",
)


def _probe_fps(video_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=r_frame_rate",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    raw = proc.stdout.strip()
    if "/" in raw:
        num, den = raw.split("/", 1)
        try:
            d = float(den)
            return round(float(num) / d, 3) if d > 0 else 30.0
        except ValueError:
            return 30.0
    try:
        return round(float(raw), 3) if raw else 30.0
    except ValueError:
        return 30.0


def _decode_pcm_stats(media_path: Path) -> Dict:
    try:
        raw = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", str(media_path), "-vn", "-ac", "2", "-ar", "48000", "-f", "f32le", "-"]
        )
    except subprocess.CalledProcessError:
        return {"mono_correlation": None, "clipped_samples": None, "decoded": False}
    if len(raw) < 16:
        return {"mono_correlation": None, "clipped_samples": 0, "decoded": True}
    stereo = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
    clipped = int(np.sum(np.abs(stereo) >= 0.999))
    l_ch, r_ch = stereo[:, 0], stereo[:, 1]
    corr = None
    if float(np.std(l_ch)) >= 1e-6 and float(np.std(r_ch)) >= 1e-6:
        val = float(np.corrcoef(l_ch, r_ch)[0, 1])
        if np.isfinite(val):
            corr = round(val, 4)
    return {"mono_correlation": corr, "clipped_samples": clipped, "decoded": True}


def _decode_stem(stem_path: Path) -> np.ndarray:
    try:
        raw = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", str(stem_path), "-ac", "1", "-ar", "48000", "-f", "f32le", "-"]
        )
    except subprocess.CalledProcessError:
        return np.empty(0)
    return np.frombuffer(raw, dtype="<f4")


def _template_start(samples, layer, expected_ms):
    """Measure the actual placement of a trimmed clip, including its quiet attack."""
    from .planner import render_role_stems

    span = (layer["trim_end_ms"] - layer["trim_start_ms"]) / layer.get("rate", 1)
    if not 0 < span <= 30000:
        return None
    with tempfile.TemporaryDirectory() as folder:
        isolated = dict(layer, start_ms=0, user_offset_ms=0)
        plan = {"layers": [isolated], "duration_sec": span / 1000}
        try:
            path = render_role_stems(plan, Path(folder))[0]
            template = _decode_stem(path).astype(float)
        except (OSError, subprocess.CalledProcessError, RuntimeError):
            return None
    energy = np.dot(template, template)
    if energy < 1e-7:
        return None
    left = max(0, round((expected_ms - 250) * 48))
    right = min(len(samples), round((expected_ms + 250) * 48) + len(template))
    segment = samples[left:right].astype(float)
    size = len(template)
    if len(segment) < size:
        return None
    # Normalized cross-correlation avoids favoring a louder neighboring hit.
    n = 1 << (len(segment) + size - 1).bit_length()
    cross = np.fft.irfft(np.fft.rfft(segment, n) * np.fft.rfft(template, n).conj(), n)
    sums = np.cumsum(np.r_[0., segment ** 2])
    power = sums[size:] - sums[:-size]
    scores = cross[:len(power)] / np.sqrt(np.maximum(power * energy, 1e-20))
    best = float(np.max(scores))
    if not np.isfinite(best) or best < 0.65:
        return None
    # Repeated identical clips can have equal peaks in overlapping windows.
    peaks = np.flatnonzero(scores >= best - 1e-7)
    peak = int(peaks[np.argmin(np.abs(peaks + left - expected_ms * 48))])
    return round((left + peak) / 48, 2)


def _detect_stem_onsets_ms(samples: np.ndarray) -> np.ndarray:
    magnitude = np.abs(samples)
    audible = np.flatnonzero(magnitude >= 1e-4)
    if audible.size == 0:
        return np.empty(0)

    # Require 10 ms of quiet between events so waveform zero crossings
    # do not become new onsets. Gate each event by its own peak.
    breaks = np.flatnonzero(np.diff(audible) > 480) + 1
    onsets = []
    for event in np.split(audible, breaks):
        levels = magnitude[event]
        gate = max(1e-4, float(levels.max()) * 0.008)
        onsets.append(event[np.argmax(levels >= gate)])
    return np.asarray(onsets) / 48.0


def _match_stem_onsets(
    samples: np.ndarray, anchors: List[tuple[int, float]], window_ms: int = 250
) -> Dict[int, float]:
    onsets = _detect_stem_onsets_ms(samples)
    candidates = []
    for layer_index, expected_ms in anchors:
        start = onsets.searchsorted(expected_ms - window_ms)
        stop = onsets.searchsorted(expected_ms + window_ms, side="right")
        for onset_index in range(start, stop):
            distance_ms = abs(onsets[onset_index] - expected_ms)
            candidates.append((distance_ms, layer_index, onset_index))

    # Resolve closest pairs first so a neighboring layer cannot claim an
    # onset that is a better match for the layer it belongs to.
    matches: Dict[int, float] = {}
    used_onsets = set()
    for _, layer_index, onset_index in sorted(candidates):
        if layer_index not in matches and onset_index not in used_onsets:
            matches[layer_index] = round(float(onsets[onset_index]), 2)
            used_onsets.add(onset_index)
    return matches


def measure_media_qa(
    video_path: Path,
    plan: Optional[Dict] = None,
    role_stems_dir: Optional[Path] = None,
    stem_wav: Optional[Path] = None,
    ceiling_dbtp: float = -1.0,
    strict: bool = False,
) -> Dict:
    """Measure decoded LUFS, true peak (dBTP), clipping, mono correlation, and strict 1-frame sync."""
    resolved = video_path.resolve()
    info_raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,size:stream=codec_type,codec_name,sample_rate,channels,r_frame_rate",
            "-of",
            "json",
            str(resolved),
        ],
        text=True,
    )
    info = json.loads(info_raw)
    duration = round(float(info.get("format", {}).get("duration", 0.0)), 3)
    audio_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    video_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    fps = _probe_fps(resolved) if video_streams else 30.0
    # Strict local frame interval — NO fixed 45ms floor!
    frame_ms = 1000.0 / max(1.0, fps)

    lufs = None
    true_peak_dbtp = None
    lra = None
    mono_corr = None
    clipped_samples = None
    if audio_streams:
        ebur = subprocess.run(
            ["ffmpeg", "-i", str(resolved), "-af", "ebur128=peak=true", "-f", "null", "-"],
            capture_output=True,
            # FFmpeg includes the input path in its UTF-8 diagnostics on Windows.
            encoding="utf-8",
            errors="replace",
        )
        m_i = re.search(r"Integrated loudness:\s*\n\s*I:\s*([-0-9.]+)\s*LUFS", ebur.stderr)
        m_p = re.search(r"True peak:\s*\n\s*Peak:\s*([-0-9.]+)\s*dBFS", ebur.stderr)
        m_l = re.search(r"Loudness range:\s*\n\s*LRA:\s*([-0-9.]+)\s*LU", ebur.stderr)
        if m_i:
            lufs = float(m_i.group(1))
        if m_p:
            true_peak_dbtp = float(m_p.group(1))
        if m_l:
            lra = float(m_l.group(1))
        pcm_stats = _decode_pcm_stats(resolved)
        mono_corr = pcm_stats["mono_correlation"]
        clipped_samples = pcm_stats["clipped_samples"]

    warnings: List[str] = []
    if not audio_streams:
        warnings.append("No audio stream found in file.")
    if true_peak_dbtp is not None and true_peak_dbtp > ceiling_dbtp:
        warnings.append(f"True peak ({true_peak_dbtp:.2f} dBTP) exceeds configured ceiling ({ceiling_dbtp:.2f} dBTP).")
    if clipped_samples is not None and clipped_samples > 0:
        warnings.append(f"Decoded audio contains {clipped_samples} clipped sample(s).")
    if mono_corr is not None and mono_corr < 0.0:
        warnings.append(f"Negative stereo phase correlation ({mono_corr:.2f}); risk of mono cancellation.")

    sync_checks: List[Dict] = []
    sync_failures: List[Dict] = []
    unknown_checks: List[Dict] = []
    skipped_events = 0
    if plan:
        plan_dur = float(plan.get("duration_sec", duration))
        if abs(duration - plan_dur) > 0.15:
            warnings.append(f"Duration mismatch: file={duration:.3f}s vs plan={plan_dur:.3f}s.")
        for cov in plan.get("coverage", []):
            if not cov.get("chosen_layers"):
                skipped_events += 1
        anchors_by_stem: Dict[Path, List[tuple[int, float]]] = {}
        active_layers = []
        for layer_index, lyr in enumerate(plan.get("layers", [])):
            if lyr.get("muted"):
                skipped_events += 1
                continue
            expected_start = float(lyr.get("start_ms", 0)) + float(lyr.get("user_offset_ms", 0))
            role = lyr.get("role", "")
            candidate_stem = (role_stems_dir / f"stem_{role}.wav") if role_stems_dir else stem_wav
            if candidate_stem is not None and candidate_stem.is_file():
                anchors_by_stem.setdefault(candidate_stem, []).append((layer_index, expected_start))
            active_layers.append((layer_index, lyr, role, expected_start))

        measured_onsets: Dict[int, float] = {}
        for stem, anchors in anchors_by_stem.items():
            samples = _decode_stem(stem)
            fallback = []
            matches = []
            for index, expected in anchors:
                layer = plan["layers"][index]
                if (role_stems_dir and {"trim_start_ms", "trim_end_ms", "volume", "path"} <= layer.keys()
                        and re.fullmatch(r"[a-zA-Z0-9_-]+", layer["role"])
                        and Path(layer["path"]).is_file()):
                    start = _template_start(samples, layer, expected)
                    if start is not None:
                        matches.append((abs(start - expected), index, start))
                else:
                    fallback.append((index, expected))
            claimed = set()
            for _, index, start in sorted(matches):
                if start not in claimed:
                    measured_onsets[index] = start
                    claimed.add(start)
            if fallback:
                for index, start in _match_stem_onsets(samples, fallback).items():
                    if start not in claimed:
                        measured_onsets[index] = start

        for layer_index, lyr, role, expected_start in active_layers:
            measured_ms = measured_onsets.get(layer_index)
            entry = {
                "layer_id": lyr.get("layer_id"),
                "role": role,
                "status": "unknown",
                "expected_start_ms": expected_start,
                "measured_start_ms": measured_ms,
                "drift_ms": None,
            }
            if measured_ms is None:
                unknown_checks.append(entry)
            else:
                drift_ms = round(abs(measured_ms - expected_start), 2)
                ok = drift_ms <= frame_ms
                entry.update(status="pass" if ok else "fail", drift_ms=drift_ms, within_one_frame=ok)
                if not ok:
                    sync_failures.append(entry)
            sync_checks.append(entry)

    if sync_failures:
        warnings.append(f"{len(sync_failures)} layer(s) exceeded ±1 frame ({frame_ms:.2f}ms) sync tolerance.")
    if strict and unknown_checks:
        warnings.append(f"Strict mode: {len(unknown_checks)} layer anchor(s) could not be measured.")

    measured_count = sum(1 for c in sync_checks if c["status"] in {"pass", "fail"})
    passed = (len(warnings) == 0) and (len(sync_failures) == 0) and (not strict or len(unknown_checks) == 0)

    return {
        "file": str(resolved),
        "duration_sec": duration,
        "fps": fps,
        "frame_ms": round(frame_ms, 2),
        "ceiling_dbtp": ceiling_dbtp,
        "strict": strict,
        "audio_codec": audio_streams[0].get("codec_name") if audio_streams else None,
        "sample_rate": audio_streams[0].get("sample_rate") if audio_streams else None,
        "channels": audio_streams[0].get("channels") if audio_streams else None,
        "integrated_lufs": lufs,
        "true_peak_dbtp": true_peak_dbtp,
        "lra_lu": lra,
        "clipped_samples": clipped_samples,
        "mono_correlation": mono_corr,
        "counts": {
            "measured": measured_count,
            "failed": len(sync_failures),
            "unknown": len(unknown_checks),
            "intentionally_skipped": skipped_events,
        },
        "sync_checks": sync_checks,
        "sync_failures": sync_failures,
        "unverified_sync_count": len(unknown_checks),
        "warnings": warnings,
        "passed": passed,
    }


def _check_ffmpeg_filters() -> Dict[str, bool]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return {name: False for name in REQUIRED_FFMPEG_FILTERS}
    try:
        proc = subprocess.run([ffmpeg, "-filters"], capture_output=True, text=True, check=False)
        text = proc.stdout
    except OSError:
        return {name: False for name in REQUIRED_FFMPEG_FILTERS}
    return {name: bool(re.search(rf"\b{name}\b", text)) for name in REQUIRED_FFMPEG_FILTERS}


def run_doctor() -> Dict:
    """Inspect local environment readiness across macOS, Windows, and Linux."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    earshot = shutil.which("earshot")
    try:
        import numpy

        numpy_ver = numpy.__version__
    except ImportError:
        numpy_ver = None

    filters = _check_ffmpeg_filters()
    missing_filters = [k for k, ok in filters.items() if not ok]
    checks = {
        "os": platform.system(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "python_ok": sys.version_info >= (3, 10),
        "utf8_encoding": (sys.getfilesystemencoding() or "").lower() == "utf-8",
        "ffmpeg": ffmpeg,
        "ffprobe": ffprobe,
        "ffmpeg_filters_ok": len(missing_filters) == 0,
        "missing_ffmpeg_filters": missing_filters,
        "numpy": numpy_ver,
        "earshot_optional": bool(earshot),
        "clap_ai_optional": is_ai_available(),
    }
    checks["ready"] = bool(checks["python_ok"] and ffmpeg and ffprobe and numpy_ver and checks["ffmpeg_filters_ok"])
    return checks
