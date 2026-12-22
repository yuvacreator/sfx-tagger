"""Video beat detection and cue-driven SFX mix planning."""

from __future__ import annotations

import csv
import math
import tempfile
from collections import Counter
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .index import STYLE_PROFILES


def probe_video_duration(video_path: Path) -> float:
    """Return video duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return round(float(proc.stdout.strip()), 3)


def detect_scene_cuts(video_path: Path, threshold: float = 0.20) -> List[float]:
    """Detect visual cut timestamps (seconds) via ffmpeg scene filter."""
    cmd = [
        "ffmpeg",
        "-i",
        str(video_path),
        "-vf",
        f"select='gt(scene,{threshold})',showinfo",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    times = [float(m) for m in re.findall(r"pts_time:([0-9.]+)", proc.stderr)]
    # Deduplicate cuts closer than 0.6s
    cleaned: List[float] = []
    for t in sorted(times):
        if not cleaned or (t - cleaned[-1]) >= 0.6:
            cleaned.append(round(t, 3))
    return cleaned


def detect_motion_peaks(
    video_path: Path,
    sample_fps: int = 4,
    min_gap_sec: float = 1.6,
    max_peaks: int = 12,
) -> List[float]:
    """Detect visual motion-energy peaks from downscaled grayscale frame differences.

    Works on continuous 3D motion-graphics videos with few hard scene cuts.
    """
    if not video_path.is_file():
        return []
    w, h = 32, 18
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={sample_fps},scale={w}:{h},format=gray",
        "-f",
        "rawvideo",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []

    frame_bytes = w * h
    n_frames = len(proc.stdout) // frame_bytes
    if n_frames < 4:
        return []

    frames = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, frame_bytes)
    diffs = np.mean(np.abs(np.diff(frames.astype(np.float32), axis=0)), axis=1)
    if diffs.size < 3:
        return []

    med = float(np.median(diffs))
    std = float(np.std(diffs))
    thresh = med + max(2.5, 0.75 * std)

    candidates = []
    for idx in range(1, len(diffs) - 1):
        val = float(diffs[idx])
        if val >= thresh and val >= diffs[idx - 1] and val >= diffs[idx + 1]:
            candidates.append((val, (idx + 1) / float(sample_fps)))

    candidates.sort(key=lambda pair: -pair[0])
    chosen: List[float] = []
    for _, ts in candidates:
        if all(abs(ts - prev) >= min_gap_sec for prev in chosen):
            chosen.append(round(ts, 3))
        if len(chosen) >= max_peaks:
            break
    return sorted(chosen)


# Roles in priority order. Offsets refer to the visual contact frame.
RECIPES = {
    "cut": ("action", "motion", "body", "detail", "lead"),
    "reveal": ("action", "motion", "lead", "body", "detail"),
    "pip_in": ("motion", "tap", "detail", "body", "lead"),
    "pip_move": ("motion", "air", "detail", "body", "tap"),
    "pip_out": ("motion", "air", "body", "detail", "tap"),
    "zoom": ("motion", "body", "air", "action", "detail"),
}
DEFAULT_LAYERS = {"cut": 1, "reveal": 4, "pip_in": 2, "pip_move": 1, "pip_out": 1, "zoom": 2}
# Preferred families, peak offset (ms), target peak dBFS, maximum length (ms).
ROLES = {
    "action": (("impact", "cut", "whoosh"), 0, -15, 650),
    "motion": (("whoosh",), -35, -21, 380),
    "tap": (("ui_pop", "cut"), 0, -20, 210),
    "detail": (("ui_pop", "cut"), 18, -29, 140),
    "body": (("impact", "whoosh"), 10, -25, 280),
    "lead": (("riser",), -75, -29, 650),
    "air": (("whoosh",), -65, -30, 230),
}


FAMILY_WORDS = {
    "ui_pop": {"button", "click", "tap", "pop"},
    "impact": {"impact", "hit", "punch", "thud"},
    "riser": {"riser", "swell", "uplifter"},
    "whoosh": {"whoosh", "zoom", "swish", "swoosh", "sweep"},
    "cut": {"cut", "snap"},
    "glitch": {"glitch", "static"},
    "ambience": {"ambience", "ambient"},
}
DIALOGUE_DISTRACTIONS = {"cartoon", "whine", "scope", "lock", "bamboo", "beatbox",
                         "shutter", "typing", "glitch", "bubble", "water", "whistle", "sequence",
                         "gear", "shake", "rattle", "siren", "alarm", "bell", "message", "slap"}
ROLE_FILTERS = {"body": "highpass=f=45,lowpass=f=450", "lead": "highpass=f=100,lowpass=f=3000",
                "motion": "highpass=f=100", "air": "highpass=f=250,lowpass=f=8500"}


def _identity(item):
    return item.get("audio_id") or item["path"]


def _editorial_family(words, acoustic_family):
    # Strong source labels disambiguate acoustically similar transients.
    for family, labels in FAMILY_WORDS.items():
        if words and words[0] in labels:
            return family
    tokens = set(words)
    for family, labels in FAMILY_WORDS.items():
        if tokens.intersection(labels):
            return family
    return acoustic_family


def _choose(pool, role, cue, total, length, style, used, recent, selected):
    families = ROLES[role][0]
    allowed = STYLE_PROFILES[style]["allowed"]
    candidates = []
    for item, words, family in pool:
        key = _identity(item)
        if key in selected or family not in families or family not in allowed:
            continue
        if style == "podcast" and words.intersection(DIALOGUE_DISTRACTIONS):
            continue
        if role == "action" and family == "whoosh" and not words.intersection(FAMILY_WORDS["impact"]):
            continue
        bass_named = bool(words.intersection({"bass", "sub", "deep", "low"}))
        centroid = item.get("spectral_centroid_hz")
        if role == "body" and ((family == "whoosh" and not bass_named)
                               or (centroid is not None and centroid > 1200)):
            continue
        duration = item.get("active_duration_sec", item["duration_sec"]) * 1000
        if role in ("tap", "detail") and duration > length * 2:
            continue
        layer = _place(item, role, cue, total, length, style)
        if layer is None:
            continue
        layer["category"] = family
        kept = layer["trim_end_ms"] - layer["trim_start_ms"]
        brightness = min((centroid if centroid is not None else 1500) / 3000, 1.0)
        score = (1.5 * families.index(family) + abs(math.log2(max(duration, 1) / length))
                 + (1 - min(1, kept / max(duration, 1))) + 1.5 * (key in recent)
                 + used[key] * 0.35)
        if role in ("motion", "tap", "lead"):
            score -= 0.8 * bool(words.intersection({"clean", "smooth", "soft", "tight", "tactile"}))
        if role == "motion" and cue["type"] == "zoom" and "zoom" in words:
            score -= 1.5
        if role == "motion" and cue["type"].startswith("pip") and "zoom" in words:
            score += 0.6
        if role == "body":
            score += brightness - bass_named
        if role == "air":
            score -= 0.7 * ("air" in words)
        candidates.append((score, item["path"], key, layer))
    return min(candidates, key=lambda candidate: candidate[:2])[2:] if candidates else (None, None)


def _place(item, role, cue, total, length, style):
    _, offset, level, _ = ROLES[role]
    beat = cue["time_ms"]
    if cue["type"] == "pip_out":
        if beat == 0:
            return None
        offset = min(offset, -35)
    target = max(0, min(total - 1, beat + offset))
    earliest = cue.get("start_ms", 0)
    target = max(earliest, target)
    first = int(item.get("active_start_ms", 0))
    last = int(item.get("active_end_ms", round(item["duration_sec"] * 1000)))
    peak = first + int(item.get("active_peak_offset_ms", item.get("peak_offset_ms", 0) - first))
    peak = max(first, min(last - 1, peak))
    onset = item.get("onset_ms")
    anchor = max(first, min(peak, onset)) if onset is not None and role in ("action", "tap") else peak
    # Trim the front at the timeline boundary instead of moving the peak.
    before = min(anchor - first, target - earliest, int(length * (0.82 if role in ("lead", "motion") else 0.4)))
    start = target - before
    stop = cue.get("end_ms", total)
    if cue["type"] == "pip_out":
        stop = min(beat, stop)
    span = min(length, last - anchor + before, stop - start)
    if span <= before:
        return None
    level += cue.get("gain_db", 0) - (4 if style == "podcast" else 0)
    gain = min(9, level - item.get("peak_db", 0))
    return {
        "role": role, "event": cue["type"], "beat_ms": beat, "anchor_ms": target,
        "peak_ms": target + peak - anchor if peak - anchor + before < span else None,
        "start_ms": start, "trim_start_ms": anchor - before, "trim_end_ms": anchor - before + span,
        "volume": round(10 ** (gain / 20), 6), "gain_db": round(gain, 2), "rate": 1.0,
        "ucs_cat_id": item.get("ucs_cat_id", ""), "pan": cue.get("pan", 0) if role in ("motion", "air") else 0,
        "category": item["category"], "filename": item.get("filename", Path(item["path"]).name),
        "path": item["path"],
    }


def build_layered_plan(video_path: Path, index_data: Dict, style: str = "cinematic",
                       exclude_synthetic: bool = True, layers_per_beat: Optional[int] = None,
                       cues: Optional[List[Dict]] = None,
                       auto_motion: bool = False) -> Dict:
    """Use explicit motion cues when supplied, otherwise detect scene cuts."""
    duration = probe_video_duration(video_path)
    total = round(duration * 1000)
    if layers_per_beat is not None and (type(layers_per_beat) is not int or not 1 <= layers_per_beat <= 5):
        raise ValueError("Choose 1 to 5 layers")
    if style not in STYLE_PROFILES:
        raise ValueError(f"Unknown style: {style}")
    if cues is None:
        cuts = detect_scene_cuts(video_path)
        cues = [{"time_ms": round(t * 1000), "type": "cut"} for t in cuts]
        if auto_motion:
            cues.extend({"time_ms": round(t * 1000), "type": "pip_move"}
                        for t in detect_motion_peaks(video_path)
                        if all(abs(t - cut) >= 0.6 for cut in cuts))
        cues = [cue for cue in cues if 0 <= cue["time_ms"] < total]
    if not isinstance(cues, list):
        raise ValueError("Cues must be a JSON array")
    for cue in cues:
        if (not isinstance(cue, dict) or cue.get("type") not in RECIPES
                or type(cue.get("time_ms")) is not int or not 0 <= cue["time_ms"] < total
                or type(cue.get("start_ms", 0)) is not int or not 0 <= cue.get("start_ms", 0) <= cue["time_ms"]
                or type(cue.get("end_ms", total)) is not int or not cue["time_ms"] <= cue.get("end_ms", total) <= total
                or ("layers" in cue and (type(cue["layers"]) is not int or not 1 <= cue["layers"] <= 5))
                or not -1 <= cue.get("pan", 0) <= 1 or not -36 <= cue.get("gain_db", 0) <= 6):
            raise ValueError(f"Invalid motion cue: {cue}")
    cues = sorted(cues, key=lambda c: c["time_ms"])
    pool = []
    for item in index_data["items"]:
        path = Path(item["path"])
        if (item.get("peak_db", 0) <= -75 or item["duration_sec"] <= 0
                or (exclude_synthetic and item.get("is_synthetic_tone"))
                or any("duplicates" in part.lower() for part in path.parts)):
            continue
        words = re.findall(r"[a-z]+", item.get("filename", path.name).lower())
        pool.append((item, set(words), _editorial_family(words, item["category"])))
    used = Counter()
    recent = set()
    layers, warnings = [], []
    if not cues:
        warnings.append("No timed events found. Supply --cues or try --auto-motion.")
    for i, cue in enumerate(cues):
        selected = set()
        count = cue.get("layers", layers_per_beat or DEFAULT_LAYERS[cue["type"]])
        gap = cues[i+1]["time_ms"] - cue["time_ms"] if i+1 < len(cues) else total
        for role in RECIPES[cue["type"]][:count]:
            length = min(ROLES[role][3], max(120, gap))
            key, layer = _choose(pool, role, cue, total, length, style, used, recent, selected)
            if layer:
                layer["cue_index"] = i
                layers.append(layer)
                selected.add(key)
                used[key] += 1
            else:
                warnings.append(f"{cue['time_ms']} ms: no eligible {role} sound for {cue['type']}")
        recent = selected
    return {"video": str(video_path.resolve()), "duration_sec": duration, "style": style,
            "detected_cuts_sec": [c["time_ms"]/1000 for c in cues], "cues": cues,
            "layer_count": len(layers), "layers": layers, "warnings": warnings}


def export_cue_csv(plan: Dict, csv_path: Path) -> None:
    """Export an NLE/DAW-ready cue sheet CSV (for Premiere, Resolve, Reaper, After Effects)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "beat_ms",
        "start_ms",
        "duration_ms",
        "role",
        "event",
        "category",
        "ucs_cat_id",
        "gain_db",
        "rate",
        "pan",
        "filename",
        "path",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for layer in plan.get("layers", []):
            writer.writerow(
                {
                    "beat_ms": layer.get("beat_ms", 0),
                    "start_ms": layer.get("start_ms", 0),
                    "duration_ms": round((layer["trim_end_ms"] - layer["trim_start_ms"]) / layer.get("rate", 1)),
                    "role": layer.get("role", ""),
                    "event": layer.get("event", ""),
                    "category": layer.get("category", ""),
                    "ucs_cat_id": layer.get("ucs_cat_id", ""),
                    "gain_db": layer.get("gain_db", 0.0),
                    "rate": layer.get("rate", 1.0),
                    "pan": layer.get("pan", 0.0),
                    "filename": layer.get("filename", ""),
                    "path": layer.get("path", ""),
                }
            )


def render_plan(plan: Dict, output_video: Path, stem_wav: Optional[Path] = None) -> None:
    """Render the mix and optionally export its dialogue-ducked effects as WAV."""
    layers = plan["layers"]
    sfx_stem = stem_wav
    paths = list(dict.fromkeys(layer["path"] for layer in layers))
    inputs = {Path(p).resolve() for p in [plan["video"], *paths]}
    if output_video.resolve() in inputs:
        raise ValueError("Output cannot replace an input file")
    if sfx_stem and (sfx_stem.suffix.lower() != ".wav" or sfx_stem.resolve() in inputs | {output_video.resolve()}):
        raise ValueError("The SFX stem must be a separate WAV output")
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                            "-show_entries", "stream=index", "-of", "csv=p=0", plan["video"]],
                           capture_output=True, text=True, check=True)
    duration = float(plan["duration_sec"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Plan duration must be finite and positive")
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", plan["video"]]
    filters = []
    stereo = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"
    for i, path in enumerate(paths, 1):
        cmd.extend(["-i", path])
        ids = [n for n, layer in enumerate(layers) if layer["path"] == path]
        outputs = "".join(f"[src{n}]" for n in ids)
        filters.append(f"[{i}:a:0]{stereo},asplit={len(ids)}{outputs}")
    for i, layer in enumerate(layers):
        start = float(layer["trim_start_ms"]) / 1000
        end = float(layer["trim_end_ms"]) / 1000
        delay = int(layer["start_ms"])
        rate = float(layer.get("rate", 1.0))
        pan = float(layer.get("pan", 0))
        volume = float(layer["volume"])
        if (not all(map(math.isfinite, (start, end, rate, pan, volume))) or not 0 <= start < end
                or not 0 <= delay < duration * 1000 or not 0.5 <= rate <= 2
                or not -1 <= pan <= 1 or not 0 <= volume <= 16):
            raise ValueError(f"Invalid trim, delay, rate, pan or gain in layer {i + 1}")
        span = (end - start) / rate
        fade = min(.035, span / 4)
        rate_filter = f"asetrate={round(48000 * rate)},aresample=48000," if rate != 1 else ""
        left, right = min(1, 1-pan), min(1, 1+pan)
        role_filter = ROLE_FILTERS.get(layer["role"])
        tone = f"{role_filter}," if role_filter else ""
        # Timestamp the delayed samples from zero so mixing retains their leading silence.
        filters.append(
            f"[src{i}]atrim=start={start}:end={end},asetpts=PTS-STARTPTS,"
            f"{rate_filter}{tone}"
            f"afade=t=in:d={min(.002, fade)},afade=t=out:st={span-fade}:d={fade},"
            f"pan=stereo|c0={left}*c0|c1={right}*c1,volume={volume},"
            f"adelay={delay}:all=1,asetpts=N/SR/TB[fx{i}]"
        )
    labels = "".join(f"[fx{i}]" for i in range(len(layers)))
    if layers:
        filters.append(f"{labels}amix=inputs={len(layers)}:normalize=0,apad,atrim=end={duration},"
                       "alimiter=limit=0.50:level=false:latency=1[bus]")
    else:
        filters.append(f"anullsrc=r=48000:cl=stereo,atrim=end={duration}[bus]")
    has_audio = bool(probe.stdout.strip())
    effect = "bus"
    if has_audio:
        filters.extend([
            f"[0:a:0]{stereo},apad,atrim=end={duration},asplit=2[original][key]",
            "[key]highpass=f=180,lowpass=f=4500[speech_band]",
            "[bus][speech_band]sidechaincompress=threshold=0.025:ratio=2.5:attack=6:release=140[ducked]",
        ])
        effect = "ducked"
    if sfx_stem:
        filters.append(f"[{effect}]asplit=2[effects][stem]")
        effect = "effects"
    if has_audio:
        filters.append(f"[original][{effect}]amix=inputs=2:normalize=0[mix]")
    else:
        filters.append(f"[{effect}]anull[mix]")
    filters.append("[mix]alimiter=limit=0.84:level=false:latency=1[out]")
    output_video.parent.mkdir(parents=True, exist_ok=True)
    if sfx_stem:
        sfx_stem.parent.mkdir(parents=True, exist_ok=True)
    stem_parent = sfx_stem.parent if sfx_stem else output_video.parent
    with (tempfile.TemporaryDirectory(dir=output_video.parent) as directory,
          tempfile.TemporaryDirectory(dir=stem_parent) as stem_directory):
        tmp = Path(directory) / output_video.name
        graph = Path(directory) / "graph.txt"
        expression = ";".join(filters)
        if len(expression) > 6500:
            graph.write_text(expression, encoding="utf-8")
            cmd.extend(["-/filter_complex", str(graph)])
        else:
            cmd.extend(["-filter_complex", expression])
        cmd.extend(["-map", "0:v:0", "-map", "[out]",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(tmp)])
        if sfx_stem:
            tmp_stem = Path(stem_directory) / sfx_stem.name
            cmd.extend(["-map", "[stem]", "-c:a", "pcm_s24le", str(tmp_stem)])
        subprocess.run(cmd, check=True)
        tmp.replace(output_video)
        if sfx_stem:
            tmp_stem.replace(sfx_stem)
