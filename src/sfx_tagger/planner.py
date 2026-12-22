"""Video beat detection (scene cuts + motion-energy peaks), 3-5 layer SFX planning, EQ carving, and stems/CSV export."""

from __future__ import annotations

import csv
import math
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .index import search_index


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
    "cut": ("action", "motion", "detail", "body", "lead"),
    "reveal": ("action", "lead", "motion", "body", "detail"),
    "pip_in": ("motion", "tap", "detail", "body", "lead"),
    "pip_move": ("motion", "detail", "air", "tap", "body"),
    "pip_out": ("motion", "air", "detail", "tap", "body"),
    "zoom": ("motion", "body", "detail", "action", "air"),
}

# Preferred families, peak offset (ms), target peak dBFS, maximum length (ms).
# Unlocked longer caps for cinematic cuts, impacts, and whooshes while still respecting beat gaps.
ROLES = {
    "action": (("impact", "cut"), 0, -14, 1800),
    "motion": (("whoosh",), -45, -20, 1200),
    "tap": (("ui_pop", "cut"), 0, -20, 240),
    "detail": (("ui_pop", "cut", "glitch"), 45, -28, 220),
    "body": (("impact", "whoosh"), 12, -24, 1200),
    "lead": (("riser", "whoosh"), -110, -26, 2200),
    "air": (("whoosh", "glitch"), -85, -28, 600),
}

HINTS = {
    "motion": ("whoosh", "zoom", "swish", "swoosh"),
    "air": ("whoosh", "swish", "swoosh", "air"),
    "body": ("bass", "sub", "deep", "low", "boom"),
    "lead": ("riser", "swell", "build"),
    "action": ("impact", "hit", "punch", "cut", "slice", "boom"),
    "tap": ("tap", "button", "pop", "click"),
    "detail": ("click", "tick", "tap", "spark"),
}


def _identity(item: Dict) -> str:
    return item.get("audio_id") or item["path"]


def _choose(pool, role, used, recent, selected, length, event):
    families = ROLES[role][0]
    candidates = [item for item in pool if _identity(item) not in selected]
    if not candidates:
        return None

    def score(item):
        category = item["category"]
        rank = families.index(category) if category in families else 4
        words = set(re.findall(r"[a-z]+", item.get("filename", "").lower()))
        if words.intersection(HINTS[role]):
            rank = -1
        if role == "motion" and ("zoom" if event == "zoom" else "whoosh") in words:
            rank = -2
        if role == "body" and words.intersection({"whoosh", "impact", "sub", "zoom", "boom"}):
            rank -= 1
        if role == "lead" and "riser" in words:
            rank = -2
        if event.startswith("pip") and words.intersection({"cartoon", "glitch", "scope", "shutter", "bamboo"}):
            rank += 4
        if role != "detail" and words.intersection({"gear", "shutter", "typing", "register"}):
            rank += 3
        key = _identity(item)
        duration = item.get("active_duration_sec", item["duration_sec"]) * 1000
        mismatch = abs(math.log2(max(duration, 1) / length))
        spectral = min(item.get("spectral_centroid_hz", 1500) / 3000, 1.0)
        if role in ("air", "detail"):
            spectral = -spectral
        elif role != "body":
            spectral = 0
        return (
            2 * rank + mismatch + spectral + 3 * (key in recent) + used[key] * 0.65,
            item["path"],
        )

    return min(candidates, key=score)


def _micro_variation(used_count: int, role: str, beat_index: int, explicit_pan: Optional[float]) -> tuple[float, float, float]:
    """Return subtle (rate_factor, gain_offset_db, pan) to prevent the robotic 'machine gun effect'."""
    if used_count <= 0:
        rate = 1.0
        gain_jitter = 0.0
    else:
        # Alternate slightly lower/higher (±2.5% speed/pitch) — organic without chipmunk artifacts.
        sign = 1.0 if (used_count + beat_index) % 2 == 0 else -1.0
        rate = round(1.0 + sign * min(0.03, 0.015 * min(2, used_count)), 4)
        gain_jitter = round(-0.75 * (used_count % 2), 2)

    if explicit_pan is not None:
        pan = float(explicit_pan)
    elif role in ("motion", "air", "detail"):
        pan = 0.16 if beat_index % 2 == 0 else -0.16
    else:
        pan = 0.0
    return rate, gain_jitter, pan


def _place(item, role, cue, total, length, style, used_count: int = 0, beat_index: int = 0):
    _, offset, level, _ = ROLES[role]
    beat = cue["time_ms"]
    if cue["type"] == "pip_out":
        offset = min(offset, -35)
    target = max(0, min(total - 1, beat + offset))
    first = int(item.get("active_start_ms", 0))
    last = int(item.get("active_end_ms", round(item["duration_sec"] * 1000)))
    peak = first + int(item.get("active_peak_offset_ms", item.get("peak_offset_ms", 0) - first))
    peak = max(first, min(last - 1, peak))
    before = min(peak - first, target, int(length * (0.9 if role == "lead" else 0.55)))
    start = target - before
    stop = beat if cue["type"] == "pip_out" else total
    span = min(length, last - peak + before, stop - start)
    if span <= 0:
        return None

    rate, gain_jitter, pan = _micro_variation(
        used_count=used_count,
        role=role,
        beat_index=beat_index,
        explicit_pan=cue.get("pan"),
    )
    level = level + cue.get("gain_db", 0) + gain_jitter - (4 if style == "podcast" else 0)
    gain = min(9, level - item.get("peak_db", 0))
    return {
        "role": role,
        "event": cue["type"],
        "beat_ms": beat,
        "peak_ms": target,
        "start_ms": start,
        "trim_start_ms": peak - before,
        "trim_end_ms": peak - before + span,
        "volume": round(10 ** (gain / 20), 6),
        "gain_db": round(gain, 2),
        "rate": rate,
        "pan": round(pan, 3),
        "category": item["category"],
        "ucs_cat_id": item.get("ucs_cat_id", ""),
        "filename": item.get("filename", Path(item["path"]).name),
        "path": item["path"],
    }


def build_layered_plan(
    video_path: Path,
    index_data: Dict,
    style: str = "cinematic",
    exclude_synthetic: bool = True,
    layers_per_beat: int = 4,
    cues: Optional[List[Dict]] = None,
    auto_motion: bool = False,
) -> Dict:
    """Use explicit motion cues when supplied, otherwise detect scene cuts (+ optional motion peaks)."""
    duration = probe_video_duration(video_path)
    total = round(duration * 1000)
    if layers_per_beat not in (3, 4, 5):
        raise ValueError("Choose 3, 4 or 5 layers")

    warnings: List[str] = []
    if cues is None:
        scene_cuts = detect_scene_cuts(video_path)
        combined = list(scene_cuts)
        # Auto-augment with motion-energy peaks when requested or on continuous footage (>6s with <3 cuts).
        if auto_motion or (video_path.is_file() and duration >= 6.0 and len(scene_cuts) < 3):
            motion_peaks = detect_motion_peaks(video_path)
            for ts in motion_peaks:
                if all(abs(ts - existing) >= 1.0 for existing in combined):
                    combined.append(ts)
            combined.sort()
            if motion_peaks:
                warnings.append(f"Added {len(combined) - len(scene_cuts)} motion-energy beat(s) for continuous footage.")
        cues = [
            {"time_ms": round(t * 1000), "type": "reveal" if (i == len(combined) - 1 and duration >= 8.0) else "cut"}
            for i, t in enumerate(combined)
            if 0 <= round(t * 1000) < total
        ]

    if not isinstance(cues, list):
        raise ValueError("Cues must be a JSON array")
    for cue in cues:
        if (
            not isinstance(cue, dict)
            or cue.get("type") not in RECIPES
            or type(cue.get("time_ms")) is not int
            or not 0 <= cue["time_ms"] < total
            or type(cue.get("layers", layers_per_beat)) is not int
            or cue.get("layers", layers_per_beat) not in (3, 4, 5)
            or not -1 <= cue.get("pan", 0) <= 1
            or not -36 <= cue.get("gain_db", 0) <= 6
        ):
            raise ValueError(f"Invalid motion cue: {cue}")

    cues = sorted(cues, key=lambda c: c["time_ms"])
    pool = search_index(
        index_data,
        style=style,
        exclude_synthetic=exclude_synthetic,
        limit=max(1, len(index_data.get("items", []))),
    )
    pool = [
        item
        for item in pool
        if item["category"] != "ambience"
        and item.get("peak_db", 0) > -75
        and item["duration_sec"] > 0
        and not any("duplicates" in part.lower() for part in Path(item["path"]).parts)
    ]
    used: Counter = Counter()
    recent = set()
    layers: List[Dict] = []

    if not cues:
        warnings.append("No cuts detected. Supply --cues for continuous footage.")

    for i, cue in enumerate(cues):
        selected = set()
        count = cue.get("layers", layers_per_beat)
        gap = cues[i + 1]["time_ms"] - cue["time_ms"] if i + 1 < len(cues) else total - cue["time_ms"]
        for role in RECIPES[cue["type"]][:count]:
            length = min(ROLES[role][3], max(120, gap))
            item = _choose(pool, role, used, recent, selected, length, cue["type"])
            if item is None:
                break
            key = _identity(item)
            layer = _place(
                item,
                role,
                cue,
                total,
                length,
                style,
                used_count=used[key],
                beat_index=i,
            )
            if layer:
                layers.append(layer)
                selected.add(key)
                used[key] += 1
        if len(selected) < count:
            warnings.append(f"{cue['time_ms']} ms: placed {len(selected)} of {count} unique sounds")
        recent = selected

    return {
        "video": str(video_path.resolve()),
        "duration_sec": duration,
        "style": style,
        "detected_cuts_sec": [c["time_ms"] / 1000 for c in cues],
        "cues": cues,
        "layer_count": len(layers),
        "layers": layers,
        "warnings": warnings,
    }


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
                    "duration_ms": layer.get("trim_end_ms", 0) - layer.get("trim_start_ms", 0),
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
    """Render to a temporary file, applying vocal-pocket EQ carving & optional stereo SFX stem export."""
    layers = plan["layers"]
    if not layers:
        raise RuntimeError("No layers to render. Check the index and cue list.")
    paths = list(dict.fromkeys(layer["path"] for layer in layers))
    if output_video.resolve() in {Path(p).resolve() for p in [plan["video"], *paths]}:
        raise ValueError("Output cannot replace an input file")

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            plan["video"],
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    has_source_audio = bool(probe.stdout.strip())
    duration = float(plan["duration_sec"])
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", plan["video"]]
    filters = []
    stereo = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"

    for i, path in enumerate(paths, 1):
        cmd.extend(["-i", path])
        ids = [n for n, layer in enumerate(layers) if layer["path"] == path]
        outputs = "".join(f"[src{n}]" for n in ids)
        filters.append(f"[{i}:a:0]{stereo},asplit={len(ids)}{outputs}")

    for i, layer in enumerate(layers):
        start = layer["trim_start_ms"] / 1000
        end = layer["trim_end_ms"] / 1000
        fade = min(0.035, max(0.002, (end - start) / 4))
        pan = layer.get("pan", 0)
        rate = float(layer.get("rate", 1.0))
        left, right = min(1, 1 - pan), min(1, 1 + pan)
        rate_filter = (
            f",asetrate={int(round(48000 * rate))},aresample=48000"
            if abs(rate - 1.0) >= 0.005
            else ""
        )
        filters.append(
            f"[src{i}]atrim=start={start}:end={end},asetpts=PTS-STARTPTS"
            f"{rate_filter},"
            f"afade=t=in:d={min(0.002, fade)},afade=t=out:st={max(0.0, end - start - fade)}:d={fade},"
            f"pan=stereo|c0={left}*c0|c1={right}*c1,volume={layer['volume']},"
            f"adelay={int(layer['start_ms'])}:all=1[fx{i}]"
        )

    labels = "".join(f"[fx{i}]" for i in range(len(layers)))
    filters.append(f"{labels}amix=inputs={len(layers)}:normalize=0,apad,atrim=end={duration}[bus_raw]")

    if stem_wav is not None:
        filters.append("[bus_raw]asplit=2[bus][stem_out]")
    else:
        filters.append("[bus_raw]anull[bus]")

    if has_source_audio:
        # Vocal-pocket EQ carving preserves sub-bass punch (<180Hz) and air (>6kHz) while clearing speech mids.
        filters.extend(
            [
                f"[0:a:0]{stereo},apad,atrim=end={duration},asplit=2[original][key]",
                "[bus]equalizer=f=2200:t=q:w=1.2:g=-3.5[bus_eq]",
                "[bus_eq][key]sidechaincompress=threshold=0.035:ratio=4:attack=8:release=180[ducked]",
                "[original][ducked]amix=inputs=2:normalize=0[mix]",
            ]
        )
    else:
        filters.append("[bus]anull[mix]")

    filters.append("[mix]alimiter=limit=0.84:level=false:latency=1[out]")

    output_video.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_video.parent) as directory:
        tmp = Path(directory) / output_video.name
        graph = Path(directory) / "graph.txt"
        expression = ";".join(filters)
        if len(expression) > 24000:
            graph.write_text(expression, encoding="utf-8")
            cmd.extend(["-/filter_complex", str(graph)])
        else:
            cmd.extend(["-filter_complex", expression])
        cmd.extend(
            [
                "-map",
                "0:v:0",
                "-map",
                "[out]",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                str(tmp),
            ]
        )
        if stem_wav is not None:
            stem_wav.parent.mkdir(parents=True, exist_ok=True)
            cmd.extend(["-map", "[stem_out]", "-c:a", "pcm_s16le", "-ar", "48000", str(stem_wav)])
        subprocess.run(cmd, check=True)
        tmp.replace(output_video)
