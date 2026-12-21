"""Video beat detection and 3–5 layer SFX mix planning."""

from __future__ import annotations

import math
import tempfile
from collections import Counter
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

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
    # Deduplicate cuts closer than 0.6s
    cleaned: List[float] = []
    for t in sorted(times):
        if not cleaned or (t - cleaned[-1]) >= 0.6:
            cleaned.append(round(t, 3))
    return cleaned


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
ROLES = {
    "action": (("impact", "cut"), 0, -15, 650),
    "motion": (("whoosh",), -45, -21, 520),
    "tap": (("ui_pop", "cut"), 0, -20, 210),
    "detail": (("ui_pop", "cut", "glitch"), 45, -29, 180),
    "body": (("impact", "whoosh"), 12, -25, 420),
    "lead": (("riser", "whoosh"), -110, -28, 1200),
    "air": (("whoosh", "glitch"), -85, -30, 320),
}


HINTS = {
    "motion": ("whoosh", "zoom", "swish"),
    "air": ("whoosh", "swish", "swoosh"),
    "body": ("bass", "sub", "deep", "low"),
    "lead": ("riser", "swell"),
    "action": ("impact", "hit", "punch"),
    "tap": ("tap", "button", "pop"),
    "detail": ("click", "tick", "tap"),
}


def _identity(item):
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
        if role == "body" and words.intersection({"whoosh", "impact", "sub", "zoom"}):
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
        spectral = item.get("spectral_centroid_hz", 1500) / 3000
        spectral = min(spectral, 1.0)
        if role in ("air", "detail"):
            spectral = -spectral
        elif role != "body":
            spectral = 0
        return (2 * rank + mismatch + spectral + 3 * (key in recent)
                + used[key] * 0.65, item["path"])

    return min(candidates, key=score)


def _place(item, role, cue, total, length, style):
    _, offset, level, _ = ROLES[role]
    beat = cue["time_ms"]
    if cue["type"] == "pip_out":
        offset = min(offset, -35)
    target = max(0, min(total - 1, beat + offset))
    first = int(item.get("active_start_ms", 0))
    last = int(item.get("active_end_ms", round(item["duration_sec"] * 1000)))
    peak = first + int(item.get("active_peak_offset_ms", item.get("peak_offset_ms", 0) - first))
    peak = max(first, min(last - 1, peak))
    # Trim the front at the timeline boundary instead of moving the peak.
    before = min(peak - first, target, int(length * (0.9 if role == "lead" else 0.55)))
    start = target - before
    stop = beat if cue["type"] == "pip_out" else total
    span = min(length, last - peak + before, stop - start)
    if span <= 0:
        return None
    level += cue.get("gain_db", 0) - (4 if style == "podcast" else 0)
    gain = min(9, level - item.get("peak_db", 0))
    return {
        "role": role, "event": cue["type"], "beat_ms": beat, "peak_ms": target,
        "start_ms": start, "trim_start_ms": peak - before, "trim_end_ms": peak - before + span,
        "volume": round(10 ** (gain / 20), 6), "pan": cue.get("pan", 0) if role in ("motion", "air") else 0,
        "category": item["category"], "filename": item.get("filename", Path(item["path"]).name),
        "path": item["path"],
    }


def build_layered_plan(video_path: Path, index_data: Dict, style: str = "cinematic",
                       exclude_synthetic: bool = True, layers_per_beat: int = 4,
                       cues: Optional[List[Dict]] = None) -> Dict:
    """Use explicit motion cues when supplied, otherwise detect scene cuts."""
    duration = probe_video_duration(video_path)
    total = round(duration * 1000)
    if layers_per_beat not in (3, 4, 5):
        raise ValueError("Choose 3, 4 or 5 layers")
    if cues is None:
        cues = [{"time_ms": round(t * 1000), "type": "cut"} for t in detect_scene_cuts(video_path)]
    if not isinstance(cues, list):
        raise ValueError("Cues must be a JSON array")
    for cue in cues:
        if (not isinstance(cue, dict) or cue.get("type") not in RECIPES
                or type(cue.get("time_ms")) is not int or not 0 <= cue["time_ms"] < total
                or type(cue.get("layers", layers_per_beat)) is not int
                or cue.get("layers", layers_per_beat) not in (3, 4, 5)
                or not -1 <= cue.get("pan", 0) <= 1 or not -36 <= cue.get("gain_db", 0) <= 6):
            raise ValueError(f"Invalid motion cue: {cue}")
    cues = sorted(cues, key=lambda c: c["time_ms"])
    pool = search_index(index_data, style=style, exclude_synthetic=exclude_synthetic,
                        limit=len(index_data["items"]))
    pool = [item for item in pool if item["category"] != "ambience"
            and item.get("peak_db", 0) > -75 and item["duration_sec"] > 0
            and not any("duplicates" in part.lower() for part in Path(item["path"]).parts)]
    used = Counter()
    recent = set()
    layers, warnings = [], []
    if not cues:
        warnings.append("No cuts detected. Supply --cues for continuous footage.")
    for i, cue in enumerate(cues):
        selected = set()
        count = cue.get("layers", layers_per_beat)
        gap = cues[i+1]["time_ms"] - cue["time_ms"] if i+1 < len(cues) else total
        for role in RECIPES[cue["type"]][:count]:
            length = min(ROLES[role][3], max(120, gap))
            item = _choose(pool, role, used, recent, selected, length, cue["type"])
            if item is None:
                break
            layer = _place(item, role, cue, total, length, style)
            if layer:
                layers.append(layer)
                selected.add(_identity(item))
                used[_identity(item)] += 1
        if len(selected) < count:
            warnings.append(f"{cue['time_ms']} ms: placed {len(selected)} of {count} unique sounds")
        recent = selected
    return {"video": str(video_path.resolve()), "duration_sec": duration, "style": style,
            "detected_cuts_sec": [c["time_ms"]/1000 for c in cues], "cues": cues,
            "layer_count": len(layers), "layers": layers, "warnings": warnings}


def render_plan(plan: Dict, output_video: Path) -> None:
    """Render to a temporary file, retaining the source track when present."""
    layers = plan["layers"]
    if not layers:
        raise RuntimeError("No layers to render. Check the index and cue list.")
    paths = list(dict.fromkeys(layer["path"] for layer in layers))
    if output_video.resolve() in {Path(p).resolve() for p in [plan["video"], *paths]}:
        raise ValueError("Output cannot replace an input file")
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                            "-show_entries", "stream=index", "-of", "csv=p=0", plan["video"]],
                           capture_output=True, text=True, check=True)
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
        fade = min(.035, (end-start)/4)
        pan = layer.get("pan", 0)
        left, right = min(1, 1-pan), min(1, 1+pan)
        filters.append(
            f"[src{i}]atrim=start={start}:end={end},asetpts=PTS-STARTPTS,"
            f"afade=t=in:d={min(.002, fade)},afade=t=out:st={end-start-fade}:d={fade},"
            f"pan=stereo|c0={left}*c0|c1={right}*c1,volume={layer['volume']},"
            f"adelay={int(layer['start_ms'])}:all=1[fx{i}]"
        )
    labels = "".join(f"[fx{i}]" for i in range(len(layers)))
    filters.append(f"{labels}amix=inputs={len(layers)}:normalize=0,apad,atrim=end={duration}[bus]")
    if probe.stdout.strip():
        filters.extend([
            f"[0:a:0]{stereo},apad,atrim=end={duration},asplit=2[original][key]",
            "[bus][key]sidechaincompress=threshold=0.035:ratio=4:attack=8:release=180[ducked]",
            "[original][ducked]amix=inputs=2:normalize=0[mix]",
        ])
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
        cmd.extend(["-map", "0:v:0", "-map", "[out]",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(tmp)])
        subprocess.run(cmd, check=True)
        tmp.replace(output_video)
