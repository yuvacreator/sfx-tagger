"""Video beat detection and 4-5 layer SFX mix planning."""

from __future__ import annotations

import json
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
    proc = subprocess.run(cmd, capture_output=True, text=True)
    times = [float(m) for m in re.findall(r"pts_time:([0-9.]+)", proc.stderr)]
    # Deduplicate cuts closer than 0.6s
    cleaned: List[float] = []
    for t in sorted(times):
        if not cleaned or (t - cleaned[-1]) >= 0.6:
            cleaned.append(round(t, 3))
    return cleaned


def _pick_candidate(
    candidates: List[Dict],
    used_counts: Dict[str, int],
) -> Optional[Dict]:
    if not candidates:
        return None
    chosen = min(candidates, key=lambda c: used_counts.get(c["path"], 0))
    used_counts[chosen["path"]] = used_counts.get(chosen["path"], 0) + 1
    return chosen


def build_layered_plan(
    video_path: Path,
    index_data: Dict,
    style: str = "cinematic",
    exclude_synthetic: bool = True,
) -> Dict:
    """Build a multi-layer (4-5 tracks per beat) SFX mix plan for a video."""
    duration_sec = probe_video_duration(video_path)
    cuts = detect_scene_cuts(video_path)
    if not cuts:
        # Fallback periodic motion beats every ~3.0s if video is continuous single-take
        cuts = [round(t, 3) for t in [0.5, 3.0, 6.5, 10.5] if t < duration_sec - 0.5]

    used_counts: Dict[str, int] = {}
    layers: List[Dict] = []

    def add_layer(role: str, beat_ms: int, item: Optional[Dict], volume: float, align_peak: bool = True) -> None:
        if item is None:
            return
        active_start = int(item.get("active_start_ms", 0))
        active_peak = int(item.get("active_peak_offset_ms", 0))
        delay_ms = max(0, beat_ms - active_peak) if align_peak else max(0, beat_ms)
        layers.append(
            {
                "role": role,
                "beat_ms": beat_ms,
                "start_ms": delay_ms,
                "trim_start_ms": active_start,
                "trim_end_ms": int(item.get("active_end_ms", int(item.get("duration_sec", 1.0) * 1000))),
                "volume": volume,
                "category": item.get("category"),
                "filename": item.get("filename"),
                "path": item.get("path"),
            }
        )

    # Layer 0: Subtle ambience bed if available
    ambience = _pick_candidate(
        search_index(index_data, category="ambience", style=style, exclude_synthetic=exclude_synthetic, limit=5),
        used_counts,
    )
    if ambience:
        add_layer("ambience_bed", 0, ambience, volume=0.22, align_peak=False)

    # Build 4-layer stack per visual beat
    for idx, cut_sec in enumerate(cuts):
        beat_ms = int(round(cut_sec * 1000))
        next_gap = (cuts[idx + 1] - cut_sec) if idx + 1 < len(cuts) else (duration_sec - cut_sec)

        # 1. Primary action (cut or impact)
        primary_cat = "cut" if next_gap >= 1.2 and idx == 0 else "impact"
        primary = _pick_candidate(
            search_index(index_data, category=primary_cat, style=style, exclude_synthetic=exclude_synthetic, limit=6),
            used_counts,
        ) or _pick_candidate(
            search_index(index_data, category="impact", style=style, exclude_synthetic=exclude_synthetic, limit=6),
            used_counts,
        )
        add_layer("primary_action", beat_ms, primary, volume=0.90, align_peak=True)

        # 2. Movement / whoosh layer (frequent whooshes)
        whoosh = _pick_candidate(
            search_index(index_data, category="whoosh", style=style, exclude_synthetic=exclude_synthetic, limit=8),
            used_counts,
        )
        add_layer("whoosh_layer", beat_ms, whoosh, volume=0.80, align_peak=True)

        # 3. Riser leading into major beats (> 2.0s into video)
        if beat_ms >= 2000:
            riser = _pick_candidate(
                search_index(index_data, category="riser", style=style, exclude_synthetic=exclude_synthetic, limit=5),
                used_counts,
            )
            add_layer("riser_lead", beat_ms, riser, volume=0.75, align_peak=True)

        # 4. Secondary texture / glitch / UI element foley
        secondary_cat = "ui_pop" if style in {"podcast", "ui-motion"} else "glitch"
        secondary = _pick_candidate(
            search_index(index_data, category=secondary_cat, style=style, exclude_synthetic=exclude_synthetic, limit=6),
            used_counts,
        )
        add_layer("element_foley", beat_ms + 60, secondary, volume=0.55, align_peak=False)

    return {
        "video": str(video_path.resolve()),
        "duration_sec": duration_sec,
        "style": style,
        "detected_cuts_sec": cuts,
        "layer_count": len(layers),
        "layers": layers,
    }


def render_plan(plan: Dict, output_video: Path) -> None:
    """Render a multi-layer SFX mix plan onto the video using ffmpeg."""
    layers = plan.get("layers", [])
    if not layers:
        raise RuntimeError("Mix plan has 0 SFX layers to render.")

    cmd = ["ffmpeg", "-y", "-i", plan["video"]]
    filter_parts = []
    mix_labels = []

    for i, layer in enumerate(layers, start=1):
        cmd.extend(["-i", layer["path"]])
        t_start = layer["trim_start_ms"] / 1000.0
        t_end = layer["trim_end_ms"] / 1000.0
        delay = layer["start_ms"]
        vol = layer["volume"]
        label = f"a{i}"
        filter_parts.append(
            f"[{i}:a]atrim=start={t_start:.3f}:end={t_end:.3f},asetpts=PTS-STARTPTS,"
            f"adelay={delay}|{delay},volume={vol:.2f}[{label}]"
        )
        mix_labels.append(f"[{label}]")

    filter_complex = (
        ";".join(filter_parts)
        + f";{''.join(mix_labels)}amix=inputs={len(layers)}:normalize=0,"
        "loudnorm=I=-14:TP=-1.5:LRA=11[aout]"
    )
    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "0:v",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-shortest",
            str(output_video),
        ]
    )
    subprocess.run(cmd, capture_output=True, check=True)
