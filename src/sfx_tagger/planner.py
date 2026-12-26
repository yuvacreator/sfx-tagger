"""Video beat detection, element-by-element cue planning, dialogue-first mixing, and 24-bit stems."""

from __future__ import annotations

import csv
import math
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .brief import BriefPolicy, item_fails_recognizable_guard, item_violates_exclusions
from .elements import MATERIAL_KEYWORDS, normalize_input_to_elements
from .groups import mark_groups
from .index import STYLE_PROFILES
from .preferences import preference_adjustment
from .schema import ensure_schema_v2, pin_plan_assets
from .vad import detect_speech_segments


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
    sample_fps: int = 12,
    min_gap_sec: float = 0.45,
    max_peaks: Optional[int] = None,
) -> List[float]:
    """Detect visual motion-energy peaks from downscaled grayscale frame differences."""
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
        if max_peaks is not None and len(chosen) >= max_peaks:
            break
    return sorted(chosen)


def detect_motion_direction(
    video_path: Path,
    start_ms: int,
    end_ms: int,
    sample_fps: int = 12,
    threshold: float = 0.08,
) -> str:
    """Detect dominant horizontal motion direction ('right', 'left', or 'center') in a clip window."""
    if not video_path.is_file() or end_ms <= start_ms + 80:
        return "center"
    w, h = 32, 18
    ss = max(0.0, start_ms / 1000.0)
    span = max(0.15, (end_ms - start_ms) / 1000.0)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{ss:.3f}",
        "-t",
        f"{span:.3f}",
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
        return "center"

    frame_bytes = w * h
    n_frames = len(proc.stdout) // frame_bytes
    if n_frames < 3:
        return "center"

    frames = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, h, w).astype(np.float32)
    diffs = np.abs(np.diff(frames, axis=0))
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)

    active_x: List[float] = []
    active_w: List[float] = []
    for d in diffs:
        col_energy = d.sum(axis=0)
        total_energy = float(col_energy.sum())
        if total_energy > 25.0:
            active_x.append(float((col_energy * xs).sum() / total_energy))
            active_w.append(total_energy)

    if len(active_x) < 2:
        return "center"

    mid = len(active_x) // 2
    first_x = float(np.average(active_x[:mid], weights=active_w[:mid]))
    second_x = float(np.average(active_x[mid:], weights=active_w[mid:]))
    delta_x = second_x - first_x
    if delta_x >= threshold:
        return "right"
    if delta_x <= -threshold:
        return "left"
    return "center"


_DIR_RIGHT = {"right", "l2r", "lr", "ltr", "left_to_right", "left-to-right"}
_DIR_LEFT = {"left", "r2l", "rl", "rtl", "right_to_left", "right-to-left"}
_DIR_CENTER = {"center", "centre", "static", "mid"}


def _parse_pan_direction(raw_direction: Optional[str]) -> Optional[str]:
    if not raw_direction:
        return None
    norm = str(raw_direction).strip().lower()
    if norm in _DIR_RIGHT:
        return "right"
    if norm in _DIR_LEFT:
        return "left"
    if norm in _DIR_CENTER:
        return "center"
    return None


def _resolve_layer_pan(role: str, cue: Dict) -> Tuple[float, float, float, str]:
    """Return (pan_mid, pan_start, pan_end, pan_direction) keeping core hits centered."""
    if role not in ("motion", "air", "lead"):
        return 0.0, 0.0, 0.0, "center"

    explicit_dir = _parse_pan_direction(cue.get("direction"))
    explicit_pan = cue.get("pan")
    if explicit_dir is None and explicit_pan is not None and abs(float(explicit_pan)) > 1e-4:
        p = max(-1.0, min(1.0, float(explicit_pan)))
        return round(p, 3), round(p, 3), round(p, 3), ("right" if p > 0 else "left")

    detected_dir = _parse_pan_direction(cue.get("detected_direction"))
    direction = explicit_dir or detected_dir
    if direction == "center":
        return 0.0, 0.0, 0.0, "center"

    if direction is None:
        direction = "right" if (int(cue.get("_sweep_index", 0)) % 2 == 0) else "left"
        width = 0.45 if role == "lead" else 0.65
    else:
        width = 0.55 if role == "lead" else 0.85

    if direction == "right":
        p_start, p_end = -width, width
    else:
        p_start, p_end = width, -width
    return round((p_start + p_end) / 2.0, 3), round(p_start, 3), round(p_end, 3), direction


def _dynamic_pan_filter(pan_start: float, pan_end: float, span_sec: float, prefix: str) -> str:
    """Constant-power FFmpeg pan filter (no center dip) supporting dynamic L->R / R->L sweeps."""
    if abs(pan_end - pan_start) > 0.01 and span_sec > 0.01:
        dur = max(0.01, float(span_sec))
        delta = pan_end - pan_start
        return (
            f"pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1,"
            f"channelsplit=channel_layout=stereo[{prefix}l][{prefix}r];"
            f"[{prefix}l]volume='cos((0.5+0.5*({pan_start:.4f}+({delta:.4f})*min(1,t/{dur:.4f})))*PI/2)*1.41421356':eval=frame[{prefix}lo];"
            f"[{prefix}r]volume='sin((0.5+0.5*({pan_start:.4f}+({delta:.4f})*min(1,t/{dur:.4f})))*PI/2)*1.41421356':eval=frame[{prefix}ro];"
            f"[{prefix}lo][{prefix}ro]amerge=inputs=2,"
        )
    if abs(pan_start) < 1e-4:
        return ""
    theta = (0.5 + 0.5 * pan_start) * (math.pi / 2.0)
    left = round(math.cos(theta) * math.sqrt(2.0), 5)
    right = round(math.sin(theta) * math.sqrt(2.0), 5)
    return f"pan=stereo|c0={left}*c0|c1={right}*c1,"


def _apply_pre_drop_contrast(layers: List[Dict], breath_ms: int = 30) -> None:
    """Create a subtle trailer micro-breath before hero action hits on overlapping lead/air tails."""
    heroes = [lyr for lyr in layers if lyr.get("role") == "action" and lyr.get("event") in ("reveal", "cut")]
    for hero in heroes:
        hit_ms = int(hero.get("anchor_ms", hero.get("beat_ms", 0)))
        cutoff_ms = hit_ms - breath_ms
        for lyr in layers:
            if lyr is hero:
                continue
            role = lyr.get("role")
            if role not in ("lead", "air") and not (role == "motion" and lyr.get("cue_index") != hero.get("cue_index")):
                continue
            l_start = int(lyr.get("start_ms", 0))
            span = int(lyr["trim_end_ms"]) - int(lyr["trim_start_ms"])
            l_end = l_start + span
            if l_start <= hit_ms - 180 and l_end > cutoff_ms:
                new_span = cutoff_ms - l_start
                if new_span >= 120:
                    lyr["trim_end_ms"] = int(lyr["trim_start_ms"]) + new_span
                    lyr["pre_drop_breath_ms"] = breath_ms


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
# Balanced pro targets (not buried -29 dB ghosts) while keeping -1.0 dBTP headroom.
ROLES = {
    "action": (("impact", "cut", "whoosh"), 0, -9, 750),
    "motion": (("whoosh",), -35, -13, 450),
    "tap": (("ui_pop", "cut"), 0, -14, 210),
    "detail": (("ui_pop", "cut"), 18, -21, 150),
    "body": (("impact", "whoosh"), 10, -15, 360),
    "lead": (("riser",), -75, -16, 750),
    "air": (("whoosh",), -65, -18, 280),
}

# Tail profiles modify role max durations cleanly so "tight" vs "punchy" produce measurably distinct mixes.
TAIL_ROLE_CAPS: Dict[str, Dict[str, int]] = {
    "tight": {"action": 340, "motion": 240, "tap": 130, "detail": 100, "body": 180, "lead": 420, "air": 160},
    "normal": {},
    "long": {"action": 1100, "motion": 680, "tap": 240, "detail": 180, "body": 620, "lead": 1200, "air": 420},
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

ROLE_FILTERS = {
    "body": "highpass=f=42,lowpass=f=240",
    "lead": "highpass=f=120,lowpass=f=3600",
    "motion": "highpass=f=110,treble=g=1.5:f=4500",
    "air": "highpass=f=350,lowpass=f=10000,treble=g=2.0:f=6000",
}


def _identity(item: Dict) -> str:
    return item.get("audio_id") or item["path"]


def _editorial_family(words: List[str], acoustic_family: str) -> str:
    for family, labels in FAMILY_WORDS.items():
        if words and words[0] in labels:
            return family
    tokens = set(words)
    for family, labels in FAMILY_WORDS.items():
        if tokens.intersection(labels):
            return family
    return acoustic_family


def _role_max_length(role: str, gap: int, policy: Optional[BriefPolicy]) -> int:
    base = ROLES[role][3]
    if policy and policy.tail in TAIL_ROLE_CAPS:
        base = TAIL_ROLE_CAPS[policy.tail].get(role, base)
    return min(base, max(120, gap))


def _place(
    item: Dict,
    role: str,
    cue: Dict,
    total: int,
    length: int,
    style: str,
    policy: Optional[BriefPolicy] = None,
) -> Optional[Dict]:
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
    # 3-anchor shape alignment: onset->contact (action/tap), peak/swell->motion (whoosh/lead).
    anchor = max(first, min(peak, onset)) if onset is not None and role in ("action", "tap") else peak
    before = min(anchor - first, target - earliest, int(length * (0.82 if role in ("lead", "motion") else 0.4)))
    start = target - before
    stop = cue.get("end_ms", total)
    if cue["type"] == "pip_out":
        stop = min(beat, stop)
    span = min(length, last - anchor + before, stop - start)
    if span <= before:
        return None

    # Apply the brief gain policy EXACTLY ONCE inside _place BEFORE alternatives are snapshotted.
    brief_trim = 0.0
    if policy is not None and "gain_db" not in cue:
        brief_trim = float(policy.gain_trim_db)
        if policy.attack == "punchy" and role in ("action", "body", "tap"):
            brief_trim += 1.5
    elif policy is None:
        brief_trim = 0.0

    effective_level = level + cue.get("gain_db", 0) + brief_trim - (2 if style == "podcast" else 0)
    if role == "motion" and "gain_db" not in cue and "crest_factor_db" in item:
        # Peak matching alone leaves dense sweeps louder than sparse ones.
        crest = item["crest_factor_db"]
        trim = max(-4.0, min(2.5, (crest - 15.0) * 0.65))
        effective_level += trim
    gain = min(9, effective_level - item.get("peak_db", 0))

    pan_mid, pan_start, pan_end, pan_direction = _resolve_layer_pan(role, cue)

    ev_id = cue.get("event_id") or f"ev_{beat}_{cue['type']}"
    el_id = cue.get("element_id") or f"el_{beat}_{cue.get('object_type', 'generic')}"
    layer_id = f"ly_{ev_id}_{role}"

    return {
        "layer_id": layer_id,
        "event_id": ev_id,
        "element_id": el_id,
        "object_type": cue.get("object_type", "generic"),
        "phase": cue.get("phase", "entry"),
        "material": cue.get("material", "neutral"),
        "role": role,
        "event": cue["type"],
        "beat_ms": beat,
        "anchor_ms": target,
        "anchor_mode": "onset" if (onset is not None and role in ("action", "tap")) else "peak_swell",
        "peak_ms": target + peak - anchor if peak - anchor + before < span else None,
        "start_ms": start,
        "trim_start_ms": anchor - before,
        "trim_end_ms": anchor - before + span,
        "user_offset_ms": 0,
        "volume": round(10 ** (gain / 20), 6),
        "gain_db": round(gain, 2),
        "rate": 1.0,
        "ucs_cat_id": item.get("ucs_cat_id", ""),
        "pan": pan_mid,
        "pan_start": pan_start,
        "pan_end": pan_end,
        "pan_direction": pan_direction,
        "category": item["category"],
        "audio_id": item.get("audio_id"),
        "source_provider": item.get("source_provider", "library"),
        "filename": item.get("filename", Path(item["path"]).name),
        "path": item["path"],
        "locked": False,
        "selected_take": 1,
    }


# Concrete Foley needs picture intent even when its spectrum resembles air or a hit.
_OBJECT_WORDS = {
    "paper": {"paper", "page", "passport", "pencil"},
    "metal": {"metal", "metallic", "clang"},
    "glass": {"glass", "clink"},
    "wood": {"wood", "wooden"},
    "stamp": {"stamp"},
    "fireworks": {"fireworks", "crackers"},
    "radio": {"radio", "raido"},
    "notification": {"message", "mesaage", "messsage", "notification"},
    "comedy": {"boing", "laugh", "fart", "clown", "giggle"},
}


def _fits_picture(words, cue, hints):
    intent = hints | {cue.get("material"), cue.get("object_type")}
    if "passport" in intent:
        intent.add("paper")
    for material, tokens in _OBJECT_WORDS.items():
        if words & tokens and not ({material, material + "_intent"} | tokens) & intent:
            return False
    return True


def _choose(
    pool,
    role,
    cue,
    total,
    length,
    style,
    used,
    recent,
    selected,
    policy: Optional[BriefPolicy] = None,
    max_score: Optional[float] = None,
    preferences=None,
    reference=None,
    frequencies=(),
    skip_notes: Optional[List[str]] = None,
    group_take=None, previous_group_take=None,
):
    families = ROLES[role][0]
    allowed = STYLE_PROFILES[style]["allowed"]
    cue_hints: Set[str] = set(cue.get("extra_hints", []))
    if policy:
        cue_hints.update(policy.material_prefs)
    mat = cue.get("material", "neutral")
    mat_words = set(MATERIAL_KEYWORDS.get(mat, ()))
    if policy and policy.material_prefs:
        for pref in policy.material_prefs:
            mat_words.update(MATERIAL_KEYWORDS.get(pref, ()))

    candidates = []
    fallback = []
    for item, words, family in pool:
        key = _identity(item)
        if key in selected or family not in families or family not in allowed:
            continue
        if not _fits_picture(words, cue, cue_hints):
            continue
        if role in ("action", "body", "lead", "air", "motion") and words & {"ui", "typing", "keyboard", "button", "pop"}:
            continue
        if role == "air" and words & {"bass", "heavy", "impact"}:
            continue
        # 1. Explicit brief exclusions apply to MAIN selections, ALTERNATIVES, and FALLBACKS.
        violated, _ = item_violates_exclusions(item, words, family, policy)
        if violated:
            continue
        # 2. Recognizable real-world SFX guard applies across ALL styles (including "professional").
        if item_fails_recognizable_guard(words, cue_hints) is not None:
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
        layer = _place(item, role, cue, total, length, style, policy=policy)
        if layer is None:
            continue
        layer["category"] = family
        kept = layer["trim_end_ms"] - layer["trim_start_ms"]
        brightness = min((centroid if centroid is not None else 1500) / 3000, 1.0)
        attack_ms = float(item.get("attack_ms", 40))
        crest = float(item.get("crest_factor_db", 10.0))

        score = (
            1.5 * families.index(family)
            + abs(math.log2(max(duration, 1) / length))
            + (1 - min(1, kept / max(duration, 1)))
            + 1.5 * (key in recent)
            + used[key] * 0.35
        )
        # Favor complementary layers over several hits in the same spectral band.
        if centroid and any(abs(math.log2(centroid / hz)) < 0.35 for hz in frequencies):
            score += 0.85
        score += preference_adjustment(preferences, key)
        if reference and centroid is not None and reference.get("confidence") != "low":
            target_hz = reference.get("spectral_centroid_hz", 0)
            if target_hz > 0:
                score += min(1.25, abs(math.log2(max(1, centroid) / target_hz)) * 0.45)
        if role in ("motion", "air", "lead", "action", "body") and words.intersection(FAMILY_WORDS[family]):
            score -= 1.25
        # Editorial descriptor fit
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
        # Material match bonus
        if mat_words and words.intersection(mat_words):
            score -= 3.0 if mat in _OBJECT_WORDS else 1.2
        # Brief attack & tail shaping
        if policy is not None:
            if policy.attack == "soft":
                score += 0.6 if attack_ms < 12 else -0.4
                score -= 0.5 * bool(words.intersection({"soft", "smooth", "gentle", "muted"}))
            elif policy.attack == "punchy":
                score -= 0.7 if crest >= 12.0 else 0.0
                score -= 0.6 * bool(words.intersection({"punchy", "hit", "impact", "hard", "slam", "sub", "bass"}))
                score += 0.4 * bool(words.intersection({"soft", "gentle"}))
            if policy.tail == "tight":
                score += 0.8 if duration > length * 1.4 else -0.5
                score -= 0.5 * bool(words.intersection({"tight", "short", "fast", "snappy"}))
            elif policy.tail == "long":
                score -= 0.4 * bool(words.intersection({"long", "wide", "airy", "tail"}))

        if max_score is not None and score > max_score:
            continue
        bucket = fallback if item.get("fallback_only") else candidates
        bucket.append((score, item["path"], key, layer))

    candidates = candidates or fallback

    if not candidates:
        if skip_notes is not None:
            skip_notes.append(f"No eligible {role} sound matching style={style}/exclusions for {cue['type']}")
        return None, None, []

    # Rank after all hard filters. Preserve the raw fit score and threshold.
    if cue.get("ui_sequence") and role == "tap":
        ui = [c for c in candidates if c[3]["category"] == "ui_pop" or
              re.search(r"click|button|tick|tap", c[3]["filename"], re.I)]
        if not ui:
            return None, None, []
        candidates = ui
        if group_take:
            candidates = [c for c in ui if c[2] == group_take] or ui
        elif previous_group_take:
            candidates = [c for c in ui if c[2] != previous_group_take] or ui
    if role in {"motion", "air"} and "slide" not in cue_hints:
        non_slides = [c for c in candidates if not re.search(r"\bslid(?:e|ing)\b", c[3]["filename"], re.I)]
        candidates = non_slides or candidates
    if role == "motion":
        sweeps = [c for c in candidates if re.search(r"who+sh|woosh|swish|swoosh", c[3]["filename"], re.I)]
        if cue["type"] == "zoom" or (cue["type"] == "pip_move" and mat in {"air", "neutral", "digital"}):
            candidates = sweeps or candidates
    candidates.sort(key=lambda candidate: candidate[:2])
    alts: List[Dict] = []
    seen_alt_keys: Set[str] = set()
    for sc, _, k, lyr in candidates:
        if k in seen_alt_keys:
            continue
        seen_alt_keys.add(k)
        alt_entry = dict(lyr)
        alt_entry["fit_score"] = round(float(sc), 3)
        alt_entry["reason"] = f"{alt_entry['category']} fit for {cue['type']} ({role}, mat={mat}, fit={alt_entry['fit_score']})"
        alts.append(alt_entry)
        if len(alts) >= 3:
            break

    best_score, _, best_key, best_layer = candidates[0]
    best_layer["fit_score"] = round(float(best_score), 3)
    best_layer["reason"] = f"{best_layer['category']} fit for {cue['type']} ({role}, mat={mat}, fit={best_layer['fit_score']})"
    best_layer["alternatives"] = alts
    return best_key, best_layer, alts


def build_layered_plan(
    video_path: Path,
    index_data: Dict,
    style: str = "cinematic",
    exclude_synthetic: bool = True,
    layers_per_beat: Optional[int] = None,
    cues: Optional[Any] = None,
    auto_motion: bool = False,
    brief_policy: Optional[BriefPolicy] = None,
    max_fit_score: Optional[float] = None,
    preferences: Optional[Dict] = None,
    reference: Optional[Dict] = None,
) -> Dict:
    """Build an element-aware, cue-driven 1-5 layer SFX plan with coverage & 3 takes."""
    duration = probe_video_duration(video_path)
    total = round(duration * 1000)
    if layers_per_beat is not None and (type(layers_per_beat) is not int or not 1 <= layers_per_beat <= 5):
        raise ValueError("Choose 1 to 5 layers")
    if brief_policy is not None:
        style = brief_policy.style
    if style not in STYLE_PROFILES:
        raise ValueError(f"Unknown style: {style}")

    all_phases = []
    if cues is None:
        cuts = detect_scene_cuts(video_path)
        raw_cues: List[Dict[str, Any]] = [
            {"time_ms": round(t * 1000), "type": "cut", "timing_source": "scene_cut", "confidence": 0.9}
            for t in cuts
        ]
        if auto_motion:
            raw_cues.extend(
                {
                    "time_ms": round(t * 1000),
                    "type": "pip_move",
                    "timing_source": "motion_estimate",
                    "confidence": 0.6,
                }
                for t in detect_motion_peaks(video_path)
                if all(abs(t - cut) >= 0.25 for cut in cuts)
            )
        raw_cues = [cue for cue in raw_cues if 0 <= cue["time_ms"] < total]
        all_phases, normalized_cues = normalize_input_to_elements(raw_cues, total)
    else:
        all_phases, normalized_cues = normalize_input_to_elements(cues, total)

    for cue in normalized_cues:
        if (
            cue.get("type") not in RECIPES
            or not -1 <= cue.get("pan", 0) <= 1
            or not -36 <= cue.get("gain_db", 0) <= 6
        ):
            raise ValueError(f"Invalid motion cue: {cue}")

    normalized_cues = sorted(normalized_cues, key=lambda c: (c["time_ms"], -c.get("priority", 3)))

    pool = []
    for item in index_data.get("items", []):
        path = Path(item["path"])
        if (
            item.get("peak_db", 0) <= -75
            or item["duration_sec"] <= 0
            or (exclude_synthetic and item.get("is_synthetic_tone"))
            or any("duplicates" in part.lower() for part in path.parts)
        ):
            continue
        words = re.findall(r"[a-z]+", item.get("filename", path.name).lower())
        family = _editorial_family(words, item["category"])
        if family == "ui_pop" and "click" in words and not {"pop", "bubble"}.intersection(words) and style == "cinematic":
            family = "cut"
        pool.append((item, set(words), family))

    centroids = {_identity(item): item.get("spectral_centroid_hz") for item, _, _ in pool}
    used: Counter = Counter()
    recent: Set[str] = set()
    layers: List[Dict] = []
    warnings: List[str] = []
    coverage_by_event: Dict[str, Dict[str, Any]] = {}

    for ph in all_phases:
        coverage_by_event[ph.event_id] = {
            "event_id": ph.event_id,
            "element_id": ph.element_id,
            "object_type": ph.object_type,
            "phase": ph.phase,
            "time_ms": ph.time_ms,
            "confidence": ph.confidence,
            "timing_source": ph.timing_source,
            "chosen_layers": [],
            "skipped_reason": ph.skip_reason,
        }

    if not normalized_cues:
        warnings.append("No timed events found. Supply --cues or try --auto-motion.")

    mark_groups(normalized_cues)
    group_takes = {}
    previous_group_take = None
    sweep_index = 0

    for i, cue in enumerate(normalized_cues):
        ev_id = cue["event_id"]
        # Suppress text/caption SFX when brief says "text ki sound vaddu".
        if brief_policy and brief_policy.suppress_text_sfx and cue.get("object_type") in {"text", "caption"}:
            coverage_by_event[ev_id]["skipped_reason"] = "suppressed_by_brief:text_sfx"
            continue

        cue["_sweep_index"] = sweep_index
        if (
            video_path.is_file()
            and _parse_pan_direction(cue.get("direction")) is None
            and abs(float(cue.get("pan", 0) or 0)) < 1e-4
        ):
            detected = detect_motion_direction(
                video_path,
                max(0, cue["time_ms"] - 450),
                min(total, cue["time_ms"] + 450),
            )
            if detected != "center":
                cue["detected_direction"] = detected
        sweep_index += 1

        selected: Set[str] = set()
        # Restrained/soft CAPS the event's budget — never inflates a 1-layer event to 2!
        default_count = cue.get("layers", DEFAULT_LAYERS[cue["type"]])
        if layers_per_beat is not None:
            count = min(default_count, layers_per_beat) if (brief_policy and brief_policy.density == "restrained") else layers_per_beat
        else:
            count = default_count

        gap = normalized_cues[i + 1]["time_ms"] - cue["time_ms"] if i + 1 < len(normalized_cues) else total

        sequence = cue.get("ui_sequence")
        # Reuse the first eligible tap. If a library lacks UI, keep the normal recipe.
        if sequence:
            key, layer, _ = _choose(
                pool, "tap", cue, total, _role_max_length("tap", 210, brief_policy),
                style, Counter(), set(), selected, policy=brief_policy,
                max_score=max_fit_score, preferences=preferences, reference=reference,
                group_take=group_takes.get(sequence), previous_group_take=previous_group_take,
            )
            if layer:
                if sequence not in group_takes:
                    used[key] += 1
                group_takes[sequence] = previous_group_take = key
                layer.update(cue_index=i, ui_sequence=sequence)
                layers.append(layer)
                coverage_by_event[ev_id]["chosen_layers"].append(layer["layer_id"])
                recent = {key}
                continue
        for role in RECIPES[cue["type"]][:count]:
            length = _role_max_length(role, gap, brief_policy)
            if role == "motion" and cue["type"] in {"pip_move", "pip_in"} and not (brief_policy and brief_policy.tail == "long"):
                length = min(length, 340)
            key, layer, _ = _choose(
                pool, role, cue, total, length, style, used, recent, selected,
                policy=brief_policy, max_score=max_fit_score,
                preferences=preferences, reference=reference,
                frequencies=[centroids[k] for k in selected if centroids[k]],
            )
            if layer:
                layer["cue_index"] = i
                layers.append(layer)
                selected.add(key)
                used[key] += 1
                coverage_by_event[ev_id]["chosen_layers"].append(layer["layer_id"])
            else:
                warnings.append(f"{cue['time_ms']} ms: no eligible {role} sound for {cue['type']}")
                if not coverage_by_event[ev_id]["chosen_layers"] and not coverage_by_event[ev_id]["skipped_reason"]:
                    coverage_by_event[ev_id]["skipped_reason"] = f"no_eligible_{role}_sound"
        recent = selected

    # Resolve only playable attacks. Stable ties favor the earlier cue.
    attacks = [layer for layer in layers if layer["role"] in ("action", "tap")]
    attacks.sort(key=lambda layer: -normalized_cues[layer["cue_index"]]["priority"])
    occupied: Set[int] = set()
    rejected: Set[str] = set()
    for layer in attacks:
        cue = normalized_cues[layer["cue_index"]]
        beat = cue["time_ms"]
        if beat in occupied:
            rejected.add(layer["layer_id"])
            coverage = coverage_by_event[cue["event_id"]]
            coverage["chosen_layers"].remove(layer["layer_id"])
            coverage["skipped_reason"] = "grouped_with_higher_priority_event"
        else:
            occupied.update(range(beat - 120, beat + 121))
    layers = [layer for layer in layers if layer["layer_id"] not in rejected]
    _apply_pre_drop_contrast(layers)

    for cue in normalized_cues:
        cue.pop("_sweep_index", None)

    return ensure_schema_v2({
        "video": str(video_path.resolve()),
        "duration_sec": duration,
        "style": style,
        "brief": brief_policy.to_dict() if brief_policy else None,
        "detected_cuts_sec": [c["time_ms"] / 1000 for c in normalized_cues],
        "cues": normalized_cues,
        "coverage": list(coverage_by_event.values()),
        "layer_count": len(layers),
        "layers": layers,
        "warnings": warnings,
    })


def export_cue_csv(plan: Dict, csv_path: Path) -> None:
    """Export an NLE/DAW-ready cue sheet CSV (Premiere, Resolve, Reaper, After Effects)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "layer_id",
        "event_id",
        "element_id",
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
        "pan_start",
        "pan_end",
        "pan_direction",
        "locked",
        "filename",
        "path",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for layer in plan.get("layers", []):
            writer.writerow(
                {
                    "layer_id": layer.get("layer_id", ""),
                    "event_id": layer.get("event_id", ""),
                    "element_id": layer.get("element_id", ""),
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
                    "pan_start": layer.get("pan_start", layer.get("pan", 0.0)),
                    "pan_end": layer.get("pan_end", layer.get("pan", 0.0)),
                    "pan_direction": layer.get("pan_direction", "center"),
                    "locked": layer.get("locked", False),
                    "filename": layer.get("filename", ""),
                    "path": layer.get("path", ""),
                }
            )


def render_role_stems(plan: Dict, stems_dir: Path) -> List[Path]:
    """Export separate 48 kHz, 24-bit stereo WAV pre-bus stems per role aligned to 00:00:00.000."""
    duration = float(plan["duration_sec"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Plan duration must be finite and positive")
    layers = [lyr for lyr in plan.get("layers", []) if not lyr.get("muted", False)]
    roles = sorted({layer["role"] for layer in layers})
    stems_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    stereo = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"

    for role in roles:
        role_layers = [lyr for lyr in layers if lyr["role"] == role]
        cmd = ["ffmpeg", "-v", "error", "-y"]
        filters = []
        # Use one -i input per layer to avoid FFmpeg asplit+adelay+amix deadlocks.
        for i, lyr in enumerate(role_layers):
            cmd.extend(["-i", lyr["path"]])
            start = float(lyr["trim_start_ms"]) / 1000
            end = float(lyr["trim_end_ms"]) / 1000
            delay = max(0, int(lyr["start_ms"]) + int(lyr.get("user_offset_ms", 0)))
            rate = float(lyr.get("rate", 1.0))
            pan = float(lyr.get("pan", 0))
            pan_start = float(lyr.get("pan_start", pan))
            pan_end = float(lyr.get("pan_end", pan))
            volume = float(lyr["volume"])
            span = (end - start) / rate
            fade = min(0.035, max(0.001, span / 4))
            rate_filter = f"asetrate={round(48000 * rate)},aresample=48000," if rate != 1 else ""
            pan_filter = _dynamic_pan_filter(pan_start, pan_end, span, f"rp{i}_")
            role_filter = ROLE_FILTERS.get(role)
            tone = f"{role_filter}," if role_filter else ""
            # Timestamp delayed samples from zero so mixing retains leading silence.
            filters.append(
                f"[{i}:a:0]{stereo},atrim=start={start}:end={end},asetpts=PTS-STARTPTS,"
                f"{rate_filter}{tone}"
                f"afade=t=in:d={min(0.002, fade)},afade=t=out:st={max(0.0, span - fade)}:d={fade},"
                f"{pan_filter}volume={volume},"
                f"adelay={delay}:all=1,asetpts=N/SR/TB[rfx{i}]"
            )
        labels = "".join(f"[rfx{i}]" for i in range(len(role_layers)))
        filters.append(f"{labels}amix=inputs={len(role_layers)}:normalize=0,apad,atrim=end={duration}[stem_role]")
        out_path = stems_dir / f"stem_{role}.wav"
        with tempfile.TemporaryDirectory(dir=stems_dir) as tmp_dir:
            tmp_out = Path(tmp_dir) / out_path.name
            graph = Path(tmp_dir) / "graph.txt"
            expr = ";".join(filters)
            if len(expr) > 6500:
                graph.write_text(expr, encoding="utf-8")
                cmd.extend(["-/filter_complex", str(graph)])
            else:
                cmd.extend(["-filter_complex", expr])
            cmd.extend(["-map", "[stem_role]", "-c:a", "pcm_s24le", "-ar", "48000", str(tmp_out)])
            subprocess.run(cmd, check=True)
            tmp_out.replace(out_path)
        written.append(out_path)
    return written


def render_plan(
    plan: Dict,
    output_video: Path,
    stem_wav: Optional[Path] = None,
    dialogue_wav: Optional[Path] = None,
    role_stems_dir: Optional[Path] = None,
    use_vad: bool = False,
) -> None:
    """Render the mix and optionally export combined & per-role 24-bit stereo WAV stems.

    Note: When `dialogue_wav` is supplied, it is used strictly as the sidechain key
    (the original video's audio stream remains the single audible voice source).
    """
    layers = [lyr for lyr in plan["layers"] if not lyr.get("muted", False)]
    sfx_stem = stem_wav
    paths = list(dict.fromkeys(layer["path"] for layer in layers))
    inputs = {Path(p).resolve() for p in [plan["video"], *paths]}
    if dialogue_wav:
        inputs.add(dialogue_wav.resolve())
    if output_video.resolve() in inputs:
        raise ValueError("Output cannot replace an input file")
    if sfx_stem and (sfx_stem.suffix.lower() != ".wav" or sfx_stem.resolve() in inputs | {output_video.resolve()}):
        raise ValueError("The SFX stem must be a separate WAV output")

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index", "-of", "csv=p=0", plan["video"]],
        capture_output=True, text=True, check=True,
    )
    duration = float(plan["duration_sec"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Plan duration must be finite and positive")

    cmd = ["ffmpeg", "-v", "error", "-y", "-i", plan["video"]]
    filters = []
    stereo = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"
    # Use one -i input per layer to avoid FFmpeg asplit+adelay+amix deadlocks.
    for layer in layers:
        cmd.extend(["-i", layer["path"]])

    dialogue_idx = None
    if dialogue_wav is not None:
        dialogue_idx = len(layers) + 1
        cmd.extend(["-i", str(dialogue_wav)])

    for i, layer in enumerate(layers):
        start = float(layer["trim_start_ms"]) / 1000
        end = float(layer["trim_end_ms"]) / 1000
        delay = max(0, int(layer["start_ms"]) + int(layer.get("user_offset_ms", 0)))
        rate = float(layer.get("rate", 1.0))
        pan = float(layer.get("pan", 0))
        pan_start = float(layer.get("pan_start", pan))
        pan_end = float(layer.get("pan_end", pan))
        volume = float(layer["volume"])
        if (not all(map(math.isfinite, (start, end, rate, pan, pan_start, pan_end, volume))) or not 0 <= start < end
                or not 0 <= delay < duration * 1000 or not 0.5 <= rate <= 2
                or not -1 <= pan <= 1 or not -1 <= pan_start <= 1 or not -1 <= pan_end <= 1
                or not 0 <= volume <= 16):
            raise ValueError(f"Invalid trim, delay, rate, pan or gain in layer {i + 1}")
        span = (end - start) / rate
        fade = min(0.035, span / 4)
        rate_filter = f"asetrate={round(48000 * rate)},aresample=48000," if rate != 1 else ""
        pan_filter = _dynamic_pan_filter(pan_start, pan_end, span, f"p{i}_")
        role_filter = ROLE_FILTERS.get(layer["role"])
        tone = f"{role_filter}," if role_filter else ""
        # Preserve verified post-delay timestamp reset so mixing retains leading silence.
        filters.append(
            f"[{i + 1}:a:0]{stereo},atrim=start={start}:end={end},asetpts=PTS-STARTPTS,"
            f"{rate_filter}{tone}"
            f"afade=t=in:d={min(0.002, fade)},afade=t=out:st={max(0.0, span - fade)}:d={fade},"
            f"{pan_filter}volume={volume},"
            f"adelay={delay}:all=1,asetpts=N/SR/TB[fx{i}]"
        )

    labels = "".join(f"[fx{i}]" for i in range(len(layers)))
    if layers:
        filters.append(
            f"{labels}amix=inputs={len(layers)}:normalize=0,apad,atrim=end={duration},"
            "alimiter=limit=0.70:level=false:latency=1[bus]"
        )
    else:
        filters.append(f"anullsrc=r=48000:cl=stereo,atrim=end={duration}[bus]")

    has_audio = bool(probe.stdout.strip())
    effect = "bus"
    if dialogue_idx is not None:
        filters.extend([
            f"[{dialogue_idx}:a:0]{stereo},apad,atrim=end={duration}[key_src]",
            "[key_src]highpass=f=180,lowpass=f=4500[speech_band]",
            "[bus]equalizer=f=2200:t=q:w=1.2:g=-3.0[bus_eq]",
            "[bus_eq][speech_band]sidechaincompress=threshold=0.045:ratio=2.0:attack=6:release=140[ducked]",
        ])
        if has_audio:
            filters.append(f"[0:a:0]{stereo},apad,atrim=end={duration}[original]")
        effect = "ducked"
    elif has_audio:
        if use_vad:
            vad_info = detect_speech_segments(Path(plan["video"]))
            segs = vad_info.get("segments", [])
            filters.append(f"[0:a:0]{stereo},apad,atrim=end={duration},asplit=2[original][key]")
            if segs:
                enable_expr = "+".join(f"between(t,{s['start_ms']/1000:.3f},{s['end_ms']/1000:.3f})" for s in segs)
                filters.extend([
                    "[key]highpass=f=180,lowpass=f=4500[speech_band]",
                    f"[bus]equalizer=f=2200:t=q:w=1.2:g=-3.0:enable='{enable_expr}'[bus_eq]",
                    "[bus_eq][speech_band]sidechaincompress=threshold=0.045:ratio=2.0:attack=6:release=140[ducked]",
                ])
                effect = "ducked"
            else:
                filters.append("[key]anullsink")
                effect = "bus"
        else:
            filters.extend([
                f"[0:a:0]{stereo},apad,atrim=end={duration},asplit=2[original][key]",
                "[key]highpass=f=180,lowpass=f=4500[speech_band]",
                "[bus][speech_band]sidechaincompress=threshold=0.045:ratio=2.0:attack=6:release=140[ducked]",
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
    if role_stems_dir is not None and layers:
        render_role_stems(plan, role_stems_dir)
