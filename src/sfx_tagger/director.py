"""Offline event proposals. Scores are heuristics, not calibrated probabilities."""

import re
import shutil
import sys
from pathlib import Path

from .elements import MATERIAL_KEYWORDS
from .groups import row_tracks


def speech(audio, t):
    return any(
        s["start_ms"] - 80 <= t <= s["end_ms"] + 100
        for s in audio["segments"] + audio.get("transcript", [])
    )


def beats(attacks):
    return [
        b
        for a, b, c in zip(attacks, attacks[1:], attacks[2:])
        if 280 <= b - a <= 900 and abs(c - 2 * b + a) < 35
    ]


def propose(v, a):
    scenes = v["scenes"]
    candidates = []
    skipped = []
    grid = beats(a["transients"])

    def add(ms, kind, score, direction="center", track=None):
        before = next((s for s in reversed(scenes) if s["ms"] < ms), {})
        after = next((s for s in scenes if s["ms"] >= ms), before)

        def titles(scene):
            return {
                x["value"].lower()
                for x in scene.get("text", [])
                if x["box"][3] > 0.08 and x["confidence"] > 0.65
            }

        new = titles(after) - titles(before)
        if kind == "cut" and new:
            kind = "reveal"
        labels = [x["name"] for x in after.get("labels", []) if x["confidence"] > 0.45]
        words = [
            s["text"]
            for s in a.get("transcript", [])
            if s["start_ms"] <= ms <= s["end_ms"]
        ]
        tokens = set(re.findall("[a-z]+", " ".join(labels + list(new) + words).lower()))
        mat = next((m for m in MATERIAL_KEYWORDS if m in tokens), "neutral")
        if tokens & {"document", "passport", "book", "page"}:
            mat = "paper"
        voice = speech(a, ms)
        if track:
            x, y, w, h = track["box"]

            def overlaps(boxes):
                return any(
                    l <= x + w / 2 <= l + b and top <= y + h / 2 <= top + d
                    for l, top, b, d in boxes
                )

            if overlaps(after.get("attention", [])):
                score += 0.05
            if voice and overlaps(after.get("faces", [])):
                score -= 0.4
        if voice and kind != "reveal":
            score -= 0.12
        if kind == "pip_move" and grid:
            near = min(grid, key=lambda b: abs(ms - b))
            if abs(ms - near) <= min(30, 1000 / v["fps"]):
                ms = near
        layers = 1 if voice else 3 if kind == "reveal" else 2 if score >= 0.85 else 1
        candidates.append(
            {
                "time_ms": ms,
                "type": kind,
                "object_type": "text"
                if kind == "reveal"
                else "paper"
                if mat == "paper"
                else "generic",
                "material": mat,
                "direction": direction,
                "priority": 5 if kind == "reveal" else 4 if kind == "cut" else 3,
                "layers": layers,
                "confidence": round(min(0.99, score), 3),
                "timing_source": "director",
            }
        )

    for t in v["cuts"]:
        add(t, "cut", 0.96)
    for c in v["cameras"]:
        if abs(c["zoom"]) > 0.017:
            add(c["ms"], "zoom", 0.78)
    rows = row_tracks(v)
    for t in v["tracks"]:
        if id(t) in rows:
            add(t["ms"], "pip_in", 0.88, "center", t)
            candidates[-1].update(
                group=rows[id(t)], object_type="panel", material="digital", layers=1
            )
            continue
        if t["frames"] < 4 or t["travel"] < 0.06 or t["support"] < 3:
            continue
        score = (
            0.45
            + min(0.24, t["travel"])
            + min(0.18, t["support"] * 0.012)
            + min(0.08, t["speed"] * 0.04)
            - min(0.2, t["reversals"] * 0.05)
        )
        add(
            t["ms"],
            "pip_move",
            score,
            t["direction"] if t["direction"] in ("left", "right") else "center",
            t,
        )
    chosen = []
    for cue in sorted(
        candidates, key=lambda x: (-x["priority"], -x["confidence"], x["time_ms"])
    ):
        ms = cue["time_ms"]
        reason = None
        if cue["confidence"] < 0.68:
            reason = "weak motion or dialogue"
        elif any(abs(ms - t) < 65 and t not in grid for t in a["transients"]):
            reason = "existing attack"
        elif any(
            abs(ms - c["time_ms"]) < 450
            and (not cue.get("group") or cue["group"] != c.get("group"))
            for c in chosen
        ):
            reason = "near stronger event"
        elif (
            not cue.get("group")
            and len(
                {
                    c.get("group", c["time_ms"])
                    for c in chosen
                    if abs(ms - c["time_ms"]) < 2000
                }
            )
            >= 3
        ):
            reason = "density limit"
        if reason:
            skipped.append({"ms": ms, "reason": reason})
        else:
            chosen.append(cue)
    return sorted(chosen, key=lambda c: c["time_ms"]), skipped


def analyze(args, cues):
    try:
        from .sense import inspect_frames, sound_context
    except ImportError as e:
        raise ValueError("Install sfx-tagger[vision] for Director") from e
    helper = None
    if not args.motion_only and sys.platform == "darwin" and shutil.which("swift"):
        helper = ["swift", str(Path(__file__).with_name("SFXVision.swift"))]
    audio = sound_context(args.video, args.whisper_weights)
    report = {
        "speech_ratio": audio["speech_ratio"],
        "device": args.device,
        "mode": "manual",
    }
    if cues is None:
        v = inspect_frames(args.video, helper)
        cues, skipped = propose(v, audio)
        report.update(
            mode="vision" if v["scenes"] else "motion",
            tracks=len(v["tracks"]),
            scenes=len(v["scenes"]),
            skipped=skipped,
            partial_failures=sum(bool(s.get("failed")) for s in v["scenes"]),
        )
    return cues, audio, report
