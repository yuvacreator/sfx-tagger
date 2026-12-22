"""Opt-in closed-loop auto-repair: fixes only unlocked layers, max 2 passes, never fakes PASS."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .planner import render_plan
from .qa import measure_media_qa
from .schema import save_schema_v2


def _apply_repairs(plan: Dict, qa_report: Dict, ceiling_dbtp: float) -> Tuple[Dict, List[str]]:
    """Apply conservative, reversible repairs to unlocked layers only."""
    revised = deepcopy(plan)
    changes: List[str] = []

    # 1. Clipping / true-peak ceiling repair: attenuate unlocked layers proportionally.
    tp = qa_report.get("true_peak_dbtp")
    if tp is not None and tp > ceiling_dbtp:
        overshoot = max(1.0, round(tp - ceiling_dbtp + 0.5, 2))
        factor = 10 ** (-overshoot / 20.0)
        for lyr in revised.get("layers", []):
            if lyr.get("locked") or lyr.get("muted"):
                continue
            lyr["gain_db"] = round(float(lyr.get("gain_db", 0.0)) - overshoot, 2)
            lyr["volume"] = round(float(lyr.get("volume", 1.0)) * factor, 6)
            changes.append(f"attenuate:{lyr.get('layer_id')}:-{overshoot}dB")

    # 2. Duplicate sound repair: swap unlocked duplicate to its next alternative take.
    seen_paths = {}
    for lyr in revised.get("layers", []):
        if lyr.get("muted"):
            continue
        p = lyr.get("path")
        if p in seen_paths and not lyr.get("locked"):
            alts = lyr.get("alternatives", [])
            for idx, alt in enumerate(alts, start=1):
                if alt.get("path") != p and idx != lyr.get("selected_take"):
                    for k in ("path", "filename", "category", "ucs_cat_id", "trim_start_ms", "trim_end_ms", "volume", "gain_db"):
                        if k in alt:
                            lyr[k] = alt[k]
                    lyr["selected_take"] = idx
                    changes.append(f"dedup_swap:{lyr.get('layer_id')}:take_{idx}")
                    break
        else:
            seen_paths[p] = lyr.get("layer_id")

    # 3. Sync drift repair: nudge unlocked layer start_ms slightly if measurable drift detected.
    for fail in qa_report.get("sync_failures", []):
        lid = fail.get("layer_id")
        exp = fail.get("expected_start_ms")
        meas = fail.get("measured_start_ms")
        if exp is None or meas is None:
            continue
        for lyr in revised.get("layers", []):
            if lyr.get("layer_id") == lid and not lyr.get("locked"):
                delta = int(round(exp - meas))
                new_start = max(0, int(lyr.get("start_ms", 0)) + delta)
                if new_start != lyr.get("start_ms"):
                    lyr["start_ms"] = new_start
                    changes.append(f"nudge_sync:{lid}:{delta:+d}ms")

    # 4. Negative mono correlation warning -> center pan on unlocked layers.
    corr = qa_report.get("mono_correlation")
    if corr is not None and corr < 0.0:
        for lyr in revised.get("layers", []):
            p_max = max(
                abs(float(lyr.get("pan", 0.0))),
                abs(float(lyr.get("pan_start", 0.0))),
                abs(float(lyr.get("pan_end", 0.0))),
            )
            if not lyr.get("locked") and p_max > 0.2:
                lyr["pan"] = 0.0
                lyr["pan_start"] = 0.0
                lyr["pan_end"] = 0.0
                lyr["pan_direction"] = "center"
                changes.append(f"center_pan:{lyr.get('layer_id')}")

    return revised, changes


def run_auto_repair(
    plan: Dict,
    out_dir: Path,
    ceiling_dbtp: float = -1.0,
    max_passes: int = 2,
    use_vad: bool = False,
    dialogue_wav: Optional[Path] = None,
) -> Dict:
    """Iteratively diagnose, repair unlocked layers, re-render to new revision, and verify.

    Stops after `max_passes` or when no further unlocked improvements exist.
    Never promotes failed QA to PASS.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    best_plan = deepcopy(plan)
    best_qa = None
    best_video = None
    history: List[Dict] = []

    current_plan = deepcopy(plan)
    for rev in range(max_passes + 1):
        rev_video = out_dir / f"rev_{rev}.mp4"
        rev_stem = out_dir / f"rev_{rev}_stem.wav"
        rev_roles = out_dir / f"rev_{rev}_roles"
        rev_json = out_dir / f"rev_{rev}_plan.json"
        save_schema_v2(current_plan, rev_json)
        render_plan(
            current_plan,
            rev_video,
            stem_wav=rev_stem,
            dialogue_wav=dialogue_wav,
            role_stems_dir=rev_roles,
            use_vad=use_vad,
        )
        qa = measure_media_qa(
            rev_video,
            plan=current_plan,
            role_stems_dir=rev_roles,
            ceiling_dbtp=ceiling_dbtp,
            strict=True,
        )
        history.append({"revision": rev, "video": str(rev_video), "passed": qa["passed"], "warnings": qa["warnings"], "true_peak_dbtp": qa["true_peak_dbtp"]})

        if best_qa is None or (qa["passed"] and not best_qa["passed"]) or (
            len(qa["warnings"]) < len(best_qa["warnings"])
        ):
            best_plan = deepcopy(current_plan)
            best_qa = qa
            best_video = rev_video

        if qa["passed"] or rev == max_passes:
            break

        next_plan, changes = _apply_repairs(current_plan, qa, ceiling_dbtp=ceiling_dbtp)
        if not changes:
            break
        history[-1]["repairs_applied"] = changes
        current_plan = next_plan

    return {
        "best_video": str(best_video),
        "best_plan": best_plan,
        "best_qa": best_qa,
        "passed": bool(best_qa and best_qa["passed"]),
        "history": history,
    }
