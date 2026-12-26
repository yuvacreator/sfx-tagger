"""Pro Mode editable project operations: stable IDs, lock/unlock, idempotent take swap, presets."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional


def load_plan(plan_path: Path) -> Dict:
    return json.loads(plan_path.read_text(encoding="utf-8"))


def save_plan(plan: Dict, plan_path: Path) -> None:
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")


def _match_layers(plan: Dict, target: str, role: Optional[str] = None) -> List[int]:
    """Match layers unambiguously by layer_id, event_id, element_id, 'cue:<n>', 'time:<ms>', or 'all'."""
    indices: List[int] = []
    t = str(target).strip()
    tl = t.lower()
    for i, layer in enumerate(plan.get("layers", [])):
        if role and layer.get("role") != role:
            continue
        if tl == "all":
            indices.append(i)
        elif layer.get("layer_id") == t or layer.get("event_id") == t or layer.get("element_id") == t:
            indices.append(i)
        elif tl.startswith("cue:") and str(layer.get("cue_index")) == tl[4:]:
            indices.append(i)
        elif tl.startswith("time:") and str(layer.get("beat_ms")) == tl[5:].rstrip("ms"):
            indices.append(i)
        elif tl.endswith("ms") and str(layer.get("beat_ms")) == tl[:-2]:
            indices.append(i)
        elif t.isdigit() and str(layer.get("cue_index")) == t:
            # Explicit numeric shorthand selects cue_index ONLY (never ambiguously beat_ms!).
            indices.append(i)
    return indices


def set_lock(plan: Dict, target: str, locked: bool, role: Optional[str] = None) -> int:
    """Lock or unlock matching layers so rerenders/edits preserve approved choices."""
    indices = _match_layers(plan, target, role=role)
    if not indices:
        raise ValueError(f"No layers matched target '{target}'" + (f" and role '{role}'" if role else ""))
    for i in indices:
        plan["layers"][i]["locked"] = bool(locked)
    return len(indices)


def swap_take(plan: Dict, target: str, role: Optional[str], take_number: int) -> Dict:
    """Replace one unlocked layer with a shortlisted alternative take (1-indexed).

    Guarantees:
    - Re-selecting the current take is a strict NO-OP (0.00 dB drift, unchanged fields).
    - A -> B -> A restores exact original take settings and audible level.
    - Preserves user's prior pan/offset intent and leaves all other layers untouched.
    """
    indices = _match_layers(plan, target, role=role)
    if not indices:
        raise ValueError(f"No layer matched target '{target}'" + (f" for role '{role}'" if role else ""))
    if len(indices) > 1 and role is None:
        raise ValueError(f"Target '{target}' matched {len(indices)} layers; pass --role or a specific layer_id.")
    idx = indices[0]
    layer = plan["layers"][idx]
    if layer.get("locked"):
        raise RuntimeError(f"Layer {layer.get('layer_id', target)} ({layer.get('role')}) is locked. Unlock it first.")

    alternatives = layer.get("alternatives", [])
    if not alternatives:
        raise ValueError(f"No alternative takes recorded for {layer.get('layer_id', target)}")
    if not 1 <= take_number <= len(alternatives):
        raise ValueError(f"Take must be between 1 and {len(alternatives)}")

    # Strict NO-OP when re-selecting the already active take!
    if layer.get("selected_take") == take_number:
        return layer

    chosen = deepcopy(alternatives[take_number - 1])
    # Preserve user intent fields separately from take-specific normalization.
    preserved_user_offset = layer.get("user_offset_ms", 0)
    preserved_user_pan = layer.get("user_pan")
    preserved_user_gain_offset = layer.get("user_gain_offset_db", 0.0)

    for key in (
        "path",
        "filename",
        "audio_id", "source_provider",
        "category",
        "ucs_cat_id",
        "start_ms",
        "peak_ms",
        "anchor_ms",
        "anchor_mode",
        "trim_start_ms",
        "trim_end_ms",
        "volume",
        "gain_db",
        "rate",
        "pan",
        "pan_start",
        "pan_end",
        "pan_direction",
        "fit_score",
        "reason",
    ):
        if key in chosen:
            layer[key] = chosen[key]

    layer["user_offset_ms"] = preserved_user_offset
    if preserved_user_pan is not None:
        layer["pan"] = preserved_user_pan
        layer["pan_start"] = preserved_user_pan
        layer["pan_end"] = preserved_user_pan
        layer["pan_direction"] = "center" if abs(float(preserved_user_pan)) < 1e-4 else ("right" if float(preserved_user_pan) > 0 else "left")
    if preserved_user_gain_offset:
        new_db = round(float(layer.get("gain_db", 0.0)) + float(preserved_user_gain_offset), 2)
        layer["gain_db"] = new_db
        layer["volume"] = round(10 ** (new_db / 20), 6)

    layer["selected_take"] = take_number
    return layer


def export_shareable_preset(plan: Dict, output_path: Path, name: str = "custom-preset") -> Dict:
    """Export a shareable style preset with ZERO private paths, media, or personal identifiers."""
    brief = plan.get("brief") or {}
    preset = {
        "preset_name": name,
        "schema_version": 1,
        "style": plan.get("style", "cinematic"),
        "density": brief.get("density", "normal"),
        "attack": brief.get("attack", "balanced"),
        "tail": brief.get("tail", "normal"),
        "speech_protection": bool(brief.get("speech_protection", False)),
        "excluded_tokens": list(brief.get("excluded_tokens", [])),
        "excluded_categories": list(brief.get("excluded_categories", [])),
        "suppress_text_sfx": bool(brief.get("suppress_text_sfx", False)),
        "material_prefs": list(brief.get("material_prefs", [])),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(preset, indent=2), encoding="utf-8")
    return preset


def find_lock_conflicts(plan: Dict, policy_exclusions_cats: List[str], policy_exclusions_tokens: List[str]) -> List[Dict]:
    """Flag locked layers that conflict with a new hard exclusion policy."""
    import re

    cat_set = set(policy_exclusions_cats)
    tok_set = set(policy_exclusions_tokens)
    conflicts = []
    for lyr in plan.get("layers", []):
        if not lyr.get("locked"):
            continue
        words = set(re.findall(r"[a-z]+", lyr.get("filename", "").lower()))
        if lyr.get("category") in cat_set or words.intersection(tok_set):
            conflicts.append(
                {
                    "layer_id": lyr.get("layer_id"),
                    "filename": lyr.get("filename"),
                    "role": lyr.get("role"),
                    "reason": "locked_layer_conflicts_with_exclusion",
                }
            )
    return conflicts
