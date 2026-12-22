"""Schema v2 editable plan format, migration, asset pinning, and content hashing."""

from __future__ import annotations

import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import __version__

SCHEMA_VERSION = 2


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file without loading it all into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_schema_v2(plan: Dict[str, Any]) -> Dict[str, Any]:
    """Migrate a legacy v1/v0 plan to Schema v2 in memory without modifying disk."""
    out = deepcopy(plan)
    if out.get("schema_version") == SCHEMA_VERSION and "layers" in out:
        return out

    out["schema_version"] = SCHEMA_VERSION
    out.setdefault("time_base", {"sample_rate": 48000, "channels": 2, "bit_depth": 24})
    out.setdefault("tool_versions", {"sfx_tagger": __version__, "python": sys.version.split()[0]})
    out.setdefault("seed", 42)
    out.setdefault("engine", "library")
    out.setdefault("resolved_intent", out.get("brief") or {"style": out.get("style", "cinematic")})
    out.setdefault("source_identities", {})
    out.setdefault("coverage", [])
    out.setdefault("warnings", [])
    out.setdefault("decisions", [])

    for idx, cue in enumerate(out.get("cues", [])):
        cue.setdefault("cue_id", cue.get("event_id") or f"c{idx + 1}")
        cue.setdefault("element_id", f"el_{idx}_{cue.get('object_type', 'generic')}")

    for idx, lyr in enumerate(out.get("layers", [])):
        lyr.setdefault("layer_id", f"ly_{idx}_{lyr.get('role', 'fx')}")
        lyr.setdefault("cue_id", lyr.get("event_id") or f"c{lyr.get('cue_index', idx) + 1}")
        lyr.setdefault("element_id", f"el_{lyr.get('cue_index', idx)}_{lyr.get('object_type', 'generic')}")
        lyr.setdefault("locked", False)
        lyr.setdefault("muted", False)
        lyr.setdefault("selected_take", 1)
        lyr.setdefault("user_offset_ms", 0)
        lyr.setdefault("user_gain_offset_db", 0.0)
        lyr.setdefault("source_provider", "library")
        lyr.setdefault("fade_in_ms", 2)
        lyr.setdefault("fade_out_ms", 35)
        lyr.setdefault("alternatives", [])

    return out


def pin_plan_assets(plan: Dict[str, Any]) -> Dict[str, str]:
    """Record SHA-256 content hashes for every referenced media/audio file so replay never drifts."""
    identities: Dict[str, str] = dict(plan.get("source_identities", {}))
    paths = [plan.get("video")]
    for lyr in plan.get("layers", []):
        paths.append(lyr.get("path"))
    for raw in paths:
        if not raw:
            continue
        p = Path(raw)
        if p.is_file() and str(p) not in identities:
            try:
                identities[str(p)] = sha256_file(p)
            except OSError:
                pass
    plan["source_identities"] = identities
    return identities


def verify_pinned_assets(plan: Dict[str, Any]) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Return (missing_assets, changed_assets) for relinking diagnostics."""
    identities = plan.get("source_identities", {})
    missing: List[Dict[str, str]] = []
    changed: List[Dict[str, str]] = []
    checked = set()

    for lyr in plan.get("layers", []):
        raw = lyr.get("path")
        if not raw or raw in checked:
            continue
        checked.add(raw)
        p = Path(raw)
        if not p.is_file():
            missing.append({"layer_id": lyr.get("layer_id", ""), "path": raw, "filename": lyr.get("filename", p.name)})
            continue
        expected = identities.get(raw)
        if expected:
            actual = sha256_file(p)
            if actual != expected:
                changed.append({"layer_id": lyr.get("layer_id", ""), "path": raw, "expected": expected[:12], "actual": actual[:12]})

    video_raw = plan.get("video")
    if video_raw and video_raw not in checked:
        vp = Path(video_raw)
        if not vp.is_file():
            missing.append({"layer_id": "video", "path": video_raw, "filename": vp.name})
        elif video_raw in identities and sha256_file(vp) != identities[video_raw]:
            changed.append({"layer_id": "video", "path": video_raw, "expected": identities[video_raw][:12], "actual": sha256_file(vp)[:12]})

    return missing, changed


def relink_asset(plan: Dict[str, Any], old_path: str, new_path: Path) -> int:
    """Update missing/moved asset path inside a plan and refresh its content hash."""
    resolved = str(new_path.resolve())
    if not new_path.is_file():
        raise FileNotFoundError(f"Replacement media not found: {resolved}")
    count = 0
    if plan.get("video") == old_path:
        plan["video"] = resolved
        count += 1
    for lyr in plan.get("layers", []):
        if lyr.get("path") == old_path:
            lyr["path"] = resolved
            lyr["filename"] = new_path.name
            count += 1
        for alt in lyr.get("alternatives", []):
            if alt.get("path") == old_path:
                alt["path"] = resolved
                alt["filename"] = new_path.name
    if count:
        plan.setdefault("source_identities", {})[resolved] = sha256_file(new_path)
    return count


def save_schema_v2(plan: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ensure_schema_v2(plan), indent=2), encoding="utf-8")
