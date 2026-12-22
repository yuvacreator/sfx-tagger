"""Opt-in reversible local preference store (never overrides hard exclusions or locks)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional


def load_preferences(path: Path) -> Dict:
    if not path.is_file():
        return {"enabled": True, "approved": [], "rejected": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_preferences(prefs: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prefs, indent=2), encoding="utf-8")


def record_preference(path: Path, audio_id: str, decision: str) -> Dict:
    if decision not in {"accept", "reject"}:
        raise ValueError("Decision must be 'accept' or 'reject'")
    prefs = load_preferences(path)
    approved = set(prefs.get("approved", []))
    rejected = set(prefs.get("rejected", []))
    if decision == "accept":
        approved.add(audio_id)
        rejected.discard(audio_id)
    else:
        rejected.add(audio_id)
        approved.discard(audio_id)
    prefs["approved"] = sorted(approved)
    prefs["rejected"] = sorted(rejected)
    save_preferences(prefs, path)
    return prefs


def set_preferences_enabled(path: Path, enabled: bool) -> Dict:
    prefs = load_preferences(path)
    prefs["enabled"] = bool(enabled)
    save_preferences(prefs, path)
    return prefs


def preference_adjustment(prefs: Optional[Dict], audio_id: str) -> float:
    """Return subtle ranking adjustment (lower is better); never overrides hard exclusions."""
    if not prefs or not prefs.get("enabled", True):
        return 0.0
    if audio_id in prefs.get("approved", []):
        return -0.75
    if audio_id in prefs.get("rejected", []):
        return 2.5
    return 0.0
