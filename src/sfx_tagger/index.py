"""JSON index generation and agent-friendly search over SFX libraries."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from .analyzer import AUDIO_EXTENSIONS, SFXAnalysis, analyze_file

INDEX_VERSION = 1


def scan_directory(root: Path, output_path: Optional[Path] = None) -> Dict:
    """Recursively scan an SFX folder, analyze each audio file, and write JSON index."""
    resolved_root = root.resolve()
    if not resolved_root.is_dir():
        raise FileNotFoundError(f"Directory not found: {resolved_root}")

    files = sorted(
        p for p in resolved_root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )
    items: List[Dict] = []
    errors: List[Dict[str, str]] = []

    for audio_path in files:
        try:
            analysis: SFXAnalysis = analyze_file(audio_path)
            items.append(analysis.to_dict())
        except Exception as exc:  # pragma: no cover - defensive per-file isolation
            errors.append({"path": str(audio_path), "error": str(exc)})

    payload = {
        "version": INDEX_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "root": str(resolved_root),
        "count": len(items),
        "errors": errors,
        "items": items,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def load_index(index_path: Path) -> Dict:
    """Load an existing sfx_index.json file."""
    if not index_path.is_file():
        raise FileNotFoundError(f"Index file not found: {index_path}")
    return json.loads(index_path.read_text(encoding="utf-8"))


def search_index(
    index_data: Dict,
    query: str = "",
    category: Optional[str] = None,
    max_duration: Optional[float] = None,
    min_duration: Optional[float] = None,
    brightness: Optional[str] = None,
    limit: int = 10,
) -> List[Dict]:
    """Filter and rank indexed SFX items for AI agents and video editors."""
    terms = [t.strip().lower() for t in query.split() if t.strip()]
    results = []

    for item in index_data.get("items", []):
        if category and item.get("category") != category:
            continue
        if brightness and item.get("brightness") != brightness:
            continue
        dur = float(item.get("duration_sec", 0.0))
        if max_duration is not None and dur > max_duration:
            continue
        if min_duration is not None and dur < min_duration:
            continue

        haystack = " ".join(
            [
                item.get("filename", "").lower(),
                item.get("category", "").lower(),
                item.get("brightness", "").lower(),
                item.get("intensity", "").lower(),
                " ".join(t.lower() for t in item.get("tags", [])),
            ]
        )
        if terms and not all(term in haystack for term in terms):
            continue

        score = 0
        for term in terms:
            if term == item.get("category"):
                score += 5
            elif term in item.get("tags", []):
                score += 3
            else:
                score += 1
        results.append((score, dur, item))

    results.sort(key=lambda pair: (-pair[0], pair[1]))
    return [pair[2] for pair in results[:limit]]
