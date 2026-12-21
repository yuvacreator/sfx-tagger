"""JSON index generation, style profiles, and agent-friendly SFX search."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set

from .ai_tagger import classify_with_clap, is_ai_available
from .analyzer import AUDIO_EXTENSIONS, SFXAnalysis, analyze_file

INDEX_VERSION = 3

STYLE_PROFILES: Dict[str, Dict[str, Set[str]]] = {
    "cinematic": {
        "allowed": {"cut", "whoosh", "impact", "riser", "glitch", "ambience"},
        "blocked": {"ui_pop"},
    },
    "podcast": {
        "allowed": {"whoosh", "impact", "ui_pop", "riser", "ambience"},
        "blocked": set(),
    },
    "ui-motion": {
        "allowed": {"ui_pop", "whoosh", "glitch", "cut", "impact"},
        "blocked": set(),
    },
    "tech-promo": {
        "allowed": {"cut", "whoosh", "impact", "riser", "glitch", "ui_pop", "ambience"},
        "blocked": set(),
    },
}


def scan_directory(
    root: Path,
    output_path: Optional[Path] = None,
    use_ai: bool = False,
) -> Dict:
    """Recursively scan an SFX folder, analyze each audio file, and write JSON index."""
    resolved_root = root.resolve()
    if not resolved_root.is_dir():
        raise FileNotFoundError(f"Directory not found: {resolved_root}")

    if use_ai and not is_ai_available():
        raise RuntimeError("AI tagging requested (--ai), but torch/transformers are not installed. Install sfx-tagger[ai].")

    files = sorted(
        p for p in resolved_root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )
    items: List[Dict] = []
    errors: List[Dict[str, str]] = []

    for audio_path in files:
        try:
            analysis: SFXAnalysis = analyze_file(audio_path)
            item = analysis.to_dict()
            if use_ai:
                ai_cat, ai_conf, ai_tags = classify_with_clap(audio_path)
                item["category"] = ai_cat
                item["ai_confidence"] = ai_conf
                for t in ai_tags:
                    if t not in item["tags"]:
                        item["tags"].insert(0, t)
            items.append(item)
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
    style: Optional[str] = None,
    max_duration: Optional[float] = None,
    min_duration: Optional[float] = None,
    brightness: Optional[str] = None,
    exclude_synthetic: bool = False,
    limit: int = 10,
) -> List[Dict]:
    """Filter and rank indexed SFX items with style-profile & quality awareness."""
    terms = [t.strip().lower() for t in query.split() if t.strip()]
    profile = STYLE_PROFILES.get(style) if style else None
    results = []

    for item in index_data.get("items", []):
        cat = item.get("category", "")
        if profile and cat not in profile["allowed"]:
            continue
        if category and cat != category:
            continue
        if brightness and item.get("brightness") != brightness:
            continue
        if exclude_synthetic and item.get("is_synthetic_tone", False):
            continue

        dur = float(item.get("active_duration_sec", item.get("duration_sec", 0.0)))
        if max_duration is not None and dur > max_duration:
            continue
        if min_duration is not None and dur < min_duration:
            continue

        haystack = " ".join(
            [
                item.get("filename", "").lower(),
                cat.lower(),
                item.get("brightness", "").lower(),
                item.get("intensity", "").lower(),
                " ".join(t.lower() for t in item.get("tags", [])),
            ]
        )
        if terms and not all(term in haystack for term in terms):
            continue

        score = 0
        if not item.get("is_synthetic_tone", False):
            score += 2
        for term in terms:
            if term == cat:
                score += 5
            elif term in item.get("tags", []):
                score += 3
            else:
                score += 1
        results.append((score, dur, item))

    results.sort(key=lambda pair: (-pair[0], pair[1]))
    return [pair[2] for pair in results[:limit]]
