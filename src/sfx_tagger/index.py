"""JSON index generation, UCS/style profiles, semantic search, and offline audio similarity."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np

from .ai_tagger import classify_with_clap, get_clap_audio_embedding, get_clap_text_embedding, is_ai_available
from .analyzer import AUDIO_EXTENSIONS, SFXAnalysis, analyze_file

INDEX_VERSION = 4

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
        raise RuntimeError(
            "AI tagging requested (--ai), but torch/transformers are not installed. Install sfx-tagger[ai]."
        )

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
                ai_cat, ai_conf, ai_tags, ai_emb = classify_with_clap(audio_path)
                item["category"] = ai_cat
                item["ai_confidence"] = ai_conf
                item["embedding"] = ai_emb
                for t in ai_tags:
                    if t not in item["tags"]:
                        item["tags"].insert(0, t)
            items.append(item)
        except Exception as exc:  # pragma: no cover - defensive per-file isolation
            errors.append({"path": str(audio_path), "error": str(exc)})

    # Identical decoded audio can have conflicting names across packs.
    # Retain a descriptive label and preserve all original paths as aliases.
    unique = {}
    for item in sorted(items, key=lambda row: -len(row["filename"])):
        original = unique.setdefault(item["audio_id"], item)
        if original is not item:
            original.setdefault("aliases", []).append(item["path"])
    items = sorted(unique.values(), key=lambda row: row["path"])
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


def _cosine(a: List[float], b: List[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    if va.shape != vb.shape or va.size == 0:
        return 0.0
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom > 1e-9 else 0.0


def find_similar(
    index_data: Dict,
    reference_audio: Path,
    style: Optional[str] = None,
    exclude_synthetic: bool = False,
    limit: int = 5,
    use_ai: bool = False,
) -> List[Dict]:
    """Find acoustically similar SFX in the index (Sononym-style offline similarity or CLAP)."""
    resolved = reference_audio.resolve()
    ref_analysis = analyze_file(resolved)
    ref_fp = ref_analysis.fingerprint
    ref_emb = get_clap_audio_embedding(resolved) if (use_ai and is_ai_available()) else None
    profile = STYLE_PROFILES.get(style) if style else None

    scored = []
    for item in index_data.get("items", []):
        if item.get("audio_id") == ref_analysis.audio_id or Path(item["path"]).resolve() == resolved:
            continue
        if profile and item.get("category", "") not in profile["allowed"]:
            continue
        if exclude_synthetic and item.get("is_synthetic_tone", False):
            continue

        if ref_emb is not None and item.get("embedding"):
            sim = _cosine(ref_emb, item["embedding"])
        else:
            fp = item.get("fingerprint", [])
            timbre_sim = _cosine(ref_fp, fp) if fp else 0.0
            dur_ref = max(0.05, ref_analysis.active_duration_sec)
            dur_item = max(0.05, float(item.get("active_duration_sec", item.get("duration_sec", 0.5))))
            dur_sim = max(0.0, 1.0 - min(1.0, abs(math.log2(dur_item / dur_ref)) / 2.5))
            sim = 0.78 * timbre_sim + 0.22 * dur_sim

        entry = dict(item)
        entry["similarity"] = round(sim, 4)
        scored.append((sim, entry))

    scored.sort(key=lambda pair: -pair[0])
    return [pair[1] for pair in scored[:limit]]


def search_index(
    index_data: Dict,
    query: str = "",
    category: Optional[str] = None,
    ucs: Optional[str] = None,
    style: Optional[str] = None,
    max_duration: Optional[float] = None,
    min_duration: Optional[float] = None,
    brightness: Optional[str] = None,
    exclude_synthetic: bool = False,
    limit: int = 10,
    semantic: bool = False,
) -> List[Dict]:
    """Filter and rank indexed SFX items with style-profile, UCS, and optional CLAP semantic search."""
    terms = [t.strip().lower() for t in query.split() if t.strip()]
    profile = STYLE_PROFILES.get(style) if style else None
    q_emb = get_clap_text_embedding(query) if (semantic and query.strip() and is_ai_available()) else None
    results = []

    for item in index_data.get("items", []):
        cat = item.get("category", "")
        if profile and cat not in profile["allowed"]:
            continue
        if category and cat != category:
            continue
        if ucs and item.get("ucs_cat_id", "").lower() != ucs.lower():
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

        if q_emb is not None and item.get("embedding"):
            sim = _cosine(q_emb, item["embedding"])
            score = round(sim * 10.0, 4)
            results.append((score, dur, item))
            continue

        haystack = " ".join(
            [
                item.get("filename", "").lower(),
                " ".join(Path(alias).name.lower() for alias in item.get("aliases", [])),
                cat.lower(),
                item.get("ucs_cat_id", "").lower(),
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
