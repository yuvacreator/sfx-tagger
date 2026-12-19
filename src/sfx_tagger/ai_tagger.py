"""Optional zero-shot CLAP audio-text classification for sfx-tagger[ai]."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

from .analyzer import load_mono_pcm

CLAP_LABELS: Dict[str, str] = {
    "cut": "sharp blade slice or precision cut sound effect",
    "whoosh": "cinematic air whoosh or fast camera transition swoosh",
    "impact": "deep cinematic bass impact boom or heavy slam",
    "riser": "cinematic tension riser build up sweep",
    "ui_pop": "short crisp digital UI pop or button click",
    "glitch": "digital glitch stutter or electronic spark zap",
    "ambience": "sustained dark atmospheric drone or room ambience",
}

_PIPELINE = None


def is_ai_available() -> bool:
    """Return True if torch and transformers are importable."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except ImportError:
        return False


def _get_clap_pipeline():
    global _PIPELINE
    if _PIPELINE is None:
        from transformers import pipeline

        _PIPELINE = pipeline(
            task="zero-shot-audio-classification",
            model="laion/clap-htsat-unfused",
        )
    return _PIPELINE


def classify_with_clap(path: Path) -> Tuple[str, float, List[str]]:
    """Run zero-shot CLAP classification and return (category, confidence, extra_tags)."""
    samples, _ = load_mono_pcm(path, sample_rate=48000)
    clf = _get_clap_pipeline()
    candidate_texts = list(CLAP_LABELS.values())
    results = clf({"array": samples, "sampling_rate": 48000}, candidate_labels=candidate_texts)
    reverse_map = {v: k for k, v in CLAP_LABELS.items()}
    top = results[0]
    category = reverse_map.get(top["label"], "whoosh")
    score = round(float(top["score"]), 3)
    extra_tags = [category, "clap-verified"]
    return category, score, extra_tags
