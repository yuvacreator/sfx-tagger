"""Optional zero-shot CLAP audio-text classification and embeddings for sfx-tagger[ai]."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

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

_MODEL_ID = "laion/clap-htsat-unfused"
_PROCESSOR = None
_MODEL = None


def is_ai_available() -> bool:
    """Return True if torch and transformers are importable."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except ImportError:
        return False


def _load_clap():
    global _PROCESSOR, _MODEL
    if _MODEL is None or _PROCESSOR is None:
        from transformers import AutoProcessor, ClapModel

        _PROCESSOR = AutoProcessor.from_pretrained(_MODEL_ID)
        _MODEL = ClapModel.from_pretrained(_MODEL_ID)
        _MODEL.eval()
    return _PROCESSOR, _MODEL


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-9 else vec


def get_clap_audio_embedding(path: Path) -> List[float]:
    """Extract a normalized CLAP audio embedding vector for semantic similarity search."""
    import torch

    samples, _ = load_mono_pcm(path, sample_rate=48000)
    processor, model = _load_clap()
    inputs = processor(audios=samples, sampling_rate=48000, return_tensors="pt", padding=True)
    with torch.no_grad():
        emb = model.get_audio_features(**inputs)[0].cpu().numpy().astype(np.float32)
    return [round(float(x), 5) for x in _normalize(emb)]


def get_clap_text_embedding(text: str) -> List[float]:
    """Extract a normalized CLAP text embedding vector."""
    import torch

    processor, model = _load_clap()
    inputs = processor(text=[text], return_tensors="pt", padding=True)
    with torch.no_grad():
        emb = model.get_text_features(**inputs)[0].cpu().numpy().astype(np.float32)
    return [round(float(x), 5) for x in _normalize(emb)]


def classify_with_clap(path: Path) -> Tuple[str, float, List[str], List[float]]:
    """Run zero-shot CLAP classification and return (category, confidence, extra_tags, embedding)."""
    audio_vec = np.asarray(get_clap_audio_embedding(path), dtype=np.float32)
    keys = list(CLAP_LABELS.keys())
    sims = []
    for k in keys:
        txt_vec = np.asarray(get_clap_text_embedding(CLAP_LABELS[k]), dtype=np.float32)
        sims.append(float(np.dot(audio_vec, txt_vec)))
    best_idx = int(np.argmax(sims))
    best_cat = keys[best_idx]
    # Softmax-like confidence for display
    shifted = np.exp((np.asarray(sims) - max(sims)) * 10.0)
    conf = round(float(shifted[best_idx] / np.sum(shifted)), 3)
    return best_cat, conf, [best_cat, "clap-verified"], [round(float(x), 5) for x in audio_vec]
