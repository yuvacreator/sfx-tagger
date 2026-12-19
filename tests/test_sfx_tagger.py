"""Tests for sfx-tagger v0.2.0 acoustic analysis, style filtering, and planner."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

from sfx_tagger.analyzer import analyze_file
from sfx_tagger.cli import main
from sfx_tagger.index import scan_directory, search_index


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_active_window_ignores_leading_silence(tmp_path: Path) -> None:
    sr = 16000
    silence = np.zeros(int(sr * 1.5), dtype=np.float32)
    t = np.linspace(0, 0.25, int(sr * 0.25), endpoint=False)
    pop = 0.8 * np.exp(-t * 24.0) * np.sin(2 * np.pi * 2200.0 * t)
    wav_path = tmp_path / "padded_pop.wav"
    _write_wav(wav_path, np.concatenate([silence, pop]), sr)

    res = analyze_file(wav_path)
    assert res.active_start_ms >= 1400
    assert res.active_duration_sec <= 0.35
    assert res.category in {"ui_pop", "impact"}


def test_synthetic_tone_detection_and_style_filter(tmp_path: Path) -> None:
    sr = 16000
    rng = np.random.default_rng(7)

    # Pure sine UI pop (synthetic)
    t_p = np.linspace(0, 0.22, int(sr * 0.22), endpoint=False)
    pop = 0.8 * np.exp(-t_p * 22.0) * np.sin(2 * np.pi * 2400.0 * t_p)
    _write_wav(tmp_path / "ui_beep.wav", pop, sr)

    # Broadband airy whoosh (foley-rich)
    t_w = np.linspace(0, 0.8, int(sr * 0.8), endpoint=False)
    env_w = np.sin(np.pi * t_w / 0.8) ** 2
    whoosh = 0.7 * env_w * rng.normal(0, 0.5, size=len(t_w))
    _write_wav(tmp_path / "cinematic_whoosh.wav", whoosh, sr)

    payload = scan_directory(tmp_path)
    items = {item["filename"]: item for item in payload["items"]}
    assert items["ui_beep.wav"]["is_synthetic_tone"] is True
    assert items["cinematic_whoosh.wav"]["is_synthetic_tone"] is False

    cinematic_results = search_index(payload, style="cinematic", exclude_synthetic=True)
    filenames = [r["filename"] for r in cinematic_results]
    assert "ui_beep.wav" not in filenames
    assert "cinematic_whoosh.wav" in filenames


def test_reverb_tail_impact_not_misclassified_as_ambience(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 3.0, int(sr * 3.0), endpoint=False)
    # Sharp front hit with long quiet tail
    hit = 0.95 * np.exp(-t * 10.0) * np.sin(2 * np.pi * 85.0 * t)
    tail = 0.04 * np.exp(-t * 1.2) * np.sin(2 * np.pi * 65.0 * t)
    wav_path = tmp_path / "boom_tail.wav"
    _write_wav(wav_path, hit + tail, sr)

    res = analyze_file(wav_path)
    assert res.category == "impact"


def test_cli_roundtrip(tmp_path: Path, capsys) -> None:
    sr = 16000
    rng = np.random.default_rng(9)
    t = np.linspace(0, 0.7, int(sr * 0.7), endpoint=False)
    sig = 0.7 * (np.sin(np.pi * t / 0.7) ** 2) * rng.normal(0, 0.5, size=len(t))
    wav_path = tmp_path / "whoosh.wav"
    _write_wav(wav_path, sig, sr)

    idx_path = tmp_path / "index.json"
    assert main(["scan", str(tmp_path), "-o", str(idx_path)]) == 0
    assert main(["inspect", str(wav_path), "--json"]) == 0
    out = capsys.readouterr().out
    assert "whoosh.wav" in out

    assert main(["search", "--style", "cinematic", "-i", str(idx_path), "--json"]) == 0
    search_out = capsys.readouterr().out
    parsed = json.loads(search_out)
    assert isinstance(parsed, list)
    assert len(parsed) == 1
