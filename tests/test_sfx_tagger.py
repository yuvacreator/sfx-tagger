"""Tests for sfx-tagger acoustic analysis, indexing, and CLI."""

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


def test_analyze_ui_pop(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 0.25, int(sr * 0.25), endpoint=False)
    env = np.exp(-t * 25.0)
    sig = 0.8 * env * np.sin(2 * np.pi * 2200.0 * t)
    wav_path = tmp_path / "pop.wav"
    _write_wav(wav_path, sig, sr)

    res = analyze_file(wav_path)
    assert res.duration_sec == 0.25
    assert res.category in {"ui_pop", "impact"}
    assert res.peak_offset_ms < 100
    assert "short" in res.tags


def test_analyze_riser(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
    env = (t / 1.5) ** 2
    sig = 0.7 * env * np.sin(2 * np.pi * 600.0 * t)
    wav_path = tmp_path / "riser.wav"
    _write_wav(wav_path, sig, sr)

    res = analyze_file(wav_path)
    assert res.category == "riser"
    assert res.peak_position_ratio >= 0.70


def test_scan_and_search(tmp_path: Path) -> None:
    sr = 16000
    rng = np.random.default_rng(42)

    # Airy whoosh peaking near the middle
    t_w = np.linspace(0, 0.8, int(sr * 0.8), endpoint=False)
    env_w = np.sin(np.pi * t_w / 0.8) ** 2
    whoosh = 0.6 * env_w * rng.normal(0, 0.5, size=len(t_w))
    _write_wav(tmp_path / "whoosh_fast.wav", whoosh, sr)

    # Dark impact peaking early
    t_i = np.linspace(0, 0.9, int(sr * 0.9), endpoint=False)
    env_i = np.exp(-t_i * 12.0)
    impact = 0.9 * env_i * np.sin(2 * np.pi * 90.0 * t_i)
    _write_wav(tmp_path / "boom_hit.wav", impact, sr)

    idx_path = tmp_path / "sfx_index.json"
    payload = scan_directory(tmp_path, output_path=idx_path)
    assert payload["count"] == 2
    assert idx_path.is_file()

    dark_hits = search_index(payload, brightness="dark")
    assert len(dark_hits) == 1
    assert dark_hits[0]["filename"] == "boom_hit.wav"


def test_cli_roundtrip(tmp_path: Path, capsys) -> None:
    sr = 16000
    t = np.linspace(0, 0.3, int(sr * 0.3), endpoint=False)
    sig = 0.8 * np.exp(-t * 20.0) * np.sin(2 * np.pi * 1800.0 * t)
    wav_path = tmp_path / "click.wav"
    _write_wav(wav_path, sig, sr)

    idx_path = tmp_path / "index.json"
    assert main(["scan", str(tmp_path), "-o", str(idx_path)]) == 0
    assert main(["inspect", str(wav_path), "--json"]) == 0
    out = capsys.readouterr().out
    assert "click.wav" in out

    assert main(["search", "short", "-i", str(idx_path), "--json"]) == 0
    search_out = capsys.readouterr().out
    parsed = json.loads(search_out.splitlines()[-1] if search_out.strip().startswith("{") else search_out)
    assert isinstance(parsed, list)
    assert len(parsed) == 1
