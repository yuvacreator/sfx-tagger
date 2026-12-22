"""Tests for sfx-tagger v0.4.0 analysis, UCS metadata, similarity search, and exports."""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import numpy as np

from sfx_tagger.analyzer import analyze_file
from sfx_tagger.cli import main
from sfx_tagger.index import find_similar, scan_directory, search_index


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_active_window_ignores_leading_silence_with_padding(tmp_path: Path) -> None:
    sr = 16000
    silence = np.zeros(int(sr * 1.5), dtype=np.float32)
    t = np.linspace(0, 0.25, int(sr * 0.25), endpoint=False)
    pop = 0.8 * np.exp(-t * 24.0) * np.sin(2 * np.pi * 2200.0 * t)
    wav_path = tmp_path / "padded_pop.wav"
    _write_wav(wav_path, np.concatenate([silence, pop]), sr)

    res = analyze_file(wav_path)
    assert res.active_start_ms >= 1350
    assert res.active_duration_sec <= 0.45
    assert len(res.fingerprint) == 16
    assert res.ucs_suggested_name.endswith("_FX.wav")


def test_synthetic_tone_detection_and_style_filter(tmp_path: Path) -> None:
    sr = 16000
    rng = np.random.default_rng(7)

    t_p = np.linspace(0, 0.22, int(sr * 0.22), endpoint=False)
    pop = 0.8 * np.exp(-t_p * 22.0) * np.sin(2 * np.pi * 2400.0 * t_p)
    _write_wav(tmp_path / "ui_beep.wav", pop, sr)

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


def test_reverb_tail_impact_classified_as_impact(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 3.0, int(sr * 3.0), endpoint=False)
    hit = 0.95 * np.exp(-t * 10.0) * np.sin(2 * np.pi * 85.0 * t)
    tail = 0.04 * np.exp(-t * 1.2) * np.sin(2 * np.pi * 65.0 * t)
    wav_path = tmp_path / "boom_tail.wav"
    _write_wav(wav_path, hit + tail, sr)

    res = analyze_file(wav_path)
    assert res.category == "impact"
    assert res.ucs_cat_id == "IMPT"
    assert res.sub_ratio > 0.4


def test_offline_similarity_search(tmp_path: Path) -> None:
    sr = 16000
    rng = np.random.default_rng(11)

    t = np.linspace(0, 0.8, int(sr * 0.8), endpoint=False)
    env = np.sin(np.pi * t / 0.8) ** 2
    _write_wav(tmp_path / "whoosh_a.wav", 0.7 * env * rng.normal(0, 0.5, len(t)), sr)
    _write_wav(tmp_path / "whoosh_b.wav", 0.65 * env * rng.normal(0, 0.5, len(t)), sr)
    _write_wav(tmp_path / "sub_boom.wav", 0.9 * np.exp(-t * 8.0) * np.sin(2 * np.pi * 70 * t), sr)

    payload = scan_directory(tmp_path)
    matches = find_similar(payload, tmp_path / "whoosh_a.wav", limit=2)
    assert len(matches) == 2
    assert matches[0]["filename"] == "whoosh_b.wav"
    assert matches[0]["similarity"] > matches[1]["similarity"]


def test_plan_exports_csv_and_stem(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    fx = tmp_path / "fx"
    fx.mkdir()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=2", str(video)],
        check=True,
    )
    rng = np.random.default_rng(3)
    t = np.linspace(0, 0.6, int(16000 * 0.6), endpoint=False)
    for name in ("w1.wav", "w2.wav", "w3.wav"):
        _write_wav(fx / name, 0.7 * np.sin(np.pi * t / 0.6) ** 2 * rng.normal(0, 0.5, len(t)))

    idx = tmp_path / "index.json"
    cues = tmp_path / "cues.json"
    csv_out = tmp_path / "cues.csv"
    stem_out = tmp_path / "sfx_stem.wav"
    vid_out = tmp_path / "out.mp4"
    cues.write_text(json.dumps([{"type": "cut", "time_ms": 800, "layers": 3}]))

    assert main(["scan", str(fx), "-o", str(idx)]) == 0
    assert (
        main(
            [
                "plan",
                str(video),
                "-i",
                str(idx),
                "--cues",
                str(cues),
                "--style",
                "cinematic",
                "--layers",
                "3",
                "--export-csv",
                str(csv_out),
                "--stem-wav",
                str(stem_out),
                "--render",
                str(vid_out),
                "-o",
                str(tmp_path / "plan.json"),
            ]
        )
        == 0
    )
    assert csv_out.is_file() and "ucs_cat_id" in csv_out.read_text(encoding="utf-8")
    assert stem_out.is_file() and stem_out.stat().st_size > 1000
    assert vid_out.is_file()


def test_sub_10_ms_transient_and_partial_envelope_frame(tmp_path: Path) -> None:
    for silence_ms in (0, 10):
        samples = np.zeros((silence_ms + 6) * 16, dtype=np.float32)
        samples[(silence_ms + 4) * 16] = 0.8
        path = tmp_path / f"tick_{silence_ms}.wav"
        _write_wav(path, samples)
        analyzed = analyze_file(path)
        assert analyzed.active_start_ms == 0  # Pre-roll padding stays within the file.
        assert analyzed.active_end_ms == silence_ms + 6
        assert analyzed.peak_offset_ms == silence_ms + 4
        assert analyzed.onset_ms == silence_ms + 4
