"""Tests for Pro Mode lock/swap, 3.361s delay regression, VAD, per-role stems, QA, studio, and Unicode paths."""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from sfx_tagger import planner
from sfx_tagger.cli import main
from sfx_tagger.project import set_lock, swap_take
from sfx_tagger.qa import measure_media_qa, run_doctor
from sfx_tagger.studio import generate_review_studio
from sfx_tagger.vad import detect_speech_segments


def _write_wav(path: Path, samples: np.ndarray, sr: int = 48000) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_3361ms_trimmed_delay_regression(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    effect = tmp_path / "fx.wav"
    stem = tmp_path / "stem.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=5", str(video)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=600:d=1.2:r=48000", str(effect)], check=True)

    plan = {
        "video": str(video),
        "duration_sec": 5.0,
        "layers": [
            {
                "role": "motion",
                "path": str(effect),
                "trim_start_ms": 250,
                "trim_end_ms": 750,
                "start_ms": 3361,
                "volume": 1.0,
            }
        ],
    }
    planner.render_plan(plan, tmp_path / "mix.mp4", stem_wav=stem)
    pcm = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(stem), "-c:a", "pcm_f32le", "-f", "f32le", "-"]
    )
    samples = np.frombuffer(pcm, dtype="<f4").reshape(-1, 2)
    active = np.flatnonzero(np.max(np.abs(samples), axis=1) > 0.002)
    onset_sec = active[0] / 48000.0
    assert abs(onset_sec - 3.361) < 0.005


def test_pro_lock_and_swap_invariance() -> None:
    plan = {
        "layers": [
            {
                "cue_index": 0,
                "beat_ms": 1000,
                "role": "action",
                "event": "cut",
                "filename": "hit_a.wav",
                "path": "/a.wav",
                "locked": False,
                "selected_take": 1,
                "alternatives": [
                    {"filename": "hit_a.wav", "path": "/a.wav"},
                    {"filename": "hit_b.wav", "path": "/b.wav"},
                ],
            },
            {
                "cue_index": 1,
                "beat_ms": 2500,
                "role": "motion",
                "event": "zoom",
                "filename": "whoosh_keep.wav",
                "path": "/w.wav",
                "locked": True,
                "selected_take": 1,
                "alternatives": [
                    {"filename": "whoosh_keep.wav", "path": "/w.wav"},
                    {"filename": "whoosh_alt.wav", "path": "/w2.wav"},
                ],
            },
        ]
    }
    other_before = dict(plan["layers"][1])
    swapped = swap_take(plan, "0", role="action", take_number=2)
    assert swapped["filename"] == "hit_b.wav"
    assert plan["layers"][1] == other_before

    with pytest.raises(RuntimeError, match="locked"):
        swap_take(plan, "2500ms", role="motion", take_number=2)

    # Ambiguous bare integer "1000" must NOT match beat_ms=1000; require explicit time:1000 / 1000ms / layer_id.
    with pytest.raises(ValueError, match="No layers matched"):
        set_lock(plan, "1000", locked=True, role="action")
    assert set_lock(plan, "time:1000", locked=True, role="action") == 1
    assert plan["layers"][0]["locked"] is True


def test_vad_distinguishes_silence_and_steady_tone_from_speech_like(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 2.0, int(sr * 2.0), endpoint=False)

    silence = tmp_path / "silence.wav"
    _write_wav(silence, np.zeros_like(t), sr)
    assert detect_speech_segments(silence)["has_speech"] is False

    tone = tmp_path / "tone.wav"
    _write_wav(tone, 0.5 * np.sin(2 * np.pi * 440 * t), sr)
    assert detect_speech_segments(tone)["has_speech"] is False

    # Amplitude-modulated multi-harmonic speech-band signal simulates speech cadence
    rng = np.random.default_rng(5)
    carrier = (
        0.5 * np.sin(2 * np.pi * 420 * t)
        + 0.35 * np.sin(2 * np.pi * 980 * t)
        + 0.2 * np.sin(2 * np.pi * 1650 * t)
        + 0.08 * rng.normal(0, 1, size=len(t))
    )
    gate = (np.sin(2 * np.pi * 2.2 * t) > -0.1).astype(np.float32)
    voice_like = tmp_path / "voice_like.wav"
    _write_wav(voice_like, 0.6 * carrier * gate, sr)
    res = detect_speech_segments(voice_like)
    assert res["has_speech"] is True
    assert len(res["segments"]) >= 1


def test_role_stems_qa_studio_and_unicode_paths(tmp_path: Path) -> None:
    folder = tmp_path / "My తెలుగు Folder"
    folder.mkdir()
    video = folder / "promo clip.mp4"
    fx = folder / "sfx lib"
    fx.mkdir()
    stems_dir = folder / "role stems"
    out_video = folder / "final mix.mp4"
    studio_html = folder / "review.html"

    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=2", str(video)], check=True)
    rng = np.random.default_rng(12)
    t = np.linspace(0, 0.5, int(48000 * 0.5), endpoint=False)
    for name in ("Whoosh_Clean_1.wav", "Whoosh_Clean_2.wav", "Impact_Hit_1.wav"):
        env = np.sin(np.pi * t / 0.5) ** 2
        _write_wav(fx / name, 0.7 * env * rng.normal(0, 0.4, len(t)), sr=48000)

    idx = folder / "index.json"
    cues = folder / "cues.json"
    plan_path = folder / "plan.json"
    cues.write_text(json.dumps([{"type": "reveal", "time_ms": 900, "layers": 2}]), encoding="utf-8")

    assert main(["scan", str(fx), "-o", str(idx)]) == 0
    assert (
        main(
            [
                "quick",
                str(video),
                "-i",
                str(idx),
                "--cues",
                str(cues),
                "--brief",
                "cinematic",
                "--layers",
                "2",
                "--role-stems",
                str(stems_dir),
                "--studio",
                str(studio_html),
                "--render",
                str(out_video),
                "-o",
                str(plan_path),
            ]
        )
        == 0
    )

    stems = sorted(stems_dir.glob("stem_*.wav"))
    assert len(stems) >= 1
    for stem in stems:
        info = json.loads(
            subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(stem)], text=True)
        )
        a = info["streams"][0]
        assert (a["codec_name"], a["sample_rate"], a["channels"]) == ("pcm_s24le", "48000", 2)
        assert abs(float(a["duration"]) - 2.0) < 0.02

    qa = measure_media_qa(out_video, plan=json.loads(plan_path.read_text(encoding="utf-8")))
    assert qa["passed"] is True
    assert qa["true_peak_dbtp"] is not None

    assert studio_html.is_file() and "SFX Tagger — Review Studio" in studio_html.read_text(encoding="utf-8")
    assert run_doctor()["ready"] is True
