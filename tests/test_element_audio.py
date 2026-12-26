"""Comprehensive verification tests for element-based sound design, briefs, IDs, and QA."""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from sfx_tagger import planner
from sfx_tagger.brief import parse_brief
from sfx_tagger.cli import main
from sfx_tagger.project import export_shareable_preset, swap_take
from sfx_tagger.qa import measure_media_qa


def _write_wav(path: Path, samples: np.ndarray, sr: int = 48000) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _sample_index() -> dict:
    return {
        "items": [
            {"path": "/fx/Pop_Soft_Slow.wav", "filename": "Pop_Soft_Slow.wav", "category": "ui_pop",
             "duration_sec": 0.16, "active_duration_sec": 0.16, "peak_db": -3.0, "attack_ms": 10,
             "crest_factor_db": 10.0, "spectral_centroid_hz": 1800, "audio_id": "pop1"},
            {"path": "/fx/Button_Tactile.wav", "filename": "Button_Tactile.wav", "category": "ui_pop",
             "duration_sec": 0.12, "active_duration_sec": 0.12, "peak_db": -4.0, "attack_ms": 8,
             "crest_factor_db": 11.0, "spectral_centroid_hz": 2100, "audio_id": "btn1"},
            {"path": "/fx/Whoosh_Clean_Tight.wav", "filename": "Whoosh_Clean_Tight.wav", "category": "whoosh",
             "duration_sec": 0.25, "active_duration_sec": 0.25, "peak_db": -2.0, "attack_ms": 60,
             "crest_factor_db": 9.0, "spectral_centroid_hz": 1900, "audio_id": "w_tight"},
            {"path": "/fx/Whoosh_Soft_Smooth.wav", "filename": "Whoosh_Soft_Smooth.wav", "category": "whoosh",
             "duration_sec": 0.45, "active_duration_sec": 0.45, "peak_db": -2.0, "attack_ms": 120,
             "crest_factor_db": 8.0, "spectral_centroid_hz": 1400, "audio_id": "w_soft"},
            {"path": "/fx/Paper_Page_Flip.wav", "filename": "Paper_Page_Flip.wav", "category": "whoosh",
             "duration_sec": 0.30, "active_duration_sec": 0.30, "peak_db": -4.0, "attack_ms": 40,
             "crest_factor_db": 11.0, "spectral_centroid_hz": 2500, "audio_id": "paper1"},
            {"path": "/fx/Impact_Sub_Punchy.wav", "filename": "Impact_Sub_Punchy.wav", "category": "impact",
             "duration_sec": 0.55, "active_duration_sec": 0.55, "peak_db": -1.0, "attack_ms": 12,
             "crest_factor_db": 16.0, "spectral_centroid_hz": 400, "audio_id": "imp1"},
            {"path": "/fx/Camera_Shutter_Low.wav", "filename": "Camera_Shutter_Low.wav", "category": "cut",
             "duration_sec": 0.14, "active_duration_sec": 0.14, "peak_db": -2.0, "attack_ms": 5,
             "crest_factor_db": 15.0, "spectral_centroid_hz": 2600, "audio_id": "shut1"},
            {"path": "/fx/Typing_Backspace.wav", "filename": "Typing_Backspace.wav", "category": "impact",
             "duration_sec": 0.12, "active_duration_sec": 0.12, "peak_db": -3.0, "attack_ms": 5,
             "crest_factor_db": 14.0, "spectral_centroid_hz": 2200, "audio_id": "type1"},
            {"path": "/fx/Gear_Soft_Rattle.wav", "filename": "Gear_Soft_Rattle.wav", "category": "impact",
             "duration_sec": 0.28, "active_duration_sec": 0.28, "peak_db": -3.0, "attack_ms": 10,
             "crest_factor_db": 12.0, "spectral_centroid_hz": 1800, "audio_id": "gear1"},
        ]
    }


def test_brief_negation_first_and_tenglish() -> None:
    p1 = parse_brief("soft podcast, no pops")
    assert p1.style == "podcast"
    assert "pop" in p1.excluded_tokens
    assert p1.attack == "soft"

    p2 = parse_brief("pops vaddu, text ki sound vaddu, cinematic, voice clear ga undali")
    assert p2.style == "cinematic"
    assert p2.speech_protection is True
    assert "pop" in p2.excluded_tokens
    assert p2.suppress_text_sfx is True


def test_no_pops_enforced_across_main_and_alternatives(monkeypatch) -> None:
    monkeypatch.setattr(planner, "probe_video_duration", lambda _: 6.0)
    policy = parse_brief("soft podcast, no pops")
    cues = [{"time_ms": 1200, "type": "pip_in"}]
    plan = planner.build_layered_plan(Path("v.mp4"), _sample_index(), cues=cues, brief_policy=policy)
    for lyr in plan["layers"]:
        assert "pop" not in lyr["filename"].lower()
        for alt in lyr.get("alternatives", []):
            assert "pop" not in alt["filename"].lower()


def test_tight_vs_punchy_cinematic_are_distinct(monkeypatch) -> None:
    monkeypatch.setattr(planner, "probe_video_duration", lambda _: 6.0)
    cues = [{"time_ms": 2000, "type": "reveal"}]
    tight = planner.build_layered_plan(Path("v.mp4"), _sample_index(), cues=cues, brief_policy=parse_brief("tight cinematic"))
    punchy = planner.build_layered_plan(Path("v.mp4"), _sample_index(), cues=cues, brief_policy=parse_brief("punchy cinematic"))
    tight_sig = [(l["role"], l["filename"], l["trim_end_ms"] - l["trim_start_ms"], l["gain_db"]) for l in tight["layers"]]
    punchy_sig = [(l["role"], l["filename"], l["trim_end_ms"] - l["trim_start_ms"], l["gain_db"]) for l in punchy["layers"]]
    assert tight_sig != punchy_sig
    t_act = next(l for l in tight["layers"] if l["role"] == "action")
    p_act = next(l for l in punchy["layers"] if l["role"] == "action")
    assert (t_act["trim_end_ms"] - t_act["trim_start_ms"]) <= (p_act["trim_end_ms"] - p_act["trim_start_ms"])
    assert p_act["gain_db"] > t_act["gain_db"]


def test_professional_blocks_unmotivated_shutter_typing_gear(monkeypatch) -> None:
    monkeypatch.setattr(planner, "probe_video_duration", lambda _: 6.0)
    cues = [{"time_ms": 1000, "type": "pip_in"}, {"time_ms": 3000, "type": "reveal"}]
    plan = planner.build_layered_plan(Path("v.mp4"), _sample_index(), cues=cues, brief_policy=parse_brief("professional"))
    banned = {"shutter", "typing", "backspace", "gear", "rattle"}
    for lyr in plan["layers"]:
        lower = lyr["filename"].lower()
        assert not any(b in lower for b in banned), f"Unmotivated SFX leaked: {lyr['filename']}"


def test_reselect_take1_noop_and_aba_roundtrip(monkeypatch) -> None:
    monkeypatch.setattr(planner, "probe_video_duration", lambda _: 6.0)
    plan = planner.build_layered_plan(
        Path("v.mp4"), _sample_index(), cues=[{"time_ms": 1500, "type": "pip_in"}],
        brief_policy=parse_brief("soft cinematic"),
    )
    motion = next(l for l in plan["layers"] if l["role"] == "motion")
    assert len(motion["alternatives"]) >= 2
    orig_gain, orig_vol, orig_file = motion["gain_db"], motion["volume"], motion["filename"]
    swap_take(plan, motion["layer_id"], role=None, take_number=1)
    assert (motion["gain_db"], motion["volume"], motion["filename"]) == (orig_gain, orig_vol, orig_file)
    swap_take(plan, motion["layer_id"], role=None, take_number=2)
    assert motion["filename"] != orig_file
    swap_take(plan, motion["layer_id"], role=None, take_number=1)
    assert (motion["gain_db"], motion["volume"], motion["filename"]) == (orig_gain, orig_vol, orig_file)


def test_element_timeline_passport_hold_fade_exit_and_overlap(monkeypatch) -> None:
    monkeypatch.setattr(planner, "probe_video_duration", lambda _: 8.0)
    timeline = {
        "elements": [
            {
                "element_id": "passport_card",
                "object_type": "passport",
                "material": "paper",
                "priority": 4,
                "phases": [
                    {"phase": "entry", "start_ms": 800, "time_ms": 1000, "end_ms": 1400},
                    {"phase": "hold", "start_ms": 1400, "time_ms": 2000, "end_ms": 3000},
                    {"phase": "exit", "start_ms": 3000, "time_ms": 3200, "end_ms": 3400, "easing": "fade", "direction": "none"},
                ],
            },
            {
                "element_id": "student_visa_title",
                "object_type": "text",
                "priority": 2,
                "phases": [{"phase": "entry", "start_ms": 950, "time_ms": 1020, "end_ms": 1350}],
            },
            {
                "element_id": "caption_phrase",
                "object_type": "caption",
                "phases": [{"phase": "entry", "start_ms": 1500, "time_ms": 1600, "end_ms": 2100}],
            },
        ]
    }
    plan = planner.build_layered_plan(Path("v.mp4"), _sample_index(), cues=timeline, style="cinematic")
    cov = {(c["element_id"], c["phase"]): c for c in plan["coverage"]}
    assert cov[("passport_card", "hold")]["skipped_reason"] == "intentional_quiet_hold"
    assert cov[("passport_card", "exit")]["skipped_reason"] == "fade_only_exit_silent"
    assert cov[("caption_phrase", "entry")]["skipped_reason"] == "grouped_phrase_silent_by_default"
    # Passport card entry should prefer Paper_Page_Flip.wav!
    p_entry = [l for l in plan["layers"] if l["element_id"] == "passport_card" and l["phase"] == "entry"]
    assert any(l["filename"] == "Paper_Page_Flip.wav" for l in p_entry)


def test_qa_fails_on_two_frame_sync_drift(tmp_path: Path) -> None:
    video = tmp_path / "sync.mp4"
    stems_dir = tmp_path / "stems"
    stems_dir.mkdir()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=2:r=30",
         "-f", "lavfi", "-i", "sine=f=440:d=2:r=48000", str(video)],
        check=True,
    )
    # Place stem onset deliberately 2 frames (67ms @ 30fps) late!
    sr = 48000
    sig = np.zeros(sr * 2, dtype=np.float32)
    t = np.linspace(0, 0.2, int(sr * 0.2), endpoint=False)
    start_sample = int(1.067 * sr)
    sig[start_sample : start_sample + len(t)] = 0.7 * np.sin(2 * np.pi * 800 * t)
    _write_wav(stems_dir / "stem_action.wav", sig, sr)

    plan = {
        "duration_sec": 2.0,
        "layers": [{"layer_id": "ly_1", "role": "action", "beat_ms": 1000, "start_ms": 1000}],
    }
    report = measure_media_qa(video, plan=plan, role_stems_dir=stems_dir)
    assert report["passed"] is False
    assert len(report["sync_failures"]) == 1
    assert report["sync_failures"][0]["drift_ms"] > report["frame_ms"]


def test_shareable_preset_excludes_private_paths(tmp_path: Path) -> None:
    plan = {
        "style": "cinematic",
        "video": "/Users/secret/private.mp4",
        "brief": {"density": "restrained", "attack": "soft", "tail": "tight", "excluded_tokens": ["pop"]},
        "layers": [{"path": "/Users/secret/fx.wav", "filename": "fx.wav"}],
    }
    out = tmp_path / "preset.json"
    preset = export_shareable_preset(plan, out, name="clean-reel")
    text = out.read_text(encoding="utf-8")
    assert "/Users/" not in text
    assert "private.mp4" not in text
    assert preset["excluded_tokens"] == ["pop"]


def test_later_high_priority_attack_wins(monkeypatch) -> None:
    monkeypatch.setattr(planner, "probe_video_duration", lambda _: 4.0)
    cues = [
        {"type": "cut", "time_ms": 1000, "priority": 2},
        {"type": "cut", "time_ms": 1100, "priority": 5},
        {"type": "cut", "time_ms": 1220, "priority": 5},
        {"type": "cut", "time_ms": 1221, "priority": 3},
    ]
    plan = planner.build_layered_plan(Path("v.mp4"), _sample_index(), cues=cues)
    assert [layer["beat_ms"] for layer in plan["layers"]] == [1100, 1221]
    assert not plan["coverage"][0]["chosen_layers"]
    assert plan["coverage"][0]["skipped_reason"] == "grouped_with_higher_priority_event"
