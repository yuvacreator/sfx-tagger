"""Comprehensive tests for SFX Tagger v0.6.0rc1 features & strict release gates."""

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
from sfx_tagger.mcp_server import handle_call
from sfx_tagger.preferences import load_preferences, preference_adjustment, record_preference, set_preferences_enabled
from sfx_tagger.providers import EarshotAdapter, make_sound
from sfx_tagger.qa import measure_media_qa, run_doctor
from sfx_tagger.reference import extract_reference_profile
from sfx_tagger.repair import _apply_repairs
from sfx_tagger.schema import ensure_schema_v2, pin_plan_assets, relink_asset, verify_pinned_assets
from sfx_tagger.studio import generate_review_studio


def _write_wav(path: Path, samples: np.ndarray, sr: int = 48000) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_no_pops_excludes_pop_but_keeps_subtle_click(monkeypatch) -> None:
    monkeypatch.setattr(planner, "probe_video_duration", lambda _: 4.0)
    idx = {
        "items": [
            {"path": "/fx/Pop_Soft_Slow.wav", "filename": "Pop_Soft_Slow.wav", "category": "ui_pop",
             "duration_sec": 0.14, "active_duration_sec": 0.14, "peak_db": -3.0, "audio_id": "pop1"},
            {"path": "/fx/Button_Click_Subtle.wav", "filename": "Button_Click_Subtle.wav", "category": "ui_pop",
             "duration_sec": 0.10, "active_duration_sec": 0.10, "peak_db": -4.0, "audio_id": "clk1"},
            {"path": "/fx/Whoosh_Clean.wav", "filename": "Whoosh_Clean.wav", "category": "whoosh",
             "duration_sec": 0.25, "active_duration_sec": 0.25, "peak_db": -2.0, "audio_id": "wh1"},
        ]
    }
    plan = planner.build_layered_plan(
        Path("v.mp4"), idx, cues=[{"time_ms": 1000, "type": "pip_in"}],
        brief_policy=parse_brief("soft podcast, no pops"),
    )
    names = [l["filename"] for l in plan["layers"]]
    assert "Pop_Soft_Slow.wav" not in names
    assert "Button_Click_Subtle.wav" in names


def test_procedural_make_determinism_and_exclusions(tmp_path: Path) -> None:
    out1 = tmp_path / "w1.wav"
    out2 = tmp_path / "w2.wav"
    r1 = make_sound("soft cinematic whoosh", out1, duration_sec=0.5, seed=42, direction="right", engine="procedural")
    r2 = make_sound("soft cinematic whoosh", out2, duration_sec=0.5, seed=42, direction="right", engine="procedural")
    assert r1["engine_used"] == "procedural"
    assert out1.read_bytes() == out2.read_bytes()
    assert r1["outputs"][0]["content_sha256"] == r2["outputs"][0]["content_sha256"]

    with pytest.raises(ValueError, match="contradicts"):
        make_sound("soft pop, no pops", tmp_path / "bad.wav", engine="procedural")


def test_earshot_adapter_degrades_cleanly() -> None:
    adapter = EarshotAdapter()
    adapter.binary = None
    assert adapter.is_available() is False
    ok, err = adapter.generate("whoosh", Path("/tmp/unused.wav"))
    assert ok is False and err == "earshot_not_installed"


def test_schema_v2_migration_pinning_and_relink(tmp_path: Path) -> None:
    fx = tmp_path / "a.wav"
    fx2 = tmp_path / "b.wav"
    _write_wav(fx, np.zeros(1000, dtype=np.float32))
    _write_wav(fx2, np.ones(1000, dtype=np.float32) * 0.1)

    legacy = {"video": str(fx), "duration_sec": 1.0, "style": "cinematic", "layers": [{"path": str(fx), "role": "motion", "beat_ms": 200}]}
    v2 = ensure_schema_v2(legacy)
    assert v2["schema_version"] == 2
    assert v2["layers"][0]["layer_id"]
    pin_plan_assets(v2)
    missing, changed = verify_pinned_assets(v2)
    assert not missing and not changed

    assert relink_asset(v2, str(fx), fx2) == 2
    assert v2["layers"][0]["path"] == str(fx2.resolve())


@pytest.mark.parametrize("fps", [24, 30, 60])
def test_qa_fails_on_two_frame_drift_at_all_fps(tmp_path: Path, fps: int) -> None:
    video = tmp_path / f"v_{fps}.mp4"
    stems = tmp_path / f"stems_{fps}"
    stems.mkdir()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=s=64x64:d=2:r={fps}",
         "-f", "lavfi", "-i", "sine=f=440:d=2:r=48000", str(video)],
        check=True,
    )
    sr = 48000
    drift_sec = 2.0 / fps
    sig = np.zeros(sr * 2, dtype=np.float32)
    start_idx = int((1.0 + drift_sec) * sr)
    t = np.linspace(0, 0.2, int(sr * 0.2), endpoint=False)
    sig[start_idx : start_idx + len(t)] = 0.7 * np.sin(2 * np.pi * 800 * t)
    _write_wav(stems / "stem_action.wav", sig, sr)

    plan = {"duration_sec": 2.0, "layers": [{"layer_id": "ly1", "role": "action", "beat_ms": 1000, "start_ms": 1000}]}
    report = measure_media_qa(video, plan=plan, role_stems_dir=stems, strict=True)
    assert report["passed"] is False
    assert len(report["sync_failures"]) == 1


@pytest.mark.parametrize(
    ("second_onset_ms", "second_status"),
    [(1000, "pass"), (1067, "fail"), (None, "unknown")],
)
def test_qa_matches_distinct_onsets_for_same_role(
    tmp_path: Path, second_onset_ms: int | None, second_status: str
) -> None:
    video = tmp_path / "video.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=2:r=30",
         "-f", "lavfi", "-i", "sine=f=440:d=2:r=48000", str(video)],
        check=True,
    )
    samples = np.zeros(96000, dtype=np.float32)
    pulse = 0.5 * np.cos(2 * np.pi * 800 * np.arange(2400) / 48000)
    for onset_ms in (800, second_onset_ms):
        if onset_ms is not None:
            start = onset_ms * 48
            samples[start : start + len(pulse)] = pulse
    _write_wav(tmp_path / "stem_action.wav", samples)
    plan = {
        "duration_sec": 2.0,
        "layers": [
            {"layer_id": "first", "role": "action", "start_ms": 800},
            {"layer_id": "second", "role": "action", "start_ms": 1000},
        ],
    }

    report = measure_media_qa(video, plan=plan, role_stems_dir=tmp_path, strict=True)
    first, second = report["sync_checks"]
    assert (first["measured_start_ms"], first["status"]) == (800, "pass")
    assert (second["measured_start_ms"], second["status"]) == (second_onset_ms, second_status)
    assert report["passed"] is (second_status == "pass")


def test_qa_strict_fails_on_unknown_anchors(tmp_path: Path) -> None:
    video = tmp_path / "plain.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=1:r=30",
         "-f", "lavfi", "-i", "sine=f=440:d=1:r=48000", str(video)],
        check=True,
    )
    plan = {"duration_sec": 1.0, "layers": [{"layer_id": "ly1", "role": "action", "beat_ms": 500, "start_ms": 500}]}
    report = measure_media_qa(video, plan=plan, strict=True)
    assert report["passed"] is False
    assert report["counts"]["unknown"] == 1


def test_reference_profile_and_preferences(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    sig = np.zeros_like(t)
    for ts in (0.3, 0.9, 1.5):
        s = int(ts * sr)
        sig[s : s + 1600] = 0.8 * np.sin(2 * np.pi * 400 * t[:1600])
    ref = tmp_path / "ref.wav"
    _write_wav(ref, sig, sr)
    prof = extract_reference_profile(ref)
    assert prof["estimated_events"] >= 2
    assert prof["confidence"] in {"high", "medium", "low"}

    pf = tmp_path / "prefs.json"
    record_preference(pf, "id_a", "accept")
    record_preference(pf, "id_b", "reject")
    prefs = load_preferences(pf)
    assert preference_adjustment(prefs, "id_a") < 0
    assert preference_adjustment(prefs, "id_b") > 0
    set_preferences_enabled(pf, False)
    assert preference_adjustment(load_preferences(pf), "id_b") == 0.0


def test_studio_escapes_malicious_filenames(tmp_path: Path) -> None:
    plan = {
        "style": "cinematic",
        "duration_sec": 2.0,
        "layers": [
            {
                "layer_id": "ly1",
                "role": "motion",
                "beat_ms": 500,
                "filename": "<script>alert(1)</script>.wav",
                "reason": "<b>unsafe</b>",
                "alternatives": [],
            }
        ],
    }
    html_path = generate_review_studio(plan, tmp_path / "review.html")
    content = html_path.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in content
    assert "\\u003cscript\\u003e" in content


def test_mcp_root_jail_blocks_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="outside scoped root"):
        handle_call(tmp_path, "sfx_search", {"index": "../../etc/passwd"})


def test_repair_respects_locks_and_attenuates_unlocked() -> None:
    plan = {
        "layers": [
            {"layer_id": "l1", "locked": True, "gain_db": 0.0, "volume": 1.0, "path": "/a.wav"},
            {"layer_id": "l2", "locked": False, "gain_db": 0.0, "volume": 1.0, "path": "/b.wav"},
        ]
    }
    qa = {"true_peak_dbtp": 0.5, "sync_failures": [], "mono_correlation": 0.9}
    repaired, changes = _apply_repairs(plan, qa, ceiling_dbtp=-1.0)
    assert repaired["layers"][0]["gain_db"] == 0.0
    assert repaired["layers"][1]["gain_db"] < 0.0
    assert any("attenuate:l2" in c for c in changes)


def test_doctor_checks_ffmpeg_filters() -> None:
    info = run_doctor()
    assert info["ready"] is True
    assert info["ffmpeg_filters_ok"] is True
    assert info["missing_ffmpeg_filters"] == []


def test_professional_keeps_cinematic_with_speech_protection() -> None:
    policy = parse_brief("professional, keep speech clear, no pops")
    assert policy.style == "cinematic"
    assert policy.speech_protection is True
    assert "pop" in policy.excluded_tokens


def test_dynamic_constant_power_pan_sweep_pcm(tmp_path: Path) -> None:
    sr = 48000
    t = np.linspace(0, 0.6, int(sr * 0.6), endpoint=False)
    sig = 0.35 * np.sin(2 * np.pi * 500 * t).astype(np.float32)
    fx = tmp_path / "sweep_src.wav"
    _write_wav(fx, sig, sr)

    def _render_and_measure(p_start: float, p_end: float, name: str):
        plan = {
            "duration_sec": 0.6,
            "layers": [{
                "layer_id": f"ly_{name}",
                "role": "motion",
                "beat_ms": 300,
                "start_ms": 0,
                "trim_start_ms": 0,
                "trim_end_ms": 600,
                "volume": 1.0,
                "rate": 1.0,
                "pan": 0.0,
                "pan_start": p_start,
                "pan_end": p_end,
                "path": str(fx),
            }],
        }
        stems_dir = tmp_path / name
        planner.render_role_stems(plan, stems_dir)
        raw = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", str(stems_dir / "stem_motion.wav"), "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"]
        )
        stereo = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
        s = stereo[:4800]
        e = stereo[-4800:]
        corr = float(np.corrcoef(stereo[:, 0], stereo[:, 1])[0, 1])
        return (
            float(np.sqrt(np.mean(s[:, 0] ** 2))),
            float(np.sqrt(np.mean(s[:, 1] ** 2))),
            float(np.sqrt(np.mean(e[:, 0] ** 2))),
            float(np.sqrt(np.mean(e[:, 1] ** 2))),
            corr,
        )

    l_s, r_s, l_e, r_e, corr_lr = _render_and_measure(-0.85, 0.85, "l2r")
    assert l_s > r_s * 2.5
    assert r_e > l_e * 2.5
    assert 0.0 < corr_lr < 0.99

    l_s2, r_s2, l_e2, r_e2, corr_rl = _render_and_measure(0.85, -0.85, "r2l")
    assert r_s2 > l_s2 * 2.5
    assert l_e2 > r_e2 * 2.5
    assert 0.0 < corr_rl < 0.99


def test_detect_motion_direction_synthetic_boxes(tmp_path: Path) -> None:
    def _make_box_video(expr_x: str, out: Path) -> Path:
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=160x90:d=1.0:r=24",
                "-f", "lavfi", "-i", "color=c=white:s=20x20:d=1.0:r=24",
                "-filter_complex", f"[0:v][1:v]overlay=x='{expr_x}':y=35:shortest=1",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out),
            ],
            check=True,
        )
        return out

    v_right = _make_box_video("10+120*t", tmp_path / "right.mp4")
    v_left = _make_box_video("130-120*t", tmp_path / "left.mp4")
    v_static = _make_box_video("70", tmp_path / "static.mp4")

    assert planner.detect_motion_direction(v_right, 0, 1000) == "right"
    assert planner.detect_motion_direction(v_left, 0, 1000) == "left"
    assert planner.detect_motion_direction(v_static, 0, 1000) == "center"


def test_core_roles_centered_and_pre_drop_breath(monkeypatch) -> None:
    monkeypatch.setattr(planner, "probe_video_duration", lambda _: 4.0)
    idx = {
        "items": [
            {"path": "/fx/Impact_Sub_Bass.wav", "filename": "Impact_Sub_Bass.wav", "category": "impact",
             "duration_sec": 0.6, "active_duration_sec": 0.6, "peak_db": -2.0, "audio_id": "imp1"},
            {"path": "/fx/Whoosh_Clean.wav", "filename": "Whoosh_Clean.wav", "category": "whoosh",
             "duration_sec": 0.45, "active_duration_sec": 0.45, "peak_db": -3.0, "active_peak_offset_ms": 220, "audio_id": "wh1"},
            {"path": "/fx/Riser_Smooth.wav", "filename": "Riser_Smooth.wav", "category": "riser",
             "duration_sec": 0.8, "active_duration_sec": 0.8, "peak_db": -4.0, "active_peak_offset_ms": 700, "audio_id": "rs1"},
            {"path": "/fx/Body_Low.wav", "filename": "Body_Low.wav", "category": "impact",
             "duration_sec": 0.4, "active_duration_sec": 0.4, "peak_db": -3.0, "spectral_centroid_hz": 200, "audio_id": "bd1"},
        ]
    }
    plan = planner.build_layered_plan(
        Path("fake.mp4"),
        idx,
        cues=[{"time_ms": 2000, "type": "reveal", "direction": "right", "layers": 4}],
    )
    by_role = {l["role"]: l for l in plan["layers"]}
    assert by_role["action"]["pan_start"] == 0.0 and by_role["action"]["pan_end"] == 0.0
    assert by_role["body"]["pan_start"] == 0.0 and by_role["body"]["pan_end"] == 0.0
    assert by_role["motion"]["pan_start"] < 0 < by_role["motion"]["pan_end"]
    assert by_role["lead"]["pan_start"] < 0 < by_role["lead"]["pan_end"]
    assert by_role["lead"]["pre_drop_breath_ms"] == 30
    hero_ms = by_role["action"]["anchor_ms"]
    lead_end = by_role["lead"]["start_ms"] + (by_role["lead"]["trim_end_ms"] - by_role["lead"]["trim_start_ms"])
    assert lead_end <= hero_ms - 30


@pytest.mark.parametrize("late_ms", [0, 67])
def test_qa_respects_quiet_attack_and_actual_drift(tmp_path, late_ms):
    samples = np.zeros(24000, dtype=np.float32)
    samples[3600:] = np.random.default_rng(2).normal(0, 0.06, 20400)
    path = tmp_path / "air.wav"
    _write_wav(path, samples)
    layer = dict(role="motion", path=str(path), start_ms=500, trim_start_ms=0,
                 trim_end_ms=500, volume=0.5, layer_id="move")
    plan = dict(duration_sec=2, layers=[layer])
    stem = planner.render_role_stems(dict(plan, layers=[dict(layer, start_ms=500 + late_ms)]), tmp_path)[0]
    report = measure_media_qa(stem, plan, role_stems_dir=tmp_path, strict=True)
    assert report["sync_checks"][0]["drift_ms"] == late_ms
    assert report["passed"] == (late_ms == 0)


def test_generic_motion_rejects_unrelated_foley(monkeypatch):
    monkeypatch.setattr(planner, "probe_video_duration", lambda _: 4.0)
    names = ["Paper_Page_Turn", "radio", "Clean_Whoosh", "Message"]
    items = [dict(path=name, filename=name, category="whoosh", duration_sec=0.4) for name in names]
    plan = planner.build_layered_plan(Path("clip"), {"items": items}, cues=[dict(type="pip_move", time_ms=1000)])
    assert [x["filename"] for x in plan["layers"][0]["alternatives"]] == ["Clean_Whoosh"]


def test_reference_and_opt_in_preferences_affect_choice(monkeypatch):
    monkeypatch.setattr(planner, "probe_video_duration", lambda _: 4.0)
    items = [dict(path=name, filename=name, audio_id=name, category="whoosh",
                  spectral_centroid_hz=hz, duration_sec=0.4) for name, hz in [("a", 500), ("b", 4000)]]

    def choose(**options):
        plan = planner.build_layered_plan(Path("clip"), {"items": items},
                                          cues=[dict(type="pip_move", time_ms=1000)], **options)
        return plan["layers"][0]["filename"]

    assert choose() == "a"
    assert choose(preferences={"approved": ["b"]}) == "b"
    assert choose(reference={"spectral_centroid_hz": 4000}) == "b"


def test_same_asset_repeated_in_overlapping_qa_windows(tmp_path):
    source = tmp_path / "click.wav"
    _write_wav(source, np.random.default_rng(3).normal(0, 0.1, 2400))
    layers = [dict(role="tap", path=str(source), start_ms=ms, trim_start_ms=0,
                   trim_end_ms=50, volume=0.5, layer_id=str(ms)) for ms in (800, 1000)]
    plan = dict(duration_sec=2, layers=layers)
    stem = planner.render_role_stems(plan, tmp_path)[0]
    report = measure_media_qa(stem, plan, role_stems_dir=tmp_path, strict=True)
    assert [x["measured_start_ms"] for x in report["sync_checks"]] == [800, 1000]


@pytest.mark.parametrize("engine", ["procedural", "hybrid"])
def test_generated_plan_uses_seed_and_honors_brief(tmp_path, monkeypatch, engine):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(planner, "probe_video_duration", lambda _: 3.0)
    _write_wav(Path("input.wav"), np.zeros(144000))
    Path("cues.json").write_text('[{"type":"reveal","time_ms":1200,"direction":"right"}]')
    paths = []
    for seed in (11, 12):
        assert main(["plan", "input.wav", "--engine", engine, "--seed", str(seed),
                     "--brief", "cinematic, no pops", "--cues", "cues.json"]) == 0
        layers = json.loads(Path("mix_plan.json").read_text())["layers"]
        assert len(layers) == 4
        assert all(l["source_provider"] == "procedural" and "pop" not in l["filename"] for l in layers)
        paths.append(Path(layers[0]["path"]))
    assert paths[0].read_bytes() != paths[1].read_bytes()
