import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sfx_tagger import planner
from sfx_tagger.cli import main


def test_cue_limits_and_deduplication(monkeypatch):
    monkeypatch.setattr(planner, "probe_video_duration", lambda _: 5)
    monkeypatch.setattr(planner, "detect_scene_cuts", lambda _: [])
    items = [{"path": str(i), "audio_id": str(i % 5), "category": "whoosh",
              "duration_sec": 1, "active_start_ms": 50, "active_peak_offset_ms": 400}
             for i in range(8)]
    video = Path("video.mp4")
    assert not planner.build_layered_plan(video, {"items": items})["layers"]
    cues = [{"time_ms": t, "type": "pip_out", "layers": n}
            for t, n in [(100, 3), (1500, 4), (3000, 5)]]
    result = planner.build_layered_plan(video, {"items": items}, cues=cues)
    for cue in cues:
        stack = [l for l in result["layers"] if l["beat_ms"] == cue["time_ms"]]
        assert len({int(l["path"]) % 5 for l in stack}) == len(stack) == 2
        for layer in stack:
            assert layer["start_ms"] + 450 - layer["trim_start_ms"] == layer["peak_ms"]
            assert layer["start_ms"] + layer["trim_end_ms"] - layer["trim_start_ms"] <= cue["time_ms"]
    assert len(result["warnings"]) == 6


def test_podcast_prioritizes_editorial_fit_and_limits_preroll(monkeypatch):
    monkeypatch.setattr(planner, "probe_video_duration", lambda _: 5)
    items = [
        ("Zoom_Scope_Lock.wav", "whoosh", 0.38),
        ("Zoom_Clean.wav", "whoosh", 0.36),
        ("Impact_Sub_Bass.wav", "whoosh", 0.28),
        ("Riser_High_Whine.wav", "riser", 0.65),
        ("Riser_Smooth.wav", "riser", 0.65),
    ]
    index = {"items": [{"path": name, "category": family, "duration_sec": duration,
                        "peak_offset_ms": 200} for name, family, duration in items]}
    cues = [{"time_ms": 600, "start_ms": 475, "type": "zoom"},
            {"time_ms": 2500, "type": "reveal"}]
    result = planner.build_layered_plan(Path("video.mp4"), index, style="podcast", cues=cues)
    zoom = [layer for layer in result["layers"] if layer["event"] == "zoom"]
    assert [layer["filename"] for layer in zoom] == ["Zoom_Clean.wav", "Impact_Sub_Bass.wav"]
    assert all(layer["start_ms"] >= 475 for layer in zoom)
    assert "Riser_Smooth.wav" in {layer["filename"] for layer in result["layers"]}
    assert "Riser_High_Whine.wav" not in {layer["filename"] for layer in result["layers"]}


@pytest.mark.parametrize("with_voice", [False, True])
def test_render_retains_source_and_duration(tmp_path, with_voice):
    video = tmp_path / "source.mp4"
    output = tmp_path / "mix.mp4"
    replay = tmp_path / "replay.mp4"
    stem = tmp_path / "effects.wav"
    fx = tmp_path / "effects"
    fx.mkdir()
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=2"]
    if with_voice:
        command.extend(["-f", "lavfi", "-i", "sine=frequency=440:duration=2"])
    subprocess.run([*command, str(video)], check=True)
    for hz in (900, 1700, 3000):
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        f"sine=frequency={hz}:duration=0.15", str(fx / f"{hz}.wav")], check=True)
    index = tmp_path / "index.json"
    cues = tmp_path / "events.json"
    cues.write_text(json.dumps([{"type": "pip_in", "time_ms": 500}]))
    assert main(["scan", str(fx), "-o", str(index)]) == 0
    assert main(["plan", str(video), "-i", str(index), "--cues", str(cues), "--style",
                 "podcast", "--include-synthetic", "--layers", "3", "--render", str(output),
                 "--sfx-stem", str(stem),
                 "-o", str(tmp_path / "plan.json")]) == 0
    assert main(["render", str(tmp_path / "plan.json"), "-o", str(replay)]) == 0
    assert output.read_bytes() == replay.read_bytes()
    pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(output), "-ac", "1",
                                   "-ar", "16000", "-f", "f32le", "-"])
    samples = np.frombuffer(pcm, dtype="<f4")
    assert abs(len(samples) - 32000) < 500
    assert np.max(abs(samples[6000:11000])) > 0.001
    assert bool(np.std(samples[24000:30000]) > 0.01) == with_voice
    info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(stem)]))
    audio = info["streams"][0]
    assert (audio["codec_name"], audio["sample_rate"], audio["channels"], float(audio["duration"])) == (
        "pcm_s24le", "48000", 2, 2.0,
    )


def test_trimmed_effect_starts_at_timeline_delay(tmp_path):
    video = tmp_path / "source.mp4"
    effect = tmp_path / "source.wav"
    stem = tmp_path / "stem.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=2", str(video)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=0.5:r=48000", str(effect)], check=True)
    plan = {"video": str(video), "duration_sec": 2, "layers": [
        {"role": "motion", "path": str(effect), "trim_start_ms": 150, "trim_end_ms": 350,
         "start_ms": 600, "volume": 1},
    ]}
    planner.render_plan(plan, tmp_path / "mix.mp4", stem)
    pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(stem), "-c:a", "pcm_f32le", "-f", "f32le", "-"])
    samples = np.frombuffer(pcm, dtype="<f4").reshape(-1, 2)
    assert len(samples) == 96000
    active = np.flatnonzero(np.max(abs(samples), axis=1) > 0.001)
    assert 28800 <= active[0] < 28900
    assert 38300 <= active[-1] < 38400
