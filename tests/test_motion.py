import json
import subprocess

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
    from pathlib import Path
    video = Path("video.mp4")
    assert not planner.build_layered_plan(video, {"items": items})["layers"]
    cues = [{"time_ms": t, "type": "pip_out", "layers": n}
            for t, n in [(100, 3), (1500, 4), (3000, 5)]]
    result = planner.build_layered_plan(video, {"items": items}, cues=cues)
    for cue in cues:
        stack = [l for l in result["layers"] if l["beat_ms"] == cue["time_ms"]]
        assert len({int(l["path"]) % 5 for l in stack}) == len(stack) == cue["layers"]
        for layer in stack:
            assert layer["start_ms"] + 450 - layer["trim_start_ms"] == layer["peak_ms"]
            assert layer["start_ms"] + layer["trim_end_ms"] - layer["trim_start_ms"] <= cue["time_ms"]


@pytest.mark.parametrize("with_voice", [False, True])
def test_render_retains_source_and_duration(tmp_path, with_voice):
    video = tmp_path / "source.mp4"
    output = tmp_path / "mix.mp4"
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
                 "-o", str(tmp_path / "plan.json")]) == 0
    pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(output), "-ac", "1",
                                   "-ar", "16000", "-f", "f32le", "-"])
    samples = np.frombuffer(pcm, dtype="<f4")
    assert abs(len(samples) - 32000) < 500
    assert np.max(abs(samples[6000:11000])) > 0.001
    assert bool(np.std(samples[24000:30000]) > 0.01) == with_voice
