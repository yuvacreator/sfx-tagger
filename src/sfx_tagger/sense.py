"""Local Apple Vision, optical flow, existing soundtrack and offline dialogue."""

import base64
import json
import subprocess

import cv2 as cv
import numpy as np

from sfx_tagger.vad import detect_speech_segments

from .motion import motion, summarize, track_frames


def inspect_frames(video, helper):
    cap = cv.VideoCapture(str(video))
    fps = cap.get(cv.CAP_PROP_FPS) or 30
    frames, scenes = [], []
    prev = None
    last = -1
    next_scene = 0
    worker = helper and subprocess.Popen(
        helper, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ms = round(cap.get(cv.CAP_PROP_POS_MSEC))
            if ms <= last:
                ms = last + round(1000 / fps)
            h, w = frame.shape[:2]
            scale = min(1.0, 384 / max(h, w))
            gray = cv.cvtColor(
                cv.resize(
                    frame,
                    (round(w * scale), round(h * scale)),
                    interpolation=cv.INTER_AREA,
                ),
                cv.COLOR_BGR2GRAY,
            )
            cut = False
            objects, camera = [], None
            if prev is not None:
                diff = cv.absdiff(prev, gray)
                cut = bool(diff.mean() > 45 and np.mean(diff > 32) > 0.56)
                if not cut:
                    objects, camera = motion(prev, gray, ms - last)
            frames.append({"ms": ms, "objects": objects, "camera": camera, "cut": cut})
            if cut:
                next_scene = ms + 170
            if worker and ms >= next_scene:
                ratio = min(1.0, 960 / max(h, w))
                thumb = cv.resize(
                    frame,
                    (round(w * ratio), round(h * ratio)),
                    interpolation=cv.INTER_AREA,
                )
                jpeg = cv.imencode(".jpg", thumb)[1]
                worker.stdin.write(base64.b64encode(jpeg) + b"\n")
                worker.stdin.flush()
                line = worker.stdout.readline()
                if not line:
                    raise RuntimeError(
                        "Apple Vision stopped. Check Swift or use --motion-only."
                    )
                record = json.loads(line)
                if len(record.get("failed", [])) == 4:
                    raise RuntimeError(
                        "macOS Vision requests failed. Check access to local Vision services."
                    )
                scenes.append(dict(record, ms=ms))
                next_scene = ms + 600
            prev, last = gray, ms
    finally:
        cap.release()
        if worker:
            worker.stdin.close()
        if worker:
            worker.wait()
    if not frames:
        raise ValueError("No decodable video frames")
    tracks = [summarize(track) for track in track_frames(frames)]
    cameras = [
        dict(frame["camera"], ms=frame["ms"]) for frame in frames if frame["camera"]
    ]
    return {
        "fps": fps,
        "frames": len(frames),
        "duration_ms": last + round(1000 / fps),
        "cuts": [f["ms"] for f in frames if f["cut"]],
        "tracks": tracks,
        "cameras": cameras,
        "scenes": scenes,
    }


def sound_context(video, weights):
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(video),
        ]
    )
    if not probe.strip():
        return {
            "segments": [],
            "speech_ratio": 0,
            "transients": [],
            "transcript": [],
            "has_audio": False,
        }
    result = detect_speech_segments(video)
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video),
            "-map",
            "0:a:0",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "f32le",
            "-",
        ]
    )
    values = np.frombuffer(raw, dtype="<f4")
    blocks = values[: len(values) // 320 * 320].reshape(-1, 320)
    levels = np.sqrt(np.mean(blocks**2, axis=1))
    attacks = np.where((levels[1:] > levels[:-1] * 3.5) & (levels[1:] > 0.035))[0] + 1
    result.update(has_audio=True, transients=(attacks * 20).tolist(), transcript=[])
    if weights:
        if not weights.is_file():
            raise FileNotFoundError("Provide a local Whisper checkpoint")
        import whisper

        model = whisper.load_model(str(weights.resolve()), device="cpu")
        words = model.transcribe(values.copy(), fp16=False, verbose=None, temperature=0)
        result["transcript"] = [
            {
                "start_ms": round(s["start"] * 1000),
                "end_ms": round(s["end"] * 1000),
                "text": s["text"].strip(),
            }
            for s in words["segments"]
            if s["no_speech_prob"] < 0.6
        ]
    return result
