"""Compare timed mono proxies of shortlisted takes before pinning the plan."""

import subprocess
from functools import lru_cache

import numpy as np

from .director import speech
from .planner import _apply_pre_drop_contrast
from .project import swap_take


@lru_cache(maxsize=96)
def decode(path, start, end):
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            str(start / 1000),
            "-i",
            path,
            "-t",
            str((end - start) / 1000),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "-",
        ]
    )
    return np.frombuffer(raw, dtype="<f4")


def preview(take):
    wave = (
        decode(take["path"], take["trim_start_ms"], take["trim_end_ms"])
        * take["volume"]
    )
    if not wave.size:
        raise ValueError("Empty Director preview")
    bins = np.abs(np.fft.rfft(wave)) ** 2
    spectrum = np.histogram(
        np.fft.rfftfreq(len(wave), 1 / 16000),
        bins=[0, 80, 180, 350, 700, 1400, 2800, 5600, 8001],
        weights=bins,
    )[0]
    spectrum = np.sqrt(spectrum / max(1e-15, spectrum.sum()))
    return (
        take.get("audio_id") or take["path"],
        take["start_ms"] * 16,
        wave,
        spectrum,
        take["element_id"],
        take["category"],
    )


def collision(a, b):
    _, i, x, s, *_ = a
    _, j, y, t, *_ = b
    start = max(i, j)
    n = min(i + len(x), j + len(y)) - start
    if n <= 0:
        return 0
    x = x[start - i : start - i + n]
    y = y[start - j : start - j + n]
    peak = np.max(np.abs(x + y))
    energy = float(x @ x + y @ y)
    cancellation = energy > 0 and float((x + y) @ (x + y)) < energy * 0.45
    return float(
        max(0, peak - 0.86) * 15
        + 2 * cancellation
        + max(0, s @ t - 0.83) * 6 * min(1, n / 1600)
    )


def optimize(plan, audio, report, items):
    from .index import _cosine

    decode.cache_clear()
    embeddings = {
        i.get("audio_id") or i["path"]: i["embedding"]
        for i in items
        if i.get("embedding")
    }
    report["embedded_assets"] = len(embeddings)
    # Each path carries recent sounds plus decisions across the entire edit.
    beam = [(0, [], [])]
    for layer in plan["layers"]:
        options = [preview(t) for t in layer["alternatives"]]
        expanded = []
        for cost, history, choices in beam:
            for k, p in enumerate(options):
                key, _start, _wave, spec, element, category = p
                if any(key == q[0] and ev == layer["event_id"] for ev, q in history):
                    continue
                penalty = (
                    layer["alternatives"][k]["fit_score"]
                    - layer["alternatives"][0]["fit_score"]
                )
                if report["device"] == "phone":
                    penalty += float(spec[:2] @ spec[:2]) * 1.5
                for age, (ev, q) in enumerate(reversed(history), 1):
                    if key == q[0]:
                        penalty += 4 / age
                    elif (
                        key in embeddings
                        and q[0] in embeddings
                        and _cosine(embeddings[key], embeddings[q[0]]) > 0.93
                    ):
                        penalty += 1.2 / age
                    elif category == q[5] and spec @ q[3] > 0.985:
                        penalty += 0.7 / age
                    if element == q[4] and ev != layer["event_id"] and category != q[5]:
                        penalty += 0.3
                    penalty += collision(p, q)
                expanded.append(
                    (
                        cost + penalty,
                        history[-11:] + [(layer["event_id"], p)],
                        choices + [k + 1],
                    )
                )
            if report["mode"] != "manual" and any(
                ev == layer["event_id"] for ev, q in history
            ):
                expanded.append((cost + 0.85, history, choices + [0]))
        # The original planner assignment always has distinct takes within each event.
        if not expanded:
            plan["warnings"].append(
                "Director retained original takes to avoid duplicate layers"
            )
            return
        beam = sorted(expanded, key=lambda state: state[0])[:12]
    report["decisions"] = []
    kept = []
    for layer, k in zip(plan["layers"], beam[0][2]):
        voice = speech(audio, layer["beat_ms"])
        report["decisions"].append(
            {
                "layer": layer["layer_id"],
                "take": k,
                "voice": voice,
                "compared": len(layer["alternatives"]),
                "reason": "masking or repetition"
                if not k
                else "fit, spectral overlap and recent usage",
            }
        )
        if not k:
            continue
        swap_take(plan, layer["layer_id"], None, k)
        if voice and report["mode"] != "manual":
            for t in [layer] + layer["alternatives"]:
                t["gain_db"] -= 5
                t["volume"] *= 10 ** (-5 / 20)
        kept.append(layer)
    plan["layers"] = kept
    plan["layer_count"] = len(kept)
    ids = {t["layer_id"] for t in kept}
    for row in plan["coverage"]:
        row["chosen_layers"] = [i for i in row["chosen_layers"] if i in ids]
    _apply_pre_drop_contrast(kept)
