"""Hybrid SFX provider interface: library, local CPU procedural synthesis, and optional Earshot adapter."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .analyzer import SFXAnalysis, analyze_file
from .brief import BriefPolicy, parse_brief

SR_SYNTH = 48000


def _write_stereo_wav(path: Path, left: np.ndarray, right: np.ndarray, sr: int = SR_SYNTH) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    stereo = np.stack([left, right], axis=1).astype(np.float32)
    peak = float(np.max(np.abs(stereo)))
    if peak > 0.92:
        stereo *= 0.89 / peak
    pcm = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bandpass(noise: np.ndarray, low_hz: float, high_hz: float, sr: int = SR_SYNTH) -> np.ndarray:
    freqs = np.fft.rfftfreq(len(noise), d=1.0 / sr)
    spec = np.fft.rfft(noise)
    # Smooth cosine-tapered bandpass prevents harsh ringing artifacts.
    low_t = np.clip((freqs - low_hz * 0.65) / max(1.0, low_hz * 0.35), 0.0, 1.0)
    high_t = np.clip((high_hz * 1.35 - freqs) / max(1.0, high_hz * 0.35), 0.0, 1.0)
    mask = (0.5 - 0.5 * np.cos(np.pi * low_t)) * (0.5 - 0.5 * np.cos(np.pi * high_t))
    return np.fft.irfft(spec * mask, n=len(noise)).astype(np.float32)


def synthesize_procedural_sfx(
    kind: str,
    duration_sec: float,
    output_path: Path,
    intensity: float = 0.7,
    seed: int = 42,
    direction: str = "center",
    policy: Optional[BriefPolicy] = None,
) -> Dict:
    """Original CPU-only NumPy stereo SFX synthesis (zero APIs, zero downloads, MIT-clean)."""
    if policy and kind in set(policy.excluded_categories):
        raise ValueError(f"Category '{kind}' is excluded by brief policy: {policy.excluded_categories}")
    if policy and kind == "ui_pop" and "pop" in set(policy.excluded_tokens):
        raise ValueError("Procedural pop synthesis blocked by explicit 'no pops' exclusion.")

    dur = max(0.08, min(10.0, float(duration_sec)))
    inten = max(0.1, min(1.0, float(intensity)))
    rng = np.random.default_rng(int(seed))
    n = max(128, int(round(dur * SR_SYNTH)))
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)

    if kind == "whoosh":
        env = (np.sin(np.pi * t / dur) ** 2.1).astype(np.float32)
        n_l = _bandpass(rng.normal(0.0, 1.0, n), 280.0, 3200.0 + 1800.0 * inten)
        n_r = _bandpass(rng.normal(0.0, 1.0, n), 300.0, 3400.0 + 1800.0 * inten)
        body = np.sin(2.0 * np.pi * np.cumsum(np.linspace(110.0, 290.0, n)) / SR_SYNTH) * 0.22
        left = (n_l * 0.75 + body) * env * inten
        right = (n_r * 0.75 + body) * env * inten
        if direction == "right":
            pan_curve = np.linspace(0.35, 1.0, n, dtype=np.float32)
            left *= (1.35 - pan_curve)
            right *= pan_curve
        elif direction == "left":
            pan_curve = np.linspace(1.0, 0.35, n, dtype=np.float32)
            left *= pan_curve
            right *= (1.35 - pan_curve)
    elif kind == "riser":
        env = ((t / dur) ** 2.3).astype(np.float32)
        freq_curve = np.geomspace(85.0, 920.0 + 400.0 * inten, n)
        tone = np.sin(2.0 * np.pi * np.cumsum(freq_curve) / SR_SYNTH) * 0.45
        air_l = _bandpass(rng.normal(0.0, 1.0, n), 500.0, 6500.0) * 0.55
        air_r = _bandpass(rng.normal(0.0, 1.0, n), 520.0, 6800.0) * 0.55
        fade_end = np.minimum(1.0, (dur - t) / 0.03)
        left = (tone + air_l) * env * fade_end * inten
        right = (tone + air_r) * env * fade_end * inten
    elif kind == "impact":
        sub = np.sin(2.0 * np.pi * np.cumsum(np.geomspace(155.0, 38.0, n)) / SR_SYNTH) * np.exp(-t * 3.8)
        hit_l = _bandpass(rng.normal(0.0, 1.0, n), 90.0, 2600.0) * np.exp(-t * 9.5) * 0.65
        hit_r = _bandpass(rng.normal(0.0, 1.0, n), 95.0, 2700.0) * np.exp(-t * 9.5) * 0.65
        attack = np.minimum(1.0, t / 0.004)
        left = (sub * 0.85 + hit_l) * attack * inten
        right = (sub * 0.85 + hit_r) * attack * inten
    elif kind == "cut":
        sweep = np.sin(2.0 * np.pi * np.cumsum(np.geomspace(2800.0, 320.0, n)) / SR_SYNTH) * 0.4
        air_l = _bandpass(rng.normal(0.0, 1.0, n), 1400.0, 8200.0) * 0.65
        air_r = _bandpass(rng.normal(0.0, 1.0, n), 1450.0, 8400.0) * 0.65
        env = np.exp(-t * (6.0 / max(0.3, dur))) * np.minimum(1.0, t / 0.005)
        left = (sweep + air_l) * env * inten
        right = (sweep + air_r) * env * inten
    elif kind == "glitch":
        burst_l = _bandpass(rng.normal(0.0, 1.0, n), 1800.0, 9500.0)
        burst_r = _bandpass(rng.normal(0.0, 1.0, n), 1900.0, 9800.0)
        stutter = (np.sin(2.0 * np.pi * 22.0 * t) > -0.2).astype(np.float32)
        env = np.exp(-t * 7.5) * stutter
        left = burst_l * env * 0.7 * inten
        right = burst_r * env * 0.7 * inten
    elif kind == "ui_pop":
        tone = np.sin(2.0 * np.pi * np.cumsum(np.linspace(620.0, 1380.0, n)) / SR_SYNTH)
        click = _bandpass(rng.normal(0.0, 1.0, n), 1600.0, 5200.0) * np.exp(-t * 75.0) * 0.35
        env = np.exp(-t * 28.0) * np.minimum(1.0, t / 0.003)
        left = (tone * 0.75 + click) * env * inten
        right = (tone * 0.75 + click) * env * inten
    elif kind == "ambience":
        d = (
            0.45 * np.sin(2.0 * np.pi * 65.4 * t)
            + 0.28 * np.sin(2.0 * np.pi * 98.0 * t)
            + 0.14 * np.sin(2.0 * np.pi * 130.8 * t)
        )
        air_l = _bandpass(rng.normal(0.0, 1.0, n), 160.0, 820.0) * 0.25
        air_r = _bandpass(rng.normal(0.0, 1.0, n), 170.0, 860.0) * 0.25
        fade = np.minimum(1.0, t / 0.25) * np.minimum(1.0, (dur - t) / 0.35)
        left = (d * 0.35 + air_l) * fade * inten
        right = (d * 0.35 + air_r) * fade * inten
    else:
        raise ValueError(f"Unsupported procedural SFX kind: {kind}")

    digest = _write_stereo_wav(output_path, left, right, SR_SYNTH)
    analysis: SFXAnalysis = analyze_file(output_path)
    item = analysis.to_dict()
    item["source_provider"] = "procedural"
    item["content_sha256"] = digest
    item["category"] = kind
    item["seed"] = seed
    return item


def infer_kind_from_brief(brief: str) -> str:
    low = brief.lower()
    for word, kind in (
        ("riser", "riser"), ("swell", "riser"), ("buildup", "riser"), ("build-up", "riser"),
        ("impact", "impact"), ("boom", "impact"), ("slam", "impact"), ("hit", "impact"), ("thud", "impact"),
        ("cut", "cut"), ("slice", "cut"), ("snap", "cut"),
        ("glitch", "glitch"), ("zap", "glitch"), ("spark", "glitch"),
        ("ambien", "ambience"), ("drone", "ambience"), ("bed", "ambience"),
        ("click", "ui_pop"), ("button", "ui_pop"), ("tap", "ui_pop"), ("pop", "ui_pop"),
    ):
        if word in low:
            return kind
    return "whoosh"


class EarshotAdapter:
    """Safe, optional CLI adapter for Leonxlnx/earshot (MIT licensed, CPU synthesis).

    Never downloads weights automatically; degrades cleanly when Earshot is absent.
    """

    def __init__(self, timeout_sec: float = 30.0) -> None:
        self.binary = shutil.which("earshot")
        self.timeout_sec = timeout_sec

    def is_available(self) -> bool:
        return self.binary is not None

    def info(self) -> Dict:
        if not self.binary:
            return {"available": False, "engine": "earshot", "reason": "not_installed"}
        try:
            proc = subprocess.run(
                [self.binary, "--help"],
                capture_output=True,
                text=True,
                timeout=min(10.0, self.timeout_sec),
                check=False,
            )
            return {
                "available": proc.returncode == 0,
                "engine": "earshot",
                "binary": self.binary,
                "help_ok": proc.returncode == 0,
            }
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"available": False, "engine": "earshot", "reason": str(exc)}

    def generate(self, prompt: str, output_path: Path, duration_sec: float = 0.8) -> Tuple[bool, Optional[str]]:
        if not self.binary:
            return False, "earshot_not_installed"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [self.binary, "make", prompt, "-o", str(output_path), "--duration", f"{duration_sec:.2f}"]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_sec, check=False)
        except subprocess.TimeoutExpired:
            return False, "earshot_timeout"
        except OSError as exc:
            return False, str(exc)
        if proc.returncode != 0 or not output_path.is_file() or output_path.stat().st_size < 128:
            return False, (proc.stderr or "earshot_invalid_output").strip()
        try:
            analyze_file(output_path)
        except Exception as exc:
            return False, f"earshot_corrupt_wav:{exc}"
        return True, None


def make_sound(
    brief: str,
    output_path: Path,
    duration_sec: float = 0.7,
    intensity: float = 0.7,
    seed: int = 42,
    variations: int = 1,
    direction: str = "center",
    engine: str = "hybrid",
) -> Dict:
    """Standalone `sfx-tagger make` entrypoint returning generated files & engine used."""
    policy = parse_brief(brief)
    kind = infer_kind_from_brief(brief)
    if kind in set(policy.excluded_categories) or (kind == "ui_pop" and "pop" in set(policy.excluded_tokens)):
        raise ValueError(f"Brief contradicts itself: '{brief}' requests '{kind}' but also excludes it.")

    generated = []
    engine_used = "procedural"
    earshot = EarshotAdapter()

    for idx in range(max(1, variations)):
        var_seed = int(seed) + idx * 17
        target = output_path if variations == 1 else output_path.with_stem(f"{output_path.stem}_v{idx + 1}")
        if engine in {"earshot", "hybrid"} and earshot.is_available():
            ok, err = earshot.generate(brief, target, duration_sec=duration_sec)
            if ok:
                engine_used = "earshot"
                item = analyze_file(target).to_dict()
                item["source_provider"] = "earshot"
                item["content_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
                generated.append(item)
                continue
            if engine == "earshot":
                raise RuntimeError(f"Earshot engine failed: {err}")
        item = synthesize_procedural_sfx(
            kind=kind,
            duration_sec=duration_sec,
            output_path=target,
            intensity=intensity,
            seed=var_seed,
            direction=direction,
            policy=policy,
        )
        generated.append(item)

    return {
        "brief": brief,
        "kind": kind,
        "engine_requested": engine,
        "engine_used": engine_used,
        "seed": seed,
        "variations": len(generated),
        "outputs": generated,
    }
