# SFX Tagger

**Sound design for video, from the command line.** Search your local effects, layer sounds against picture, and export 24-bit stems. Check the rendered audio against the timeline within one video frame.

[![SFX Tagger demo showing a folder scan, a sound brief, layered waveforms, stereo panning and stem export](docs/demo/sfx-tagger-preview.jpg)](https://github.com/yuvacreator/sfx-tagger/releases/download/v0.7.1/sfx-tagger-30s.mp4)

[**Download the 30-second demo with sound**](https://github.com/yuvacreator/sfx-tagger/releases/download/v0.7.1/sfx-tagger-30s.mp4) · [Try the silent clip](#try-the-demo) · [Install](#install) · [Latest release](https://github.com/yuvacreator/sfx-tagger/releases/latest)

Listen on headphones at 15–17 seconds. The sound follows the violet ball as it crosses the screen. The launch mix uses hand-timed cues, local effects, and a separate music track.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Offline First](https://img.shields.io/badge/mode-offline--first-orange)

## Use the free Agensi skill

[Open SFX Tagger on Agensi](https://agensi.io/skills/sfx-tagger-automatic-video-sound-design) and try this prompt after [installing the CLI and FFmpeg](#install).

> Use SFX Tagger on my silent product reel. Use the supplied cues and generate effects locally. Give each camera zoom a whoosh, keep related UI clicks consistent, and export separate stems. Check the rendered mix for timing drift and report repeated effects.

## Try the demo

After [installing SFX Tagger and FFmpeg](#install), save the [silent MP4](https://github.com/yuvacreator/sfx-tagger/releases/download/v0.7.1/sfx-tagger-test.mp4) and [demo-cues.json](https://raw.githubusercontent.com/yuvacreator/sfx-tagger/main/docs/demo/demo-cues.json) in one folder. Run these commands there. The procedural engine generates the effects locally, so you can try the workflow without a sound library.

```sh
sfx-tagger quick sfx-tagger-test.mp4 --engine procedural --style tech-promo --cues demo-cues.json -o demo.json --role-stems stems --render demo.mp4
sfx-tagger qa demo.mp4 --plan demo.json --role-stems stems --strict --json
```

The test uses 18 cue points. Listen for one consistent sound across the three folder cards, then a second group for the four stem rows. The generated mix will sound different from the finished launch video. On v0.7.1 the local test measured 22 layers with zero failures and zero unknowns.

## UI sequences and motion levels in v0.7.1

Give adjacent cards a shared group. For example, use these cues with `plan --cues cards.json`.

```json
[
  {"time_ms": 2700, "type": "pip_in", "group": "files"},
  {"time_ms": 2990, "type": "pip_in", "group": "files"},
  {"time_ms": 3280, "type": "pip_in", "group": "files"}
]
```

Adjacent panel, icon, button, chart and paper cues can also group by type. A new group, material, phase, event type or gap over 700 ms starts a new sequence. A sequence uses one eligible UI take across its entries. The next sequence prefers a different eligible take. Attacks within 120 ms still share a single priority slot. If no UI take fits, the standard recipe applies. The benchmark retains raw repeat counts and splits out intentional group reuse.

Director can infer stacked rows from motion tracks. This heuristic can miss overlapping cards or mistake unrelated movement for a sequence. Explicit cue groups give more control. Motion cues prefer sweeps over slides. Director measures the loudest 80 ms of the trimmed motion take for bounded gain correction. Explicit cue gain overrides automatic leveling. Existing saved plans keep their original mix.

## Director preview in v0.7.0

Install FFmpeg and the optional vision extra from the repository. Apple Vision uses the local Swift toolchain on macOS. Other platforms use OpenCV motion and cuts. Use `--motion-only` to skip Swift.

```bash
uv tool install --force --python 3.12 '.[vision]'
sfx-tagger scan ./sounds -o sfx_index.json
sfx-tagger quick clip.mp4 --director --brief "cinematic, no pops" --explain -o plan.json
sfx-tagger benchmark plan.json contacts.json --tolerance-ms 33
```

Use a JSON list such as `[{"time_ms":800},{"time_ms":1000}]` for contacts. Benchmark counts each played cue once, compares timings with one-to-one matching and reports all repeated asset uses, including intentional reuse. Use strict QA on rendered role stems for measured audio sync.

Director tracks motion relative to the camera, checks new titles at cuts and uses speech, faces, attention, material hints and existing attacks to prioritize or skip events. Regular attacks can shift motion by at most one frame. Pass `--cues` for authoritative timings. With the optional openai-whisper package installed, `--whisper-weights /path/to/small.pt` adds local dialogue hints. No checkpoint is downloaded by Director.

A 12-path search compares short mono previews of up to three eligible takes per layer. It penalizes recent reuse, similar spectra or available CLAP embeddings, overlapping energy and cancellation. It can omit secondary automatic layers. Use `--device phone` to penalize bass-only candidates, `--prefs` for editor feedback and `--reference` for a statistical target. Inspect the director section of the plan for skipped events and take choices.

Scores are heuristic. Fast cuts, subtle motion, ambiguous objects, speech estimates and music can mislead selection. Preview comparisons do not certify the final stereo mix, artistic intent or story continuity. Review before delivery. Long clips may need substantial memory and processing time.

---

## Why `sfx-tagger` Is Different

Most SFX tools either only search files, rely on paid cloud APIs, or dump flat mono clicks on every cut. `sfx-tagger` gives you an end-to-end, reproducible sound-design pipeline in one free CLI:

- **Dynamic Constant-Power Stereo Panning (`L→R` / `R→L`):** Sweeps moving elements (`motion`, `air`, `lead`) smoothly across the stereo field using constant-power `cos(θ)/sin(θ)` math (zero center volume dip), while keeping core hits (`action`, `body`, `tap`, `detail`) locked dead-center for punch.
- **Auto Horizontal Motion Direction Detection:** Reads downscaled frame diffs directly from video to detect whether on-screen motion travels left-to-right or right-to-left, and pans the whoosh to follow it automatically.
- **Pre-Drop Micro-Contrast & Frequency Pockets:** Carves a subtle 30 ms trailer micro-breath before hero `reveal`/`cut` impacts and separates roles into clean frequency bands (`body` sub `42–240 Hz`, `lead` `120–3600 Hz`, `motion` air lift `4.5 kHz`, `air` `350 Hz–10 kHz`).
- **Quick Mode + Pro Mode on ONE Schema v2 Plan:** One command gives you a playable MP4 + editable `mix_plan.json` with SHA-256 asset pinning. Pro Mode lets you `lock`, `unlock`, `swap` (idempotent `A → B → A` exact restore), and `relink` moved assets.
- **Negation-First Brief Compiler (English + Tenglish):** Understands `"professional, keep speech clear, no pops"`, `"punchy cinematic"`, `"tight"`, `"pops vaddu"`, `"text ki sound vaddu"` — keeping cinematic presence while enabling Speech-Band VAD when voice clarity is requested, and blocking unmotivated shutter/typing/gear/bleep/shake SFX.
- **Element-by-Element Sound Design:** Models `pip`, `passport`, `paper`, `text`, `caption`, `button`, `icon`, `cursor`, `panel`, `chart`, `logo`, and `background` across `entry`, `move`, `interaction`, `hold`, and `exit` (intentional quiet holds and fade-only silent exits).
- **Sample-Accurate 3-Anchor Timing:** Verified FFmpeg post-trim delay reset (`atrim` → `asetpts=PTS-STARTPTS` → `adelay` → `asetpts=N/SR/TB`) with one `-i` input per layer (no `asplit+adelay+amix` deadlocks). Lands within a fraction of a frame.
- **24-bit Stereo Stems + Strict 1-Frame QA + Auto-Repair:** Exports `48 kHz` `pcm_s24le` combined & per-role stems (`stem_action.wav`, `stem_motion.wav`, `stem_body.wav`, etc.) aligned to `00:00:00.000`. Strict QA verifies decoded LUFS, true peak (`-1.0 dBTP`), clipping, mono correlation, and **1-frame sync at 24/30/60 fps**.
- **Offline CPU Synthesis (`make`) + Optional Earshot Adapter:** Generates original stereo `whoosh`, `riser`, `impact`, `cut`, `ui_pop`, `glitch`, and `ambience` on CPU with deterministic seeds.
- **XSS-Safe Browser Review Studio (`studio` / `serve`):** Standalone zero-install HTML studio with A/B/C takes, Undo/Redo, Loop, Solo, Mute, Gain/Pan/Offset sliders, CSV/JSON export, and loopback `127.0.0.1` server.
- **Scoped Stdio MCP Server (`mcp`):** Root-jailed tools (`sfx_doctor`, `sfx_search`, `sfx_make`, `sfx_plan`, `sfx_qa`) so AI coding agents can design and QA sound safely.

---

## Install

Requirements: **Python 3.10+**, `ffmpeg` & `ffprobe` (with `adelay`, `atrim`, `aresample`, `amix`, `ebur128`, `sidechaincompress`, `alimiter`, `equalizer`, `afade`).

```bash
# Recommended (global CLI via uv)
uv tool install git+https://github.com/yuvacreator/sfx-tagger.git

# Or from source
git clone https://github.com/yuvacreator/sfx-tagger.git
cd sfx-tagger
uv tool install --editable .

# Optional local CLAP semantic embeddings
pip install -e ".[ai]"

# Verify your setup
sfx-tagger doctor
```

---

## Quick Start

```bash
# 1. Index your local SFX library (generates UCS tags, active bounds, fingerprints)
sfx-tagger scan ./my-sfx-library -o index.json

# 2. Quick Mode: one brief -> mixed video + editable plan + 24-bit stems + Review Studio
sfx-tagger quick edit.mp4 -i index.json \
  --brief "professional, keep speech clear, no pops" \
  --use-vad \
  --stem-wav effects.wav \
  --role-stems ./stems \
  --render out.mp4 \
  --studio review.html \
  -o mix_plan.json

# 3. Run strict broadcast QA (checks LUFS, dBTP, clipping, mono correlation & 1-frame sync)
sfx-tagger qa out.mp4 --plan mix_plan.json --role-stems ./stems --stem-wav effects.wav --strict --json
```

### Pro Mode Workflow

```bash
# Inspect cue coverage & skipped beats
sfx-tagger coverage mix_plan.json

# Audition Take 2 for a specific layer, lock it, and re-render cleanly
sfx-tagger swap mix_plan.json ly_ev_0_pip_in_motion --take 2
sfx-tagger lock mix_plan.json ly_ev_0_pip_in_motion
sfx-tagger render mix_plan.json -o pro.mp4 --use-vad --stem-wav effects.wav --role-stems ./stems

# Generate an original sound offline on CPU (deterministic seed)
sfx-tagger make "soft cinematic whoosh" --duration 0.6 --intensity 0.7 --direction right --seed 42 -o whoosh.wav

# Export a shareable preset (no private local file paths leaked)
sfx-tagger preset-export mix_plan.json -o preset.json
```

---

## How to Get the Best Sounds

`sfx-tagger` is a deterministic mixing and placement engine — the quality of your final mix depends directly on **how you feed it**:

1. **Use real recorded studio one-shots in your library.**
   Keep clean 48 kHz WAV/MP3 assets (whooshes, sub impacts, crisp risers, tactile clicks). Avoid folders packed with raw synthetic beeps; `sfx-tagger` automatically detects and filters `is_synthetic_tone` files by default.
2. **Name files descriptively for sharper editorial matching.**
   Names like `Whoosh_Fast_Clean.wav`, `Impact_Sub_Bass.wav`, `Riser_Smooth.wav`, or `Button_Tactile.wav` let the planner pick the exact texture for `zoom`, `reveal`, `pip_in`, and `body` roles.
3. **Write clear, directional `--brief` prompts.**
   - Podcast / talking head with punchy transitions: `"professional, keep speech clear, no pops"` (keeps cinematic energy while turning on Speech-Band VAD!)
   - High-energy promo / trailer: `"punchy cinematic, no pops"`
   - Fast short-form edits / Reels: `"tight cinematic, keep voice clear"`
   - Clean UI / SaaS demo: `"ui motion, tight, soft"`
   - Tenglish works too: `"voice clear ga undali, pops vaddu, text ki sound vaddu"`
4. **Pass explicit cues & motion direction when you know them.**
   Auto-detection works well for obvious horizontal movement, but supplying `"direction": "right"` or `"direction": "left"` (or element keyframes from After Effects / HyperFrames / Remotion) locks L→R and R→L stereo fly-bys to the exact pixel motion.
5. **Always pass `--use-vad` (or `--dialogue voice.wav`) on spoken videos.**
   VAD engages the `2.2 kHz` vocal-pocket EQ carve and gentle sidechain **only during actual speech**, keeping pauses and transitions open, bright, and punchy.
6. **Finish in your NLE with `--role-stems ./stems`.**
   Drop `stem_action.wav`, `stem_motion.wav`, `stem_body.wav`, and `stem_lead.wav` straight onto `00:00:00.000` in Premiere Pro, DaVinci Resolve, or Reaper for instant individual level tweaking.
7. **Always run `qa --strict` before publishing.**
   Confirm `true_peak_dbtp <= -1.0`, `clipped_samples == 0`, and every layer within 1 frame of its target anchor.

---

## Privacy & Honest Limitations

- **100% offline-first:** Your audio, video, filenames, and paths never leave your machine.
- **No copied reference audio:** Reference profiling extracts pacing, dynamics, and spectral statistics only.
- **Motion detection is heuristic:** Downscaled frame-diff tracking works great for clean horizontal moves, while explicit cue/keyframe JSON is always more accurate on complex handheld scenes.
- **Pre-bus stems:** Per-role stems are 24-bit stereo WAVs aligned to `00:00:00.000`; bus limiting runs after summing.
- **Benchmarks:** Verified locally on macOS arm64 (`40/40` offline tests passing + real 15s `Voice_Only.mp4` render QA). Blind loudness-matched listening comparisons against commercial tools (BOOM, Krotos, Soundly) have not been benchmarked yet.

---

## Contributing & License

Issues, PRs, real-world SFX pack feedback, and Windows/Linux test reports are very welcome.

MIT — see [LICENSE](LICENSE). Built by [Yuvaraj](https://github.com/yuvacreator).
