# sfx-tagger

Acoustic SFX analyzer, optional CLAP AI classifier, and multi-layer video beat planner CLI.

AI video-editing agents cannot hear `SFX_042.wav`. `sfx-tagger` extracts the active non-silent window of each sound effect, measures exact acoustic physics (duration, active bounds, RMS/peak dB, crest factor, **peak transient millisecond offset**, spectral centroid/bandwidth, and synthetic-tone detection), and builds a style-aware searchable `sfx_index.json` plus a multi-layer `mix_plan.json` for video cuts.

## Features in v0.3.0

- **Active-Window Analysis:** Automatically ignores leading silence and long reverb tails when computing `active_duration_sec` and classifying impacts, cuts, and risers.
- **Style Profiles (`--style`):** Built-in `cinematic`, `podcast`, `ui-motion`, and `tech-promo` profiles (e.g., `cinematic` automatically filters out `ui_pop` sounds).
- **Synthetic vs. Foley Quality Flag:** Detects narrowband pure sine tones (`is_synthetic_tone`) so searches can prioritize rich studio foley (`--exclude-synthetic`).
- **Optional Zero-Shot CLAP AI (`--ai`):** Install `sfx-tagger[ai]` to classify sounds using `laion/clap-htsat-unfused`.
- **Motion planner:** Mix 3–5 layers per event, retain original audio and duck effects against the source track.

## Requirements

- Python 3.10+
- `numpy`
- `ffmpeg` (recommended for non-WAV audio and video `plan` / `--render`)

## Installation

```bash
pip install -e .
# With optional CLAP AI support:
pip install -e ".[ai]"
# Or globally with uv:
uv tool install .
```

## Usage

### 1. Scan an SFX library

```bash
sfx-tagger scan ./my-sfx-library -o sfx_index.json
# Optional neural zero-shot CLAP classification:
sfx-tagger scan ./my-sfx-library -o sfx_index.json --ai
```

### 2. Inspect a single SFX file

```bash
sfx-tagger inspect ./my-sfx-library/whoosh_01.wav --json
```

### 3. Search with style & quality filters

```bash
sfx-tagger search "crisp" --style cinematic --exclude-synthetic --max-duration 1.0 --json
```

### 4. Plan & render a multi-layer SFX mix for a video

```bash
sfx-tagger plan ./promo.mp4 -i sfx_index.json --style cinematic -o mix_plan.json --render promo_sfx.mp4
```

### 5. Sync to PiP and zoom keyframes

Save the following as `cues.json`. Times are in milliseconds from video start.
Use the landing frame for entrances and the last visible frame for exits.

```json
[
  {"time_ms": 800, "type": "pip_in", "layers": 3, "pan": -0.25},
  {"time_ms": 1800, "type": "pip_move", "pan": 0.25},
  {"time_ms": 2700, "type": "pip_out", "layers": 3},
  {"time_ms": 4200, "type": "reveal", "layers": 5, "gain_db": -3},
  {"time_ms": 6000, "type": "zoom"}
]
```

```bash
sfx-tagger plan promo.mp4 --style podcast --layers 4 --cues cues.json --render mixed.mp4
```

Explicit cues replace auto cut detection. The sixth event type is `cut`. Without
cues, continuous shots with no detected cuts produce a warning and an empty plan.
Use the animation timeline to supply PiP events. The detector only identifies visual cuts.

Choose 3, 4 (default) or 5 layers per cue. Pan ranges from -1 (left) to +1
(right) for movement and air layers. Gain ranges from -36 to +6 dB.
Roles use staggered peaks, active-window trims, filename hints, acoustic tags,
duration and recent usage. Rescan existing libraries for decoded mono audio IDs.
Duplicate review folders containing "duplicates" are excluded from planning.
Small libraries can yield fewer layers. Check `warnings` in the JSON.

Rendering mixes the first audio stream with the effects in stereo at 48 kHz.
All original audio, including music, triggers ducking. A sample limiter controls
peaks. Silent video works too. Use FFmpeg 7+ with ffprobe for large filter graphs.

## Running Tests

```bash
pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
