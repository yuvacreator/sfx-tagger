# sfx-tagger

Acoustic SFX analyzer, optional CLAP AI classifier, and multi-layer video beat planner CLI.

AI video-editing agents cannot hear `SFX_042.wav`. `sfx-tagger` extracts the active non-silent window of each sound effect, measures exact acoustic physics (duration, active bounds, RMS/peak dB, crest factor, **peak transient millisecond offset**, spectral centroid/bandwidth, and synthetic-tone detection), and builds a style-aware searchable `sfx_index.json` plus a multi-layer `mix_plan.json` for video cuts.

## What's New in v0.2.0

- **Active-Window Analysis:** Automatically ignores leading silence and long reverb tails when computing `active_duration_sec` and classifying impacts, cuts, and risers.
- **Style Profiles (`--style`):** Built-in `cinematic`, `podcast`, `ui-motion`, and `tech-promo` profiles (e.g., `cinematic` automatically filters out `ui_pop` sounds).
- **Synthetic vs. Foley Quality Flag:** Detects narrowband pure sine tones (`is_synthetic_tone`) so searches can prioritize rich studio foley (`--exclude-synthetic`).
- **Optional Zero-Shot CLAP AI (`--ai`):** Install `sfx-tagger[ai]` to classify sounds using `laion/clap-htsat-unfused`.
- **Multi-Layer Beat Planner (`plan`):** Detects video cuts via `ffmpeg` and outputs a 4–5 layer SFX stack per beat (`--render` exports directly to MP4 at `-14 LUFS`).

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

## Running Tests

```bash
pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
