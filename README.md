# sfx-tagger

Open-source SFX analyzer, offline/CLAP audio similarity search, UCS metadata tagger, and multi-layer video sound-design CLI.

Built to give solo creators, editors, and AI video-editing agents the core workflows that usually live behind expensive desktop apps—**free, offline-first, and scriptable**:

- **Sononym-style Audio Similarity (`similar`):** Offline 16-band log-mel spectral fingerprinting (`numpy` only) + optional **CLAP** neural embeddings (`sfx-tagger[ai]`).
- **Universal Category System (UCS) Metadata:** Auto-tags industry `CatID` (`WHSH`, `SWSHCut`, `IMPT`, `DSGNRsr`, `UI`, `DSGNGlt`, `AMB`) and suggests non-destructive UCS names without mangling legacy filenames.
- **Padded Active-Window Analysis:** `-42 dB` gate with `+40ms` pre-pad / `+100ms` tail-pad preserves natural reverb tails and transients while ignoring leading silence in raw downloads.
- **Anti-Machine-Gun Micro-Variation:** Cycles unique sounds via SHA-256 `audio_id` and adds subtle speed/pitch (`±1.5%–3%`), gain, and stereo `pan` variations on repeated assets.
- **Vocal-Pocket EQ Carving + Sidechain Ducking:** Carves `2.2 kHz` speech mids out of the SFX bus when dialogue is present so **sub-bass punch and crisp air stay intact**.
- **Auto Motion-Energy Beat Detection:** Supplements scene cuts with frame-difference motion peaks so continuous 3D motion-graphics videos don't miss climax bursts.
- **NLE Interoperability:** Exports timecoded cue sheets (`--export-csv`) and isolated mastered stereo SFX stems (`--stem-wav`) for Premiere Pro, DaVinci Resolve, After Effects, or Reaper.

## Requirements

- Python 3.10+
- `numpy`
- `ffmpeg` & `ffprobe`

## Installation

```bash
pip install -e .
# Optional CLAP neural tagging & semantic search:
pip install -e ".[ai]"
# Or globally with uv:
uv tool install .
```

## Quick Start

### 1. Scan an SFX library (with UCS + fingerprint + optional CLAP AI)

```bash
sfx-tagger scan ./my-sfx-library -o sfx_index.json
sfx-tagger scan ./my-sfx-library -o sfx_index.json --ai
```

### 2. Inspect a single file

```bash
sfx-tagger inspect ./my-sfx-library/whoosh_01.wav
sfx-tagger inspect ./my-sfx-library/whoosh_01.wav --json
```

### 3. Search by keyword, UCS, style, or CLAP semantic text

```bash
sfx-tagger search "crisp" --style cinematic --ucs WHSH --exclude-synthetic
sfx-tagger search "heavy metallic slice" --semantic --style cinematic
```

### 4. Find acoustically similar sounds (offline or CLAP)

```bash
sfx-tagger similar ./ref_whoosh.wav -i sfx_index.json --style cinematic --limit 5
```

### 5. Plan, export cues/stems, and render a 3–5 layer mix

```bash
sfx-tagger plan ./promo.mp4 -i sfx_index.json --style cinematic --layers 4 \
  --auto-motion --export-csv cues.csv --stem-wav sfx_stem.wav \
  -o mix_plan.json --render promo_sfx.mp4
```

You can also pass explicit `--cues events.json` for frame-exact motion events (`cut`, `reveal`, `pip_in`, `pip_move`, `pip_out`, `zoom`).

## Running Tests

```bash
pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
