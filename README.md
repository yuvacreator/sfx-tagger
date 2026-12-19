# sfx-tagger

Acoustic SFX analyzer, classifier, and agent-ready search CLI for video editing.

AI video-editing agents cannot hear `SFX_042.wav`. `sfx-tagger` measures exact acoustic physics (duration, RMS/peak dB, crest factor, **peak transient millisecond offset**, attack time, spectral centroid, and zero-crossing rate), classifies each file into practical editorial categories (`whoosh`, `impact`, `riser`, `ui_pop`, `glitch`, `ambience`), and builds a searchable `sfx_index.json` so editors and AI agents can pick the right sound and align its exact hit point to a video cut.

## Features

- **Format-agnostic decoding:** Supports `.wav`, `.mp3`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.opus` via `ffmpeg` (with zero-dependency stdlib fallback for 16-bit PCM `.wav`).
- **Frame-accurate sync metadata:** Reports `peak_offset_ms` and `attack_ms` so cuts, zooms, and PiP entrances align cleanly with sound transients.
- **Agent-ready JSON index:** Query local SFX libraries with structured filters (`--category`, `--brightness`, `--max-duration`, `--json`).
- **Lightweight & fast:** Only `numpy` as a runtime dependency.

## Requirements

- Python 3.9+
- `numpy`
- `ffmpeg` (recommended for non-WAV formats)

## Installation

```bash
pip install -e .
# or with uv
uv tool install .
```

## Usage

### 1. Scan an SFX library

```bash
sfx-tagger scan ./my-sfx-library -o sfx_index.json
```

### 2. Inspect a single SFX file

```bash
sfx-tagger inspect ./my-sfx-library/whoosh_01.wav
sfx-tagger inspect ./my-sfx-library/whoosh_01.wav --json
```

### 3. Search for exact SFX (for editors or AI agents)

```bash
sfx-tagger search "crisp short" --category whoosh --max-duration 0.8 --json
sfx-tagger search --brightness dark --category impact -i sfx_index.json
```

## Example JSON Output

```json
{
  "path": "/path/to/whoosh_01.wav",
  "filename": "whoosh_01.wav",
  "duration_sec": 0.62,
  "peak_db": -1.2,
  "rms_db": -14.5,
  "crest_factor_db": 13.3,
  "peak_offset_ms": 290,
  "peak_position_ratio": 0.468,
  "attack_ms": 180,
  "spectral_centroid_hz": 3640.5,
  "zero_crossing_rate": 0.2412,
  "category": "whoosh",
  "brightness": "crisp",
  "intensity": "balanced",
  "tags": ["whoosh", "crisp", "balanced", "medium", "airy"]
}
```

Use `peak_offset_ms` to align the loudest transient of a whoosh or impact directly with a cut or PiP entrance frame.

## Contributing

1. Fork the repository and create a feature branch.
2. Install dev dependencies: `pip install -e ".[dev]"`
3. Run tests: `pytest -v`
4. Open a Pull Request with clear test coverage.

## License

MIT — see [LICENSE](LICENSE).
