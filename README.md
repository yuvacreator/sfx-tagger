# sfx-tagger

**Make professional sound effects easy.**

An open-source CLI for finding, layering, and syncing sound effects from your own library. Quick workflows work from a short brief. Pro workflows use the same editable plan.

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

## Quick mode

Scan your library once, then build and render a first pass.

```sh
sfx-tagger scan ./my-sfx-library -o sfx_index.json
sfx-tagger plan promo.mp4 --brief "soft cinematic, keep voice clear" --render mixed.mp4
```

Briefs recognize a small set of English keywords. Speech-related terms select the podcast style, and words such as “soft” and “subtle” request fewer, quieter layers. Use `--style` to override the inferred style. The planner starts with detected scene cuts. For continuous clips, `--auto-motion` adds estimated motion peaks. Use explicit cues for frame-accurate placement.

## Pro mode

```sh
sfx-tagger plan promo.mp4 --cues events.json --style ui-motion --export-csv cue-sheet.csv -o mix_plan.json
sfx-tagger render mix_plan.json -o mixed.mp4 --stem-wav effects.wav
```

A cue uses `time_ms` for contact and optional `start_ms` and `end_ms` for the allowed effects window. Supported cue types are `cut`, `reveal`, `pip_in`, `pip_move`, `pip_out`, and `zoom`. Each cue can override `layers` (1–5), `gain_db` and motion `pan`. Explicit cues take precedence over auto-detection.

Adjust a layer’s source path, trim, timeline start, volume, or pan in the saved plan. The render command uses the saved placements as written. It does not rank or replace clips. Rescan the library to add transient onsets to existing indexes. The optional WAV contains the combined stereo effects bus at 48 kHz and 24 bits. Place it at the start of the edit. The first audio stream drives speech-band ducking, so music in that range can also affect the ducking.

## Library tools

```sh
sfx-tagger inspect ./my-sfx-library/whoosh_01.wav --json
sfx-tagger search "crisp" --style cinematic --exclude-synthetic
sfx-tagger similar ./ref_whoosh.wav -i sfx_index.json --limit 5
```

The index includes suggested UCS metadata and a 16-band spectral fingerprint for offline similarity searches. Install the optional AI dependencies and scan with `--ai` to enable CLAP search.

## Running tests

```sh
pytest -v
```

## License

MIT. See [LICENSE](LICENSE).
