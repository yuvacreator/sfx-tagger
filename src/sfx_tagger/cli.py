"""Command-line interface for sfx-tagger."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .analyzer import analyze_file
from .index import STYLE_PROFILES, load_index, scan_directory, search_index
from .planner import build_layered_plan, render_plan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sfx-tagger",
        description="Analyze, classify, and plan multi-layer SFX mixes for video editing.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    scan_p = sub.add_parser("scan", help="Scan a folder of SFX files and build a JSON index.")
    scan_p.add_argument("directory", type=Path, help="Folder containing SFX audio files")
    scan_p.add_argument("-o", "--output", type=Path, default=Path("sfx_index.json"))
    scan_p.add_argument("--ai", action="store_true", help="Use zero-shot CLAP AI model (requires sfx-tagger[ai])")

    inspect_p = sub.add_parser("inspect", help="Analyze a single SFX file.")
    inspect_p.add_argument("file", type=Path, help="Path to an SFX audio file")
    inspect_p.add_argument("--json", action="store_true", help="Output raw JSON")

    search_p = sub.add_parser("search", help="Search an indexed SFX library.")
    search_p.add_argument("query", nargs="?", default="", help="Keywords (e.g. 'crisp whoosh short')")
    search_p.add_argument("-i", "--index", type=Path, default=Path("sfx_index.json"))
    search_p.add_argument("--category", choices=["cut", "whoosh", "impact", "riser", "ui_pop", "glitch", "ambience"])
    search_p.add_argument("--style", choices=sorted(STYLE_PROFILES.keys()))
    search_p.add_argument("--brightness", choices=["dark", "mid", "crisp"])
    search_p.add_argument("--min-duration", type=float, default=None)
    search_p.add_argument("--max-duration", type=float, default=None)
    search_p.add_argument("--exclude-synthetic", action="store_true")
    search_p.add_argument("--limit", type=int, default=10)
    search_p.add_argument("--json", action="store_true", help="Output raw JSON")

    plan_p = sub.add_parser("plan", help="Detect video beats and build a multi-layer SFX mix plan.")
    plan_p.add_argument("video", type=Path, help="Input video file")
    plan_p.add_argument("-i", "--index", type=Path, default=Path("sfx_index.json"))
    plan_p.add_argument("--style", choices=sorted(STYLE_PROFILES.keys()), default="cinematic")
    plan_p.add_argument("--include-synthetic", action="store_true")
    plan_p.add_argument("-o", "--output", type=Path, default=Path("mix_plan.json"))
    plan_p.add_argument("--layers", type=int, choices=[3, 4, 5], default=4)
    plan_p.add_argument("--cues", type=Path, help="JSON array of timed motion events")
    plan_p.add_argument("--render", type=Path, default=None, help="Optional output MP4 to render directly")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "scan":
        payload = scan_directory(args.directory, output_path=args.output, use_ai=args.ai)
        print(f"Indexed {payload['count']} SFX file(s) -> {args.output}")
        if payload["errors"]:
            print(f"Skipped {len(payload['errors'])} file(s) with errors.", file=sys.stderr)
        return 0

    if args.command == "inspect":
        result = analyze_file(args.file)
        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            synth = " [synthetic-tone]" if result.is_synthetic_tone else ""
            print(
                f"{result.filename} | {result.category} ({result.brightness}, {result.intensity}){synth} | "
                f"active={result.active_duration_sec}s (full={result.duration_sec}s) | "
                f"peak@{result.peak_offset_ms}ms | tags={','.join(result.tags)}"
            )
        return 0

    if args.command == "search":
        data = load_index(args.index)
        matches = search_index(
            data,
            query=args.query,
            category=args.category,
            style=args.style,
            max_duration=args.max_duration,
            min_duration=args.min_duration,
            brightness=args.brightness,
            exclude_synthetic=args.exclude_synthetic,
            limit=args.limit,
        )
        if args.json:
            print(json.dumps(matches, indent=2))
        else:
            if not matches:
                print("No matching SFX found.")
            for m in matches:
                print(
                    f"[{m['category']}] {m['filename']} | active={m.get('active_duration_sec', m['duration_sec'])}s | "
                    f"peak@{m['peak_offset_ms']}ms | {m['brightness']} | {m['path']}"
                )
        return 0

    if args.command == "plan":
        data = load_index(args.index)
        plan = build_layered_plan(
            args.video,
            data,
            style=args.style,
            exclude_synthetic=not args.include_synthetic,
            layers_per_beat=args.layers,
            cues=json.loads(args.cues.read_text(encoding="utf-8")) if args.cues else None,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        print(f"Planned {plan['layer_count']} SFX layers across {len(plan['detected_cuts_sec'])} beat(s) -> {args.output}")
        for warning in plan["warnings"]:
            print(warning, file=sys.stderr)
        if args.render is not None:
            render_plan(plan, args.render)
            print(f"Rendered SFX mix -> {args.render}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
