"""Command-line interface for sfx-tagger."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .analyzer import analyze_file
from .index import load_index, scan_directory, search_index


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sfx-tagger",
        description="Analyze, classify, and search local SFX libraries for video editing.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    scan_p = sub.add_parser("scan", help="Scan a folder of SFX files and build a JSON index.")
    scan_p.add_argument("directory", type=Path, help="Folder containing SFX audio files")
    scan_p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("sfx_index.json"),
        help="Output JSON index path (default: sfx_index.json)",
    )

    inspect_p = sub.add_parser("inspect", help="Analyze a single SFX file.")
    inspect_p.add_argument("file", type=Path, help="Path to an SFX audio file")
    inspect_p.add_argument("--json", action="store_true", help="Output raw JSON")

    search_p = sub.add_parser("search", help="Search an indexed SFX library.")
    search_p.add_argument("query", nargs="?", default="", help="Keywords (e.g. 'crisp whoosh short')")
    search_p.add_argument(
        "-i",
        "--index",
        type=Path,
        default=Path("sfx_index.json"),
        help="Path to sfx_index.json (default: sfx_index.json)",
    )
    search_p.add_argument("--category", choices=["whoosh", "impact", "riser", "ui_pop", "glitch", "ambience"])
    search_p.add_argument("--brightness", choices=["dark", "mid", "crisp"])
    search_p.add_argument("--min-duration", type=float, default=None)
    search_p.add_argument("--max-duration", type=float, default=None)
    search_p.add_argument("--limit", type=int, default=10)
    search_p.add_argument("--json", action="store_true", help="Output raw JSON")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "scan":
        payload = scan_directory(args.directory, output_path=args.output)
        print(f"Indexed {payload['count']} SFX file(s) -> {args.output}")
        if payload["errors"]:
            print(f"Skipped {len(payload['errors'])} file(s) with errors.", file=sys.stderr)
        return 0

    if args.command == "inspect":
        result = analyze_file(args.file)
        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(
                f"{result.filename} | {result.category} ({result.brightness}, {result.intensity}) | "
                f"{result.duration_sec}s | peak@{result.peak_offset_ms}ms | "
                f"rms={result.rms_db}dB | tags={','.join(result.tags)}"
            )
        return 0

    if args.command == "search":
        data = load_index(args.index)
        matches = search_index(
            data,
            query=args.query,
            category=args.category,
            max_duration=args.max_duration,
            min_duration=args.min_duration,
            brightness=args.brightness,
            limit=args.limit,
        )
        if args.json:
            print(json.dumps(matches, indent=2))
        else:
            if not matches:
                print("No matching SFX found.")
            for m in matches:
                print(
                    f"[{m['category']}] {m['filename']} | {m['duration_sec']}s | "
                    f"peak@{m['peak_offset_ms']}ms | {m['brightness']} | {m['path']}"
                )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
