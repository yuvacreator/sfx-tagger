"""Command-line interface for sfx-tagger v0.6.0."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

from . import __version__
from .analyzer import analyze_file
from .brief import parse_brief
from .index import STYLE_PROFILES, find_similar, load_index, scan_directory, search_index
from .mcp_server import serve_stdio
from .planner import build_layered_plan, export_cue_csv, render_plan
from .preferences import load_preferences, record_preference, set_preferences_enabled
from .project import export_shareable_preset, load_plan, save_plan, set_lock, swap_take
from .providers import make_sound, synthesize_procedural_sfx
from .qa import measure_media_qa, run_doctor
from .reference import extract_reference_profile
from .repair import run_auto_repair
from .schema import ensure_schema_v2, pin_plan_assets, relink_asset, verify_pinned_assets
from .studio import generate_review_studio, serve_review_studio


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sfx-tagger",
        description="Make professional sound design easy: Quick Mode, Pro Mode, synthesis, stems, strict QA, and Studio.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    scan_p = sub.add_parser("scan", help="Scan a folder of SFX files and build a JSON index.")
    scan_p.add_argument("directory", type=Path)
    scan_p.add_argument("-o", "--output", type=Path, default=Path("sfx_index.json"))
    scan_p.add_argument("--ai", action="store_true")

    inspect_p = sub.add_parser("inspect", help="Analyze a single SFX file.")
    inspect_p.add_argument("file", type=Path)
    inspect_p.add_argument("--json", action="store_true")

    search_p = sub.add_parser("search", help="Search an indexed SFX library.")
    search_p.add_argument("query", nargs="?", default="")
    search_p.add_argument("-i", "--index", type=Path, default=Path("sfx_index.json"))
    search_p.add_argument("--category", choices=["cut", "whoosh", "impact", "riser", "ui_pop", "glitch", "ambience"])
    search_p.add_argument("--ucs", default=None)
    search_p.add_argument("--style", choices=sorted(STYLE_PROFILES.keys()))
    search_p.add_argument("--brightness", choices=["dark", "mid", "crisp"])
    search_p.add_argument("--min-duration", type=float, default=None)
    search_p.add_argument("--max-duration", type=float, default=None)
    search_p.add_argument("--exclude-synthetic", action="store_true")
    search_p.add_argument("--semantic", action="store_true")
    search_p.add_argument("--limit", type=int, default=10)
    search_p.add_argument("--json", action="store_true")

    sim_p = sub.add_parser("similar", help="Find acoustically similar SFX to a reference sound.")
    sim_p.add_argument("reference", type=Path)
    sim_p.add_argument("-i", "--index", type=Path, default=Path("sfx_index.json"))
    sim_p.add_argument("--style", choices=sorted(STYLE_PROFILES.keys()))
    sim_p.add_argument("--exclude-synthetic", action="store_true")
    sim_p.add_argument("--ai", action="store_true")
    sim_p.add_argument("--limit", type=int, default=5)
    sim_p.add_argument("--json", action="store_true")

    make_p = sub.add_parser("make", help="Generate original CPU procedural SFX (or via optional Earshot).")
    make_p.add_argument("brief", help="Plain-language sound description, e.g. 'soft cinematic whoosh'")
    make_p.add_argument("-o", "--output", type=Path, required=True)
    make_p.add_argument("--duration", type=float, default=0.7)
    make_p.add_argument("--intensity", type=float, default=0.7)
    make_p.add_argument("--direction", choices=["center", "left", "right"], default="center")
    make_p.add_argument("--seed", type=int, default=42)
    make_p.add_argument("--variations", type=int, default=1)
    make_p.add_argument("--engine", choices=["procedural", "earshot", "hybrid"], default="hybrid")
    make_p.add_argument("--json", action="store_true")

    for name, help_text in (
        ("plan", "Build a Schema v2 editable SFX mix from cuts, explicit cues, or element sidecar."),
        ("quick", "Quick Mode: one brief creates a usable mix + editable project plan."),
    ):
        plan_p = sub.add_parser(name, help=help_text)
        plan_p.add_argument("video", type=Path)
        plan_p.add_argument("-i", "--index", type=Path, default=Path("sfx_index.json"))
        plan_p.add_argument("--style", choices=sorted(STYLE_PROFILES.keys()))
        plan_p.add_argument("--brief", help="Plain-English/Tenglish direction")
        plan_p.add_argument("--seed", type=int, default=42)
        plan_p.add_argument("--engine", choices=["library", "procedural", "hybrid"], default="library")
        plan_p.add_argument("--reference", type=Path, default=None, help="Statistical reference track (no audio copied)")
        plan_p.add_argument("--prefs", type=Path, default=None, help="Opt-in local preference profile JSON")
        plan_p.add_argument("--include-synthetic", action="store_true")
        plan_p.add_argument("-o", "--output", type=Path, default=Path("mix_plan.json"))
        plan_p.add_argument("--layers", type=int, choices=range(1, 6))
        plan_p.add_argument("--cues", type=Path)
        plan_p.add_argument("--director", action="store_true", help="Context-aware cues and take comparison")
        plan_p.add_argument("--device", choices=["full", "phone"], default="full")
        plan_p.add_argument("--motion-only", action="store_true", help="Skip Apple Vision")
        plan_p.add_argument("--whisper-weights", type=Path, help="Optional local Whisper checkpoint")
        plan_p.add_argument("--auto-motion", action="store_true")
        plan_p.add_argument("--max-fit-score", type=float, default=None)
        plan_p.add_argument("--dialogue", type=Path, default=None)
        plan_p.add_argument("--use-vad", action="store_true")
        plan_p.add_argument("--export-csv", type=Path, default=None)
        plan_p.add_argument("--stem-wav", "--sfx-stem", type=Path)
        plan_p.add_argument("--role-stems", type=Path, default=None)
        plan_p.add_argument("--render", type=Path, default=None)
        plan_p.add_argument("--repair", action="store_true", help="Run opt-in 2-pass auto-repair loop")
        plan_p.add_argument("--ceiling-dbtp", type=float, default=-1.0)
        plan_p.add_argument("--studio", type=Path, default=None)
        plan_p.add_argument("--explain", action="store_true", help="Print resolved configuration & intent")

    render_p = sub.add_parser("render", help="Render a saved plan without selecting sounds again.")
    render_p.add_argument("plan", type=Path)
    render_p.add_argument("-o", "--output", type=Path, required=True)
    render_p.add_argument("--dialogue", type=Path, default=None)
    render_p.add_argument("--use-vad", action="store_true")
    render_p.add_argument("--stem-wav", "--sfx-stem", type=Path)
    render_p.add_argument("--role-stems", type=Path, default=None)
    render_p.add_argument("--repair", action="store_true")
    render_p.add_argument("--ceiling-dbtp", type=float, default=-1.0)

    lock_p = sub.add_parser("lock", help="Lock approved cue(s) in a saved plan.")
    lock_p.add_argument("plan", type=Path)
    lock_p.add_argument("target")
    lock_p.add_argument("--role", default=None)

    unlock_p = sub.add_parser("unlock", help="Unlock cue(s) in a saved plan.")
    unlock_p.add_argument("plan", type=Path)
    unlock_p.add_argument("target")
    unlock_p.add_argument("--role", default=None)

    swap_p = sub.add_parser("swap", help="Swap one unlocked cue take without touching others.")
    swap_p.add_argument("plan", type=Path)
    swap_p.add_argument("target")
    swap_p.add_argument("--role", default=None)
    swap_p.add_argument("--take", type=int, required=True)

    relink_p = sub.add_parser("relink", help="Relink a moved/missing media file in a saved plan.")
    relink_p.add_argument("plan", type=Path)
    relink_p.add_argument("--old", required=True)
    relink_p.add_argument("--new", type=Path, required=True)

    cov_p = sub.add_parser("coverage", help="Inspect element/phase SFX decisions and skipped reasons.")
    cov_p.add_argument("plan", type=Path)
    cov_p.add_argument("--json", action="store_true")

    preset_p = sub.add_parser("preset-export", help="Export a shareable preset with zero private paths.")
    preset_p.add_argument("plan", type=Path)
    preset_p.add_argument("-o", "--output", type=Path, required=True)
    preset_p.add_argument("--name", default="custom-preset")

    studio_p = sub.add_parser("studio", help="Generate standalone XSS-safe browser Review Studio HTML.")
    studio_p.add_argument("plan", type=Path)
    studio_p.add_argument("-o", "--output", type=Path, default=Path("sfx_review.html"))

    serve_p = sub.add_parser("serve", help="Serve Review Studio strictly on loopback (127.0.0.1).")
    serve_p.add_argument("plan", type=Path)
    serve_p.add_argument("--port", type=int, default=8765)

    bench = sub.add_parser("benchmark", help="Compare audible planned events with editor timings")
    bench.add_argument("plan", type=Path)
    bench.add_argument("truth", type=Path)
    bench.add_argument("--tolerance-ms", type=int, default=33)

    qa_p = sub.add_parser("qa", help="Run strict decoded LUFS, true-peak (dBTP), clipping & 1-frame sync QA.")
    qa_p.add_argument("media", type=Path)
    qa_p.add_argument("--plan", type=Path, default=None)
    qa_p.add_argument("--stem-wav", type=Path, default=None)
    qa_p.add_argument("--role-stems", type=Path, default=None)
    qa_p.add_argument("--ceiling-dbtp", type=float, default=-1.0)
    qa_p.add_argument("--strict", action="store_true")
    qa_p.add_argument("--json", action="store_true")

    prefs_p = sub.add_parser("prefs", help="Manage opt-in reversible local preference profile.")
    prefs_p.add_argument("--file", type=Path, default=Path("sfx_prefs.json"))
    prefs_p.add_argument("action", choices=["inspect", "accept", "reject", "enable", "disable"])
    prefs_p.add_argument("audio_id", nargs="?")

    mcp_p = sub.add_parser("mcp", help="Run scoped stdio MCP server for coding agents.")
    mcp_p.add_argument("--root", type=Path, default=Path("."))

    doc_p = sub.add_parser("doctor", help="Check Mac/Windows/Linux environment & FFmpeg filters.")
    doc_p.add_argument("--json", action="store_true")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "benchmark":
        from .benchmark import evaluate
        print(json.dumps(evaluate(json.loads(args.plan.read_text(encoding="utf-8")),
                                  json.loads(args.truth.read_text(encoding="utf-8")), args.tolerance_ms), indent=2))
        return 0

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
                f"{result.filename} | {result.category} [{result.ucs_cat_id}] ({result.brightness}, {result.intensity}){synth} | "
                f"active={result.active_duration_sec}s (full={result.duration_sec}s) | "
                f"onset@{result.onset_ms}ms | peak@{result.peak_offset_ms}ms | ucs_name={result.ucs_suggested_name}"
            )
        return 0

    if args.command == "search":
        data = load_index(args.index)
        matches = search_index(
            data, query=args.query, category=args.category, ucs=args.ucs, style=args.style,
            max_duration=args.max_duration, min_duration=args.min_duration,
            brightness=args.brightness, exclude_synthetic=args.exclude_synthetic,
            limit=args.limit, semantic=args.semantic,
        )
        if args.json:
            print(json.dumps(matches, indent=2))
        else:
            if not matches:
                print("No matching SFX found.")
            for m in matches:
                print(
                    f"[{m['category']}|{m.get('ucs_cat_id', '')}] {m['filename']} | "
                    f"active={m.get('active_duration_sec', m['duration_sec'])}s | peak@{m['peak_offset_ms']}ms | {m['path']}"
                )
        return 0

    if args.command == "similar":
        data = load_index(args.index)
        matches = find_similar(
            data, args.reference, style=args.style, exclude_synthetic=args.exclude_synthetic,
            limit=args.limit, use_ai=args.ai,
        )
        if args.json:
            print(json.dumps(matches, indent=2))
        else:
            for m in matches:
                print(f"[{m['similarity']:.3f}] [{m['category']}] {m['filename']} | {m['path']}")
        return 0

    if args.command == "make":
        res = make_sound(
            brief=args.brief, output_path=args.output, duration_sec=args.duration,
            intensity=args.intensity, seed=args.seed, variations=args.variations,
            direction=args.direction, engine=args.engine,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"Generated {res['variations']} {res['kind']} SFX via {res['engine_used']} -> {args.output}")
        return 0

    if args.command in {"plan", "quick"}:
        if args.stem_wav and not args.render:
            parser.error("--stem-wav requires --render")
        if args.role_stems and not args.render:
            parser.error("--role-stems requires --render")
        policy = parse_brief(args.brief, explicit_style=args.style, explicit_layers=args.layers) if args.brief else None
        style = policy.style if policy else (args.style or "cinematic")
        layers_override = policy.max_layers_override if policy else args.layers
        ref_profile = extract_reference_profile(args.reference) if args.reference else None
        prefs = load_preferences(args.prefs) if args.prefs else None
        if args.engine == "procedural":
            data = {"items": []}
        elif args.engine == "hybrid" and not args.index.exists() and args.index == Path("sfx_index.json"):
            data = {"items": []}
        else:
            data = load_index(args.index)
        if args.engine != "library":
            args.output.parent.mkdir(parents=True, exist_ok=True)
            bank = Path(tempfile.mkdtemp(prefix="sfx-bank-", dir=args.output.parent))
            for offset, (kind, name, seconds) in enumerate([
                ("whoosh", "whoosh", 0.45), ("whoosh", "air_whoosh", 0.23),
                ("impact", "impact", 0.65), ("impact", "sub_hit", 0.32),
                ("riser", "riser", 0.74), ("cut", "cut", 0.12),
                ("cut", "cut_short", 0.08), ("ui_pop", "pop", 0.12),
            ]):
                if policy and (kind in policy.excluded_categories or name in policy.excluded_tokens):
                    continue
                item = synthesize_procedural_sfx(kind, seconds, bank / (name + ".wav"),
                                                 seed=(args.seed + offset) % (2**32))
                item["fallback_only"] = args.engine == "hybrid"
                data["items"].append(item)
        cues = json.loads(args.cues.read_text(encoding="utf-8")) if args.cues else None
        if args.director:
            from .director import analyze
            from .critic import optimize
            cues, audio, report = analyze(args, cues)
        elif args.motion_only or args.whisper_weights or args.device != "full":
            parser.error("Director options require --director")
        plan = build_layered_plan(
            args.video, data, style=style, exclude_synthetic=not args.include_synthetic,
            layers_per_beat=layers_override, cues=cues,
            auto_motion=args.auto_motion or (args.command == "quick"),
            brief_policy=policy, max_fit_score=args.max_fit_score,
            preferences=prefs, reference=ref_profile,
        )
        if args.director:
            optimize(plan, audio, report, data["items"])
            plan["director"] = report
            if args.explain:
                print(json.dumps(report, indent=2))
        plan["seed"] = args.seed
        plan["engine"] = args.engine
        if ref_profile:
            plan["reference_profile"] = ref_profile
        if prefs:
            plan["preferences_enabled"] = bool(prefs.get("enabled", True))
        pin_plan_assets(plan)
        plan = ensure_schema_v2(plan)

        inputs = {path.resolve() for path in (args.video, args.index, args.cues, args.dialogue, args.whisper_weights, args.reference, args.prefs) if path is not None}
        inputs.update(Path(item["path"]).resolve() for item in data["items"])
        outputs = [path.resolve() for path in (args.output, args.export_csv, args.render, args.stem_wav, args.studio) if path]
        if inputs.intersection(outputs) or len(set(outputs)) != len(outputs):
            parser.error("Each output must use a separate path outside the input files")

        save_plan(plan, args.output)
        print(f"Planned {plan['layer_count']} SFX layers across {len(plan['detected_cuts_sec'])} beat(s) -> {args.output}")
        if args.explain:
            print(json.dumps({"style": style, "seed": args.seed, "engine": args.engine,
                              "brief": policy.to_dict() if policy else None,
                              "reference": ref_profile}, indent=2))
        if policy and policy.recognized_rules:
            print(f"Brief rules: {', '.join(policy.recognized_rules)}")
        if policy and policy.unsupported_terms:
            print(f"Unsupported brief terms: {', '.join(policy.unsupported_terms)}", file=sys.stderr)
        if args.export_csv is not None:
            export_cue_csv(plan, args.export_csv)
            print(f"Exported cue sheet CSV -> {args.export_csv}")
        if args.studio is not None:
            generate_review_studio(plan, args.studio)
            print(f"Generated Review Studio -> {args.studio}")
        for warning in plan["warnings"]:
            print(warning, file=sys.stderr)
        if args.render is not None:
            use_vad_eff = args.use_vad or bool(policy and policy.speech_protection and not args.dialogue)
            if args.repair:
                rep = run_auto_repair(plan, args.render.parent / f"{args.render.stem}_revisions",
                                      ceiling_dbtp=args.ceiling_dbtp, use_vad=use_vad_eff, dialogue_wav=args.dialogue)
                print(json.dumps(rep["history"], indent=2))
                return 0 if rep["passed"] else 1
            render_plan(plan, args.render, stem_wav=args.stem_wav, dialogue_wav=args.dialogue,
                        role_stems_dir=args.role_stems, use_vad=use_vad_eff)
            print(f"Rendered SFX mix -> {args.render}")
        return 0

    if args.command == "render":
        plan = ensure_schema_v2(load_plan(args.plan))
        missing, changed = verify_pinned_assets(plan)
        if missing:
            print(f"Missing media ({len(missing)}): {missing}. Use `sfx-tagger relink`.", file=sys.stderr)
            return 1
        if changed:
            print(f"Warning: {len(changed)} pinned media file(s) changed since planning.", file=sys.stderr)
        if args.repair:
            rep = run_auto_repair(plan, args.output.parent / f"{args.output.stem}_revisions",
                                  ceiling_dbtp=args.ceiling_dbtp, use_vad=args.use_vad, dialogue_wav=args.dialogue)
            print(json.dumps(rep["history"], indent=2))
            return 0 if rep["passed"] else 1
        render_plan(plan, args.output, stem_wav=args.stem_wav, dialogue_wav=args.dialogue,
                    role_stems_dir=args.role_stems, use_vad=args.use_vad)
        print(f"Rendered saved plan -> {args.output}")
        return 0

    if args.command in {"lock", "unlock"}:
        plan = ensure_schema_v2(load_plan(args.plan))
        count = set_lock(plan, args.target, locked=(args.command == "lock"), role=args.role)
        save_plan(plan, args.plan)
        print(f"{args.command.title()}ed {count} layer(s) in {args.plan}")
        return 0

    if args.command == "swap":
        plan = ensure_schema_v2(load_plan(args.plan))
        layer = swap_take(plan, args.target, role=args.role, take_number=args.take)
        save_plan(plan, args.plan)
        print(f"Swapped {layer['layer_id']} -> Take {args.take}: {layer['filename']} (gain={layer['gain_db']} dB)")
        return 0

    if args.command == "relink":
        plan = ensure_schema_v2(load_plan(args.plan))
        count = relink_asset(plan, args.old, args.new)
        save_plan(plan, args.plan)
        print(f"Relinked {count} reference(s) to {args.new}")
        return 0

    if args.command == "coverage":
        plan = ensure_schema_v2(load_plan(args.plan))
        cov = plan.get("coverage", [])
        if args.json:
            print(json.dumps(cov, indent=2))
        else:
            for c in cov:
                chosen = ",".join(c.get("chosen_layers", [])) or "SILENT"
                reason = f" | reason={c['skipped_reason']}" if c.get("skipped_reason") else ""
                print(f"{c['time_ms']:>6}ms | {c['element_id']} ({c['object_type']}/{c['phase']}) | {chosen}{reason}")
        return 0

    if args.command == "preset-export":
        plan = ensure_schema_v2(load_plan(args.plan))
        export_shareable_preset(plan, args.output, name=args.name)
        print(f"Exported shareable preset -> {args.output}")
        return 0

    if args.command == "studio":
        plan = ensure_schema_v2(load_plan(args.plan))
        generate_review_studio(plan, args.output)
        print(f"Generated Review Studio -> {args.output}")
        return 0

    if args.command == "serve":
        plan = ensure_schema_v2(load_plan(args.plan))
        serve_review_studio(plan, port=args.port)
        return 0

    if args.command == "qa":
        plan = ensure_schema_v2(load_plan(args.plan)) if args.plan else None
        report = measure_media_qa(
            args.media, plan=plan, role_stems_dir=args.role_stems,
            stem_wav=args.stem_wav, ceiling_dbtp=args.ceiling_dbtp, strict=args.strict,
        )
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            status = "PASS" if report["passed"] else "FAIL/WARN"
            print(
                f"[{status}] {report['file']} | dur={report['duration_sec']}s | fps={report['fps']} "
                f"(frame={report['frame_ms']}ms) | LUFS={report['integrated_lufs']} | "
                f"Peak={report['true_peak_dbtp']} dBTP | Clipped={report['clipped_samples']} | "
                f"MonoCorr={report['mono_correlation']} | SyncFails={len(report['sync_failures'])} "
                f"Unknown={report['unverified_sync_count']}"
            )
            for w in report["warnings"]:
                print(f"  - {w}", file=sys.stderr)
        return 0 if report["passed"] else 1

    if args.command == "prefs":
        if args.action == "inspect":
            print(json.dumps(load_preferences(args.file), indent=2))
        elif args.action in {"enable", "disable"}:
            print(json.dumps(set_preferences_enabled(args.file, args.action == "enable"), indent=2))
        else:
            if not args.audio_id:
                parser.error("accept/reject requires an audio_id")
            print(json.dumps(record_preference(args.file, args.audio_id, args.action), indent=2))
        return 0

    if args.command == "mcp":
        return serve_stdio(args.root)

    if args.command == "doctor":
        checks = run_doctor()
        if args.json:
            print(json.dumps(checks, indent=2))
        else:
            status = "READY" if checks["ready"] else "MISSING DEPENDENCIES"
            print(
                f"[{status}] OS={checks['os']} | Python={checks['python']} | "
                f"ffmpeg={bool(checks['ffmpeg'])} | filters_ok={checks['ffmpeg_filters_ok']} | "
                f"numpy={checks['numpy']} | earshot={checks['earshot_optional']} | CLAP={checks['clap_ai_optional']}"
            )
        return 0 if checks["ready"] else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
