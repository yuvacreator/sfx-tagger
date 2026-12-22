"""Optional scoped stdio MCP server for coding agents (zero external deps, strict root jail)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

from . import __version__
from .brief import parse_brief
from .index import load_index, search_index
from .planner import build_layered_plan
from .providers import make_sound
from .qa import measure_media_qa, run_doctor


def _safe_path(root: Path, user_path: str) -> Path:
    resolved_root = root.resolve()
    target = (resolved_root / user_path).resolve() if not Path(user_path).is_absolute() else Path(user_path).resolve()
    if resolved_root not in target.parents and target != resolved_root:
        raise ValueError(f"Path outside scoped root ({resolved_root}): {user_path}")
    return target


def list_tools() -> list[Dict[str, Any]]:
    return [
        {"name": "sfx_doctor", "description": "Check local environment readiness.", "inputSchema": {"type": "object", "properties": {}}},
        {
            "name": "sfx_search",
            "description": "Search an indexed SFX library inside the scoped root.",
            "inputSchema": {
                "type": "object",
                "required": ["index"],
                "properties": {
                    "index": {"type": "string"},
                    "query": {"type": "string"},
                    "style": {"type": "string"},
                    "limit": {"type": "integer"},
                },
            },
        },
        {
            "name": "sfx_make",
            "description": "Generate an original CPU procedural SFX WAV inside the scoped root.",
            "inputSchema": {
                "type": "object",
                "required": ["brief", "output"],
                "properties": {
                    "brief": {"type": "string"},
                    "output": {"type": "string"},
                    "duration_sec": {"type": "number"},
                    "seed": {"type": "integer"},
                },
            },
        },
        {
            "name": "sfx_plan",
            "description": "Build a Schema v2 editable SFX plan inside the scoped root.",
            "inputSchema": {
                "type": "object",
                "required": ["video", "index", "output"],
                "properties": {
                    "video": {"type": "string"},
                    "index": {"type": "string"},
                    "brief": {"type": "string"},
                    "output": {"type": "string"},
                },
            },
        },
        {
            "name": "sfx_qa",
            "description": "Run strict decoded audio QA on a media file inside the scoped root.",
            "inputSchema": {
                "type": "object",
                "required": ["media"],
                "properties": {"media": {"type": "string"}, "plan": {"type": "string"}},
            },
        },
    ]


def handle_call(root: Path, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "sfx_doctor":
        return run_doctor()
    if name == "sfx_search":
        idx = load_index(_safe_path(root, args["index"]))
        return {
            "matches": search_index(
                idx,
                query=args.get("query", ""),
                style=args.get("style"),
                limit=int(args.get("limit", 5)),
            )
        }
    if name == "sfx_make":
        out = _safe_path(root, args["output"])
        return make_sound(
            brief=args["brief"],
            output_path=out,
            duration_sec=float(args.get("duration_sec", 0.7)),
            seed=int(args.get("seed", 42)),
            engine="procedural",
        )
    if name == "sfx_plan":
        vid = _safe_path(root, args["video"])
        idx = load_index(_safe_path(root, args["index"]))
        out = _safe_path(root, args["output"])
        policy = parse_brief(args.get("brief"))
        plan = build_layered_plan(vid, idx, brief_policy=policy)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        return {"plan": str(out), "layer_count": plan["layer_count"], "warnings": plan["warnings"]}
    if name == "sfx_qa":
        media = _safe_path(root, args["media"])
        plan = json.loads(_safe_path(root, args["plan"]).read_text(encoding="utf-8")) if args.get("plan") else None
        return measure_media_qa(media, plan=plan, strict=True)
    raise ValueError(f"Unknown MCP tool: {name}")


def serve_stdio(root: Path) -> int:
    """Minimal JSON-RPC 2.0 MCP server loop over stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        req_id = req.get("id")
        method = req.get("method")
        try:
            if method == "initialize":
                result = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "sfx-tagger", "version": __version__},
                }
            elif method == "tools/list":
                result = {"tools": list_tools()}
            elif method == "tools/call":
                params = req.get("params") or {}
                payload = handle_call(root, params["name"], params.get("arguments") or {})
                result = {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]}
            else:
                raise ValueError(f"Unsupported MCP method: {method}")
            resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    return 0
