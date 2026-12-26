"""Hardened standalone Browser Review Studio (XSS-safe, Undo/Redo, A/B/C, loopback server)."""

from __future__ import annotations

import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Set
from urllib.parse import parse_qs, urlparse

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>SFX Tagger — Review Studio</title>
<style>
  :root {
    --bg: #100E0C; --card: #26231F; --accent: #FF6A1A; --text: #E8E0D5;
    --muted: #A39A8E; --border: #3B3630; --ok: #3EB489; --warn: #EAB308;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); padding: 20px; line-height: 1.45;
  }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; padding-bottom: 14px; border-bottom: 1px solid var(--border); margin-bottom: 18px;
  }
  h1 { margin: 0; font-size: 20px; letter-spacing: 0.4px; }
  h1 span { color: var(--accent); }
  .actions { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  button, .btn {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    padding: 7px 12px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 12px;
  }
  button.primary { background: var(--accent); color: #100E0C; border-color: var(--accent); }
  button.locked { border-color: var(--ok); color: var(--ok); }
  button.active { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent) inset; }
  button.muted { border-color: var(--warn); color: var(--warn); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .layout { display: grid; grid-template-columns: 1.2fr 1fr; gap: 18px; }
  @media (max-width: 900px) { .layout { grid-template-columns: 1fr; } }
  .panel { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px; }
  video { width: 100%; max-height: 400px; border-radius: 10px; background: #000; }
  .timeline {
    position: relative; height: 48px; background: #171411; border: 1px solid var(--border);
    border-radius: 8px; margin-top: 12px; overflow: hidden;
  }
  .marker {
    position: absolute; top: 6px; bottom: 6px; width: 7px; border-radius: 3px;
    background: var(--accent); cursor: pointer; transform: translateX(-50%); opacity: 0.9;
  }
  .marker.locked { background: var(--ok); }
  .marker.muted { background: #6B7280; opacity: 0.45; }
  .cue-list { max-height: 540px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; }
  .cue-card { background: #1B1815; border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
  .cue-card.selected { border-color: var(--accent); }
  .row { display: flex; justify-content: space-between; align-items: center; gap: 6px; flex-wrap: wrap; }
  .badge { font-size: 10px; text-transform: uppercase; letter-spacing: 0.5px; padding: 2px 7px; border-radius: 999px; background: #332E28; color: var(--text); }
  .meta { font-size: 12px; color: var(--muted); margin: 4px 0 8px; word-break: break-word; }
  .takes { display: flex; gap: 6px; flex-wrap: wrap; margin: 8px 0; }
  .sliders { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; font-size: 12px; }
  input[type=range] { width: 100%; accent-color: var(--accent); }
</style>
</head>
<body>
<header>
  <h1><span>//</span> SFX Tagger — Review Studio</h1>
  <div class="actions">
    <label class="btn">Relink Video <input id="videoFile" type="file" accept="video/*" hidden></label>
    <label class="btn">Relink Original <input id="origFile" type="file" accept="video/*,audio/*" hidden></label>
    <button id="modeToggle">Listening: Processed</button>
    <button id="live" hidden>Live SFX</button>
    <button id="loopBtn">Loop: Off</button>
    <button id="undoBtn" disabled>Undo</button>
    <button id="redoBtn" disabled>Redo</button>
    <button id="exportCsvBtn">Export CSV</button>
    <button id="exportBtn" class="primary">Export plan.json</button>
  </div>
</header>

<div class="layout">
  <div class="panel">
    <video id="player" controls></video>
    <output id="peak" class="meta" hidden></output>
    <div id="timeline" class="timeline" title="Click marker to jump with pre-roll"></div>
    <div class="meta" id="summary"></div>
    <div class="meta" id="coverageSummary"></div>
  </div>
  <div class="panel">
    <div class="cue-list" id="cueList"></div>
  </div>
</div>

<script>
let PLAN = __PLAN_JSON__;
const UNDO_STACK = [];
const REDO_STACK = [];
let soloIdx = null;
let listenOriginal = false;
let loopPreview = false;
let processedSrc = "";
let originalSrc = "";
let stopTimer = null;
let selectedIdx = 0;

function esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  })[c]);
}

const player = document.getElementById("player");
const timeline = document.getElementById("timeline");
const cueList = document.getElementById("cueList");
const summary = document.getElementById("summary");
const coverageSummary = document.getElementById("coverageSummary");
const undoBtn = document.getElementById("undoBtn");
const redoBtn = document.getElementById("redoBtn");
const modeToggle = document.getElementById("modeToggle");
const loopBtn = document.getElementById("loopBtn");

// Live audition uses the original picture plus individual local layers.
const liveButton = document.getElementById("live");
const buffers = new Map();
let context;
let meter;
let peakLevel = 0;
const peakOutput = document.getElementById("peak");
function showPeak() {
  if (!live) return;
  const samples = new Float32Array(meter.fftSize);
  meter.getFloatTimeDomainData(samples);
  for (const value of samples) peakLevel = Math.max(peakLevel, Math.abs(value));
  peakOutput.textContent = "Live SFX peak  " + (peakLevel ? (20 * Math.log10(peakLevel)).toFixed(1) + " dBFS" : "—");
  if (!player.paused) requestAnimationFrame(showPeak);
}
player.addEventListener("playing", () => {
  peakLevel = 0;
  showPeak();
});
let live = false;
let generation = 0;
let playing = [];
const mediaURL = path => "/media?path=" + encodeURIComponent(path);
liveButton.hidden = !__SERVED__;

function stopLayers() {
  generation++;
  playing.forEach(source => source.stop());
  playing = [];
}

function scheduleMix() {
  stopLayers();
  if (!live || player.paused || player.seeking || player.muted) return;
  const token = generation;
  PLAN.layers.forEach(async (layer, index) => {
    if (soloIdx === null ? layer.muted : index !== soloIdx) return;
    try {
      if (!buffers.has(layer.path)) {
        buffers.set(layer.path, fetch(mediaURL(layer.path))
          .then(response => response.arrayBuffer())
          .then(bytes => context.decodeAudioData(bytes)));
      }
      const buffer = await buffers.get(layer.path);
      if (generation !== token) return;
      const rate = layer.rate || 1;
      const start = (layer.start_ms + (layer.user_offset_ms || 0)) / 1000;
      const span = (layer.trim_end_ms - layer.trim_start_ms) / (1000 * rate);
      const elapsed = Math.max(0, player.currentTime - start);
      if (elapsed >= span) return;
      const when = context.currentTime + Math.max(0, start - player.currentTime) / player.playbackRate;
      const end = when + (span - elapsed) / player.playbackRate;
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.playbackRate.value = rate * player.playbackRate;
      const gain = context.createGain();
      const level = layer.volume * player.volume;
      gain.gain.setValueAtTime(0, when);
      gain.gain.linearRampToValueAtTime(level, Math.min(when + 0.002, (when + end) / 2));
      gain.gain.setValueAtTime(level, Math.max((when + end) / 2, end - 0.035));
      gain.gain.linearRampToValueAtTime(0, end);
      const pan = context.createStereoPanner();
      const from = layer.pan_start ?? layer.pan ?? 0;
      const to = layer.pan_end ?? layer.pan ?? 0;
      pan.pan.setValueAtTime(from + (to - from) * elapsed / span, when);
      pan.pan.linearRampToValueAtTime(to, end);
      source.connect(gain).connect(pan).connect(meter);
      source.start(when, layer.trim_start_ms / 1000 + elapsed * rate);
      source.stop(end);
      playing.push(source);
    } catch {
      buffers.delete(layer.path);
      if (token === generation) liveButton.textContent = "Missing audio: " + layer.filename;
    }
  });
}

liveButton.onclick = async () => {
  context ??= new AudioContext();
  await context.resume();
  if (!meter) {
    meter = context.createAnalyser();
    meter.fftSize = 4096;
    meter.connect(context.destination);
  }
  live = !live;
  peakOutput.hidden = !live;
  liveButton.textContent = live ? "Live SFX: On" : "Live SFX: Off";
  modeToggle.disabled = live;
  const time = player.currentTime;
  const resume = !player.paused;
  const original = originalSrc || mediaURL(PLAN.video);
  player.src = live || listenOriginal ? original : (processedSrc || original);
  player.currentTime = time;
  stopLayers();
  if (resume) await player.play();
};
for (const event of ["playing", "seeked", "ratechange", "volumechange"]) {
  player.addEventListener(event, scheduleMix);
}
for (const event of ["pause", "waiting", "seeking", "ended"]) player.addEventListener(event, stopLayers);

function updateUndoBtns() {
  undoBtn.disabled = UNDO_STACK.length === 0;
  redoBtn.disabled = REDO_STACK.length === 0;
}

function pushUndo() {
  UNDO_STACK.push(JSON.stringify(PLAN));
  if (UNDO_STACK.length > 40) UNDO_STACK.shift();
  REDO_STACK.length = 0;
  updateUndoBtns();
}

function stopScheduled() {
  if (stopTimer) { clearTimeout(stopTimer); stopTimer = null; }
  player.pause();
}

player.addEventListener("pause", () => clearTimeout(stopTimer));

document.getElementById("videoFile").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (f) { processedSrc = URL.createObjectURL(f); if (!live && !listenOriginal) player.src = processedSrc; }
});
document.getElementById("origFile").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (f) { originalSrc = URL.createObjectURL(f); if (!live && listenOriginal) player.src = originalSrc; }
});
modeToggle.addEventListener("click", () => {
  const t = player.currentTime || 0;
  listenOriginal = !listenOriginal;
  modeToggle.textContent = listenOriginal ? "Listening: Original" : "Listening: Processed";
  const next = listenOriginal ? (originalSrc || processedSrc) : (processedSrc || originalSrc);
  if (next && player.src !== next) { player.src = next; player.currentTime = t; }
});
loopBtn.addEventListener("click", () => {
  loopPreview = !loopPreview;
  loopBtn.textContent = loopPreview ? "Loop: On" : "Loop: Off";
  loopBtn.classList.toggle("active", loopPreview);
});
undoBtn.addEventListener("click", () => {
  if (!UNDO_STACK.length) return;
  REDO_STACK.push(JSON.stringify(PLAN));
  PLAN = JSON.parse(UNDO_STACK.pop());
  updateUndoBtns(); render();
});
redoBtn.addEventListener("click", () => {
  if (!REDO_STACK.length) return;
  UNDO_STACK.push(JSON.stringify(PLAN));
  PLAN = JSON.parse(REDO_STACK.pop());
  updateUndoBtns(); render();
});
document.getElementById("exportBtn").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(PLAN, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "mix_plan_reviewed.json";
  a.click();
});
document.getElementById("exportCsvBtn").addEventListener("click", () => {
  const cols = ["layer_id","beat_ms","start_ms","role","category","filename","gain_db","pan","locked"];
  const rows = [cols.join(",")];
  PLAN.layers.forEach(l => rows.push(cols.map(c => JSON.stringify(l[c] ?? "")).join(",")));
  const blob = new Blob([rows.join("\\n")], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "mix_cues_reviewed.csv";
  a.click();
});

function previewWindow(beatMs) {
  if (!player.src) return;
  stopScheduled();
  const pre = Math.max(0, (beatMs - 500) / 1000);
  player.currentTime = pre;
  player.play().catch(() => {});
  stopTimer = setTimeout(() => {
    if (loopPreview) previewWindow(beatMs);
    else player.pause();
  }, 1500);
}

function render() {
  scheduleMix();
  timeline.innerHTML = "";
  cueList.innerHTML = "";
  const durMs = Math.max(1, Math.round((PLAN.duration_sec || 1) * 1000));
  summary.textContent = `Style: ${PLAN.style} | Duration: ${PLAN.duration_sec}s | Active layers: ${PLAN.layers.filter(l => !l.muted).length}/${PLAN.layers.length}`;
  if (PLAN.coverage) {
    const silent = PLAN.coverage.filter(c => !c.chosen_layers || !c.chosen_layers.length).length;
    coverageSummary.textContent = `Coverage: ${PLAN.coverage.length} element phases (${silent} silent/skipped)`;
  }

  PLAN.layers.forEach((lyr, idx) => {
    const pct = Math.min(99, Math.max(1, (((lyr.beat_ms || 0) + (lyr.user_offset_ms || 0)) / durMs) * 100));
    const mk = document.createElement("div");
    mk.className = "marker" + (lyr.locked ? " locked" : "") + (lyr.muted ? " muted" : "");
    mk.style.left = pct + "%";
    mk.title = `${((lyr.beat_ms || 0)/1000).toFixed(2)}s ${lyr.role}: ${lyr.filename}`;
    mk.addEventListener("click", () => { selectedIdx = idx; previewWindow((lyr.beat_ms || 0) + (lyr.user_offset_ms || 0)); render(); });
    timeline.appendChild(mk);

    const card = document.createElement("div");
    card.className = "cue-card" + (idx === selectedIdx ? " selected" : "");

    const headerRow = document.createElement("div");
    headerRow.className = "row";
    const infoLeft = document.createElement("div");
    infoLeft.innerHTML = `<span class="badge">${esc(lyr.role)}</span> <span class="badge">${esc(lyr.object_type || lyr.event || "cue")}</span> <strong>${((lyr.beat_ms || 0)/1000).toFixed(2)}s</strong>`;
    const btnRight = document.createElement("div");
    btnRight.className = "row";

    const mkBtn = (label, cls, fn) => {
      const b = document.createElement("button");
      b.textContent = label;
      if (cls) b.className = cls;
      b.addEventListener("click", fn);
      return b;
    };
    btnRight.appendChild(mkBtn("Preview", "", () => { selectedIdx = idx; previewWindow((lyr.beat_ms || 0) + (lyr.user_offset_ms || 0)); render(); }));
    btnRight.appendChild(mkBtn("Solo", soloIdx === idx ? "active" : "", () => { soloIdx = soloIdx === idx ? null : idx; render(); }));
    btnRight.appendChild(mkBtn(lyr.muted ? "Muted" : "Mute", lyr.muted ? "muted" : "", () => { pushUndo(); soloIdx = null; lyr.muted = !lyr.muted; render(); }));
    btnRight.appendChild(mkBtn(lyr.locked ? "Locked" : "Unlock", lyr.locked ? "locked" : "", () => { pushUndo(); lyr.locked = !lyr.locked; render(); }));
    headerRow.append(infoLeft, btnRight);
    card.appendChild(headerRow);

    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = `${lyr.layer_id || ""} | ${lyr.filename || ""} | ${lyr.category || ""} | ${lyr.ucs_cat_id || "—"} | ${lyr.reason || ""}`;
    card.appendChild(meta);

    const alts = lyr.alternatives || [];
    if (alts.length) {
      const takesDiv = document.createElement("div");
      takesDiv.className = "takes";
      alts.forEach((alt, i) => {
        const b = mkBtn(`Take ${i+1}: ${alt.filename || ""}`, (lyr.selected_take || 1) === i + 1 ? "active" : "", () => {
          if (lyr.locked || (lyr.selected_take || 1) === i + 1) return;
          pushUndo();
          const keepOff = lyr.user_offset_ms || 0;
          const keepPan = lyr.user_pan;
          ["path","filename","category","ucs_cat_id","start_ms","peak_ms","anchor_ms","anchor_mode",
           "trim_start_ms","trim_end_ms","volume","gain_db","rate","pan","pan_start","pan_end","pan_direction","fit_score","reason"].forEach(k => {
            if (k in alt) lyr[k] = alt[k];
          });
          lyr.user_offset_ms = keepOff;
          if (keepPan !== undefined) { lyr.pan = keepPan; lyr.pan_start = keepPan; lyr.pan_end = keepPan; }
          lyr.selected_take = i + 1;
          render();
        });
        b.disabled = !!lyr.locked;
        takesDiv.appendChild(b);
      });
      card.appendChild(takesDiv);
    }

    const sliders = document.createElement("div");
    sliders.className = "sliders";
    const mkSlider = (label, min, max, step, val, onChange) => {
      const lbl = document.createElement("label");
      lbl.textContent = label + " ";
      const inp = document.createElement("input");
      inp.type = "range"; inp.min = min; inp.max = max; inp.step = step; inp.value = val;
      inp.disabled = !!lyr.locked;
      inp.addEventListener("change", () => onChange(parseFloat(inp.value)));
      lbl.appendChild(inp);
      return lbl;
    };
    sliders.appendChild(mkSlider(`Gain (${(lyr.gain_db ?? 0).toFixed(1)}dB)`, -24, 9, 0.5, lyr.gain_db ?? 0, (db) => {
      if (lyr.locked) return; pushUndo(); lyr.gain_db = db; lyr.volume = Number((10 ** (db / 20)).toFixed(6)); render();
    }));
    sliders.appendChild(mkSlider(`Pan (${(lyr.pan ?? 0).toFixed(2)})`, -1, 1, 0.05, lyr.pan ?? 0, (p) => {
      if (lyr.locked) return; pushUndo(); lyr.pan = p; lyr.pan_start = p; lyr.pan_end = p; lyr.user_pan = p; render();
    }));
    sliders.appendChild(mkSlider(`Offset (${lyr.user_offset_ms ?? 0}ms)`, -250, 250, 10, lyr.user_offset_ms ?? 0, (o) => {
      if (lyr.locked) return; pushUndo(); lyr.user_offset_ms = Math.round(o); render();
    }));
    card.appendChild(sliders);
    cueList.appendChild(card);
  });
}

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  if (e.code === "Space") { e.preventDefault(); player.paused ? player.play().catch(()=>{}) : player.pause(); }
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
    e.preventDefault();
    if (e.shiftKey) redoBtn.click(); else undoBtn.click();
  }
});

render();
</script>
</body>
</html>
"""


def generate_review_studio(plan: Dict, output_html: Path) -> Path:
    """Write a standalone, XSS-safe, cross-platform browser Review Studio HTML file."""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    safe_json = json.dumps(plan).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    html = HTML_TEMPLATE.replace("__SERVED__", "false").replace("__PLAN_JSON__", safe_json)
    output_html.write_text(html, encoding="utf-8")
    return output_html


def serve_review_studio(plan: Dict, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Serve Review Studio strictly on loopback (127.0.0.1) for approved plan media only."""
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Review Studio server must bind strictly to loopback (127.0.0.1).")

    approved: Set[Path] = set()
    if plan.get("video"):
        approved.add(Path(plan["video"]).resolve())
    for lyr in plan.get("layers", []):
        if lyr.get("path"):
            approved.add(Path(lyr["path"]).resolve())
        for alt in lyr.get("alternatives", []):
            if alt.get("path"):
                approved.add(Path(alt["path"]).resolve())

    safe_json = json.dumps(plan).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    page_bytes = HTML_TEMPLATE.replace("__SERVED__", "true").replace("__PLAN_JSON__", safe_json).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in {"/", "/index.html"}:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page_bytes)))
                self.end_headers()
                self.wfile.write(page_bytes)
                return
            if parsed.path == "/media":
                qs = parse_qs(parsed.query)
                raw = (qs.get("path") or [""])[0]
                target = Path(raw).resolve()
                if target not in approved or not target.is_file():
                    self.send_error(403, "Asset not approved")
                    return
                ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
                size = target.stat().st_size
                start, end = 0, size - 1
                requested = re.fullmatch(r"bytes=([0-9]+)-([0-9]*)", self.headers.get("Range", ""))
                if requested:
                    start = int(requested[1])
                    if requested[2]:
                        end = min(end, int(requested[2]))
                    if start > end:
                        self.send_error(416)
                        return
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                else:
                    self.send_response(200)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Type", ctype)
                remaining = end - start + 1
                self.send_header("Content-Length", str(remaining))
                self.end_headers()
                with target.open("rb") as stream:
                    stream.seek(start)
                    while remaining:
                        block = stream.read(min(remaining, 65536))
                        if not block:
                            break
                        try:
                            self.wfile.write(block)
                        except (BrokenPipeError, ConnectionResetError):
                            break
                        remaining -= len(block)
                return
            self.send_error(404)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Serving SFX Review Studio at http://{host}:{port}/ (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
