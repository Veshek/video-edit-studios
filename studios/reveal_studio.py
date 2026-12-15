#!/usr/bin/env python3
"""
Reveal & Focus Compositor Studio (shared JSON-state tool for user + AI).

Built for cinematic object/product reveal shots:
  1. Reversed / landing foreground clip -> seamless handoff to transparent Subject Cutout PNG
  2. Background scene clip fading in BEHIND the cutout subject (draggable BG Fade-In curve)
  3. Rack-focus Blur -> Sharp curve + subtle Zoom Push curve on the subject
  4. Draggable, resizable, rotatable Yellow Label Highlighter (multiply blend, L->R sweep)
  5. Draggable Audio Volume Riser curve + optional Muffled -> Clear low-pass sweep
  6. Shared JSON state (Auto-Save every 2s) + 1-click Export -> HyperFrames or standalone MP4
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import librosa
import numpy as np


def probe_duration(path: Path) -> float:
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
        return max(0.2, float(out))
    except Exception:
        return 5.0


def eval_curve(t: float, pts: list[dict] | None, default: float = 1.0) -> float:
    if not pts:
        return default
    if t <= pts[0]["t"]:
        return float(pts[0]["v"])
    if t >= pts[-1]["t"]:
        return float(pts[-1]["v"])
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if a["t"] <= t <= b["t"]:
            u = (t - a["t"]) / max(1e-6, b["t"] - a["t"])
            return float(a["v"]) * (1.0 - u) + float(b["v"]) * u
    return float(pts[-1]["v"])


class RevealStudioState:
    def __init__(self, clips_dir: Path, cutout_path: Path, audio_path: Path,
                 state_file: Path, hf_dir: Path, out_dir: Path):
        self.clips_dir = clips_dir.resolve()
        self.cutout_path = cutout_path.resolve()
        self.audio_path = audio_path.resolve()
        self.state_file = state_file.resolve()
        self.hf_dir = hf_dir.resolve()
        self.out_dir = out_dir.resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.state_file.parent.mkdir(parents=True, exist_ok=True)

        print(f"Loading waveform ({self.audio_path.name})...")
        self.y_full, self.sr_full = librosa.load(str(self.audio_path), sr=8000, mono=True)
        self.audio_total_dur = len(self.y_full) / float(self.sr_full)

        # Defaults
        self.data: dict = {
            "fg_clip": "IMG_0989-reversed.mp4",
            "bg_clip": "clip-finasteride-5m36-5m50.mp4",
            "bg_start": 0.0,
            "hold_after_s": 1.45,
            "use_cutout": True,
            "audio_start": 0.0,
            "duration": 6.5,
            "bpm": 155.0,
            "aspect": "9:16",
            "max_blur_px": 16.0,
            "max_zoom": 1.14,
            "audio_muffle": True,
            "comp_name": "finasteride-reveal",
            "curves": {
                "bg_opacity": [
                    {"t": 0.0, "v": 0.0},
                    {"t": 1.45, "v": 0.0},
                    {"t": 2.4, "v": 0.55},
                    {"t": 4.8, "v": 0.85},
                    {"t": 6.5, "v": 0.90},
                ],
                "focus": [
                    {"t": 0.0, "v": 1.0},
                    {"t": 1.45, "v": 0.15},
                    {"t": 4.6, "v": 1.0},
                    {"t": 6.5, "v": 1.0},
                ],
                "audio_vol": [
                    {"t": 0.0, "v": 0.15},
                    {"t": 1.45, "v": 0.22},
                    {"t": 5.2, "v": 1.0},
                    {"t": 6.5, "v": 1.0},
                ],
                "zoom": [
                    {"t": 0.0, "v": 0.0},
                    {"t": 1.45, "v": 0.0},
                    {"t": 6.5, "v": 1.0},
                ],
            },
            "highlight": {
                "enabled": True,
                "x_pct": 57.2,
                "y_pct": 58.2,
                "w_pct": 11.8,
                "h_pct": 4.2,
                "angle": 5.5,
                "start": 3.6,
                "end": 4.6,
                "color": "#FACC15",
                "opacity": 0.78,
            },
        }
        if self.state_file.exists():
            try:
                saved = json.loads(self.state_file.read_text(encoding="utf-8"))
                self._deep_merge(self.data, saved)
                print(f"Loaded state from {self.state_file.name}")
            except Exception as e:
                print(f"Warning loading state: {e}")

    def _deep_merge(self, dst: dict, src: dict):
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                self._deep_merge(dst[k], v)
            else:
                dst[k] = v

    def list_clips(self) -> list[str]:
        if not self.clips_dir.exists():
            return []
        return sorted([p.name for p in self.clips_dir.iterdir() if p.suffix.lower() in (".mp4", ".mov", ".webm")])

    def waveform_bins(self, n_bins: int = 360) -> list[float]:
        a0 = float(self.data.get("audio_start", 0.0))
        dur = max(0.5, float(self.data.get("duration", 6.5)))
        i0 = max(0, int(a0 * self.sr_full))
        i1 = min(len(self.y_full), int((a0 + dur) * self.sr_full))
        seg = self.y_full[i0:i1]
        if len(seg) < n_bins:
            return [0.1] * n_bins
        chunks = np.array_split(np.abs(seg), n_bins)
        peaks = [float(np.max(c)) if len(c) else 0.0 for c in chunks]
        mx = max(peaks) or 1.0
        return [round(p / mx, 3) for p in peaks]

    def save(self, payload: dict | None = None):
        if payload:
            clean = {k: v for k, v in payload.items() if k not in ("waveform", "clips", "has_cutout")}
            self._deep_merge(self.data, clean)
        self.state_file.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

    def export_hyperframes(self, payload: dict | None = None) -> dict:
        if payload:
            self.save(payload)
        d = self.data
        comp_id = re.sub(r"[^a-zA-Z0-9_-]", "-", str(d.get("comp_name") or "finasteride-reveal").strip()) or "finasteride-reveal"
        comps_dir = self.hf_dir / "compositions"
        ov_dir = self.hf_dir / "assets" / "overlays"
        comps_dir.mkdir(parents=True, exist_ok=True)
        ov_dir.mkdir(parents=True, exist_ok=True)

        cutout_name = self.cutout_path.name
        if self.cutout_path.exists():
            shutil.copy2(self.cutout_path, ov_dir / cutout_name)

        W, H = (1080, 1920) if d.get("aspect", "9:16") == "9:16" else (1920, 1080)
        dur = float(d.get("duration", 6.5))
        fg_clip = str(d.get("fg_clip", "IMG_0989-reversed.mp4"))
        bg_clip = str(d.get("bg_clip", "clip-finasteride-5m36-5m50.mp4"))
        cfg_json = json.dumps({
            "dur": dur,
            "hold_after_s": float(d.get("hold_after_s", 1.45)),
            "use_cutout": bool(d.get("use_cutout", True)),
            "bg_start": float(d.get("bg_start", 0.0)),
            "max_blur_px": float(d.get("max_blur_px", 16.0)),
            "max_zoom": float(d.get("max_zoom", 1.14)),
            "curves": d.get("curves", {}),
            "highlight": d.get("highlight", {}),
        })

        # Center 16:9 letterbox box inside 9:16 (or full 16:9)
        frame_w = W
        frame_h = int(round(W * 9 / 16)) if H > W else H
        frame_top = (H - frame_h) // 2

        html = f'''<template>
  <style>
    #root {{
      position: relative;
      width: {W}px;
      height: {H}px;
      overflow: hidden;
      background: #0b0d14;
    }}
    #frame-box {{
      position: absolute;
      left: 0;
      top: {frame_top}px;
      width: {frame_w}px;
      height: {frame_h}px;
      overflow: hidden;
      background: #000;
    }}
    .layer-media {{
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      object-fit: cover;
      transform-origin: center center;
    }}
    #hl-box {{
      position: absolute;
      pointer-events: none;
      mix-blend-mode: multiply;
      border-radius: 4px;
      transform-origin: center center;
    }}
  </style>
  <div id="root" data-composition-id="{comp_id}" data-start="0" data-duration="{dur:.3f}" data-width="{W}" data-height="{H}">
    <div id="frame-box">
      <video id="bg-vid" class="layer-media" src="assets/clips/{bg_clip}" muted playsinline style="z-index:2;opacity:0;"></video>
      <video id="fg-vid" class="layer-media" src="assets/clips/{fg_clip}" muted playsinline style="z-index:4;"></video>
      <div id="bottle-group" style="position:absolute;inset:0;z-index:6;transform-origin:center center;opacity:0;">
        <img id="cutout-img" class="layer-media" src="assets/overlays/{cutout_name}" style="z-index:6;" />
        <div id="hl-box" style="z-index:8;"></div>
      </div>
    </div>
  </div>
  <script>
    (() => {{
      const CFG = {cfg_json};
      const bgVid = document.getElementById("bg-vid");
      const fgVid = document.getElementById("fg-vid");
      const bottleGrp = document.getElementById("bottle-group");
      const hlBox = document.getElementById("hl-box");

      function evalC(pts, t, fb) {{
        if (!pts || !pts.length) return fb;
        if (t <= pts[0].t) return pts[0].v;
        if (t >= pts[pts.length - 1].t) return pts[pts.length - 1].v;
        for (let i = 0; i < pts.length - 1; i++) {{
          const a = pts[i], b = pts[i + 1];
          if (t >= a.t && t <= b.t) {{
            const u = (t - a.t) / Math.max(1e-6, b.t - a.t);
            return a.v * (1 - u) + b.v * u;
          }}
        }}
        return pts[pts.length - 1].v;
      }}

      function renderAt(t) {{
        const hold = CFG.hold_after_s;
        const bgOp = Math.max(0, Math.min(1, evalC(CFG.curves.bg_opacity, t, 0)));
        const foc = Math.max(0, Math.min(1, evalC(CFG.curves.focus, t, 1)));
        const zm = Math.max(0, Math.min(1, evalC(CFG.curves.zoom, t, 0)));
        const blurPx = (1 - foc) * CFG.max_blur_px;
        const scale = 1 + zm * (CFG.max_zoom - 1);

        if (fgVid.readyState >= 1) {{
          const ft = Math.min(hold, Math.max(0, t));
          if (Math.abs(fgVid.currentTime - ft) > 0.04) fgVid.currentTime = ft;
        }}
        if (bgVid.readyState >= 1) {{
          const bt = Math.max(0, CFG.bg_start + Math.max(0, t - hold));
          if (Math.abs(bgVid.currentTime - bt) > 0.04) bgVid.currentTime = bt;
        }}

        bgVid.style.opacity = String(bgOp);
        if (t < hold || !CFG.use_cutout) {{
          fgVid.style.opacity = String(1 - bgOp * 0.85);
          fgVid.style.filter = `blur(${{blurPx.toFixed(2)}}px)`;
          fgVid.style.transform = `scale(${{scale.toFixed(4)}})`;
          bottleGrp.style.opacity = "0";
        }} else {{
          fgVid.style.opacity = String(Math.max(0, 1 - bgOp));
          fgVid.style.filter = `blur(${{(blurPx * 0.6).toFixed(2)}}px)`;
          fgVid.style.transform = `scale(${{scale.toFixed(4)}})`;
          bottleGrp.style.opacity = "1";
          bottleGrp.style.filter = `blur(${{blurPx.toFixed(2)}}px)`;
          bottleGrp.style.transform = `scale(${{scale.toFixed(4)}})`;
        }}

        const hl = CFG.highlight || {{}};
        if (hl.enabled) {{
          const p = Math.max(0, Math.min(1, (t - hl.start) / Math.max(0.01, hl.end - hl.start)));
          hlBox.style.left = (hl.x_pct - hl.w_pct / 2) + "%";
          hlBox.style.top = (hl.y_pct - hl.h_pct / 2) + "%";
          hlBox.style.width = hl.w_pct + "%";
          hlBox.style.height = hl.h_pct + "%";
          hlBox.style.background = hl.color || "#FACC15";
          hlBox.style.opacity = p > 0 ? String(hl.opacity ?? 0.72) : "0";
          hlBox.style.transform = `rotate(${{hl.angle || 0}}deg)`;
          hlBox.style.clipPath = `inset(0 ${{(100 * (1 - p)).toFixed(2)}}% 0 0)`;
        }} else {{
          hlBox.style.opacity = "0";
        }}
      }}

      const proxy = {{ t: 0 }};
      const tl = gsap.timeline({{ paused: true }});
      tl.to(proxy, {{ t: CFG.dur, duration: CFG.dur, ease: "none", onUpdate: () => renderAt(proxy.t) }}, 0);
      window.__timelines = window.__timelines || {{}};
      window.__timelines["{comp_id}"] = tl;
      renderAt(0);
    }})();
  </script>
</template>
'''
        out_path = comps_dir / f"{comp_id}.html"
        out_path.write_text(html, encoding="utf-8")
        return {
            "ok": True,
            "comp_id": comp_id,
            "file": str(out_path),
            "mount_tag": (
                f'<div id="{comp_id}-layer" class="clip" data-start="0" data-duration="{dur:.3f}" '
                f'data-track-index="3" data-track-kind="graphics" data-composition-id="{comp_id}" '
                f'data-composition-src="compositions/{comp_id}.html" '
                f'style="position:absolute;inset:0;z-index:45;pointer-events:none;"></div>'
            ),
        }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Reveal &amp; Focus Compositor Studio</title>
<style>
  :root { --bg:#080b12; --panel:#101522; --panel2:#161d2f; --border:#24304a; --cyan:#00f0ff; --pink:#ff2d95; --amber:#facc15; --green:#4ade80; --txt:#e2e8f0; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--txt); font-family:Inter,system-ui,sans-serif; font-size:13px; }
  header { display:flex; align-items:center; justify-content:space-between; gap:12px; padding:10px 16px; background:var(--panel); border-bottom:1px solid var(--border); flex-wrap:wrap; }
  h1 { margin:0; font-size:15px; letter-spacing:.02em; color:#fff; }
  .pill { background:#0b101c; border:1px solid var(--border); border-radius:99px; padding:2px; display:inline-flex; gap:2px; }
  button, select, input { background:#182035; color:#fff; border:1px solid #2b3957; border-radius:7px; padding:5px 10px; font-size:12px; cursor:pointer; }
  button:hover { border-color:var(--cyan); }
  button.primary { background:#0ea5e9; border-color:#38bdf8; color:#04101c; font-weight:700; }
  button.pink { background:#be185d; border-color:#f472b6; color:#fff; font-weight:700; }
  .pill button { border:none; border-radius:99px; background:transparent; color:#94a3b8; padding:4px 10px; }
  .pill button.active { background:#00f0ff; color:#04101c; font-weight:800; }
  .main { display:grid; grid-template-columns: 420px 1fr; gap:14px; padding:14px; max-width:1680px; margin:0 auto; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:12px; margin-bottom:12px; }
  .card-head { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:10px; flex-wrap:wrap; }
  .card-title { font-weight:700; color:#fff; font-size:13px; }
  .stage-wrap { display:flex; flex-direction:column; align-items:center; gap:10px; }
  .stage { position:relative; width:360px; height:640px; background:#0b0d14; border:2px solid var(--border); border-radius:12px; overflow:hidden; user-select:none; }
  .stage.wide { width:400px; height:225px; }
  .frame-box { position:absolute; left:0; width:100%; background:#000; overflow:hidden; }
  .layer-media { position:absolute; inset:0; width:100%; height:100%; object-fit:cover; transform-origin:center center; pointer-events:none; }
  #hlBox { position:absolute; mix-blend-mode:multiply; border-radius:3px; transform-origin:center center; cursor:grab; }
  #hlBox.selected { outline:2px dashed #fff; box-shadow:0 0 0 1px #000; }
  #hlHandle { position:absolute; right:-6px; bottom:-6px; width:12px; height:12px; border-radius:50%; background:#00f0ff; border:2px solid #000; cursor:nwse-resize; }
  .wave-wrap { position:relative; width:100%; height:190px; border:1px solid var(--border); border-radius:10px; overflow:hidden; background:#080b12; cursor:crosshair; }
  canvas.fill { position:absolute; inset:0; width:100%; height:100%; display:block; }
  .grid3 { display:grid; grid-template-columns:repeat(3, 1fr); gap:8px; }
  .grid4 { display:grid; grid-template-columns:repeat(4, 1fr); gap:8px; }
  .field { display:flex; flex-direction:column; gap:4px; }
  .field label { font-size:11px; color:#94a3b8; }
  .tc { font-family:ui-monospace,monospace; font-size:13px; color:var(--cyan); }
  .status { font-size:12px; color:#94a3b8; }
</style>
</head>
<body>
<header>
  <div style="display:flex;align-items:center;gap:10px;">
    <h1>🎬 Reveal &amp; Focus Compositor Studio</h1>
    <div class="pill">
      <button id="btnAsp916" class="active" onclick="setAspect('9:16')">9:16 Vertical</button>
      <button id="btnAsp169" onclick="setAspect('16:9')">16:9 Horizontal</button>
    </div>
  </div>
  <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
    <span id="status" class="status">Ready</span>
    <button onclick="saveState()">Save JSON</button>
    <input id="compName" type="text" value="finasteride-reveal" style="width:140px;" title="HyperFrames composition name" />
    <button class="pink" onclick="exportHF()">Export → HyperFrames</button>
  </div>
</header>

<div class="main">
  <div class="stage-wrap">
    <div id="stage" class="stage">
      <div id="frameBox" class="frame-box">
        <video id="bgVid" class="layer-media" muted playsinline preload="auto" style="z-index:2;"></video>
        <video id="fgVid" class="layer-media" muted playsinline preload="auto" style="z-index:4;"></video>
        <div id="bottleGrp" style="position:absolute;inset:0;z-index:6;transform-origin:center center;">
          <img id="cutoutImg" class="layer-media" src="/media/cutout" style="z-index:6;" />
          <div id="hlBox" class="selected" style="z-index:8;"><div id="hlHandle"></div></div>
        </div>
      </div>
    </div>
    <div style="display:flex;align-items:center;gap:10px;width:360px;justify-content:space-between;">
      <button id="playBtn" class="primary" onclick="togglePlay()">▶ Play</button>
      <span id="tc" class="tc">0.00s / 6.50s</span>
      <label style="display:inline-flex;align-items:center;gap:4px;font-size:11.5px;color:#cbd5e1;cursor:pointer;">
        <input id="chkMuffle" type="checkbox" checked onchange="STATE.audio_muffle=this.checked;" /> Muffled→Clear Audio
      </label>
    </div>
    <div style="font-size:11px;color:#94a3b8;text-align:center;max-width:360px;">
      Drag the <b>yellow box</b> directly over <b>FINASTERIDE</b> on the bottle · Drag cyan corner dot to resize
    </div>
  </div>

  <div>
    <!-- 1. Foreground & Background Layers -->
    <div class="card">
      <div class="card-head">
        <span class="card-title">1. Layers (Reversed Bottle Foreground + Fading Background Scene)</span>
        <label style="display:inline-flex;align-items:center;gap:5px;font-size:12px;color:var(--cyan);cursor:pointer;">
          <input id="chkCutout" type="checkbox" checked onchange="STATE.use_cutout=this.checked; renderFrame(curT);" />
          Use Transparent Bottle Cutout (BG behind bottle)
        </label>
      </div>
      <div class="grid4">
        <div class="field"><label>Foreground Clip (Landing)</label><select id="selFg" onchange="onClipChange()"></select></div>
        <div class="field"><label>Background Scene Clip</label><select id="selBg" onchange="onClipChange()"></select></div>
        <div class="field"><label>Hold &amp; Reveal After (s)</label><input id="numHold" type="number" step="0.05" onchange="STATE.hold_after_s=parseFloat(this.value)||0; renderFrame(curT);" /></div>
        <div class="field"><label>BG Clip Start Offset (s)</label><input id="numBgStart" type="number" step="0.1" onchange="STATE.bg_start=parseFloat(this.value)||0; renderFrame(curT);" /></div>
      </div>
      <div class="grid4" style="margin-top:8px;">
        <div class="field"><label>Audio Start (s)</label><input id="numAudStart" type="number" step="0.1" onchange="applyAudioTiming()" /></div>
        <div class="field"><label>Total Duration (s)</label><input id="numDur" type="number" step="0.25" onchange="applyAudioTiming()" /></div>
        <div class="field"><label>Max Blur (px): <span id="lblBlur">16</span></label><input id="rngBlur" type="range" min="0" max="32" step="1" oninput="STATE.max_blur_px=parseFloat(this.value); document.getElementById('lblBlur').textContent=this.value; renderFrame(curT);" /></div>
        <div class="field"><label>Max Zoom: <span id="lblZoom">1.14×</span></label><input id="rngZoom" type="range" min="1.0" max="1.35" step="0.01" oninput="STATE.max_zoom=parseFloat(this.value); document.getElementById('lblZoom').textContent=parseFloat(this.value).toFixed(2)+'×'; renderFrame(curT);" /></div>
      </div>
    </div>

    <!-- 2. Multi-Curve Waveform Automation -->
    <div class="card">
      <div class="card-head">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <span class="card-title">2. Automation Curves over Audio Waveform</span>
          <div class="pill">
            <button id="tab_bg_opacity" class="active" onclick="setCurveTab('bg_opacity')">🎬 BG Fade-In</button>
            <button id="tab_focus" onclick="setCurveTab('focus')">🔍 Bottle Focus</button>
            <button id="tab_audio_vol" onclick="setCurveTab('audio_vol')">🔊 Audio Riser</button>
            <button id="tab_zoom" onclick="setCurveTab('zoom')">🔭 Zoom Push</button>
          </div>
        </div>
        <span id="curveHint" style="font-size:11px;color:var(--cyan);">Up = 100% · Down = 0% · Click Add · Double-Click Delete</span>
      </div>
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
        <span style="font-size:11px;color:var(--cyan);font-weight:700;">PLAYHEAD</span>
        <input type="range" id="playheadScrub" min="0" max="6.5" step="0.01" value="0" style="flex:1;accent-color:#00f0ff;height:14px;cursor:ew-resize;" oninput="seekTo(parseFloat(this.value)||0)" />
        <span style="font-size:10.5px;color:#94a3b8;">Swipe ⇄ / Shift+Scroll</span>
        <span id="scrubTc" style="font-family:ui-monospace,monospace;font-size:11.5px;color:#fff;min-width:48px;text-align:right;">0.00s</span>
      </div>
      <div id="waveWrap" class="wave-wrap">
        <canvas id="waveCanvas" class="fill"></canvas>
      </div>
    </div>

    <!-- 3. Yellow Label Highlighter -->
    <div class="card">
      <div class="card-head">
        <span class="card-title">3. Yellow Label Highlighter (Sweeps Left → Right over FINASTERIDE)</span>
        <label style="display:inline-flex;align-items:center;gap:5px;font-size:12px;color:var(--amber);cursor:pointer;">
          <input id="chkHl" type="checkbox" checked onchange="STATE.highlight.enabled=this.checked; renderFrame(curT);" /> Enabled
        </label>
      </div>
      <div class="grid4">
        <div class="field"><label>Sweep Start (s)</label><input id="hlStart" type="number" step="0.05" oninput="STATE.highlight.start=parseFloat(this.value)||0; renderFrame(curT);" /></div>
        <div class="field"><label>Sweep End (s)</label><input id="hlEnd" type="number" step="0.05" oninput="STATE.highlight.end=parseFloat(this.value)||0; renderFrame(curT);" /></div>
        <div class="field"><label>Angle (°): <span id="lblAng">4°</span></label><input id="hlAng" type="range" min="-35" max="35" step="0.5" oninput="STATE.highlight.angle=parseFloat(this.value); document.getElementById('lblAng').textContent=this.value+'°'; renderFrame(curT);" /></div>
        <div class="field"><label>Opacity: <span id="lblHlOp">72%</span></label><input id="hlOp" type="range" min="0.1" max="1" step="0.02" oninput="STATE.highlight.opacity=parseFloat(this.value); document.getElementById('lblHlOp').textContent=Math.round(this.value*100)+'%'; renderFrame(curT);" /></div>
      </div>
      <div class="grid4" style="margin-top:8px;">
        <div class="field"><label>X (%)</label><input id="hlX" type="number" step="0.2" oninput="STATE.highlight.x_pct=parseFloat(this.value)||0; renderFrame(curT);" /></div>
        <div class="field"><label>Y (%)</label><input id="hlY" type="number" step="0.2" oninput="STATE.highlight.y_pct=parseFloat(this.value)||0; renderFrame(curT);" /></div>
        <div class="field"><label>Width (%)</label><input id="hlW" type="number" step="0.2" oninput="STATE.highlight.w_pct=parseFloat(this.value)||1; renderFrame(curT);" /></div>
        <div class="field"><label>Height (%)</label><input id="hlH" type="number" step="0.1" oninput="STATE.highlight.h_pct=parseFloat(this.value)||1; renderFrame(curT);" /></div>
      </div>
    </div>
  </div>
</div>

<audio id="aud" src="/media/audio" preload="auto" crossorigin="anonymous"></audio>

<script>
let STATE = null;
let activeCurve = "bg_opacity";
let curT = 0;
let playing = false;
let rafId = null;
let dragPtIdx = -1, hoverPtIdx = -1, scrubDragging = false;
let audioCtx = null, gainNode = null, filterNode = null;

const CURVE_META = {
  bg_opacity: { color: "#00f0ff", fill: "rgba(0,240,255,0.18)", hint: "BG Fade-In · Up=100% Visible / Down=0% Hidden" },
  focus:      { color: "#facc15", fill: "rgba(250,204,21,0.18)", hint: "Bottle Focus · Up=Sharp 0px / Down=Blurry" },
  audio_vol:  { color: "#4ade80", fill: "rgba(74,222,128,0.18)", hint: "Audio Riser · Up=100% Loud & Clear / Down=Quiet & Muffled" },
  zoom:       { color: "#ff2d95", fill: "rgba(255,45,149,0.18)", hint: "Zoom Push · Up=Max Zoom / Down=1.00×" },
};

const stage = document.getElementById("stage");
const frameBox = document.getElementById("frameBox");
const fgVid = document.getElementById("fgVid");
const bgVid = document.getElementById("bgVid");
const bottleGrp = document.getElementById("bottleGrp");
const hlBox = document.getElementById("hlBox");
const hlHandle = document.getElementById("hlHandle");
const aud = document.getElementById("aud");
const waveWrap = document.getElementById("waveWrap");
const waveCanvas = document.getElementById("waveCanvas");
const waveCtx = waveCanvas.getContext("2d");

function ensureWebAudio() {
  if (audioCtx) return;
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC) return;
  audioCtx = new AC();
  const src = audioCtx.createMediaElementSource(aud);
  filterNode = audioCtx.createBiquadFilter();
  filterNode.type = "lowpass";
  filterNode.frequency.value = 20000;
  gainNode = audioCtx.createGain();
  gainNode.gain.value = 1.0;
  src.connect(filterNode);
  filterNode.connect(gainNode);
  gainNode.connect(audioCtx.destination);
}

function evalPts(pts, t, fb) {
  if (!pts || !pts.length) return fb;
  if (t <= pts[0].t) return pts[0].v;
  if (t >= pts[pts.length - 1].t) return pts[pts.length - 1].v;
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i], b = pts[i + 1];
    if (t >= a.t && t <= b.t) {
      const u = (t - a.t) / Math.max(1e-6, b.t - a.t);
      return a.v * (1 - u) + b.v * u;
    }
  }
  return pts[pts.length - 1].v;
}

function layoutStage() {
  const isVert = STATE.aspect === "9:16";
  stage.classList.toggle("wide", !isVert);
  document.getElementById("btnAsp916").classList.toggle("active", isVert);
  document.getElementById("btnAsp169").classList.toggle("active", !isVert);
  if (isVert) {
    const fh = Math.round(360 * 9 / 16);
    frameBox.style.height = fh + "px";
    frameBox.style.top = Math.round((640 - fh) / 2) + "px";
  } else {
    frameBox.style.height = "100%";
    frameBox.style.top = "0px";
  }
}

function setAspect(a) { STATE.aspect = a; layoutStage(); renderFrame(curT); }

function setCurveTab(k) {
  activeCurve = k; dragPtIdx = -1; hoverPtIdx = -1;
  for (const id of Object.keys(CURVE_META)) {
    document.getElementById("tab_" + id)?.classList.toggle("active", id === k);
  }
  const m = CURVE_META[k];
  const h = document.getElementById("curveHint");
  h.style.color = m.color; h.textContent = m.hint;
  drawWave();
}

function syncUI() {
  document.getElementById("compName").value = STATE.comp_name || "finasteride-reveal";
  document.getElementById("chkCutout").checked = !!STATE.use_cutout;
  document.getElementById("chkMuffle").checked = !!STATE.audio_muffle;
  document.getElementById("numHold").value = STATE.hold_after_s;
  document.getElementById("numBgStart").value = STATE.bg_start;
  document.getElementById("numAudStart").value = STATE.audio_start;
  document.getElementById("numDur").value = STATE.duration;
  document.getElementById("rngBlur").value = STATE.max_blur_px;
  document.getElementById("lblBlur").textContent = STATE.max_blur_px;
  document.getElementById("rngZoom").value = STATE.max_zoom;
  document.getElementById("lblZoom").textContent = Number(STATE.max_zoom).toFixed(2) + "×";

  const hl = STATE.highlight;
  document.getElementById("chkHl").checked = !!hl.enabled;
  document.getElementById("hlStart").value = hl.start;
  document.getElementById("hlEnd").value = hl.end;
  document.getElementById("hlAng").value = hl.angle;
  document.getElementById("lblAng").textContent = hl.angle + "°";
  document.getElementById("hlOp").value = hl.opacity;
  document.getElementById("lblHlOp").textContent = Math.round(hl.opacity * 100) + "%";
  document.getElementById("hlX").value = Number(hl.x_pct).toFixed(1);
  document.getElementById("hlY").value = Number(hl.y_pct).toFixed(1);
  document.getElementById("hlW").value = Number(hl.w_pct).toFixed(1);
  document.getElementById("hlH").value = Number(hl.h_pct).toFixed(1);
}

function onClipChange() {
  STATE.fg_clip = document.getElementById("selFg").value;
  STATE.bg_clip = document.getElementById("selBg").value;
  fgVid.src = "/media/clip/" + encodeURIComponent(STATE.fg_clip);
  bgVid.src = "/media/clip/" + encodeURIComponent(STATE.bg_clip);
  renderFrame(curT);
}

async function applyAudioTiming() {
  STATE.audio_start = parseFloat(document.getElementById("numAudStart").value) || 0;
  STATE.duration = Math.max(1.0, parseFloat(document.getElementById("numDur").value) || 6.5);
  await saveState();
  const r = await fetch("/api/state");
  const d = await r.json();
  STATE.waveform = d.waveform;
  drawWave();
  seekTo(Math.min(curT, STATE.duration));
}

function renderFrame(t) {
  const hold = Number(STATE.hold_after_s || 1.45);
  const bgOp = Math.max(0, Math.min(1, evalPts(STATE.curves.bg_opacity, t, 0)));
  const foc = Math.max(0, Math.min(1, evalPts(STATE.curves.focus, t, 1)));
  const vol = Math.max(0, Math.min(1, evalPts(STATE.curves.audio_vol, t, 1)));
  const zm = Math.max(0, Math.min(1, evalPts(STATE.curves.zoom, t, 0)));

  const blurPx = (1 - foc) * Number(STATE.max_blur_px || 16);
  const scale = 1 + zm * (Number(STATE.max_zoom || 1.14) - 1);

  if (fgVid.readyState >= 1) {
    const ft = Math.min(hold, Math.max(0, t));
    if (!playing || Math.abs(fgVid.currentTime - ft) > 0.08) fgVid.currentTime = ft;
  }
  if (bgVid.readyState >= 1) {
    const bt = Math.max(0, Number(STATE.bg_start || 0) + Math.max(0, t - hold));
    if (!playing || Math.abs(bgVid.currentTime - bt) > 0.12) bgVid.currentTime = bt;
  }

  bgVid.style.opacity = String(bgOp);
  if (t < hold || !STATE.use_cutout) {
    fgVid.style.opacity = String(1 - bgOp * 0.85);
    fgVid.style.filter = `blur(${blurPx.toFixed(2)}px)`;
    fgVid.style.transform = `scale(${scale.toFixed(4)})`;
    bottleGrp.style.opacity = "0";
    bottleGrp.style.pointerEvents = "none";
  } else {
    fgVid.style.opacity = String(Math.max(0, 1 - bgOp));
    fgVid.style.filter = `blur(${(blurPx * 0.6).toFixed(2)}px)`;
    fgVid.style.transform = `scale(${scale.toFixed(4)})`;
    bottleGrp.style.opacity = "1";
    bottleGrp.style.pointerEvents = "auto";
    bottleGrp.style.filter = `blur(${blurPx.toFixed(2)}px)`;
    bottleGrp.style.transform = `scale(${scale.toFixed(4)})`;
  }

  const hl = STATE.highlight;
  if (hl.enabled) {
    const p = Math.max(0, Math.min(1, (t - hl.start) / Math.max(0.01, hl.end - hl.start)));
    hlBox.style.left = (hl.x_pct - hl.w_pct / 2) + "%";
    hlBox.style.top = (hl.y_pct - hl.h_pct / 2) + "%";
    hlBox.style.width = hl.w_pct + "%";
    hlBox.style.height = hl.h_pct + "%";
    hlBox.style.background = hl.color || "#FACC15";
    // Show subtle dashed preview when paused before sweep so user can always drag it!
    const visOp = p > 0 ? hl.opacity : (playing ? 0 : 0.28);
    hlBox.style.opacity = String(visOp);
    hlBox.style.transform = `rotate(${hl.angle || 0}deg)`;
    hlBox.style.clipPath = p > 0 ? `inset(0 ${(100 * (1 - p)).toFixed(2)}% 0 0)` : (playing ? "inset(0 100% 0 0)" : "none");
  } else {
    hlBox.style.opacity = "0";
  }

  if (gainNode) gainNode.gain.value = vol;
  if (filterNode) {
    filterNode.frequency.value = STATE.audio_muffle ? (380 + Math.pow(vol, 2.2) * 19620) : 20000;
  }

  document.getElementById("tc").textContent = `${t.toFixed(2)}s / ${STATE.duration.toFixed(2)}s`;
  const sc = document.getElementById("playheadScrub");
  sc.max = STATE.duration; sc.value = t;
  document.getElementById("scrubTc").textContent = `${t.toFixed(2)}s`;
}

function seekTo(t) {
  curT = Math.max(0, Math.min(STATE.duration, t));
  const ta = STATE.audio_start + curT;
  if (Math.abs(aud.currentTime - ta) > 0.04) aud.currentTime = ta;
  renderFrame(curT);
  drawWave();
}

function togglePlay() {
  ensureWebAudio();
  if (audioCtx && audioCtx.state === "suspended") audioCtx.resume();
  if (playing) {
    playing = false; aud.pause(); fgVid.pause(); bgVid.pause();
    document.getElementById("playBtn").textContent = "▶ Play";
    if (rafId) cancelAnimationFrame(rafId);
    renderFrame(curT);
  } else {
    if (curT >= STATE.duration - 0.05) curT = 0;
    aud.currentTime = STATE.audio_start + curT;
    playing = true; aud.play();
    document.getElementById("playBtn").textContent = "⏸ Pause";
    tick();
  }
}

function tick() {
  if (!playing) return;
  curT = aud.currentTime - STATE.audio_start;
  if (curT >= STATE.duration) { togglePlay(); seekTo(0); return; }
  renderFrame(curT);
  drawWave();
  rafId = requestAnimationFrame(tick);
}

// --- Draggable / Resizable Highlighter Box on Preview ---
let hlDragMode = null, hlStartX = 0, hlStartY = 0, hlOrig = null;
hlBox.addEventListener("pointerdown", (e) => {
  e.stopPropagation();
  hlDragMode = (e.target === hlHandle) ? "resize" : "move";
  hlStartX = e.clientX; hlStartY = e.clientY;
  hlOrig = { ...STATE.highlight };
  hlBox.setPointerCapture(e.pointerId);
});
hlBox.addEventListener("pointermove", (e) => {
  if (!hlDragMode) return;
  const rect = frameBox.getBoundingClientRect();
  const dx = ((e.clientX - hlStartX) / rect.width) * 100;
  const dy = ((e.clientY - hlStartY) / rect.height) * 100;
  if (hlDragMode === "move") {
    STATE.highlight.x_pct = Number(Math.max(2, Math.min(98, hlOrig.x_pct + dx)).toFixed(2));
    STATE.highlight.y_pct = Number(Math.max(2, Math.min(98, hlOrig.y_pct + dy)).toFixed(2));
  } else {
    STATE.highlight.w_pct = Number(Math.max(2, Math.min(60, hlOrig.w_pct + dx * 2)).toFixed(2));
    STATE.highlight.h_pct = Number(Math.max(1, Math.min(25, hlOrig.h_pct + dy * 2)).toFixed(2));
  }
  syncUI(); renderFrame(curT);
});
hlBox.addEventListener("pointerup", () => { hlDragMode = null; });

// --- Waveform & Multi-Curve Editor ---
function drawWave() {
  const W = waveWrap.clientWidth || 700, H = waveWrap.clientHeight || 190;
  if (waveCanvas.width !== W || waveCanvas.height !== H) { waveCanvas.width = W; waveCanvas.height = H; }
  waveCtx.fillStyle = "#080b12"; waveCtx.fillRect(0, 0, W, H);
  const padT = 22, padB = 14, innerH = H - padT - padB;
  const xOf = (t) => (t / STATE.duration) * W;
  const yOf = (v) => padT + (1 - v) * innerH;

  // Waveform
  const wf = STATE.waveform || [], bw = W / Math.max(1, wf.length);
  waveCtx.fillStyle = "rgba(148,163,184,0.22)";
  for (let i = 0; i < wf.length; i++) {
    const h = wf[i] * innerH * 0.78;
    waveCtx.fillRect(i * bw, padT + (innerH - h) / 2, Math.max(1, bw - 1), h);
  }
  // Bottle landing marker line
  const hx = xOf(STATE.hold_after_s || 1.45);
  waveCtx.strokeStyle = "rgba(255,255,255,0.35)"; waveCtx.setLineDash([4, 4]);
  waveCtx.beginPath(); waveCtx.moveTo(hx, padT); waveCtx.lineTo(hx, H - padB); waveCtx.stroke();
  waveCtx.setLineDash([]);
  waveCtx.fillStyle = "#cbd5e1"; waveCtx.font = "bold 10px Inter,sans-serif";
  waveCtx.fillText("Bottle Lands", hx + 4, padT + 12);

  // Highlight sweep band
  const hl = STATE.highlight;
  if (hl.enabled) {
    const sx0 = xOf(hl.start), sx1 = xOf(hl.end);
    waveCtx.fillStyle = "rgba(250,204,21,0.14)";
    waveCtx.fillRect(sx0, 3, Math.max(4, sx1 - sx0), 16);
    waveCtx.strokeStyle = "#facc15"; waveCtx.lineWidth = 1;
    waveCtx.strokeRect(sx0, 3, Math.max(4, sx1 - sx0), 16);
    waveCtx.fillStyle = "#fde047"; waveCtx.fillText("FINASTERIDE Highlight", sx0 + 4, 14);
  }

  // Faint preview of inactive curves
  for (const [k, meta] of Object.entries(CURVE_META)) {
    if (k === activeCurve) continue;
    const pts = STATE.curves[k] || [];
    if (pts.length < 2) continue;
    waveCtx.beginPath();
    pts.forEach((p, i) => i === 0 ? waveCtx.moveTo(xOf(p.t), yOf(p.v)) : waveCtx.lineTo(xOf(p.t), yOf(p.v)));
    waveCtx.strokeStyle = meta.color; waveCtx.globalAlpha = 0.25; waveCtx.lineWidth = 1.5; waveCtx.stroke();
    waveCtx.globalAlpha = 1.0;
  }

  // Active curve
  const meta = CURVE_META[activeCurve];
  const pts = STATE.curves[activeCurve] || [];
  if (pts.length >= 2) {
    waveCtx.beginPath();
    waveCtx.moveTo(xOf(pts[0].t), H - padB);
    for (const p of pts) waveCtx.lineTo(xOf(p.t), yOf(p.v));
    waveCtx.lineTo(xOf(pts[pts.length - 1].t), H - padB);
    waveCtx.closePath();
    waveCtx.fillStyle = meta.fill; waveCtx.fill();

    waveCtx.beginPath();
    pts.forEach((p, i) => i === 0 ? waveCtx.moveTo(xOf(p.t), yOf(p.v)) : waveCtx.lineTo(xOf(p.t), yOf(p.v)));
    waveCtx.strokeStyle = meta.color; waveCtx.lineWidth = 2.6; waveCtx.stroke();

    for (let i = 0; i < pts.length; i++) {
      const px = xOf(pts[i].t), py = yOf(pts[i].v);
      const hot = (i === dragPtIdx || i === hoverPtIdx);
      waveCtx.beginPath(); waveCtx.arc(px, py, hot ? 7.5 : 5, 0, Math.PI * 2);
      waveCtx.fillStyle = hot ? "#fff" : meta.color; waveCtx.fill();
      waveCtx.strokeStyle = "#fff"; waveCtx.lineWidth = 1.5; waveCtx.stroke();
      if (hot) {
        const tip = `${pts[i].t.toFixed(2)}s · ${Math.round(pts[i].v * 100)}%`;
        waveCtx.font = "bold 10.5px ui-monospace,monospace";
        const tw = waveCtx.measureText(tip).width + 10;
        const tx = Math.max(4, Math.min(W - tw - 4, px - tw / 2));
        const ty = Math.max(padT + 2, py - 26);
        waveCtx.fillStyle = "rgba(8,11,18,0.92)"; waveCtx.fillRect(tx, ty, tw, 18);
        waveCtx.strokeStyle = meta.color; waveCtx.strokeRect(tx, ty, tw, 18);
        waveCtx.fillStyle = "#fff"; waveCtx.fillText(tip, tx + 5, ty + 13);
      }
    }
  }

  // Playhead
  const px = xOf(curT);
  waveCtx.strokeStyle = "#fff"; waveCtx.lineWidth = 2;
  waveCtx.beginPath(); waveCtx.moveTo(px, 0); waveCtx.lineTo(px, H); waveCtx.stroke();
  waveCtx.fillStyle = "#00f0ff";
  waveCtx.beginPath(); waveCtx.moveTo(px - 11, 0); waveCtx.lineTo(px + 11, 0); waveCtx.lineTo(px, 14); waveCtx.closePath(); waveCtx.fill();
}

function scrubWheel(deltaPx) {
  if (playing) togglePlay();
  const secPer100 = Math.max(0.10, Math.min(0.55, STATE.duration * 0.08));
  seekTo(curT + (deltaPx / 100) * secPer100);
}
waveWrap.addEventListener("wheel", (e) => {
  e.preventDefault(); e.stopPropagation();
  scrubWheel(Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY);
}, { passive: false });
window.addEventListener("wheel", (e) => {
  const tag = (e.target?.tagName || "").toLowerCase();
  if (tag === "input" || tag === "select") return;
  const horiz = Math.abs(e.deltaX) > Math.abs(e.deltaY) && Math.abs(e.deltaX) > 1;
  if (e.shiftKey || horiz) {
    e.preventDefault();
    scrubWheel(Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY);
  }
}, { passive: false });

waveWrap.addEventListener("pointerdown", (e) => {
  const rect = waveWrap.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const padT = 22, padB = 14, innerH = rect.height - padT - padB;
  const xOf = (t) => (t / STATE.duration) * rect.width;
  const yOf = (v) => padT + (1 - v) * innerH;
  const tClick = Math.max(0, Math.min(STATE.duration, (mx / rect.width) * STATE.duration));
  if (my < padT || Math.abs(mx - xOf(curT)) <= 15) {
    scrubDragging = true; waveWrap.setPointerCapture(e.pointerId); seekTo(tClick); return;
  }
  const pts = STATE.curves[activeCurve];
  for (let i = 0; i < pts.length; i++) {
    if (Math.hypot(mx - xOf(pts[i].t), my - yOf(pts[i].v)) <= 15) {
      dragPtIdx = i; hoverPtIdx = i; waveWrap.setPointerCapture(e.pointerId); drawWave(); return;
    }
  }
  const v = Math.max(0, Math.min(1, 1 - (my - padT) / Math.max(1, innerH)));
  pts.push({ t: Number(tClick.toFixed(3)), v: Number(v.toFixed(3)) });
  pts.sort((a, b) => a.t - b.t);
  dragPtIdx = pts.findIndex(p => Math.abs(p.t - tClick) < 0.002);
  waveWrap.setPointerCapture(e.pointerId);
  seekTo(tClick);
});
waveWrap.addEventListener("pointermove", (e) => {
  const rect = waveWrap.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const padT = 22, padB = 14, innerH = rect.height - padT - padB;
  const xOf = (t) => (t / STATE.duration) * rect.width;
  const yOf = (v) => padT + (1 - v) * innerH;
  if (scrubDragging) { seekTo((mx / rect.width) * STATE.duration); return; }
  if (dragPtIdx >= 0) {
    const pts = STATE.curves[activeCurve];
    pts[dragPtIdx].v = Number(Math.max(0, Math.min(1, 1 - (my - padT) / Math.max(1, innerH))).toFixed(3));
    if (dragPtIdx > 0 && dragPtIdx < pts.length - 1) {
      const tMin = pts[dragPtIdx - 1].t + 0.02, tMax = pts[dragPtIdx + 1].t - 0.02;
      pts[dragPtIdx].t = Number(Math.max(tMin, Math.min(tMax, (mx / rect.width) * STATE.duration)).toFixed(3));
    }
    drawWave(); renderFrame(curT); return;
  }
  let nh = -1;
  if (my < padT || Math.abs(mx - xOf(curT)) <= 15) waveWrap.style.cursor = "ew-resize";
  else {
    const pts = STATE.curves[activeCurve];
    for (let i = 0; i < pts.length; i++) if (Math.hypot(mx - xOf(pts[i].t), my - yOf(pts[i].v)) <= 15) { nh = i; break; }
    waveWrap.style.cursor = nh >= 0 ? "grab" : "crosshair";
  }
  if (nh !== hoverPtIdx) { hoverPtIdx = nh; drawWave(); }
});
waveWrap.addEventListener("pointerup", () => { dragPtIdx = -1; scrubDragging = false; });
waveWrap.addEventListener("dblclick", (e) => {
  const rect = waveWrap.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const padT = 22, padB = 14, innerH = rect.height - padT - padB;
  const xOf = (t) => (t / STATE.duration) * rect.width, yOf = (v) => padT + (1 - v) * innerH;
  const pts = STATE.curves[activeCurve];
  for (let i = 1; i < pts.length - 1; i++) {
    if (Math.hypot(mx - xOf(pts[i].t), my - yOf(pts[i].v)) <= 15) {
      pts.splice(i, 1); hoverPtIdx = -1; drawWave(); renderFrame(curT); return;
    }
  }
});

let _lastSig = "";
function _payload() { if (!STATE) return null; const { waveform, clips, has_cutout, ...rest } = STATE; return JSON.stringify(rest); }
async function saveState() {
  STATE.comp_name = document.getElementById("compName").value.trim() || "finasteride-reveal";
  const body = _payload(); _lastSig = body;
  await fetch("/api/save", { method: "POST", headers: { "Content-Type": "application/json" }, body });
  document.getElementById("status").textContent = "Saved ✓";
}
setInterval(async () => {
  const s = _payload(); if (!s || s === _lastSig) return;
  if (!_lastSig) { _lastSig = s; return; }
  _lastSig = s;
  try { await fetch("/api/save", { method: "POST", headers: { "Content-Type": "application/json" }, body: s }); document.getElementById("status").textContent = "Auto-saved ✓"; } catch (e) {}
}, 2000);

async function exportHF() {
  STATE.comp_name = document.getElementById("compName").value.trim() || "finasteride-reveal";
  document.getElementById("status").textContent = "Exporting HyperFrames comp...";
  const r = await fetch("/api/export-hf", { method: "POST", headers: { "Content-Type": "application/json" }, body: _payload() });
  const d = await r.json();
  document.getElementById("status").textContent = d.ok ? `✓ Exported hf-project/compositions/${d.comp_id}.html` : ("Error: " + d.error);
}

async function init() {
  const r = await fetch("/api/state");
  STATE = await r.json();
  const selFg = document.getElementById("selFg"), selBg = document.getElementById("selBg");
  for (const name of (STATE.clips || [])) {
    selFg.add(new Option(name, name, false, name === STATE.fg_clip));
    selBg.add(new Option(name, name, false, name === STATE.bg_clip));
  }
  fgVid.src = "/media/clip/" + encodeURIComponent(STATE.fg_clip);
  bgVid.src = "/media/clip/" + encodeURIComponent(STATE.bg_clip);
  layoutStage(); syncUI(); setCurveTab("bg_opacity");
  fgVid.addEventListener("loadedmetadata", () => renderFrame(curT));
  bgVid.addEventListener("loadedmetadata", () => renderFrame(curT));
  seekTo(0);
}
init();
</script>
</body>
</html>
"""


def make_handler(st: RevealStudioState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def send_json(self, code: int, obj: dict):
            b = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def send_file_range(self, path: Path):
            if not path.exists():
                self.send_response(404); self.end_headers(); return
            size = path.stat().st_size
            ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                m = re.match(r"bytes=(\d+)-(\d*)", rng)
                if m:
                    s = int(m.group(1))
                    e = int(m.group(2)) if m.group(2) else size - 1
                    e = min(e, size - 1)
                    length = e - s + 1
                    self.send_response(206)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {s}-{e}/{size}")
                    self.send_header("Content-Length", str(length))
                    self.end_headers()
                    with path.open("rb") as f:
                        f.seek(s)
                        self.wfile.write(f.read(length))
                    return
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            p = urllib.parse.urlparse(self.path).path
            if p == "/" or p == "/index.html":
                b = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            elif p == "/api/state":
                out = dict(st.data)
                out["waveform"] = st.waveform_bins(360)
                out["clips"] = st.list_clips()
                out["has_cutout"] = st.cutout_path.exists()
                self.send_json(200, out)
            elif p == "/media/audio":
                self.send_file_range(st.audio_path)
            elif p == "/media/cutout":
                self.send_file_range(st.cutout_path)
            elif p.startswith("/media/clip/"):
                name = urllib.parse.unquote(p[len("/media/clip/"):])
                self.send_file_range(st.clips_dir / Path(name).name)
            else:
                self.send_response(404); self.end_headers()

        def do_POST(self):
            p = urllib.parse.urlparse(self.path).path
            n = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            if p == "/api/save":
                st.save(body)
                self.send_json(200, {"ok": True})
            elif p == "/api/export-hf":
                self.send_json(200, st.export_hyperframes(body))
            else:
                self.send_json(404, {"error": "not found"})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--cutout", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--state-file", required=True)
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--port", type=int, default=8769)
    args = ap.parse_args()

    st = RevealStudioState(
        Path(args.clips_dir), Path(args.cutout), Path(args.audio),
        Path(args.state_file), Path(args.hf_dir), Path(args.out_dir),
    )
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(st))
    print(f"Reveal & Focus Compositor Studio READY at http://localhost:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
