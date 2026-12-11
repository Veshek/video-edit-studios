#!/usr/bin/env python3
"""Interactive Beat-Montage Pacing Studio (/beat-montage).

Launches a local web studio where you can:
  - See your song's real waveform and BPM bar grid
  - Drag pacing curve keyframes OR vertical per-bar sliders to raise & pull back
    the cut barrage speed anywhere on the timeline (2f hyper-flash <-> 38f hold)
  - Preview your actual focal-cropped photos/video frames live in 9:16 synced to the music
  - Export a frame-identical 1080x1920 H.264/AAC MP4 via render_montage.py --curve-json

Usage:
  .venv/bin/python .agents/skills/beat-montage/scripts/pacing_studio.py \
      --images raw/drive-montage-mix/selected-extended \
      --audio raw/music/no-church-in-the-wild.mp3 \
      --audio-start 0.324 --duration 30.968 --bpm 93.0 \
      --out-dir exports/no-church-in-the-wild-montage \
      --port 8765
"""
import argparse
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import librosa
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import render_montage as rm  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = ROOT / ".venv/bin/python"
EARSHOT = ROOT / ".venv/bin/earshot"
RENDER_SCRIPT = SCRIPT_DIR / "render_montage.py"
FONT_ARCHIVO = ROOT / "asset-library/fonts/ArchivoBlack-Regular.ttf"
FONT_INTER = ROOT / "asset-library/fonts/Inter[opsz,wght].ttf"


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = (h or "#00F0FF").lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except Exception:
        return (0, 240, 255)


def _eval_linear_curve(t_sec: float, pts: list[dict] | None, fallback: float = 0.8) -> float:
    if not pts:
        return fallback
    if t_sec <= float(pts[0]["t"]):
        return float(pts[0]["v"])
    if t_sec >= float(pts[-1]["t"]):
        return float(pts[-1]["v"])
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        ta, tb = float(a["t"]), float(b["t"])
        if ta <= t_sec <= tb:
            u = (t_sec - ta) / max(1e-6, tb - ta)
            return float(a["v"]) * (1.0 - u) + float(b["v"]) * u
    return float(pts[-1]["v"])


def _compute_neon_intensity(cue: dict, t: float, bpm: float, neon_curve: list[dict] | None = None) -> float:
    mode = cue.get("neon_mode", "curve")
    dim = float(cue.get("dim_floor", 0.14))
    if mode in ("none", "steady"):
        return 1.0
    if mode == "curve":
        v = max(0.0, min(1.0, _eval_linear_curve(t, neon_curve, 0.85)))
        return dim + (1.0 - dim) * v
    lt = max(0.0, t - float(cue.get("start", 0.0)))
    if mode == "beat":
        bd = 60.0 / max(40.0, float(bpm or 155.0))
        phase = (lt % bd) / bd
        return dim + (1.0 - dim) * math.exp(-4.5 * phase)
    hz = max(0.5, float(cue.get("flash_hz", 5.0)))
    wave = 0.5 * (1.0 + math.cos(2.0 * math.pi * hz * lt))
    return dim + (1.0 - dim) * (wave ** 1.4)


def render_text_overlay_rgba(w: int, h: int, cues: list[dict], t: float, bpm: float, neon_curve: list[dict] | None = None):
    active = [c for c in cues if float(c.get("start", 0)) <= t <= float(c.get("end", 0)) and str(c.get("text", "")).strip()]
    if not active:
        return None
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    font_path = str(FONT_ARCHIVO if FONT_ARCHIVO.exists() else FONT_INTER)
    for cue in active:
        text = str(cue.get("text", ""))
        if cue.get("uppercase", True):
            text = text.upper()
        font_size = max(24, int(float(cue.get("font_size", 88)) * (w / 1080.0)))
        font = ImageFont.truetype(font_path, font_size)
        intensity = _compute_neon_intensity(cue, t, bpm, neon_curve)
        mode = cue.get("neon_mode", "flash")
        rgb = _hex_to_rgb(cue.get("color", "#00F0FF"))
        cy = int((float(cue.get("y_pct", 50.0)) / 100.0) * h)

        max_w = int(w * 0.72)
        lines: list[str] = []
        tmp_draw = ImageDraw.Draw(canvas)
        for rl in (text.splitlines() or [text]):
            words = rl.split()
            if not words:
                lines.append("")
                continue
            cur = words[0]
            for wd in words[1:]:
                test = cur + " " + wd
                bb = tmp_draw.textbbox((0, 0), test, font=font)
                if (bb[2] - bb[0]) <= max_w:
                    cur = test
                else:
                    lines.append(cur)
                    cur = wd
            lines.append(cur)

        lh = int(font_size * 1.12)
        start_y = cy - (lh * len(lines)) // 2

        if mode != "none":
            glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            gd = ImageDraw.Draw(glow)
            ga = int(255 * min(1.0, intensity * 1.05))
            sw = max(2, int(font_size * 0.08))
            for i, line in enumerate(lines):
                bb = gd.textbbox((0, 0), line, font=font)
                x = (w - (bb[2] - bb[0])) // 2
                gd.text((x, start_y + i * lh), line, font=font, fill=(*rgb, ga), stroke_width=sw, stroke_fill=(*rgb, ga))
            canvas = Image.alpha_composite(canvas, glow.filter(ImageFilter.GaussianBlur(radius=max(6, int(26 * (w / 1080.0) * intensity)))))
            canvas = Image.alpha_composite(canvas, glow.filter(ImageFilter.GaussianBlur(radius=max(2, int(9 * (w / 1080.0) * intensity)))))

        core = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        cd = ImageDraw.Draw(core)
        ca = int(255 * intensity)
        sw = max(2, int(font_size * 0.07))
        if mode != "none":
            cr, cg, cb = int(255 * 0.72 + rgb[0] * 0.28), int(255 * 0.72 + rgb[1] * 0.28), int(255 * 0.72 + rgb[2] * 0.28)
            fill_rgba, stroke_rgba = (cr, cg, cb, ca), (*rgb, int(ca * 0.85))
        else:
            fill_rgba, stroke_rgba = (255, 255, 255, ca), (20, 19, 18, ca)
        for i, line in enumerate(lines):
            bb = cd.textbbox((0, 0), line, font=font)
            x = (w - (bb[2] - bb[0])) // 2
            cd.text((x, start_y + i * lh), line, font=font, fill=fill_rgba, stroke_width=sw, stroke_fill=stroke_rgba)
        canvas = Image.alpha_composite(canvas, core)
    return canvas


STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Beat Montage — Rhythmic Video &amp; Neon Text Studio</title>
<style>
  @font-face { font-family: 'ArchivoBlack'; src: url('/font/archivo') format('truetype'); }
  .safe-guide { position:absolute; inset:0; pointer-events:none; display:none; z-index:4; }
  .safe-guide.on { display:block; }
  .safe-box { position:absolute; left:11.1%; right:15.3%; top:11.7%; bottom:22.6%; border:1.5px dashed rgba(244,235,118,0.8); }
  .safe-label { position:absolute; left:12%; top:12.5%; font-size:9px; color:#f4eb76; background:rgba(0,0,0,0.65); padding:2px 5px; border-radius:3px; }
  .cue-chips { display:flex; gap:6px; flex-wrap:wrap; margin:8px 0; }
  .cue-chip { padding:5px 10px; border-radius:999px; background:#1b1e26; border:1px solid #2e3445; font-size:11.5px; cursor:pointer; color:#eef1f7; }
  .cue-chip.active { border-color:#00f0ff; background:rgba(0,240,255,0.14); color:#00f0ff; }
  .neon-swatches { display:flex; gap:6px; align-items:center; margin-top:4px; }
  .neon-swatch { width:20px; height:20px; border-radius:50%; border:2px solid transparent; cursor:pointer; }
  .neon-swatch.active { border-color:#fff; transform:scale(1.15); }
  :root {
    --bg: #0c0d10;
    --panel: #14161c;
    --panel-2: #1b1e26;
    --border: #272b36;
    --text: #eef1f7;
    --muted: #8b93a7;
    --accent: #f59e0b;
    --accent-2: #fbbf24;
    --accent-glow: rgba(245, 158, 11, 0.25);
    --green: #34d399;
    --red: #f87171;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    overflow-x: clip;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 12px 22px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    gap: 16px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    letter-spacing: -0.02em;
    font-size: 15px;
  }
  .brand-dot {
    width: 10px; height: 10px; border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 12px var(--accent);
  }
  .meta-pills {
    display: flex; gap: 8px; flex-wrap: wrap; align-items: center;
  }
  .pill {
    font-size: 12px; color: var(--muted);
    background: var(--panel-2); border: 1px solid var(--border);
    padding: 4px 10px; border-radius: 999px;
    font-variant-numeric: tabular-nums;
  }
  .pill b { color: var(--text); font-weight: 600; }

  main {
    display: grid;
    grid-template-columns: 356px 1fr;
    gap: 18px;
    padding: 18px 22px;
    flex: 1;
    max-width: 1680px;
    width: 100%;
    margin: 0 auto;
  }
  main.landscape {
    grid-template-columns: 468px 1fr;
  }
  @media (max-width: 1080px) {
    main, main.landscape { grid-template-columns: 1fr; }
  }

  /* Left Phone / Landscape Preview Column */
  .preview-col {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 12px;
    position: sticky;
    top: 18px;
    align-self: start;
  }
  @media (max-width: 1080px) {
    .preview-col { position: static; }
  }
  .phone-frame {
    position: relative;
    width: 324px;
    height: 576px;
    border-radius: 22px;
    overflow: hidden;
    background: #050507;
    border: 2px solid #2b303d;
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.65);
    transition: width 0.2s ease, height 0.2s ease, border-radius 0.2s ease;
  }
  .phone-frame.landscape {
    width: 448px;
    height: 252px;
    border-radius: 14px;
  }
  .aspect-toggle {
    display: inline-flex;
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 2px;
    gap: 2px;
  }
  .aspect-btn {
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 11.5px;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 999px;
    cursor: pointer;
    transition: all 0.12s ease;
  }
  .aspect-btn.active {
    background: var(--accent);
    color: #120d02;
  }
  #previewCanvas {
    width: 100%;
    height: 100%;
    display: block;
  }
  .preview-hud {
    position: absolute;
    top: 12px; left: 12px; right: 12px;
    display: flex; justify-content: space-between; align-items: center;
    pointer-events: none;
  }
  .hud-badge {
    background: rgba(10, 11, 15, 0.72);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255,255,255,0.12);
    color: #fff;
    font-size: 11px;
    font-weight: 600;
    padding: 4px 9px;
    border-radius: 999px;
    font-variant-numeric: tabular-nums;
  }
  .hud-badge.hot { border-color: var(--accent); color: var(--accent-2); }
  .preview-footer-hud {
    position: absolute;
    bottom: 10px; left: 12px; right: 12px;
    display: flex; justify-content: space-between;
    font-size: 11px; color: rgba(255,255,255,0.75);
    text-shadow: 0 1px 4px rgba(0,0,0,0.9);
    pointer-events: none;
  }

  .transport {
    width: 324px;
    max-width: 100%;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 10px 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    transition: width 0.2s ease;
  }
  .transport.landscape {
    width: 448px;
  }
  .btn {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 7px 12px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.12s ease;
    display: inline-flex; align-items: center; gap: 6px;
  }
  .btn:hover { border-color: #42495c; background: #232733; }
  .btn.primary {
    background: var(--accent); color: #120d02; border-color: var(--accent);
  }
  .btn.primary:hover { background: var(--accent-2); border-color: var(--accent-2); }
  .btn.active { border-color: var(--accent); color: var(--accent-2); background: rgba(245,158,11,0.12); }
  .btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .timecode {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12.5px;
    color: var(--text);
    font-variant-numeric: tabular-nums;
  }

  /* Right Studio Controls Column */
  .studio-col {
    display: flex;
    flex-direction: column;
    gap: 14px;
    min-width: 0;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px 16px;
  }
  .card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 10px;
    flex-wrap: wrap;
  }
  .card-title {
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }
  .presets {
    display: flex; gap: 6px; flex-wrap: wrap;
  }
  .preset-btn {
    font-size: 11.5px; padding: 5px 10px; border-radius: 8px;
  }

  /* Curve + Waveform Canvas */
  .curve-wrap {
    position: relative;
    width: 100%;
    height: 270px;
    border-radius: 10px;
    overflow: hidden;
    background: #0b0c10;
    border: 1px solid var(--border);
    user-select: none;
  }
  #curveCanvas {
    width: 100%;
    height: 100%;
    display: block;
    cursor: crosshair;
  }
  .hint-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 8px;
    font-size: 11.5px;
    color: var(--muted);
    gap: 12px;
    flex-wrap: wrap;
  }

  /* Per-Bar Vertical Fader Bank */
  .fader-bank {
    display: grid;
    gap: 6px;
    align-items: end;
    padding-top: 4px;
  }
  .fader-col {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 6px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 8px 4px;
    transition: border-color 0.12s;
  }
  .fader-col.playing {
    border-color: var(--accent);
    box-shadow: inset 0 0 18px rgba(245, 158, 11, 0.12);
  }
  .fader-val {
    font-size: 11px;
    font-weight: 700;
    color: var(--accent-2);
    font-variant-numeric: tabular-nums;
  }
  .fader-track {
    height: 112px;
    width: 24px;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  input[type="range"].v-slider {
    -webkit-appearance: none;
    appearance: none;
    width: 104px;
    height: 6px;
    transform: rotate(-90deg);
    background: #2b3040;
    border-radius: 999px;
    outline: none;
    cursor: pointer;
  }
  input[type="range"].v-slider::-webkit-slider-thumb {
    -webkit-appearance: none;
    appearance: none;
    width: 16px;
    height: 16px;
    border-radius: 50%;
    background: var(--accent);
    border: 2px solid #fff7e6;
    box-shadow: 0 0 8px rgba(245, 158, 11, 0.6);
    cursor: grab;
  }
  input[type="range"].v-slider::-moz-range-thumb {
    width: 16px;
    height: 16px;
    border-radius: 50%;
    background: var(--accent);
    border: 2px solid #fff7e6;
    cursor: grab;
  }
  .fader-label {
    font-size: 10.5px;
    color: var(--muted);
    font-weight: 600;
  }

  /* Export & Style Controls */
  .controls-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
    gap: 10px;
    align-items: end;
  }
  .field {
    display: flex; flex-direction: column; gap: 5px;
  }
  .field label {
    font-size: 11px; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;
  }
  select, input[type="text"] {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 10px;
    font-size: 12.5px;
    outline: none;
  }
  select:focus, input[type="text"]:focus { border-color: var(--accent); }
  .export-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-top: 12px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
    flex-wrap: wrap;
  }
  .export-status {
    font-size: 12.5px;
    color: var(--muted);
    flex: 1;
    min-width: 220px;
  }
  .export-status.ok { color: var(--green); }
  .export-status.err { color: var(--red); }
  .fx-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px 16px;
    margin-top: 6px;
  }
  .fx-slider-box {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 11px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .fx-slider-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    font-weight: 600;
  }
  .fx-slider-head span.pct {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--accent-2);
    font-size: 11.5px;
  }
  .fx-slider-box input[type="range"] {
    width: 100%;
    accent-color: var(--accent);
    cursor: pointer;
  }
  .fx-sub {
    font-size: 10.5px;
    color: var(--muted);
  }
  .btn.hf {
    background: #1f2937;
    color: #93c5fd;
    border-color: #3b82f6;
  }
  .btn.hf:hover { background: #263549; border-color: #60a5fa; }
  .hf-row {
    display: grid;
    grid-template-columns: 1fr 160px auto;
    gap: 10px;
    align-items: end;
    margin-top: 12px;
    padding-top: 12px;
    border-top: 1px dashed var(--border);
  }
  .lane-tabs {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    margin-bottom: 10px;
    align-items: center;
  }
  .lane-tab {
    background: var(--panel-2);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    transition: all 0.12s ease;
  }
  .lane-tab:hover { color: var(--text); border-color: #464e63; }
  .lane-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
  .lane-tab.active { color: #fff; background: rgba(255,255,255,0.08); }
  .lane-tab[data-lane="pacing"].active { border-color: #f59e0b; color: #fbbf24; background: rgba(245,158,11,0.14); }
  .lane-tab[data-lane="glitch"].active { border-color: #22d3ee; color: #67e8f9; background: rgba(34,211,238,0.14); }
  .lane-tab[data-lane="rgb"].active { border-color: #f43f5e; color: #fda4af; background: rgba(244,63,94,0.14); }
  .lane-tab[data-lane="vhs"].active { border-color: #a78bfa; color: #c4b5fd; background: rgba(167,139,250,0.14); }
  .lane-tab[data-lane="grain"].active { border-color: #34d399; color: #6ee7b7; background: rgba(52,211,153,0.14); }
  .lane-tab[data-lane="neon"].active { border-color: #ff2d95; color: #ff85c0; background: rgba(255,45,149,0.16); }
  .range-wrap {
    position: relative;
    width: 100%;
    height: 74px;
    border-radius: 10px;
    overflow: hidden;
    background: #0b0c10;
    border: 1px solid var(--border);
    user-select: none;
  }
  #rangeCanvas {
    width: 100%;
    height: 100%;
    display: block;
  }
  .range-readout {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11.5px;
    color: var(--accent-2);
    font-variant-numeric: tabular-nums;
  }
  @media (max-width: 760px) {
    .hf-row { grid-template-columns: 1fr; }
  }
  .loading-overlay {
    position: absolute; inset: 0;
    display: flex; align-items: center; justify-content: center;
    background: rgba(10,11,15,0.85);
    font-size: 13px; color: var(--accent-2); font-weight: 600;
    z-index: 5;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="brand-dot"></span>
    <span>Beat Montage — Pacing Studio</span>
  </div>
  <div class="meta-pills">
    <div class="aspect-toggle" id="aspectToggle" title="Switch vertical 9:16 or landscape 16:9">
      <button class="aspect-btn active" data-aspect="9:16">9:16</button>
      <button class="aspect-btn" data-aspect="16:9">16:9</button>
    </div>
    <span class="pill">Track: <b id="metaTrack">...</b></span>
    <span class="pill">BPM: <b id="metaBpm">...</b></span>
    <span class="pill">Media: <b id="metaMedia">...</b></span>
    <span class="pill">Total Cuts: <b id="metaCuts">...</b></span>
  </div>
</header>

<main id="studioMain">
  <!-- Left Column: Live Preview -->
  <section class="preview-col">
    <div class="phone-frame" id="previewFrame">
      <div class="loading-overlay" id="loadingOverlay">Loading preview frames...</div>
      <video id="sourceVideo" muted playsinline preload="auto" style="display:none;"></video>
      <canvas id="previewCanvas" width="450" height="800"></canvas>
      <div class="safe-guide" id="safeGuide">
        <div class="safe-box"></div>
        <div class="safe-label">IG REELS SAFE ZONE</div>
      </div>
      <div class="preview-hud">
        <span class="hud-badge" id="hudBar">Bar 1 / 12</span>
        <span class="hud-badge hot" id="hudSpeed">19f · 1.6/s</span>
      </div>
      <div class="preview-footer-hud">
        <span id="hudCut">Cut 1 / --</span>
        <span id="hudFile">--</span>
      </div>
    </div>

    <div class="transport" id="transportBar">
      <div style="display:flex; gap:6px; align-items:center;">
        <button class="btn primary" id="btnPlay" title="Space">▶ Play</button>
        <button class="btn" id="btnRestart" title="R">↺</button>
        <button class="btn active" id="btnLoop" title="Loop playback">∞</button>
      </div>
      <span class="timecode" id="timecode">00:00.00 / 00:00.00</span>
    </div>
  </section>

  <!-- Right Column: Music Window + Curve Canvas + Bar Sliders + Export -->
  <section class="studio-col">
    <!-- Full-Track Music Range Selector -->
    <div class="card" style="padding:12px 16px;">
      <div class="card-head" style="margin-bottom:8px;">
        <div style="display:flex; align-items:center; gap:12px; flex-wrap:wrap;">
          <span class="card-title">Music Clip Window (Drag Edges to Set Duration · Drag Middle to Slide)</span>
          <span class="range-readout" id="rangeReadout">00:00.32 → 00:31.29 · 30.97s (12.0 bars)</span>
        </div>
        <div class="presets" style="align-items:center;">
          <button class="btn preset-btn bar-len-btn" data-bars="2">2 Bars</button>
          <button class="btn preset-btn bar-len-btn" data-bars="4">4 Bars</button>
          <button class="btn preset-btn bar-len-btn" data-bars="8">8 Bars</button>
          <button class="btn preset-btn bar-len-btn" data-bars="12">12 Bars</button>
          <button class="btn preset-btn bar-len-btn" data-bars="16">16 Bars</button>
          <label style="display:inline-flex; align-items:center; gap:5px; font-size:11.5px; color:var(--muted); margin-left:6px; cursor:pointer;">
            <input type="checkbox" id="chkSnapBeat" checked style="accent-color:var(--accent);" />
            Snap to Beat
          </label>
        </div>
      </div>
      <div class="range-wrap">
        <canvas id="rangeCanvas"></canvas>
      </div>
    </div>

    <!-- Automation Curve over Real Waveform -->
    <div class="card">
      <div class="card-head" style="margin-bottom:8px;">
        <span class="card-title" id="curveCardTitle">Waveform Automation — Pacing Speed</span>
        <div class="presets" id="pacingPresets">
          <button class="btn preset-btn active" data-preset="rising">Rising</button>
          <button class="btn preset-btn" data-preset="wave">Wave / Breathe</button>
          <button class="btn preset-btn" data-preset="multi-act">Drop &amp; Breathe</button>
          <button class="btn preset-btn" data-preset="build-ramp">Build-Ramp</button>
          <button class="btn preset-btn" data-preset="steady">Steady 1-Beat</button>
          <button class="btn preset-btn" data-preset="max">Max Barrage</button>
        </div>
        <div class="presets" id="fxCurvePresets" style="display:none;">
          <button class="btn preset-btn" data-fxshape="off">Off (0%)</button>
          <button class="btn preset-btn" data-fxshape="ramp">Ramp Up</button>
          <button class="btn preset-btn" data-fxshape="drop">Drop Spike</button>
          <button class="btn preset-btn" data-fxshape="wave">Wave</button>
          <button class="btn preset-btn" data-fxshape="flat60">Steady 60%</button>
        </div>
      </div>

      <div class="lane-tabs" id="laneTabs">
        <button class="lane-tab active" data-lane="pacing"><span class="lane-dot" style="background:#f59e0b"></span>Pacing</button>
        <button class="lane-tab" data-lane="glitch"><span class="lane-dot" style="background:#22d3ee"></span>Glitch</button>
        <button class="lane-tab" data-lane="rgb"><span class="lane-dot" style="background:#f43f5e"></span>RGB Split</button>
        <button class="lane-tab" data-lane="vhs"><span class="lane-dot" style="background:#a78bfa"></span>VHS / CRT</button>
        <button class="lane-tab" data-lane="grain"><span class="lane-dot" style="background:#34d399"></span>Grain</button>
        <button class="lane-tab" data-lane="neon"><span class="lane-dot" style="background:#ff2d95"></span>Neon Text</button>
      </div>

      <div class="curve-wrap">
        <canvas id="curveCanvas"></canvas>
      </div>

      <div class="hint-row">
        <span><b>Drag points</b> up/down/left/right · <b>Click</b> waveform to add point · <b>Double-click</b> point to remove · <b>Click top ruler</b> to scrub</span>
        <span id="curveRangeHint">Range: <b>0.07s</b> (15/s · 2f) ↔ <b>1.27s</b> (0.8/s · 38f)</span>
      </div>
    </div>

    <!-- Visual FX Mixer -->
    <div class="card">
      <div class="card-head">
        <span class="card-title">Visual FX Mixer (Live Preview + Frame-Identical Render)</span>
        <div class="presets">
          <button class="btn preset-btn fx-preset-btn active" data-fx="clean">Clean</button>
          <button class="btn preset-btn fx-preset-btn" data-fx="glitch">Glitch &amp; Tear</button>
          <button class="btn preset-btn fx-preset-btn" data-fx="rgb">RGB Cyber</button>
          <button class="btn preset-btn fx-preset-btn" data-fx="vhs">Analog VHS</button>
          <button class="btn preset-btn fx-preset-btn" data-fx="editorial">35mm Grain</button>
          <button class="btn preset-btn fx-preset-btn" data-fx="overload">Full Overload</button>
        </div>
      </div>

      <div style="display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; margin-bottom:10px;">
        <div class="field" style="flex-direction:row; align-items:center; gap:8px;">
          <label for="selFxMode" style="margin:0;">FX Reactivity Mode:</label>
          <select id="selFxMode">
            <option value="speed-linked" selected>Link to Pacing Speed (Recommended)</option>
            <option value="on-cut">On-Cut Flash (1–2f Snap on Every Cut)</option>
            <option value="constant">Constant (Always-On Texture)</option>
          </select>
        </div>
        <span id="fxModeHint" style="font-size:11.5px; color:var(--muted);">FX ramps up automatically as your barrage speeds up, and cools down on slow holds.</span>
      </div>

      <div class="fx-grid">
        <div class="fx-slider-box">
          <div class="fx-slider-head">
            <span>Digital Glitch &amp; Pixel Tearing</span>
            <span class="pct" id="valFxGlitch">0%</span>
          </div>
          <input type="range" id="rngFxGlitch" min="0" max="100" step="1" value="0" />
          <span class="fx-sub">Horizontal slice tears &amp; corrupt scan strips</span>
        </div>

        <div class="fx-slider-box">
          <div class="fx-slider-head">
            <span>RGB Split &amp; Chromatic Aberration</span>
            <span class="pct" id="valFxRgb">0%</span>
          </div>
          <input type="range" id="rngFxRgb" min="0" max="100" step="1" value="0" />
          <span class="fx-sub">Red/cyan channel separation &amp; color fringe</span>
        </div>

        <div class="fx-slider-box">
          <div class="fx-slider-head">
            <span>VHS Tracking &amp; CRT Scanlines</span>
            <span class="pct" id="valFxVhs">0%</span>
          </div>
          <input type="range" id="rngFxVhs" min="0" max="100" step="1" value="0" />
          <span class="fx-sub">Rolling analog tracking band &amp; CRT lines</span>
        </div>

        <div class="fx-slider-box">
          <div class="fx-slider-head">
            <span>Grainy Noise &amp; Film Static</span>
            <span class="pct" id="valFxGrain">18%</span>
          </div>
          <input type="range" id="rngFxGrain" min="0" max="100" step="1" value="18" />
          <span class="fx-sub">35mm animated grain &amp; white-noise specks</span>
        </div>
      </div>
    </div>

    <!-- Continuous Video Source + Timed Rhythmic Neon Text -->
    <div class="card">
      <div class="card-head" style="margin-bottom:8px;">
        <span class="card-title">Video Source &amp; Timed Rhythmic Neon Text</span>
        <div class="presets" style="align-items:center;">
          <button class="btn preset-btn" id="btnAddTextCue">+ Add Text at Playhead</button>
          <button class="btn preset-btn" id="btnCueStart">Set Start = Playhead</button>
          <button class="btn preset-btn" id="btnCueEnd">Set End = Playhead</button>
          <label style="display:inline-flex; align-items:center; gap:5px; font-size:11.5px; color:var(--muted); margin-left:6px; cursor:pointer;">
            <input type="checkbox" id="chkSafeZone" style="accent-color:#f4eb76;" />
            IG Safe Zone
          </label>
        </div>
      </div>

      <div class="controls-grid" style="margin-bottom:10px;">
        <div class="field">
          <label>Visual Source Mode</label>
          <select id="selSourceMode">
            <option value="barrage">Image Barrage (Cuts)</option>
            <option value="video">Single Continuous Video</option>
          </select>
        </div>
        <div class="field">
          <label>Video Asset (<span id="lblVideoName">none</span>)</label>
          <div style="display:flex; gap:6px; align-items:center;">
            <input type="file" id="fileVideoInput" accept="video/*" style="display:none;" />
            <button class="btn preset-btn" id="btnUploadVideo" style="flex:1; border-color:#00f0ff; color:#00f0ff;">⬆ Load / Upload Video</button>
            <select id="selVideoFit" style="width:110px;">
              <option value="cover" selected>Cover 9:16</option>
              <option value="contain">Contain</option>
            </select>
          </div>
        </div>
        <div class="field">
          <label>Video Offset &amp; Micro-Nudge</label>
          <div style="display:flex; gap:4px; align-items:center;">
            <button class="btn preset-btn" data-vnudge="-1">-1s</button>
            <button class="btn preset-btn" data-vnudge="-0.1">-0.1</button>
            <input type="number" id="numVideoStart" step="0.1" value="0.0" style="width:68px; text-align:center;" />
            <button class="btn preset-btn" data-vnudge="0.1">+0.1</button>
            <button class="btn preset-btn" data-vnudge="1">+1s</button>
          </div>
        </div>
      </div>

      <!-- Interactive Video Slip & Slide Track -->
      <div id="videoSlipSection" style="margin-bottom:10px;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:5px; font-size:11.5px; color:var(--muted);">
          <span>Video Slip &amp; Slide Track (Drag Window Left/Right to Sync Video Underneath Music)</span>
          <span id="videoSlipReadout" style="font-family:ui-monospace,monospace; color:#00f0ff;">00:00.00 → 00:31.00</span>
        </div>
        <div id="videoSlipWrap" style="position:relative; width:100%; height:64px; background:#090c12; border:1px solid #26314a; border-radius:8px; overflow:hidden; cursor:grab;">
          <canvas id="videoSlipCanvas" style="width:100%; height:100%; display:block;"></canvas>
        </div>
      </div>

      <div class="cue-chips" id="cueChips"></div>

      <div id="cueInspector" style="display:none; background:#0f1219; border:1px solid #242a38; border-radius:10px; padding:10px 12px;">
        <div class="controls-grid" style="margin-bottom:8px;">
          <div class="field" style="grid-column: span 2;">
            <label>On-Screen Text (use \n or Enter for 2 lines)</label>
            <input type="text" id="txtCueText" placeholder="EPISODE 3 | DHT BLOCKERS" />
          </div>
          <div class="field">
            <label>Neon Effect Mode</label>
            <select id="selCueNeon">
              <option value="curve">Waveform Curve (Draw in Neon Text Lane)</option>
              <option value="flash">Auto Flash (Bright ↔ Dim Hz)</option>
              <option value="beat">Auto Beat Pulse (BPM)</option>
              <option value="steady">Neon Steady Glow</option>
              <option value="none">Clean Bold (No Neon)</option>
            </select>
          </div>
        </div>
        <div class="controls-grid" style="margin-bottom:8px;">
          <div class="field">
            <label>Start (s)</label>
            <input type="number" id="numCueStart" step="0.05" />
          </div>
          <div class="field">
            <label>End (s)</label>
            <input type="number" id="numCueEnd" step="0.05" />
          </div>
          <div class="field">
            <label>Flash Speed (Hz) · <span id="valCueHz">5.0</span></label>
            <input type="range" id="rngCueHz" min="1" max="12" step="0.5" value="5" />
          </div>
        </div>
        <div class="controls-grid">
          <div class="field">
            <label>Dim Floor · <span id="valCueDim">16%</span></label>
            <input type="range" id="rngCueDim" min="5" max="70" step="5" value="16" />
          </div>
          <div class="field">
            <label>Y Pos · <span id="valCueY">48%</span> / Size · <span id="valCueSize">90</span>px</label>
            <div style="display:flex; gap:6px;">
              <input type="range" id="rngCueY" min="16" max="76" step="1" value="48" style="flex:1;" />
              <input type="range" id="rngCueSize" min="40" max="150" step="2" value="90" style="flex:1;" />
            </div>
          </div>
          <div class="field">
            <label>Neon Color &amp; Actions</label>
            <div style="display:flex; align-items:center; justify-content:space-between; gap:8px;">
              <div class="neon-swatches" id="neonSwatches"></div>
              <button class="btn preset-btn" id="btnDelCue" style="border-color:#ef4444;color:#fca5a5;">Delete</button>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- Style, MP4 & HyperFrames Export -->
    <div class="card">
      <div class="card-head">
        <span class="card-title">Look &amp; Export (1080×1920 MP4 or HyperFrames Scene)</span>
      </div>
      <div class="controls-grid">
        <div class="field">
          <label>Grade</label>
          <select id="selGrade">
            <option value="warm-editorial" selected>Warm Editorial</option>
            <option value="none">Raw / Ungraded</option>
            <option value="bw-contrast">B&amp;W High Contrast</option>
          </select>
        </div>
        <div class="field">
          <label>Camera Motion</label>
          <select id="selMotion">
            <option value="punch" selected>Punch Zoom</option>
            <option value="zoom-out">Zoom Out</option>
            <option value="zoom-in">Zoom In</option>
            <option value="none">Static</option>
          </select>
        </div>
        <div class="field">
          <label>Clip Change SFX</label>
          <select id="selSfx">
            <option value="0" selected>Off (Pure Music)</option>
            <option value="1">On (Earshot Ticks)</option>
          </select>
        </div>
        <div class="field">
          <label>MP4 Filename</label>
          <input type="text" id="txtFilename" value="no-church-custom.mp4" />
        </div>
      </div>

      <div class="export-row">
        <div class="export-status" id="exportStatus">Dial in your pacing curve &amp; FX above, preview with Spacebar, then export MP4 or sync to HyperFrames.</div>
        <button class="btn primary" id="btnExport" style="padding:10px 18px; font-size:13.5px;">⬇ Export <span id="exportResLabel">1080×1920</span> MP4</button>
      </div>

      <div class="hf-row">
        <div class="field">
          <label>HyperFrames Project Folder (relative to workspace)</label>
          <input type="text" id="txtHfProject" value="exports/hf-barrage" />
        </div>
        <div class="field">
          <label>Section Name</label>
          <input type="text" id="txtHfSection" value="barrage" />
        </div>
        <button class="btn hf" id="btnExportHf" style="padding:9px 16px; font-size:13px;">🎬 Export to HyperFrames Scene</button>
      </div>
    </div>
  </section>
</main>

<audio id="audioEl" preload="auto"></audio>

<script>
(() => {
  const MIN_F = 2;
  const MAX_F = 38;
  const LOG_MIN = Math.log(MIN_F);
  const LOG_MAX = Math.log(MAX_F);

  let cfg = null;
  let images = []; // [{name, img}]
  let keyframes = []; // [{t, frames}]
  let fxCurves = { glitch: [], rgb: [], vhs: [], grain: [], neon: [] }; // each [{t, v}] where v in 0..1
  let activeLane = "pacing"; // "pacing" | "glitch" | "rgb" | "vhs" | "grain" | "neon"
  let aspectRatio = "9:16"; // "9:16" | "16:9"
  let cuts = []; // [{st, en, f0, f1, span}]
  let loopEnabled = true;
  let isPlaying = false;
  let dragIdx = -1;
  let scrubbing = false;
  let hoverIdx = -1;
  let activeBarIdx = -1;

  const LANE_META = {
    pacing: { title: "Waveform Automation — Pacing Speed", faderTitle: "Per-Bar Speed Sliders (Raise & Pull Back Any Bar Live)", color: "#f59e0b", rgba: "245, 158, 11", range: "Range: <b>0.07s</b> (15/s · 2f) ↔ <b>1.27s</b> (0.8/s · 38f)" },
    glitch: { title: "Waveform Automation — Digital Glitch & Pixel Tearing", faderTitle: "Per-Bar Glitch Intensity Sliders (0% – 100%)", color: "#22d3ee", rgba: "34, 211, 238", range: "Range: <b>0%</b> (Clean) ↔ <b>100%</b> (Max Pixel Tearing)" },
    rgb:    { title: "Waveform Automation — RGB Split & Chromatic Aberration", faderTitle: "Per-Bar RGB Split Intensity Sliders (0% – 100%)", color: "#f43f5e", rgba: "244, 63, 94", range: "Range: <b>0%</b> (Clean) ↔ <b>100%</b> (Wide Channel Split)" },
    vhs:    { title: "Waveform Automation — VHS Tracking & CRT Scanlines", faderTitle: "Per-Bar VHS / CRT Intensity Sliders (0% – 100%)", color: "#a78bfa", rgba: "167, 139, 250", range: "Range: <b>0%</b> (Clean) ↔ <b>100%</b> (Heavy VHS + Scanlines)" },
    grain:  { title: "Waveform Automation — Grainy Noise & Film Static", faderTitle: "Per-Bar Grain & Static Sliders (0% – 100%)", color: "#34d399", rgba: "52, 211, 153", range: "Range: <b>0%</b> (Clean) ↔ <b>100%</b> (Heavy 35mm Static)" },
    neon:   { title: "Waveform Automation — Neon Text Brightness & Flash", faderTitle: "Per-Bar Neon Text Brightness Sliders (0% Dim – 100% Bright)", color: "#ff2d95", rgba: "255, 45, 149", range: "Range: <b>0%</b> (Dim Floor) ↔ <b>100%</b> (Peak Neon Glow)" },
  };

  const audio = document.getElementById("audioEl");
  const prevCanvas = document.getElementById("previewCanvas");
  const prevCtx = prevCanvas.getContext("2d");
  const fxBuf = document.createElement("canvas");
  fxBuf.width = 225;
  fxBuf.height = 400;
  const fxCtx = fxBuf.getContext("2d", { willReadFrequently: true });
  const curveCanvas = document.getElementById("curveCanvas");
  const curveCtx = curveCanvas.getContext("2d");
  const rangeCanvas = document.getElementById("rangeCanvas");
  const rangeCtx = rangeCanvas.getContext("2d");

  let rangeStart = 0;
  let rangeDur = 30.968;
  let rangeDragMode = null; // "left" | "right" | "move" | null
  let rangeDragAnchorX = 0;
  let rangeOrigStart = 0;
  let rangeOrigDur = 0;
  let rangeBusy = false;

  let fxFrameTick = 0;

  function formatSpeedShort(frames) {
    const fps = cfg ? cfg.fps : 30;
    const sec = frames / fps;
    if (frames <= 6) return `${(fps / Math.max(1, frames)).toFixed(0)}/s`;
    return `${sec.toFixed(2)}s`;
  }

  function evalLinearCurve(tSec, pts, fallback = 0) {
    if (!pts || !pts.length) return fallback;
    if (tSec <= pts[0].t) return pts[0].v;
    if (tSec >= pts[pts.length - 1].t) return pts[pts.length - 1].v;
    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i], b = pts[i + 1];
      if (a.t <= tSec && tSec <= b.t) {
        const u = (tSec - a.t) / Math.max(1e-6, b.t - a.t);
        return a.v * (1 - u) + b.v * u;
      }
    }
    return pts[pts.length - 1].v;
  }

  function setFlatFxCurve(lane, val01) {
    const D = cfg ? cfg.duration : 30.968;
    fxCurves[lane] = [{ t: 0, v: val01 }, { t: D, v: val01 }];
  }

  function makeFxShape(shape) {
    const D = cfg ? cfg.duration : 30.968;
    const barS = cfg ? cfg.bar_seconds : 2.58;
    if (shape === "off") return [{ t: 0, v: 0 }, { t: D, v: 0 }];
    if (shape === "flat60") return [{ t: 0, v: 0.6 }, { t: D, v: 0.6 }];
    if (shape === "ramp") return [
      { t: 0, v: 0.0 },
      { t: D * 0.25, v: 0.12 },
      { t: D * 0.62, v: 0.52 },
      { t: D * 0.85, v: 0.90 },
      { t: D, v: 0.20 },
    ];
    if (shape === "drop") return [
      { t: 0, v: 0.05 },
      { t: Math.min(D * 0.55, barS * 7.2), v: 0.15 },
      { t: Math.min(D * 0.68, barS * 8.0), v: 0.92 },
      { t: Math.min(D * 0.82, barS * 9.5), v: 0.72 },
      { t: D, v: 0.10 },
    ];
    if (shape === "wave") {
      const pts = [];
      const n = 8;
      for (let i = 0; i <= n; i++) {
        const t = (i / n) * D;
        const v = Number((0.08 + 0.76 * (0.5 - 0.5 * Math.cos((i / n) * Math.PI * 3))).toFixed(3));
        pts.push({ t, v });
      }
      return pts;
    }
    return [{ t: 0, v: 0.3 }, { t: D, v: 0.3 }];
  }

  function getFxParams(tSec = 0) {
    return {
      glitch: evalLinearCurve(tSec, fxCurves.glitch, Number(document.getElementById("rngFxGlitch").value) / 100),
      rgb: evalLinearCurve(tSec, fxCurves.rgb, Number(document.getElementById("rngFxRgb").value) / 100),
      vhs: evalLinearCurve(tSec, fxCurves.vhs, Number(document.getElementById("rngFxVhs").value) / 100),
      grain: evalLinearCurve(tSec, fxCurves.grain, Number(document.getElementById("rngFxGrain").value) / 100),
      mode: document.getElementById("selFxMode").value,
    };
  }

  function computeFxMultipliers(cutFrameIdx, cutSpan, mode) {
    const speedNorm = framesToNormSpeed(cutSpan);
    if (mode === "on-cut") {
      if (cutFrameIdx === 0) return [1.25, 1.15];
      if (cutFrameIdx === 1) return [0.55, 0.75];
      return [0.08, 0.45];
    }
    if (mode === "constant") return [1.0, 1.0];
    const cutPop = cutFrameIdx === 0 ? 0.22 : 0.0;
    return [
      Math.min(1.35, 0.12 + 1.08 * Math.pow(speedNorm, 1.25) + cutPop),
      Math.min(1.25, 0.38 + 0.68 * speedNorm + cutPop * 0.5),
    ];
  }

  function applyCanvasFx(srcCtx, fw, fh, frameIdx, cutFrameIdx, cutSpan, fx) {
    if (fx.glitch <= 0.005 && fx.rgb <= 0.005 && fx.vhs <= 0.005 && fx.grain <= 0.005) return;
    const [grMult, vgMult] = computeFxMultipliers(cutFrameIdx, cutSpan, fx.mode);
    const gAmt = Math.min(1, fx.glitch * grMult);
    const rAmt = Math.min(1, fx.rgb * grMult);
    const vAmt = Math.min(1, fx.vhs * vgMult);
    const nAmt = Math.min(1, fx.grain * vgMult);

    const imgData = srcCtx.getImageData(0, 0, fw, fh);
    const src = imgData.data;
    const dst = new Uint8ClampedArray(src.length);

    const rowShift = new Int16Array(fh);
    const rowCorrupt = new Uint8Array(fh);
    if (gAmt > 0.02) {
      const sliceCount = Math.floor(2 + gAmt * 14);
      for (let s = 0; s < sliceCount; s++) {
        if (Math.random() > 0.35 + gAmt * 0.55) continue;
        const y0 = Math.floor(Math.random() * fh);
        const h = Math.floor(2 + Math.random() * (6 + gAmt * 26));
        const shift = Math.round((Math.random() * 2 - 1) * fw * (0.025 + gAmt * 0.16));
        const corrupt = Math.random() < gAmt * 0.28 ? 1 : 0;
        for (let y = y0; y < Math.min(fh, y0 + h); y++) {
          rowShift[y] = shift;
          rowCorrupt[y] = corrupt;
        }
      }
    }

    const trackY = (frameIdx * fh * 0.011) % fh;
    const bandHalf = Math.max(4, fh * (0.018 + vAmt * 0.028));
    const rgbShift = Math.round((rAmt * 0.032 + vAmt * 0.006) * fw);
    const scanDark = vAmt * 0.38;
    const grainAmp = nAmt * 92;

    for (let y = 0; y < fh; y++) {
      let xOff = rowShift[y];
      let inTrack = false;
      if (vAmt > 0.02) {
        const dTrack = Math.abs(y - trackY);
        if (dTrack < bandHalf) {
          inTrack = true;
          const strength = 1 - dTrack / bandHalf;
          xOff += Math.round(Math.sin(y * 0.35 + frameIdx) * strength * vAmt * fw * 0.055);
        }
      }
      const scanMult = (vAmt > 0.02 && (y % 3 === 0)) ? (1 - scanDark) : 1.0;
      const corrupt = rowCorrupt[y] === 1;
      const rowStart = y * fw;

      for (let x = 0; x < fw; x++) {
        const idx = (rowStart + x) * 4;
        const sx = (x + xOff + fw * 4) % fw;
        const srX = Math.min(fw - 1, Math.max(0, sx - rgbShift));
        const sbX = Math.min(fw - 1, Math.max(0, sx + rgbShift));

        let r = src[(rowStart + srX) * 4];
        let g = src[(rowStart + sx) * 4 + 1];
        let b = src[(rowStart + sbX) * 4 + 2];

        if (corrupt) {
          const tmp = r; r = b; b = Math.min(255, tmp + 35);
        }
        if (inTrack && Math.random() < vAmt * 0.38) {
          const snow = 150 + Math.random() * 105;
          r = r * 0.4 + snow * 0.6;
          g = g * 0.4 + snow * 0.6;
          b = b * 0.4 + snow * 0.6;
        }
        if (grainAmp > 1) {
          const noise = (Math.random() - 0.5) * grainAmp;
          const speck = (nAmt > 0.50 && Math.random() < (nAmt - 0.50) * 0.03) ? 145 : 0;
          r += noise + speck;
          g += noise + speck;
          b += noise + speck;
        }
        dst[idx] = r * scanMult;
        dst[idx + 1] = g * scanMult;
        dst[idx + 2] = b * scanMult;
        dst[idx + 3] = 255;
      }
    }
    imgData.data.set(dst);
    srcCtx.putImageData(imgData, 0, 0);
  }

  const RULER_H = 26;
  const CUTS_STRIP_H = 22;
  const PAD_L = 46;
  const PAD_R = 14;

  // Map frame span (2..38) <-> normalized Y (0 = top/fast 2f, 1 = bottom/slow 38f)
  function framesToNormSpeed(frames) {
    // 1.0 = fastest (MIN_F), 0.0 = slowest (MAX_F)
    const lf = Math.log(Math.max(MIN_F, Math.min(MAX_F, frames)));
    return (LOG_MAX - lf) / (LOG_MAX - LOG_MIN);
  }
  function normSpeedToFrames(norm) {
    const clamped = Math.max(0, Math.min(1, norm));
    return Math.exp(LOG_MAX - clamped * (LOG_MAX - LOG_MIN));
  }

  // Exact mirror of Python eval_keyframe_span & build_custom_curve_schedule
  function evalKeyframeSpan(tSec, kfs) {
    if (!kfs.length) return 10;
    let val = kfs[kfs.length - 1].frames;
    if (tSec <= kfs[0].t) {
      val = kfs[0].frames;
    } else if (tSec < kfs[kfs.length - 1].t) {
      for (let i = 0; i < kfs.length - 1; i++) {
        const a = kfs[i], b = kfs[i + 1];
        if (a.t <= tSec && tSec <= b.t) {
          const u = (tSec - a.t) / Math.max(1e-6, b.t - a.t);
          const fa = Math.max(MIN_F, a.frames);
          const fb = Math.max(MIN_F, b.frames);
          val = Math.exp(Math.log(fa) * (1 - u) + Math.log(fb) * u);
          break;
        }
      }
    }
    return Math.max(MIN_F, Math.min(MAX_F, Math.round(val)));
  }

  function recomputeCuts() {
    if (!cfg) return;
    keyframes.sort((a, b) => a.t - b.t);
    const fps = cfg.fps;
    const totalFrames = Math.max(1, Math.round(cfg.duration * fps));
    cuts = [];
    let f = 0;
    while (f < totalFrames) {
      const span = evalKeyframeSpan(f / fps, keyframes);
      let fEnd = Math.min(totalFrames, f + span);
      if (totalFrames - fEnd < MIN_F && fEnd < totalFrames) fEnd = totalFrames;
      cuts.push({ st: f / fps, en: fEnd / fps, f0: f, f1: fEnd, span: fEnd - f });
      f = fEnd;
    }
    document.getElementById("metaCuts").textContent = `${cuts.length} cuts`;
    syncFadersFromCurve();
    drawCurve();
  }

  function makePreset(name) {
    const D = cfg.duration;
    const beatF = Math.max(8, Math.min(28, Math.round((60 / cfg.bpm) * cfg.fps)));
    const holdF = Math.min(MAX_F, beatF * 2);
    const numBars = Math.max(2, Math.round(D / cfg.bar_seconds));
    const barS = cfg.bar_seconds;

    if (name === "rising") {
      // Smooth continuous monotonic rise into hyper-barrage, crisp 1-beat finish
      return [
        { t: 0, frames: beatF },
        { t: Math.min(D * 0.10, barS), frames: beatF },
        { t: D * 0.35, frames: Math.max(4, Math.round(beatF * 0.48)) },
        { t: D * 0.65, frames: 3.2 },
        { t: D * 0.80, frames: 2 },
        { t: Math.max(0, D - barS * 0.35), frames: 2 },
        { t: D, frames: beatF },
      ];
    }
    if (name === "wave") {
      // Raise up, pull back down to breathe, slam back up higher!
      const pts = [];
      for (let b = 0; b <= numBars; b++) {
        const t = Math.min(D, b * barS);
        const phase = b / Math.max(1, numBars);
        const wave = 0.5 - 0.5 * Math.cos(phase * Math.PI * 3.0);
        const frames = normSpeedToFrames(0.18 + 0.80 * wave);
        pts.push({ t, frames: Number(frames.toFixed(2)) });
      }
      pts[pts.length - 1].t = D;
      return pts;
    }
    if (name === "multi-act") {
      return [
        { t: 0, frames: beatF },
        { t: Math.min(D, barS * 1.6), frames: beatF },
        { t: Math.min(D, barS * 3.9), frames: 2.2 },
        { t: Math.min(D, barS * 4.05), frames: beatF },
        { t: Math.min(D, barS * 5.7), frames: beatF },
        { t: Math.min(D, barS * 7.92), frames: 2 },
        { t: Math.min(D, barS * 8.05), frames: holdF },
        { t: Math.min(D, barS * 8.6), frames: Math.round(beatF * 0.55) },
        { t: Math.min(D, barS * 11.4), frames: 2 },
        { t: D, frames: holdF },
      ];
    }
    if (name === "build-ramp") {
      return [
        { t: 0, frames: beatF },
        { t: D * 0.42, frames: beatF },
        { t: D * 0.72, frames: 5 },
        { t: D * 0.94, frames: 2 },
        { t: D, frames: beatF },
      ];
    }
    if (name === "steady") {
      return [
        { t: 0, frames: beatF },
        { t: D, frames: beatF },
      ];
    }
    if (name === "max") {
      return [
        { t: 0, frames: 2 },
        { t: D, frames: 2 },
      ];
    }
    return [{ t: 0, frames: beatF }, { t: D, frames: 2 }];
  }

  function buildFaderBank() {}
  function syncFadersFromCurve() {}

  // Coordinate conversions for curveCanvas
  function getCurveMetrics() {
    const rect = curveCanvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(200, Math.round(rect.width));
    const h = Math.max(150, Math.round(rect.height));
    if (curveCanvas.width !== w * dpr || curveCanvas.height !== h * dpr) {
      curveCanvas.width = w * dpr;
      curveCanvas.height = h * dpr;
    }
    return {
      w, h, dpr,
      plotX0: PAD_L,
      plotX1: w - PAD_R,
      plotY0: RULER_H + 8,
      plotY1: h - CUTS_STRIP_H - 8,
    };
  }

  function tToX(t, m) {
    return m.plotX0 + (t / cfg.duration) * (m.plotX1 - m.plotX0);
  }
  function xToT(x, m) {
    return Math.max(0, Math.min(cfg.duration, ((x - m.plotX0) / (m.plotX1 - m.plotX0)) * cfg.duration));
  }
  function framesToY(frames, m) {
    const norm = framesToNormSpeed(frames); // 1 = top, 0 = bottom
    return m.plotY1 - norm * (m.plotY1 - m.plotY0);
  }
  function yToFrames(y, m) {
    const norm = (m.plotY1 - y) / (m.plotY1 - m.plotY0);
    return normSpeedToFrames(norm);
  }

  function val01ToY(v, m) {
    const c = Math.max(0, Math.min(1, v));
    return m.plotY1 - c * (m.plotY1 - m.plotY0);
  }
  function yToVal01(y, m) {
    return Math.max(0, Math.min(1, (m.plotY1 - y) / (m.plotY1 - m.plotY0)));
  }

  function drawCurve() {
    if (!cfg) return;
    const m = getCurveMetrics();
    const ctx = curveCtx;
    const lane = LANE_META[activeLane];
    ctx.save();
    ctx.scale(m.dpr, m.dpr);

    // Background
    ctx.fillStyle = "#0b0c10";
    ctx.fillRect(0, 0, m.w, m.h);

    // Top time ruler
    ctx.fillStyle = "#13151d";
    ctx.fillRect(0, 0, m.w, RULER_H);
    ctx.strokeStyle = "#252936";
    ctx.beginPath();
    ctx.moveTo(0, RULER_H); ctx.lineTo(m.w, RULER_H);
    ctx.stroke();

    // Horizontal Y-axis reference lines
    ctx.font = "600 10px ui-monospace, SFMono-Regular, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    if (activeLane === "pacing") {
      const refFrames = [
        { f: 2, label: "15/s" },
        { f: 4, label: "7.5/s" },
        { f: 8, label: "0.27s" },
        { f: 19, label: "0.63s" },
        { f: 38, label: "1.27s" },
      ];
      for (const rf of refFrames) {
        const y = framesToY(rf.f, m);
        ctx.strokeStyle = rf.f === 2 ? "rgba(245,158,11,0.22)" : "rgba(255,255,255,0.06)";
        ctx.beginPath();
        ctx.moveTo(m.plotX0, y); ctx.lineTo(m.plotX1, y);
        ctx.stroke();
        ctx.fillStyle = rf.f === 2 ? "#fbbf24" : "#6f778c";
        ctx.fillText(rf.label, m.plotX0 - 6, y);
      }
    } else {
      for (const pct of [100, 75, 50, 25, 0]) {
        const y = val01ToY(pct / 100, m);
        ctx.strokeStyle = pct === 100 ? `rgba(${lane.rgba}, 0.25)` : "rgba(255,255,255,0.06)";
        ctx.beginPath();
        ctx.moveTo(m.plotX0, y); ctx.lineTo(m.plotX1, y);
        ctx.stroke();
        ctx.fillStyle = pct === 100 ? lane.color : "#6f778c";
        ctx.fillText(`${pct}%`, m.plotX0 - 6, y);
      }
    }

    // Vertical Bar lines + Ruler labels
    const numBars = Math.ceil(cfg.duration / cfg.bar_seconds);
    ctx.textAlign = "left";
    for (let b = 0; b <= numBars; b++) {
      const t = b * cfg.bar_seconds;
      if (t > cfg.duration + 0.05) break;
      const x = tToX(Math.min(cfg.duration, t), m);
      const isSection = (b % 4 === 0);
      ctx.strokeStyle = isSection ? `rgba(${lane.rgba}, 0.28)` : "rgba(255, 255, 255, 0.07)";
      ctx.lineWidth = isSection ? 1.2 : 1;
      ctx.beginPath();
      ctx.moveTo(x, RULER_H); ctx.lineTo(x, m.h - CUTS_STRIP_H);
      ctx.stroke();

      if (b < numBars) {
        ctx.fillStyle = isSection ? lane.color : "#7c859b";
        ctx.fillText(`B${b + 1}`, x + 4, RULER_H / 2);
      }
    }

    // Real Audio Waveform Peaks (subtle backdrop inside plot)
    const peaks = cfg.waveform;
    const midY = (m.plotY0 + m.plotY1) / 2;
    const ampH = (m.plotY1 - m.plotY0) * 0.44;
    ctx.fillStyle = "rgba(120, 140, 185, 0.16)";
    const pw = (m.plotX1 - m.plotX0) / peaks.length;
    for (let i = 0; i < peaks.length; i++) {
      const x = m.plotX0 + i * pw;
      const ph = Math.max(1.5, peaks[i] * ampH);
      ctx.fillRect(x, midY - ph, Math.max(1, pw - 0.4), ph * 2);
    }

    // Cut tick marks along the bottom strip
    ctx.fillStyle = "#11131a";
    ctx.fillRect(0, m.h - CUTS_STRIP_H, m.w, CUTS_STRIP_H);
    ctx.strokeStyle = "rgba(245, 158, 11, 0.55)";
    ctx.lineWidth = 1;
    for (const c of cuts) {
      const x = tToX(c.st, m);
      const tall = c.span >= 15 ? 14 : (c.span >= 6 ? 10 : 6);
      ctx.beginPath();
      ctx.moveTo(x, m.h - 3);
      ctx.lineTo(x, m.h - 3 - tall);
      ctx.stroke();
    }
    ctx.fillStyle = "#6f778c";
    ctx.textAlign = "right";
    ctx.fillText("CUTS", m.plotX0 - 6, m.h - CUTS_STRIP_H / 2);

    // Faint ghost of Pacing curve when editing an FX lane
    if (activeLane !== "pacing" && keyframes.length >= 2) {
      ctx.beginPath();
      for (let i = 0; i < keyframes.length; i++) {
        const x = tToX(keyframes[i].t, m);
        const y = framesToY(keyframes[i].frames, m);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = "rgba(245, 158, 11, 0.22)";
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 4]);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Active Lane Curve Area Fill + Stroke + Handles
    const pts = activeLane === "pacing" ? keyframes : fxCurves[activeLane];
    const ptY = (p) => activeLane === "pacing" ? framesToY(p.frames, m) : val01ToY(p.v, m);

    if (pts.length >= 2) {
      const grad = ctx.createLinearGradient(0, m.plotY0, 0, m.plotY1);
      grad.addColorStop(0, `rgba(${lane.rgba}, 0.34)`);
      grad.addColorStop(1, `rgba(${lane.rgba}, 0.02)`);

      ctx.beginPath();
      for (let i = 0; i < pts.length; i++) {
        const x = tToX(pts[i].t, m);
        const y = ptY(pts[i]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.lineTo(tToX(pts[pts.length - 1].t, m), m.plotY1);
      ctx.lineTo(tToX(pts[0].t, m), m.plotY1);
      ctx.closePath();
      ctx.fillStyle = grad;
      ctx.fill();

      ctx.beginPath();
      for (let i = 0; i < pts.length; i++) {
        const x = tToX(pts[i].t, m);
        const y = ptY(pts[i]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = lane.color;
      ctx.lineWidth = 2.6;
      ctx.stroke();
    }

    for (let i = 0; i < pts.length; i++) {
      const x = tToX(pts[i].t, m);
      const y = ptY(pts[i]);
      const active = (i === dragIdx || i === hoverIdx);
      ctx.beginPath();
      ctx.arc(x, y, active ? 7.5 : 5.5, 0, Math.PI * 2);
      ctx.fillStyle = active ? "#ffffff" : lane.color;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#0b0c10";
      ctx.stroke();

      if (active) {
        let label = "";
        if (activeLane === "pacing") {
          const fr = Math.round(pts[i].frames);
          label = `${formatSpeedShort(fr)} (${fr}f) @ ${pts[i].t.toFixed(1)}s`;
        } else {
          label = `${Math.round(pts[i].v * 100)}% @ ${pts[i].t.toFixed(1)}s`;
        }
        ctx.font = "700 11px -apple-system, sans-serif";
        ctx.textAlign = "center";
        const tw = ctx.measureText(label).width + 12;
        const lx = Math.max(m.plotX0 + tw / 2, Math.min(m.plotX1 - tw / 2, x));
        const ly = Math.max(RULER_H + 14, y - 18);
        ctx.fillStyle = "rgba(12, 13, 16, 0.92)";
        ctx.fillRect(lx - tw / 2, ly - 9, tw, 18);
        ctx.fillStyle = lane.color;
        ctx.fillText(label, lx, ly);
      }
    }

    // Playhead
    const curT = Math.max(0, Math.min(cfg.duration, audio.currentTime || 0));
    const px = tToX(curT, m);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(px, 0); ctx.lineTo(px, m.h);
    ctx.stroke();
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.moveTo(px - 6, 0); ctx.lineTo(px + 6, 0); ctx.lineTo(px, 9);
    ctx.closePath();
    ctx.fill();

    ctx.restore();
  }

  // Curve Mouse Interaction (supports Pacing AND all 4 FX lanes)
  function findHandle(mx, my, m) {
    const pts = activeLane === "pacing" ? keyframes : fxCurves[activeLane];
    let best = -1, bestD = 14;
    for (let i = 0; i < pts.length; i++) {
      const x = tToX(pts[i].t, m);
      const y = activeLane === "pacing" ? framesToY(pts[i].frames, m) : val01ToY(pts[i].v, m);
      const d = Math.hypot(mx - x, my - y);
      if (d < bestD) { best = i; bestD = d; }
    }
    return best;
  }

  curveCanvas.addEventListener("pointerdown", (e) => {
    if (!cfg) return;
    const rect = curveCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const m = getCurveMetrics();
    curveCanvas.setPointerCapture(e.pointerId);

    if (my <= RULER_H + 4) {
      scrubbing = true;
      audio.currentTime = xToT(mx, m);
      renderPreviewFrame(audio.currentTime);
      drawCurve();
      return;
    }

    const idx = findHandle(mx, my, m);
    if (idx >= 0) {
      dragIdx = idx;
      drawCurve();
    } else if (mx >= m.plotX0 && mx <= m.plotX1 && my >= m.plotY0 && my <= m.plotY1) {
      const t = xToT(mx, m);
      if (activeLane === "pacing") {
        const frames = Number(yToFrames(my, m).toFixed(2));
        keyframes.push({ t, frames });
        keyframes.sort((a, b) => a.t - b.t);
        dragIdx = keyframes.findIndex(k => k.t === t && k.frames === frames);
        document.querySelectorAll(".preset-btn[data-preset]").forEach(el => el.classList.remove("active"));
        recomputeCuts();
      } else {
        const v = Number(yToVal01(my, m).toFixed(3));
        const pts = fxCurves[activeLane];
        pts.push({ t, v });
        pts.sort((a, b) => a.t - b.t);
        dragIdx = pts.findIndex(k => k.t === t && k.v === v);
        syncFadersFromCurve();
        drawCurve();
        renderPreviewFrame(audio.currentTime || 0);
      }
    }
  });

  curveCanvas.addEventListener("pointermove", (e) => {
    if (!cfg) return;
    const rect = curveCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const m = getCurveMetrics();

    if (scrubbing) {
      audio.currentTime = xToT(mx, m);
      renderPreviewFrame(audio.currentTime);
      drawCurve();
      return;
    }

    if (dragIdx >= 0) {
      if (activeLane === "pacing") {
        const kf = keyframes[dragIdx];
        kf.frames = Number(yToFrames(my, m).toFixed(2));
        if (dragIdx > 0 && dragIdx < keyframes.length - 1) {
          const minT = keyframes[dragIdx - 1].t + 0.08;
          const maxT = keyframes[dragIdx + 1].t - 0.08;
          kf.t = Math.max(minT, Math.min(maxT, xToT(mx, m)));
        }
        document.querySelectorAll(".preset-btn[data-preset]").forEach(el => el.classList.remove("active"));
        recomputeCuts();
      } else {
        const pts = fxCurves[activeLane];
        const kf = pts[dragIdx];
        kf.v = Number(yToVal01(my, m).toFixed(3));
        if (dragIdx > 0 && dragIdx < pts.length - 1) {
          const minT = pts[dragIdx - 1].t + 0.08;
          const maxT = pts[dragIdx + 1].t - 0.08;
          kf.t = Math.max(minT, Math.min(maxT, xToT(mx, m)));
        }
        syncFadersFromCurve();
        drawCurve();
        renderPreviewFrame(audio.currentTime || 0);
      }
      return;
    }

    const h = findHandle(mx, my, m);
    if (h !== hoverIdx) {
      hoverIdx = h;
      curveCanvas.style.cursor = h >= 0 ? "grab" : (my <= RULER_H + 4 ? "ew-resize" : "crosshair");
      drawCurve();
    }
  });

  curveCanvas.addEventListener("pointerup", () => {
    dragIdx = -1;
    scrubbing = false;
    drawCurve();
  });

  curveCanvas.addEventListener("dblclick", (e) => {
    if (!cfg) return;
    const rect = curveCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const m = getCurveMetrics();
    const idx = findHandle(mx, my, m);
    const pts = activeLane === "pacing" ? keyframes : fxCurves[activeLane];
    if (idx > 0 && idx < pts.length - 1) {
      pts.splice(idx, 1);
      if (activeLane === "pacing") recomputeCuts();
      else { syncFadersFromCurve(); drawCurve(); renderPreviewFrame(audio.currentTime || 0); }
    }
  });

  // Live 9:16 Preview Renderer
  function findCutAtTime(t) {
    // Binary search cuts
    let lo = 0, hi = cuts.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (t < cuts[mid].st) hi = mid - 1;
      else if (t >= cuts[mid].en) lo = mid + 1;
      else return mid;
    }
    return Math.max(0, Math.min(cuts.length - 1, lo));
  }

  const sourceVideo = document.getElementById("sourceVideo");
  const NEON_COLORS = ["#00F0FF", "#FF2D95", "#F4EB76", "#6EE7B7", "#FF5A47", "#FFFFFF"];
  let sourceMode = "barrage";
  let videoStart = 0.0;
  let videoFit = "cover";
  let textCues = [
    {
      id: "cue-1",
      text: "EPISODE 3\\nDHT BLOCKERS",
      start: 0.0,
      end: 1.5,
      y_pct: 48,
      font_size: 90,
      color: "#00F0FF",
      neon_mode: "curve",
      flash_hz: 5.0,
      dim_floor: 0.14,
      uppercase: true,
    }
  ];
  let selectedCueId = "cue-1";

  function drawSourceVisual(ctx, W, H, item, scale) {
    if (sourceMode === "video" && cfg && cfg.has_video && sourceVideo.readyState >= 2 && sourceVideo.videoWidth > 0) {
      const vw = sourceVideo.videoWidth, vh = sourceVideo.videoHeight;
      let dw, dh;
      if (videoFit === "contain") {
        const s = Math.min(W / vw, H / vh) * scale;
        dw = vw * s; dh = vh * s;
      } else {
        const s = Math.max(W / vw, H / vh) * scale;
        dw = vw * s; dh = vh * s;
      }
      ctx.drawImage(sourceVideo, (W - dw) / 2, (H - dh) / 2, dw, dh);
      return;
    }
    if (item && item.img.complete) {
      const dw = W * scale, dh = H * scale;
      ctx.drawImage(item.img, (W - dw) / 2, (H - dh) / 2, dw, dh);
    }
  }

  function computeNeonIntensityJS(cue, t) {
    const mode = cue.neon_mode || "curve";
    const dim = Number(cue.dim_floor ?? 0.14);
    if (mode === "none" || mode === "steady") return 1.0;
    if (mode === "curve") {
      const v = Math.max(0, Math.min(1, evalLinearCurve(t, fxCurves.neon, 0.85)));
      return dim + (1 - dim) * v;
    }
    const lt = Math.max(0, t - Number(cue.start));
    if (mode === "beat") {
      const bd = 60 / Math.max(40, (cfg && cfg.bpm) || 155);
      const ph = (lt % bd) / bd;
      return dim + (1 - dim) * Math.exp(-4.5 * ph);
    }
    const hz = Math.max(0.5, Number(cue.flash_hz || 5.0));
    const wave = 0.5 * (1 + Math.cos(2 * Math.PI * hz * lt));
    return dim + (1 - dim) * Math.pow(wave, 1.4);
  }

  function drawTextCues(ctx, W, H, t) {
    if (!textCues.length) return;
    for (const cue of textCues) {
      if (t < cue.start || t > cue.end || !cue.text.trim()) continue;
      const raw = cue.text.replace(/\\n/g, "\n");
      const txt = cue.uppercase ? raw.toUpperCase() : raw;
      const fSize = Math.round((cue.font_size || 90) * (W / 1080));
      ctx.save();
      ctx.font = `900 ${fSize}px ArchivoBlack, Impact, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const intensity = computeNeonIntensityJS(cue, t);
      const mode = cue.neon_mode || "flash";
      const col = cue.color || "#00F0FF";

      const maxW = W * 0.72;
      const lines = [];
      for (const rl of txt.split("\n")) {
        const words = rl.split(/\s+/).filter(Boolean);
        if (!words.length) { lines.push(""); continue; }
        let cur = words[0];
        for (let i = 1; i < words.length; i++) {
          const test = cur + " " + words[i];
          if (ctx.measureText(test).width <= maxW) cur = test;
          else { lines.push(cur); cur = words[i]; }
        }
        lines.push(cur);
      }

      const lh = fSize * 1.12;
      const cy = (cue.y_pct / 100) * H;
      const y0 = cy - ((lines.length - 1) * lh) / 2;
      ctx.globalAlpha = intensity;
      for (let i = 0; i < lines.length; i++) {
        const y = y0 + i * lh;
        if (mode !== "none") {
          ctx.shadowColor = col;
          ctx.shadowBlur = 28 * intensity;
          ctx.lineWidth = Math.max(2, fSize * 0.08);
          ctx.strokeStyle = col;
          ctx.strokeText(lines[i], W / 2, y);
          ctx.shadowBlur = 10 * intensity;
          ctx.fillStyle = "#FFFFFF";
          ctx.fillText(lines[i], W / 2, y);
        } else {
          ctx.shadowColor = "rgba(0,0,0,0.9)";
          ctx.shadowBlur = 8;
          ctx.lineWidth = Math.max(3, fSize * 0.09);
          ctx.strokeStyle = "#141312";
          ctx.strokeText(lines[i], W / 2, y);
          ctx.fillStyle = "#FFFFFF";
          ctx.fillText(lines[i], W / 2, y);
        }
      }
      ctx.restore();
    }
  }

  function syncSourceVideo(t, force) {
    if (sourceMode !== "video" || !cfg || !cfg.has_video) return;
    const totalV = Math.max(0.5, cfg.video_total_dur || 60);
    const targetV = (videoStart + Math.max(0, t)) % totalV;
    if (force || Math.abs(sourceVideo.currentTime - targetV) > 0.14) {
      sourceVideo.currentTime = targetV;
    }
  }

  function renderPreviewFrame(t) {
    if (!cfg || !cuts.length) return;
    if (sourceMode === "barrage" && !images.length) return;
    const clampedT = Math.max(0, Math.min(cfg.duration - 0.001, t));
    syncSourceVideo(clampedT, !isPlaying);
    const cutIdx = findCutAtTime(clampedT);
    const cut = cuts[cutIdx];
    const item = images.length ? images[cutIdx % images.length] : null;

    const W = prevCanvas.width, H = prevCanvas.height;
    const fx = getFxParams(clampedT);
    const hasFx = (fx.glitch > 0.005 || fx.rgb > 0.005 || fx.vhs > 0.005 || fx.grain > 0.005);
    const fxSliderMap = [
      ["rngFxGlitch", "valFxGlitch", Math.round(fx.glitch * 100)],
      ["rngFxRgb", "valFxRgb", Math.round(fx.rgb * 100)],
      ["rngFxVhs", "valFxVhs", Math.round(fx.vhs * 100)],
      ["rngFxGrain", "valFxGrain", Math.round(fx.grain * 100)],
    ];
    for (const [sid, vid, pct] of fxSliderMap) {
      const sEl = document.getElementById(sid);
      if (sEl && document.activeElement !== sEl) sEl.value = pct;
      document.getElementById(vid).textContent = `${pct}%`;
    }

    // Live grade filter approximation
    const grade = document.getElementById("selGrade").value;
    let cssFilter = "none";
    if (grade === "warm-editorial") {
      cssFilter = "contrast(1.08) saturate(1.12) sepia(0.14)";
    } else if (grade === "bw-contrast") {
      cssFilter = "grayscale(1) contrast(1.25)";
    }

    // Live camera motion
    const motion = document.getElementById("selMotion").value;
    const localProg = Math.max(0, Math.min(1, (clampedT - cut.st) / Math.max(0.01, cut.en - cut.st)));
    let scale = 1.0;
    if (motion === "punch") scale = 1.11 - 0.09 * Math.pow(localProg, 0.55);
    else if (motion === "zoom-out") scale = 1.12 - 0.10 * (clampedT / cfg.duration);
    else if (motion === "zoom-in") scale = 1.02 + 0.10 * (clampedT / cfg.duration);

    if (hasFx) {
      const fw = fxBuf.width, fh = fxBuf.height;
      fxCtx.save();
      fxCtx.filter = cssFilter;
      fxCtx.fillStyle = "#000";
      fxCtx.fillRect(0, 0, fw, fh);
      drawSourceVisual(fxCtx, fw, fh, item, scale);
      fxCtx.restore();

      const frameIdx = isPlaying ? Math.floor(clampedT * cfg.fps) : fxFrameTick++;
      const cutFrameIdx = isPlaying ? Math.max(0, Math.floor((clampedT - cut.st) * cfg.fps)) : 0;
      applyCanvasFx(fxCtx, fw, fh, frameIdx, cutFrameIdx, cut.span, fx);

      prevCtx.save();
      prevCtx.filter = "none";
      prevCtx.drawImage(fxBuf, 0, 0, W, H);
      prevCtx.restore();
    } else {
      prevCtx.save();
      prevCtx.filter = cssFilter;
      prevCtx.fillStyle = "#000";
      prevCtx.fillRect(0, 0, W, H);
      drawSourceVisual(prevCtx, W, H, item, scale);
      prevCtx.restore();
    }

    // Render timed rhythmic Neon Text cues on top!
    drawTextCues(prevCtx, W, H, clampedT);
    if (typeof drawVideoSlip === "function") drawVideoSlip();

    // Update HUD badges
    const barIdx = Math.min(
      Math.max(0, Math.round(cfg.duration / cfg.bar_seconds) - 1),
      Math.floor(clampedT / cfg.bar_seconds)
    );
    const totalBars = Math.max(1, Math.round(cfg.duration / cfg.bar_seconds));
    const cps = (cfg.fps / Math.max(1, cut.span)).toFixed(1);
    const secStr = (cut.span / cfg.fps).toFixed(2);
    document.getElementById("hudBar").textContent = `Bar ${barIdx + 1} / ${totalBars}`;
    document.getElementById("hudSpeed").textContent = `${secStr}s · ${cps}/s (${cut.span}f)`;
    document.getElementById("hudCut").textContent = `Cut ${cutIdx + 1} / ${cuts.length}`;
    document.getElementById("hudFile").textContent = item ? item.name : "";
    document.getElementById("timecode").textContent = `${formatTime(clampedT)} / ${formatTime(cfg.duration)}`;

    if (barIdx !== activeBarIdx) {
      activeBarIdx = barIdx;
      document.querySelectorAll(".fader-col").forEach(el => {
        el.classList.toggle("playing", Number(el.dataset.bar) === barIdx);
      });
    }
  }

  function formatTime(s) {
    const m = Math.floor(s / 60);
    const sec = (s % 60).toFixed(2).padStart(5, "0");
    return `${String(m).padStart(2, "0")}:${sec}`;
  }

  function animLoop() {
    if (isPlaying) {
      if (audio.currentTime >= cfg.duration - 0.02) {
        if (loopEnabled) {
          audio.currentTime = 0;
          audio.play().catch(() => {});
        } else {
          pausePlayback();
        }
      }
      renderPreviewFrame(audio.currentTime);
      drawCurve();
      drawRange();
      requestAnimationFrame(animLoop);
    }
  }

  function startPlayback() {
    if (audio.currentTime >= cfg.duration - 0.05) audio.currentTime = 0;
    syncSourceVideo(audio.currentTime, true);
    audio.play().then(() => {
      if (sourceMode === "video" && cfg && cfg.has_video) sourceVideo.play().catch(() => {});
      isPlaying = true;
      document.getElementById("btnPlay").textContent = "❚❚ Pause";
      requestAnimationFrame(animLoop);
    }).catch(err => console.warn("Audio play blocked:", err));
  }
  function pausePlayback() {
    audio.pause();
    sourceVideo.pause();
    isPlaying = false;
    document.getElementById("btnPlay").textContent = "▶ Play";
    renderPreviewFrame(audio.currentTime || 0);
    drawCurve();
    drawRange();
  }

  // Bind UI buttons
  document.getElementById("btnPlay").addEventListener("click", () => isPlaying ? pausePlayback() : startPlayback());
  document.getElementById("btnRestart").addEventListener("click", () => {
    audio.currentTime = 0;
    renderPreviewFrame(0);
    drawCurve();
  });
  document.getElementById("btnLoop").addEventListener("click", (e) => {
    loopEnabled = !loopEnabled;
    e.currentTarget.classList.toggle("active", loopEnabled);
  });
  const FX_PRESETS = {
    clean:     { g: 0,  r: 0,  v: 0,  n: 0  },
    glitch:    { g: 75, r: 22, v: 0,  n: 12 },
    rgb:       { g: 12, r: 85, v: 0,  n: 10 },
    vhs:       { g: 15, r: 28, v: 82, n: 34 },
    editorial: { g: 0,  r: 0,  v: 8,  n: 22 },
    overload:  { g: 72, r: 65, v: 58, n: 48 },
  };
  const FX_MODE_HINTS = {
    "speed-linked": "FX ramps up automatically as your barrage speeds up, and cools down on slow holds.",
    "on-cut": "FX snaps cleanly for 1–2 frames on every image cut, then settles clean between cuts.",
    "constant": "FX stays locked at the exact slider intensity across the entire clip.",
  };
  function syncFxReadouts() {
    document.getElementById("valFxGlitch").textContent = document.getElementById("rngFxGlitch").value + "%";
    document.getElementById("valFxRgb").textContent = document.getElementById("rngFxRgb").value + "%";
    document.getElementById("valFxVhs").textContent = document.getElementById("rngFxVhs").value + "%";
    document.getElementById("valFxGrain").textContent = document.getElementById("rngFxGrain").value + "%";
  }
  const FX_SLIDER_LANE = {
    rngFxGlitch: "glitch",
    rngFxRgb: "rgb",
    rngFxVhs: "vhs",
    rngFxGrain: "grain",
  };
  Object.entries(FX_SLIDER_LANE).forEach(([id, lane]) => {
    document.getElementById(id).addEventListener("input", (e) => {
      setFlatFxCurve(lane, Number(e.target.value) / 100);
      syncFxReadouts();
      document.querySelectorAll(".fx-preset-btn").forEach(b => b.classList.remove("active"));
      if (activeLane === lane) { syncFadersFromCurve(); drawCurve(); }
      renderPreviewFrame(audio.currentTime || 0);
    });
  });

  // Lane Switcher Tabs (Pacing / Glitch / RGB Split / VHS / Grain)
  document.querySelectorAll("#laneTabs .lane-tab").forEach(tab => {
    tab.addEventListener("click", () => {
      activeLane = tab.dataset.lane;
      dragIdx = -1;
      hoverIdx = -1;
      document.querySelectorAll("#laneTabs .lane-tab").forEach(t => t.classList.toggle("active", t === tab));
      const meta = LANE_META[activeLane];
      document.getElementById("curveCardTitle").textContent = meta.title;
      document.getElementById("curveRangeHint").innerHTML = meta.range;
      document.getElementById("pacingPresets").style.display = activeLane === "pacing" ? "flex" : "none";
      document.getElementById("fxCurvePresets").style.display = activeLane === "pacing" ? "none" : "flex";
      drawCurve();
    });
  });

  // Quick FX Curve Shape Buttons
  document.querySelectorAll("[data-fxshape]").forEach(btn => {
    btn.addEventListener("click", () => {
      if (activeLane === "pacing") return;
      fxCurves[activeLane] = makeFxShape(btn.dataset.fxshape);
      syncFadersFromCurve();
      drawCurve();
      renderPreviewFrame(audio.currentTime || 0);
    });
  });

  document.getElementById("selFxMode").addEventListener("change", (e) => {
    document.getElementById("fxModeHint").textContent = FX_MODE_HINTS[e.target.value] || "";
    renderPreviewFrame(audio.currentTime || 0);
  });
  document.querySelectorAll(".fx-preset-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".fx-preset-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      const p = FX_PRESETS[btn.dataset.fx];
      document.getElementById("rngFxGlitch").value = p.g;
      document.getElementById("rngFxRgb").value = p.r;
      document.getElementById("rngFxVhs").value = p.v;
      document.getElementById("rngFxGrain").value = p.n;
      setFlatFxCurve("glitch", p.g / 100);
      setFlatFxCurve("rgb", p.r / 100);
      setFlatFxCurve("vhs", p.v / 100);
      setFlatFxCurve("grain", p.n / 100);
      syncFxReadouts();
      if (activeLane !== "pacing") { syncFadersFromCurve(); drawCurve(); }
      renderPreviewFrame(audio.currentTime || 0);
    });
  });
  document.getElementById("selGrade").addEventListener("change", () => renderPreviewFrame(audio.currentTime || 0));
  document.getElementById("selMotion").addEventListener("change", () => renderPreviewFrame(audio.currentTime || 0));

  document.querySelectorAll(".preset-btn[data-preset]").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".preset-btn[data-preset]").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      keyframes = makePreset(btn.dataset.preset);
      recomputeCuts();
      renderPreviewFrame(audio.currentTime || 0);
    });
  });

  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.code === "Space") { e.preventDefault(); isPlaying ? pausePlayback() : startPlayback(); }
    if (e.key === "r" || e.key === "R") { audio.currentTime = 0; renderPreviewFrame(0); drawCurve(); }
  });
  window.addEventListener("resize", () => { drawCurve(); drawRange(); });

  // Full-Track Music Window Selector (Canvas + Pointer Drag + Bar Pills)
  function getRangeMetrics() {
    const rect = rangeCanvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(200, Math.round(rect.width));
    const h = Math.max(50, Math.round(rect.height));
    if (rangeCanvas.width !== w * dpr || rangeCanvas.height !== h * dpr) {
      rangeCanvas.width = w * dpr;
      rangeCanvas.height = h * dpr;
    }
    return { w, h, dpr, padX: 8 };
  }

  function snapBeatIfNeeded(valSec, anchorSec = 0) {
    if (!cfg || !document.getElementById("chkSnapBeat").checked) return valSec;
    const beatSec = 60 / Math.max(40, cfg.bpm);
    return anchorSec + Math.round((valSec - anchorSec) / beatSec) * beatSec;
  }

  function updateRangeReadout(busyLabel = "") {
    if (!cfg) return;
    const endT = rangeStart + rangeDur;
    const bars = rangeDur / cfg.bar_seconds;
    const el = document.getElementById("rangeReadout");
    el.textContent = busyLabel || `${formatTime(rangeStart)} → ${formatTime(endT)} · ${rangeDur.toFixed(2)}s (${bars.toFixed(1)} bars)`;
  }

  function drawRange() {
    if (!cfg || !cfg.full_waveform) return;
    const m = getRangeMetrics();
    const ctx = rangeCtx;
    const fullD = Math.max(1, cfg.full_audio_duration || cfg.duration);
    const xOf = (t) => m.padX + (Math.max(0, Math.min(fullD, t)) / fullD) * (m.w - 2 * m.padX);

    ctx.save();
    ctx.scale(m.dpr, m.dpr);
    ctx.fillStyle = "#0b0c10";
    ctx.fillRect(0, 0, m.w, m.h);

    const x0 = xOf(rangeStart);
    const x1 = xOf(rangeStart + rangeDur);

    // Draw full-track waveform
    const peaks = cfg.full_waveform;
    const midY = m.h / 2;
    const ampH = m.h * 0.42;
    const pw = (m.w - 2 * m.padX) / peaks.length;
    for (let i = 0; i < peaks.length; i++) {
      const x = m.padX + i * pw;
      const inSel = (x >= x0 && x <= x1);
      ctx.fillStyle = inSel ? "rgba(245, 158, 11, 0.72)" : "rgba(120, 140, 185, 0.24)";
      const ph = Math.max(1.5, peaks[i] * ampH);
      ctx.fillRect(x, midY - ph, Math.max(1, pw - 0.5), ph * 2);
    }

    // Selected window overlay + crisp trim handles
    ctx.fillStyle = "rgba(245, 158, 11, 0.12)";
    ctx.fillRect(x0, 0, Math.max(2, x1 - x0), m.h);
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2;
    ctx.strokeRect(x0 + 1, 1, Math.max(2, x1 - x0 - 2), m.h - 2);

    // Left & right handle grips
    ctx.fillStyle = "#fbbf24";
    ctx.fillRect(x0 - 2, 0, 6, m.h);
    ctx.fillRect(x1 - 4, 0, 6, m.h);
    ctx.fillStyle = "#0b0c10";
    ctx.fillRect(x0, m.h / 2 - 10, 2, 20);
    ctx.fillRect(x1 - 2, m.h / 2 - 10, 2, 20);

    // Live playhead inside selected window
    const curGlobalT = rangeStart + Math.max(0, Math.min(rangeDur, audio.currentTime || 0));
    const px = xOf(curGlobalT);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px, 0); ctx.lineTo(px, m.h);
    ctx.stroke();

    ctx.restore();
  }

  async function commitAudioRange(newStart, newDur) {
    if (!cfg || rangeBusy) return;
    rangeBusy = true;
    const wasPlaying = isPlaying;
    if (wasPlaying) pausePlayback();
    updateRangeReadout("Slicing audio window...");

    const prevDur = cfg.duration;
    try {
      const res = await fetch("/api/audio-range", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ audio_start: newStart, duration: newDur }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Range update failed");

      cfg.audio_start = data.audio_start;
      cfg.duration = data.duration;
      cfg.waveform = data.waveform;
      cfg.slice_version = data.slice_version;
      rangeStart = data.audio_start;
      rangeDur = data.duration;

      // Proportionally rescale Pacing & FX curves to match new duration
      const ratio = cfg.duration / Math.max(0.1, prevDur);
      keyframes = keyframes.map(k => ({ t: Number((k.t * ratio).toFixed(4)), frames: k.frames }));
      if (keyframes.length) {
        keyframes[0].t = 0;
        keyframes[keyframes.length - 1].t = cfg.duration;
      }
      for (const lane of ["glitch", "rgb", "vhs", "grain", "neon"]) {
        fxCurves[lane] = (fxCurves[lane] || []).map(p => ({ t: Number((p.t * ratio).toFixed(4)), v: p.v }));
        if (fxCurves[lane].length) {
          fxCurves[lane][0].t = 0;
          fxCurves[lane][fxCurves[lane].length - 1].t = cfg.duration;
        }
      }

      audio.src = `/audio?v=${cfg.slice_version}`;
      audio.load();
      audio.currentTime = 0;

      buildFaderBank();
      recomputeCuts();
      updateRangeReadout();
      drawRange();
      renderPreviewFrame(0);
      if (wasPlaying) {
        audio.addEventListener("canplay", () => startPlayback(), { once: true });
      }
    } catch (err) {
      updateRangeReadout(`Error: ${err.message}`);
    } finally {
      rangeBusy = false;
    }
  }

  rangeCanvas.addEventListener("pointerdown", (e) => {
    if (!cfg || rangeBusy) return;
    const rect = rangeCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const m = getRangeMetrics();
    const fullD = Math.max(1, cfg.full_audio_duration || cfg.duration);
    const xOf = (t) => m.padX + (t / fullD) * (m.w - 2 * m.padX);
    const x0 = xOf(rangeStart);
    const x1 = xOf(rangeStart + rangeDur);

    rangeCanvas.setPointerCapture(e.pointerId);
    rangeDragAnchorX = mx;
    rangeOrigStart = rangeStart;
    rangeOrigDur = rangeDur;

    if (Math.abs(mx - x0) <= 10) rangeDragMode = "left";
    else if (Math.abs(mx - x1) <= 10) rangeDragMode = "right";
    else if (mx > x0 && mx < x1) rangeDragMode = "move";
    else {
      // Clicked outside selection: center window around clicked time
      const clickT = ((mx - m.padX) / (m.w - 2 * m.padX)) * fullD;
      rangeStart = Math.max(0, Math.min(fullD - rangeDur, clickT - rangeDur / 2));
      rangeOrigStart = rangeStart;
      rangeDragMode = "move";
      updateRangeReadout();
      drawRange();
    }
  });

  rangeCanvas.addEventListener("pointermove", (e) => {
    if (!cfg) return;
    const rect = rangeCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const m = getRangeMetrics();
    const fullD = Math.max(1, cfg.full_audio_duration || cfg.duration);
    const xOf = (t) => m.padX + (t / fullD) * (m.w - 2 * m.padX);

    if (!rangeDragMode) {
      const x0 = xOf(rangeStart);
      const x1 = xOf(rangeStart + rangeDur);
      if (Math.abs(mx - x0) <= 10 || Math.abs(mx - x1) <= 10) rangeCanvas.style.cursor = "ew-resize";
      else if (mx > x0 && mx < x1) rangeCanvas.style.cursor = "grab";
      else rangeCanvas.style.cursor = "pointer";
      return;
    }

    const dt = ((mx - rangeDragAnchorX) / (m.w - 2 * m.padX)) * fullD;
    const minDur = Math.max(1.0, cfg.bar_seconds * 0.5);
    if (rangeDragMode === "move") {
      let ns = Math.max(0, Math.min(fullD - rangeOrigDur, rangeOrigStart + dt));
      rangeStart = Number(ns.toFixed(3));
    } else if (rangeDragMode === "right") {
      let nd = Math.max(minDur, Math.min(fullD - rangeOrigStart, rangeOrigDur + dt));
      nd = Math.max(minDur, Math.min(fullD - rangeOrigStart, snapBeatIfNeeded(nd, 0)));
      rangeDur = Number(nd.toFixed(3));
    } else if (rangeDragMode === "left") {
      const origEnd = rangeOrigStart + rangeOrigDur;
      let ns = Math.max(0, Math.min(origEnd - minDur, rangeOrigStart + dt));
      let nd = origEnd - ns;
      nd = Math.max(minDur, Math.min(origEnd, snapBeatIfNeeded(nd, 0)));
      rangeStart = Number((origEnd - nd).toFixed(3));
      rangeDur = Number(nd.toFixed(3));
    }
    updateRangeReadout();
    drawRange();
  });

  rangeCanvas.addEventListener("pointerup", () => {
    if (!rangeDragMode) return;
    rangeDragMode = null;
    commitAudioRange(rangeStart, rangeDur);
  });

  document.querySelectorAll(".bar-len-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      if (!cfg) return;
      const bars = Number(btn.dataset.bars);
      const fullD = Math.max(1, cfg.full_audio_duration || cfg.duration);
      const targetDur = Math.min(fullD - rangeStart, bars * cfg.bar_seconds);
      commitAudioRange(rangeStart, Number(targetDur.toFixed(3)));
    });
  });

  function getExportDims() {
    return aspectRatio === "16:9" ? { width: 1920, height: 1080 } : { width: 1080, height: 1920 };
  }

  async function loadThumbsForAspect(mode) {
    if (!cfg) return;
    const key = mode === "16:9" ? "16x9" : "9x16";
    const overlay = document.getElementById("loadingOverlay");
    overlay.style.display = "flex";
    overlay.textContent = `Loading ${mode} frames...`;
    let loaded = 0;
    await Promise.all(cfg.media.map((m, i) => new Promise(resolve => {
      const img = new Image();
      img.onload = img.onerror = () => {
        loaded++;
        overlay.textContent = `Loading ${mode} frames (${loaded}/${cfg.media.length})...`;
        resolve();
      };
      img.src = `/thumb/${key}/${i}.jpg`;
      images[i] = { name: m.name, img };
    })));
    overlay.style.display = "none";
    renderPreviewFrame(audio.currentTime || 0);
  }

  document.querySelectorAll("#aspectToggle .aspect-btn").forEach(btn => {
    btn.addEventListener("click", async () => {
      const next = btn.dataset.aspect;
      if (next === aspectRatio) return;
      aspectRatio = next;
      const isLand = aspectRatio === "16:9";
      document.querySelectorAll("#aspectToggle .aspect-btn").forEach(b => b.classList.toggle("active", b === btn));
      document.getElementById("studioMain").classList.toggle("landscape", isLand);
      document.getElementById("previewFrame").classList.toggle("landscape", isLand);
      document.getElementById("transportBar").classList.toggle("landscape", isLand);
      document.getElementById("exportResLabel").textContent = isLand ? "1920×1080" : "1080×1920";
      prevCanvas.width = isLand ? 800 : 450;
      prevCanvas.height = isLand ? 450 : 800;
      fxBuf.width = isLand ? 400 : 225;
      fxBuf.height = isLand ? 225 : 400;
      await loadThumbsForAspect(aspectRatio);
      drawCurve();
      drawRange();
    });
  });

  // Full-Res MP4 Export
  document.getElementById("btnExport").addEventListener("click", async () => {
    const btn = document.getElementById("btnExport");
    const status = document.getElementById("exportStatus");
    const dims = getExportDims();
    btn.disabled = true;
    status.className = "export-status";
    status.textContent = `Starting ${dims.width}×${dims.height} render...`;

    try {
      const fx = getFxParams(0);
      const res = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          keyframes,
          fx_curves: fxCurves,
          source_mode: sourceMode,
          video_start: videoStart,
          fit_mode: videoFit,
          text_cues: textCues.map(c => ({ ...c, text: c.text.replace(/\\n/g, "\n") })),
          width: dims.width,
          height: dims.height,
          grade: document.getElementById("selGrade").value,
          motion: document.getElementById("selMotion").value,
          grain: fx.grain,
          fx_glitch: fx.glitch,
          fx_rgb: fx.rgb,
          fx_vhs: fx.vhs,
          fx_grain: fx.grain,
          fx_mode: fx.mode,
          sfx: document.getElementById("selSfx").value === "1",
          filename: document.getElementById("txtFilename").value.trim() || "custom-montage.mp4",
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Export request failed");

      const jobId = data.job_id;
      const t0 = Date.now();
      const poll = setInterval(async () => {
        const jr = await fetch(`/api/export/${jobId}`);
        const jd = await jr.json();
        const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
        if (jd.status === "running") {
          status.textContent = `Rendering ${dims.width}×${dims.height} MP4 (${cuts.length} cuts)... ${elapsed}s`;
        } else if (jd.status === "done") {
          clearInterval(poll);
          btn.disabled = false;
          status.className = "export-status ok";
          status.textContent = `✓ Exported in ${elapsed}s -> ${jd.output} (${jd.loudness || "verified"})`;
        } else {
          clearInterval(poll);
          btn.disabled = false;
          status.className = "export-status err";
          status.textContent = `Export failed: ${jd.error}`;
        }
      }, 900);
    } catch (err) {
      btn.disabled = false;
      status.className = "export-status err";
      status.textContent = `Error: ${err.message}`;
    }
  });

  // Export directly to HyperFrames Scene (compositions/<section>.html + assets)
  document.getElementById("btnExportHf").addEventListener("click", async () => {
    const btn = document.getElementById("btnExportHf");
    const status = document.getElementById("exportStatus");
    const dims = getExportDims();
    btn.disabled = true;
    status.className = "export-status";
    status.textContent = `Writing ${dims.width}×${dims.height} HyperFrames scene & timed .clip elements...`;
    try {
      const fx = getFxParams(0);
      const res = await fetch("/api/export-hyperframes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          keyframes,
          fx_curves: fxCurves,
          source_mode: sourceMode,
          video_start: videoStart,
          fit_mode: videoFit,
          text_cues: textCues.map(c => ({ ...c, text: c.text.replace(/\\n/g, "\n") })),
          width: dims.width,
          height: dims.height,
          grade: document.getElementById("selGrade").value,
          motion: document.getElementById("selMotion").value,
          fx_glitch: fx.glitch,
          fx_rgb: fx.rgb,
          fx_vhs: fx.vhs,
          fx_grain: fx.grain,
          fx_mode: fx.mode,
          project_dir: document.getElementById("txtHfProject").value.trim() || "exports/hf-barrage",
          section_name: document.getElementById("txtHfSection").value.trim() || "barrage",
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "HyperFrames export failed");
      status.className = "export-status ok";
      status.textContent = `✓ HyperFrames scene ready (${data.cuts} clips) -> ${data.scene_file}`;
    } catch (err) {
      status.className = "export-status err";
      status.textContent = `HyperFrames error: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  });

  // Bind Source Mode & Timed Rhythmic Neon Text Controls
  function getSelCue() { return textCues.find(c => c.id === selectedCueId); }

  function renderCueUI() {
    const chips = document.getElementById("cueChips");
    chips.innerHTML = "";
    for (const c of textCues) {
      const b = document.createElement("button");
      b.className = "cue-chip" + (c.id === selectedCueId ? " active" : "");
      b.textContent = `${c.text.replace(/\\n|\n/g, " / ").slice(0, 18) || "(empty)"} (${c.start.toFixed(1)}–${c.end.toFixed(1)}s)`;
      b.onclick = () => {
        selectedCueId = c.id;
        audio.currentTime = Math.max(0, Math.min(cfg.duration - 0.05, c.start));
        renderCueUI();
        renderPreviewFrame(audio.currentTime);
        drawCurve();
      };
      chips.appendChild(b);
    }
    const insp = document.getElementById("cueInspector");
    const c = getSelCue();
    if (!c) { insp.style.display = "none"; return; }
    insp.style.display = "block";
    document.getElementById("txtCueText").value = c.text;
    document.getElementById("selCueNeon").value = c.neon_mode;
    document.getElementById("numCueStart").value = c.start.toFixed(2);
    document.getElementById("numCueEnd").value = c.end.toFixed(2);
    document.getElementById("rngCueHz").value = c.flash_hz;
    document.getElementById("valCueHz").textContent = Number(c.flash_hz).toFixed(1);
    document.getElementById("rngCueDim").value = Math.round(c.dim_floor * 100);
    document.getElementById("valCueDim").textContent = `${Math.round(c.dim_floor * 100)}%`;
    document.getElementById("rngCueY").value = c.y_pct;
    document.getElementById("valCueY").textContent = `${c.y_pct}%`;
    document.getElementById("rngCueSize").value = c.font_size;
    document.getElementById("valCueSize").textContent = c.font_size;
    const sw = document.getElementById("neonSwatches");
    sw.innerHTML = "";
    for (const col of NEON_COLORS) {
      const dot = document.createElement("div");
      dot.className = "neon-swatch" + (c.color === col ? " active" : "");
      dot.style.background = col;
      dot.onclick = () => { c.color = col; renderCueUI(); renderPreviewFrame(audio.currentTime || 0); };
      sw.appendChild(dot);
    }
  }

  document.getElementById("selSourceMode").addEventListener("change", (e) => {
    sourceMode = e.target.value;
    if (sourceMode === "video" && isPlaying) sourceVideo.play().catch(() => {});
    else sourceVideo.pause();
    renderPreviewFrame(audio.currentTime || 0);
  });
  document.getElementById("numVideoStart").addEventListener("input", (e) => {
    videoStart = Math.max(0, parseFloat(e.target.value) || 0);
    syncSourceVideo(audio.currentTime || 0, true);
    renderPreviewFrame(audio.currentTime || 0);
  });
  document.getElementById("selVideoFit").addEventListener("change", (e) => {
    videoFit = e.target.value;
    renderPreviewFrame(audio.currentTime || 0);
  });
  document.getElementById("chkSafeZone").addEventListener("change", (e) => {
    document.getElementById("safeGuide").classList.toggle("on", e.target.checked);
  });
  document.getElementById("btnAddTextCue").addEventListener("click", () => {
    const t = Number((audio.currentTime || 0).toFixed(2));
    const id = "cue-" + Date.now().toString(36);
    textCues.push({
      id, text: "NEW NEON TEXT", start: t, end: Number(Math.min(cfg.duration, t + 1.5).toFixed(2)),
      y_pct: 50, font_size: 88, color: "#00F0FF", neon_mode: "curve", flash_hz: 5.0, dim_floor: 0.14, uppercase: true
    });
    selectedCueId = id;
    renderCueUI();
    renderPreviewFrame(audio.currentTime || 0);
  });
  document.getElementById("btnCueStart").addEventListener("click", () => {
    const c = getSelCue(); if (!c) return;
    c.start = Number((audio.currentTime || 0).toFixed(2));
    if (c.end <= c.start) c.end = Number(Math.min(cfg.duration, c.start + 0.5).toFixed(2));
    renderCueUI(); renderPreviewFrame(audio.currentTime || 0);
  });
  document.getElementById("btnCueEnd").addEventListener("click", () => {
    const c = getSelCue(); if (!c) return;
    c.end = Number(Math.max(c.start + 0.1, audio.currentTime || 0).toFixed(2));
    renderCueUI(); renderPreviewFrame(audio.currentTime || 0);
  });
  document.getElementById("btnDelCue").addEventListener("click", () => {
    textCues = textCues.filter(c => c.id !== selectedCueId);
    selectedCueId = textCues[0]?.id || null;
    renderCueUI(); renderPreviewFrame(audio.currentTime || 0);
  });
  document.getElementById("txtCueText").addEventListener("input", (e) => { const c = getSelCue(); if (!c) return; c.text = e.target.value; renderCueUI(); renderPreviewFrame(audio.currentTime || 0); });
  document.getElementById("selCueNeon").addEventListener("change", (e) => { const c = getSelCue(); if (!c) return; c.neon_mode = e.target.value; renderPreviewFrame(audio.currentTime || 0); });
  document.getElementById("numCueStart").addEventListener("input", (e) => { const c = getSelCue(); if (!c) return; c.start = parseFloat(e.target.value) || 0; renderCueUI(); renderPreviewFrame(audio.currentTime || 0); });
  document.getElementById("numCueEnd").addEventListener("input", (e) => { const c = getSelCue(); if (!c) return; c.end = parseFloat(e.target.value) || 0; renderCueUI(); renderPreviewFrame(audio.currentTime || 0); });
  document.getElementById("rngCueHz").addEventListener("input", (e) => { const c = getSelCue(); if (!c) return; c.flash_hz = parseFloat(e.target.value); document.getElementById("valCueHz").textContent = c.flash_hz.toFixed(1); renderPreviewFrame(audio.currentTime || 0); });
  document.getElementById("rngCueDim").addEventListener("input", (e) => { const c = getSelCue(); if (!c) return; c.dim_floor = parseFloat(e.target.value) / 100; document.getElementById("valCueDim").textContent = `${e.target.value}%`; renderPreviewFrame(audio.currentTime || 0); });
  document.getElementById("rngCueY").addEventListener("input", (e) => { const c = getSelCue(); if (!c) return; c.y_pct = parseFloat(e.target.value); document.getElementById("valCueY").textContent = `${c.y_pct}%`; renderPreviewFrame(audio.currentTime || 0); });
  document.getElementById("rngCueSize").addEventListener("input", (e) => { const c = getSelCue(); if (!c) return; c.font_size = parseFloat(e.target.value); document.getElementById("valCueSize").textContent = c.font_size; renderPreviewFrame(audio.currentTime || 0); });

  sourceVideo.addEventListener("loadeddata", () => renderPreviewFrame(audio.currentTime || 0));

  // Interactive Video Slip & Slide Track + Video Asset Upload
  const videoSlipWrap = document.getElementById("videoSlipWrap");
  const videoSlipCanvas = document.getElementById("videoSlipCanvas");
  const videoSlipCtx = videoSlipCanvas.getContext("2d");
  const videoStripImg = new Image();
  let videoSlipDragging = false;
  let videoSlipDragOriginX = 0;
  let videoSlipDragOriginStart = 0;

  function fmtMinSec(s) {
    const m = Math.floor(Math.max(0, s) / 60);
    const rem = Math.max(0, s) - m * 60;
    return `${String(m).padStart(2, "0")}:${rem.toFixed(2).padStart(5, "0")}`;
  }

  function drawVideoSlip() {
    const sec = document.getElementById("videoSlipSection");
    if (!cfg || !cfg.has_video) {
      sec.style.display = "none";
      return;
    }
    sec.style.display = "block";
    const W = videoSlipWrap.clientWidth || 720;
    const H = videoSlipWrap.clientHeight || 64;
    if (videoSlipCanvas.width !== W || videoSlipCanvas.height !== H) {
      videoSlipCanvas.width = W;
      videoSlipCanvas.height = H;
    }
    const totalV = Math.max(1, cfg.video_total_dur || 60);
    const clipDur = Math.min(totalV, cfg.duration || 30);

    videoSlipCtx.fillStyle = "#090c12";
    videoSlipCtx.fillRect(0, 0, W, H);

    // Draw filmstrip background if loaded
    if (videoStripImg.complete && videoStripImg.naturalWidth > 0) {
      videoSlipCtx.save();
      videoSlipCtx.globalAlpha = 0.42;
      videoSlipCtx.drawImage(videoStripImg, 0, 0, W, H);
      videoSlipCtx.restore();
    }

    // Highlighted draggable active window
    const x0 = (videoStart / totalV) * W;
    const wWin = Math.max(18, (clipDur / totalV) * W);
    videoSlipCtx.save();
    if (videoStripImg.complete && videoStripImg.naturalWidth > 0) {
      videoSlipCtx.beginPath();
      videoSlipCtx.rect(x0, 0, wWin, H);
      videoSlipCtx.clip();
      videoSlipCtx.globalAlpha = 0.92;
      videoSlipCtx.drawImage(videoStripImg, 0, 0, W, H);
    }
    videoSlipCtx.restore();

    videoSlipCtx.fillStyle = "rgba(0, 240, 255, 0.16)";
    videoSlipCtx.fillRect(x0, 0, wWin, H);
    videoSlipCtx.strokeStyle = "#00f0ff";
    videoSlipCtx.lineWidth = 2.5;
    videoSlipCtx.strokeRect(x0 + 1, 1, Math.max(4, wWin - 2), H - 2);

    // Current music playhead mapped inside the video window
    const curV = (videoStart + (audio.currentTime || 0)) % totalV;
    const px = (curV / totalV) * W;
    videoSlipCtx.strokeStyle = "#f4eb76";
    videoSlipCtx.lineWidth = 2;
    videoSlipCtx.beginPath();
    videoSlipCtx.moveTo(px, 0);
    videoSlipCtx.lineTo(px, H);
    videoSlipCtx.stroke();

    document.getElementById("videoSlipReadout").textContent =
      `${fmtMinSec(videoStart)} → ${fmtMinSec(Math.min(totalV, videoStart + clipDur))} / ${fmtMinSec(totalV)}`;
  }

  function setVideoOffset(newStart) {
    if (!cfg || !cfg.has_video) return;
    const totalV = Math.max(1, cfg.video_total_dur || 60);
    const maxStart = Math.max(0, totalV - 0.5);
    videoStart = Math.max(0, Math.min(maxStart, newStart));
    document.getElementById("numVideoStart").value = videoStart.toFixed(2);
    syncSourceVideo(audio.currentTime || 0, true);
    drawVideoSlip();
    renderPreviewFrame(audio.currentTime || 0);
  }

  videoSlipWrap.addEventListener("pointerdown", (e) => {
    if (!cfg || !cfg.has_video) return;
    const rect = videoSlipWrap.getBoundingClientRect();
    const totalV = Math.max(1, cfg.video_total_dur || 60);
    const clipDur = Math.min(totalV, cfg.duration || 30);
    const mx = e.clientX - rect.left;
    const x0 = (videoStart / totalV) * rect.width;
    const wWin = Math.max(18, (clipDur / totalV) * rect.width);
    videoSlipDragging = true;
    videoSlipWrap.style.cursor = "grabbing";
    videoSlipWrap.setPointerCapture(e.pointerId);
    if (mx >= x0 && mx <= x0 + wWin) {
      videoSlipDragOriginX = e.clientX;
      videoSlipDragOriginStart = videoStart;
    } else {
      // Clicked outside window: center window on click
      const clickedT = (mx / rect.width) * totalV;
      setVideoOffset(clickedT - clipDur * 0.5);
      videoSlipDragOriginX = e.clientX;
      videoSlipDragOriginStart = videoStart;
    }
  });
  videoSlipWrap.addEventListener("pointermove", (e) => {
    if (!videoSlipDragging || !cfg || !cfg.has_video) return;
    const rect = videoSlipWrap.getBoundingClientRect();
    const totalV = Math.max(1, cfg.video_total_dur || 60);
    const dx = e.clientX - videoSlipDragOriginX;
    const dt = (dx / Math.max(1, rect.width)) * totalV;
    setVideoOffset(videoSlipDragOriginStart + dt);
  });
  videoSlipWrap.addEventListener("pointerup", () => {
    videoSlipDragging = false;
    videoSlipWrap.style.cursor = "grab";
  });

  document.querySelectorAll("[data-vnudge]").forEach((btn) => {
    btn.addEventListener("click", () => {
      setVideoOffset(videoStart + parseFloat(btn.dataset.vnudge));
    });
  });

  document.getElementById("btnUploadVideo").addEventListener("click", () => {
    document.getElementById("fileVideoInput").click();
  });
  document.getElementById("fileVideoInput").addEventListener("change", async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    const btn = document.getElementById("btnUploadVideo");
    btn.textContent = "Uploading...";
    btn.disabled = true;
    try {
      const res = await fetch("/api/upload-video", {
        method: "POST",
        headers: { "X-Filename": encodeURIComponent(file.name), "Content-Type": "application/octet-stream" },
        body: file,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Upload failed");
      cfg.has_video = true;
      cfg.video_name = data.video_name;
      cfg.video_total_dur = data.video_total_dur;
      cfg.video_version = data.video_version;
      videoStart = 0;
      sourceMode = "video";
      document.getElementById("selSourceMode").value = "video";
      document.getElementById("lblVideoName").textContent = cfg.video_name;
      document.getElementById("numVideoStart").value = "0.00";
      document.getElementById("metaMedia").textContent = `${cfg.video_name} + ${cfg.media.length} imgs`;
      sourceVideo.src = `/video?v=${cfg.video_version}`;
      sourceVideo.load();
      videoStripImg.onload = () => drawVideoSlip();
      videoStripImg.src = `/video-strip.jpg?v=${cfg.video_version}`;
      drawVideoSlip();
    } catch (err) {
      alert("Video upload error: " + err.message);
    } finally {
      btn.textContent = "⬆ Load / Upload Video";
      btn.disabled = false;
      e.target.value = "";
    }
  });

  // Boot
  async function init() {
    const res = await fetch("/api/config");
    cfg = await res.json();
    document.getElementById("metaTrack").textContent = cfg.audio_name;
    document.getElementById("metaBpm").textContent = `${cfg.bpm.toFixed(1)} BPM`;
    document.getElementById("metaMedia").textContent = cfg.has_video ? `${cfg.video_name} + ${cfg.media.length} imgs` : `${cfg.media.length} items`;
    document.getElementById("txtFilename").value = cfg.default_export_name;

    if (cfg.has_video) {
      document.getElementById("lblVideoName").textContent = cfg.video_name;
      sourceVideo.src = `/video?v=${cfg.video_version || 1}`;
      sourceVideo.load();
      videoStart = cfg.video_start || 0;
      document.getElementById("numVideoStart").value = videoStart.toFixed(2);
      sourceMode = "video";
      document.getElementById("selSourceMode").value = "video";
      videoStripImg.onload = () => drawVideoSlip();
      videoStripImg.src = `/video-strip.jpg?v=${cfg.video_version || 1}`;
    }
    drawVideoSlip();
    window.addEventListener("resize", drawVideoSlip);
    renderCueUI();

    audio.src = `/audio?v=${cfg.slice_version || 1}`;
    rangeStart = cfg.audio_start || 0;
    rangeDur = cfg.duration;
    updateRangeReadout();
    drawRange();

    // Preload all focal-cropped preview thumbnails for current aspect ratio
    await loadThumbsForAspect(aspectRatio);

    buildFaderBank();
    keyframes = makePreset("rising");
    setFlatFxCurve("glitch", 0);
    setFlatFxCurve("rgb", 0);
    setFlatFxCurve("vhs", 0);
    setFlatFxCurve("grain", 0.18);
    fxCurves.neon = makeFxShape("wave");
    recomputeCuts();
    renderPreviewFrame(0);
  }

  init();
})();
</script>
</body>
</html>
"""


class StudioState:
    def __init__(self, images_dir: Path | None, audio_path: Path, audio_start: float,
                 duration: float, bpm: float, out_dir: Path, fps: int = 30,
                 video_path: Path | None = None, video_start: float = 0.0):
        self.images_dir = images_dir.resolve() if images_dir else None
        self.video_path = None
        self.video_start = float(video_start)
        self.video_total_dur = 0.0
        self.video_version = 1
        self.video_filmstrip_bytes = b""
        self.video_lock = threading.Lock()
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="pacing_studio_"))
        if video_path and Path(video_path).exists():
            self.set_video_asset(Path(video_path), self.video_start)
        self.audio_path = audio_path.resolve()
        self.audio_start = audio_start
        self.duration = duration
        self.bpm = bpm
        self.fps = fps
        self.bar_seconds = 4.0 * 60.0 / max(40.0, bpm)
        self.out_dir = out_dir.resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.jobs = {}
        self.jobs_lock = threading.Lock()

        # 1. Pre-load focal-cropped 450x800 JPEG previews in RAM (if images_dir provided)
        paths = []
        if self.images_dir and self.images_dir.exists():
            paths = sorted(p for p in self.images_dir.iterdir() if p.is_file() and p.suffix.lower() in rm.VALID_EXTS)
        if not paths and not self.video_path:
            raise SystemExit("Error: provide --images <dir> and/or --video <file.mp4>")
        self.media_paths = paths
        self.media_meta = [{"name": p.name} for p in paths]
        self.thumbs_by_aspect = {"9x16": {}, "16x9": {}}
        self.thumbs_lock = threading.Lock()
        for i in range(len(paths)):
            self.get_thumb(i, "9x16")

        # 2. Compute full-track waveform once (for interactive range selector) + extract initial slice
        self.audio_slice = self.tmp_dir / "slice.mp3"
        self.audio_lock = threading.Lock()
        self.slice_version = 1

        y_full, sr_full = librosa.load(str(self.audio_path), sr=8000, mono=True)
        self.full_audio_duration = float(len(y_full) / sr_full) if len(y_full) else max(duration, 10.0)
        fbins = 360
        fchunk = max(1, len(y_full) // fbins)
        fpeaks = []
        for i in range(fbins):
            seg = y_full[i * fchunk:(i + 1) * fchunk]
            fpeaks.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)
        fpmax = max(fpeaks) or 1.0
        self.full_waveform = [round(p / fpmax, 4) for p in fpeaks]
        self._full_y = y_full
        self._full_sr = sr_full

        self.set_audio_range(audio_start, duration)

    def set_video_asset(self, video_path: Path, video_start: float = 0.0) -> dict:
        vpath = video_path.resolve()
        cap = cv2.VideoCapture(str(vpath))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cnt = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        total_dur = float(cnt / fps) if fps > 0 and cnt > 0 else 60.0
        # Build fast 16-frame horizontal filmstrip JPEG for the Slip & Slide track
        n_thumbs, tw, th = 16, 80, 64
        strip = np.zeros((th, tw * n_thumbs, 3), dtype=np.uint8)
        for i in range(n_thumbs):
            t_ms = ((i + 0.5) / n_thumbs) * total_dur * 1000.0
            cap.set(cv2.CAP_PROP_POS_MSEC, t_ms)
            ok, frame = cap.read()
            if ok and frame is not None:
                fh, fw = frame.shape[:2]
                sc = max(tw / fw, th / fh)
                nw, nh = max(tw, int(fw * sc)), max(th, int(fh * sc))
                rz = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
                x0, y0 = (nw - tw) // 2, (nh - th) // 2
                strip[:, i * tw:(i + 1) * tw] = rz[y0:y0 + th, x0:x0 + tw]
        cap.release()
        ok, enc = cv2.imencode(".jpg", strip, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        blob = enc.tobytes() if ok else b""
        with self.video_lock:
            self.video_path = vpath
            self.video_start = float(video_start)
            self.video_total_dur = total_dur
            self.video_filmstrip_bytes = blob
            self.video_version += 1
            ver = self.video_version
        return {
            "video_name": vpath.name,
            "video_total_dur": round(total_dur, 3),
            "video_version": ver,
        }

    def get_thumb(self, idx: int, aspect: str = "9x16") -> bytes:
        key = "16x9" if aspect == "16x9" else "9x16"
        with self.thumbs_lock:
            cached = self.thumbs_by_aspect[key].get(idx)
        if cached is not None:
            return cached
        p = self.media_paths[idx]
        pw, ph = (800, 450) if key == "16x9" else (450, 800)
        if p.suffix.lower() in rm.VALID_VID_EXTS:
            vframes = rm.load_video_snippet_frames(p, pw, ph, max_frames=1, grade="none")
            bgr = vframes[0] if vframes else np.zeros((ph, pw, 3), dtype=np.uint8)
        else:
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            bgr = rm.cover_crop_focal(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR), pw, ph)
        ch, cw = bgr.shape[:2]
        y0, x0 = max(0, (ch - ph) // 2), max(0, (cw - pw) // 2)
        crop = bgr[y0:y0 + ph, x0:x0 + pw]
        ok, enc = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        blob = enc.tobytes() if ok else b""
        with self.thumbs_lock:
            self.thumbs_by_aspect[key][idx] = blob
        return blob

    def set_audio_range(self, audio_start: float, duration: float) -> dict:
        """Re-slice audio window live and recompute zoomed 480-bin waveform."""
        max_dur = max(1.0, self.full_audio_duration)
        st = max(0.0, min(max(0.0, max_dur - 1.0), float(audio_start)))
        dur = max(1.0, min(max_dur - st, float(duration)))
        fade_out = max(0.0, dur - 0.55)
        tmp_out = self.tmp_dir / f"slice_{uuid.uuid4().hex[:6]}.mp3"
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{st:.3f}", "-t", f"{dur:.3f}", "-i", str(self.audio_path),
            "-af", f"volume=-3dB,afade=t=in:st=0:d=0.06,afade=t=out:st={fade_out:.3f}:d=0.55,alimiter=limit=0.92",
            "-ar", "48000", "-ac", "2", "-b:a", "192k", str(tmp_out),
        ], check=True)
        audio_bytes = tmp_out.read_bytes()
        try:
            tmp_out.unlink()
        except OSError:
            pass

        # Slice zoomed 480-bin waveform directly from cached full-track PCM (instant!)
        s0 = max(0, int(round(st * self._full_sr)))
        s1 = min(len(self._full_y), max(s0 + 1, int(round((st + dur) * self._full_sr))))
        seg_y = self._full_y[s0:s1]
        bins = 480
        chunk = max(1, len(seg_y) // bins)
        peaks = []
        for i in range(bins):
            seg = seg_y[i * chunk:(i + 1) * chunk]
            peaks.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)
        pmax = max(peaks) or 1.0
        wf = [round(p / pmax, 4) for p in peaks]

        with self.audio_lock:
            self.audio_start = st
            self.duration = dur
            self.audio_bytes = audio_bytes
            self.waveform = wf
            self.slice_version += 1
            ver = self.slice_version

        return {
            "audio_start": round(st, 3),
            "duration": round(dur, 3),
            "waveform": wf,
            "slice_version": ver,
            "bar_seconds": self.bar_seconds,
        }

    def start_export(self, payload: dict) -> str:
        job_id = uuid.uuid4().hex[:10]
        raw_name = re.sub(r"[^A-Za-z0-9._-]", "-", str(payload.get("filename", "custom-montage.mp4"))).strip("-")
        if not raw_name:
            raw_name = f"custom-montage-{job_id}.mp4"
        if not raw_name.lower().endswith(".mp4"):
            raw_name += ".mp4"
        out_path = self.out_dir / raw_name
        kf_path = self.tmp_dir / f"curve_{job_id}.json"
        kf_path.write_text(json.dumps(payload["keyframes"]), encoding="utf-8")
        fx_curves_path = None
        if payload.get("fx_curves"):
            fx_curves_path = self.tmp_dir / f"fx_curves_{job_id}.json"
            fx_curves_path.write_text(json.dumps(payload["fx_curves"]), encoding="utf-8")

        with self.jobs_lock:
            self.jobs[job_id] = {"status": "running", "output": str(out_path)}

        def worker():
            try:
                fx_glitch = float(payload.get("fx_glitch", 0.0))
                fx_rgb = float(payload.get("fx_rgb", 0.0))
                fx_vhs = float(payload.get("fx_vhs", 0.0))
                fx_grain = float(payload.get("fx_grain", payload.get("grain", 0.18)))
                fx_mode = str(payload.get("fx_mode", "speed-linked"))
                out_w = int(payload.get("width", 1080))
                out_h = int(payload.get("height", 1920))
                source_mode = str(payload.get("source_mode", "barrage"))
                v_start = float(payload.get("video_start", self.video_start))
                fit_mode = str(payload.get("fit_mode", "cover"))
                text_cues = [c for c in (payload.get("text_cues") or []) if str(c.get("text", "")).strip()]
                neon_curve = (payload.get("fx_curves") or {}).get("neon")

                if source_mode == "video" and self.video_path:
                    # Continuous single-video render + synced audio + timed rhythmic Neon Text
                    FPS = self.fps
                    total_frames = max(1, int(round(self.duration * FPS)))
                    tmp_vid = self.tmp_dir / f"vid_{job_id}.mp4"
                    ff_cmd = [
                        "ffmpeg", "-y", "-v", "error",
                        "-f", "rawvideo", "-vcodec", "rawvideo",
                        "-s", f"{out_w}x{out_h}", "-pix_fmt", "bgr24", "-r", str(FPS),
                        "-i", "-",
                        "-ss", f"{self.audio_start:.3f}", "-t", f"{self.duration:.3f}", "-i", str(self.audio_path),
                        "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                        "-movflags", "+faststart", "-shortest",
                        str(tmp_vid),
                    ]
                    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
                    cap = cv2.VideoCapture(str(self.video_path))
                    cap.set(cv2.CAP_PROP_POS_MSEC, v_start * 1000.0)
                    last_bgr = np.zeros((out_h, out_w, 3), dtype=np.uint8)
                    for f_idx in range(total_frames):
                        t = f_idx / float(FPS)
                        ok, frame = cap.read()
                        if not ok:
                            cap.set(cv2.CAP_PROP_POS_MSEC, v_start * 1000.0)
                            ok, frame = cap.read()
                        if ok:
                            fh, fw = frame.shape[:2]
                            if fit_mode == "contain":
                                sc = min(out_w / fw, out_h / fh)
                                nw, nh = int(fw * sc), int(fh * sc)
                                rz = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
                                c_bgr = np.zeros((out_h, out_w, 3), dtype=np.uint8)
                                x0, y0 = (out_w - nw) // 2, (out_h - nh) // 2
                                c_bgr[y0:y0 + nh, x0:x0 + nw] = rz
                            else:
                                sc = max(out_w / fw, out_h / fh)
                                nw, nh = int(fw * sc), int(fh * sc)
                                rz = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
                                x0, y0 = (nw - out_w) // 2, (nh - out_h) // 2
                                c_bgr = rz[y0:y0 + out_h, x0:x0 + out_w]
                            last_bgr = c_bgr
                        out_bgr = last_bgr
                        if text_cues:
                            ov = render_text_overlay_rgba(out_w, out_h, text_cues, t, self.bpm, neon_curve)
                            if ov is not None:
                                ov_np = np.array(ov)
                                alpha = ov_np[:, :, 3:4].astype(np.float32) / 255.0
                                ov_bgr = ov_np[:, :, [2, 1, 0]].astype(np.float32)
                                out_bgr = np.clip(out_bgr.astype(np.float32) * (1.0 - alpha) + ov_bgr * alpha, 0, 255).astype(np.uint8)
                        proc.stdin.write(out_bgr.tobytes())
                    cap.release()
                    proc.stdin.close()
                    if proc.wait() != 0:
                        raise RuntimeError("FFmpeg continuous video export failed")
                    shutil.move(str(tmp_vid), str(out_path))
                else:
                    render_target = (self.tmp_dir / f"barrage_{job_id}.mp4") if text_cues else out_path
                    cmd = [
                        str(VENV_PY), str(RENDER_SCRIPT),
                        "--images", str(self.images_dir),
                        "--audio", str(self.audio_path),
                        "--audio-start", f"{self.audio_start:.3f}",
                        "--duration", f"{self.duration:.3f}",
                        "--bpm", f"{self.bpm:.2f}",
                        "--width", str(out_w),
                        "--height", str(out_h),
                        "--curve", "custom",
                        "--curve-json", str(kf_path),
                        "--motion", str(payload.get("motion", "punch")),
                        "--grade", str(payload.get("grade", "warm-editorial")),
                        "--fx-glitch", f"{fx_glitch:.3f}",
                        "--fx-rgb", f"{fx_rgb:.3f}",
                        "--fx-vhs", f"{fx_vhs:.3f}",
                        "--fx-grain", f"{fx_grain:.3f}",
                        "--fx-mode", fx_mode,
                        "--out", str(render_target),
                    ]
                    if fx_curves_path is not None:
                        cmd.extend(["--fx-curves-json", str(fx_curves_path)])
                    if payload.get("sfx"):
                        cmd.append("--sfx")
                    res = subprocess.run(cmd, capture_output=True, text=True)
                    if res.returncode != 0:
                        raise RuntimeError(res.stderr.strip() or res.stdout.strip() or "render failed")
                    if text_cues:
                        # Composite timed rhythmic Neon Text cues over the rendered barrage MP4
                        cap = cv2.VideoCapture(str(render_target))
                        FPS = self.fps
                        ff_cmd = [
                            "ffmpeg", "-y", "-v", "error",
                            "-f", "rawvideo", "-vcodec", "rawvideo",
                            "-s", f"{out_w}x{out_h}", "-pix_fmt", "bgr24", "-r", str(FPS),
                            "-i", "-",
                            "-i", str(render_target),
                            "-map", "0:v:0", "-map", "1:a:0?",
                            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                            "-pix_fmt", "yuv420p", "-c:a", "copy",
                            "-movflags", "+faststart", "-shortest",
                            str(out_path),
                        ]
                        proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
                        f_idx = 0
                        while True:
                            ok, frame = cap.read()
                            if not ok:
                                break
                            t = f_idx / float(FPS)
                            ov = render_text_overlay_rgba(out_w, out_h, text_cues, t, self.bpm, neon_curve)
                            if ov is not None:
                                ov_np = np.array(ov)
                                alpha = ov_np[:, :, 3:4].astype(np.float32) / 255.0
                                ov_bgr = ov_np[:, :, [2, 1, 0]].astype(np.float32)
                                frame = np.clip(frame.astype(np.float32) * (1.0 - alpha) + ov_bgr * alpha, 0, 255).astype(np.uint8)
                            proc.stdin.write(frame.tobytes())
                            f_idx += 1
                        cap.release()
                        proc.stdin.close()
                        if proc.wait() != 0:
                            raise RuntimeError("Neon text composite failed")
                        try:
                            render_target.unlink()
                        except OSError:
                            pass
                loudness = ""
                if EARSHOT.exists():
                    mres = subprocess.run([str(EARSHOT), "measure", str(out_path)], capture_output=True, text=True)
                    if mres.returncode == 0:
                        m = re.search(r"(-[\d.]+ LUFS).*?(true peak -[\d.]+ dBTP)", mres.stdout)
                        if m:
                            loudness = f"{m.group(1)}, {m.group(2)}"
                with self.jobs_lock:
                    self.jobs[job_id] = {
                        "status": "done",
                        "output": str(out_path),
                        "loudness": loudness,
                    }
            except Exception as exc:
                with self.jobs_lock:
                    self.jobs[job_id] = {"status": "error", "error": str(exc)}

        threading.Thread(target=worker, daemon=True).start()
        return job_id

    def export_hyperframes(self, payload: dict) -> dict:
        """Write a HyperFrames-compatible scene composition with timed .clip elements + assets."""
        rel_proj = str(payload.get("project_dir", "exports/hf-barrage")).strip().lstrip("/")
        if not rel_proj:
            rel_proj = "exports/hf-barrage"
        proj_dir = (ROOT / rel_proj).resolve()
        if ROOT not in proj_dir.parents and proj_dir != ROOT:
            raise ValueError("project_dir must stay inside workspace")

        section = re.sub(r"[^a-z0-9_-]", "-", str(payload.get("section_name", "barrage")).lower()).strip("-")
        if not section:
            section = "barrage"

        assets_sub = proj_dir / "assets" / section
        comps_dir = proj_dir / "compositions"
        assets_sub.mkdir(parents=True, exist_ok=True)
        comps_dir.mkdir(parents=True, exist_ok=True)

        # Export focal-cropped assets at requested 9:16 or 16:9 resolution
        rel_media = []
        W = int(payload.get("width", 1080))
        H = int(payload.get("height", 1920))
        tag = f"{W}x{H}"
        for idx, p in enumerate(self.media_paths):
            out_jpg = assets_sub / f"img_{tag}_{idx + 1:03d}.jpg"
            if not out_jpg.exists():
                if p.suffix.lower() in rm.VALID_VID_EXTS:
                    vframes = rm.load_video_snippet_frames(p, W, H, max_frames=1, grade="none")
                    bgr = vframes[0] if vframes else np.zeros((H, W, 3), dtype=np.uint8)
                else:
                    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
                    bgr = rm.cover_crop_focal(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR), W, H)
                ch, cw = bgr.shape[:2]
                y0, x0 = max(0, (ch - H) // 2), max(0, (cw - W) // 2)
                cv2.imwrite(str(out_jpg), bgr[y0:y0 + H, x0:x0 + W], [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            rel_media.append(f"assets/{section}/{out_jpg.name}")

        # Copy trimmed audio slice
        audio_dst = assets_sub / "audio.mp3"
        audio_dst.write_bytes(self.audio_bytes)

        # Compute exact cut schedule matching studio & render_montage.py
        cuts = rm.build_custom_curve_schedule(self.duration, payload["keyframes"], self.fps, min_frames=2)

        fx_cfg = {
            "glitch": round(float(payload.get("fx_glitch", 0.0)), 3),
            "rgb": round(float(payload.get("fx_rgb", 0.0)), 3),
            "vhs": round(float(payload.get("fx_vhs", 0.0)), 3),
            "grain": round(float(payload.get("fx_grain", 0.18)), 3),
            "mode": str(payload.get("fx_mode", "speed-linked")),
            "motion": str(payload.get("motion", "punch")),
            "grade": str(payload.get("grade", "warm-editorial")),
        }

        clip_nodes = []
        cuts_json = []
        for ci, (st, en, f0, f1) in enumerate(cuts):
            dur = max(1 / self.fps, en - st)
            src = rel_media[ci % len(rel_media)]
            clip_nodes.append(
                f'    <div id="{section}-cut-{ci:03d}" class="clip cut-slot" '
                f'data-start="{st:.3f}" data-duration="{dur:.3f}" data-track-index="0">'
                f'<img class="cut-img" src="{src}" data-var-src="{src}" data-layout-allow-overflow="true" alt="" /></div>'
            )
            cuts_json.append({"id": f"{section}-cut-{ci:03d}", "st": round(st, 4), "en": round(en, 4), "span": f1 - f0})

        fx_curves = payload.get("fx_curves") or {
            "glitch": [{"t": 0, "v": fx_cfg["glitch"]}, {"t": round(self.duration, 4), "v": fx_cfg["glitch"]}],
            "rgb": [{"t": 0, "v": fx_cfg["rgb"]}, {"t": round(self.duration, 4), "v": fx_cfg["rgb"]}],
            "vhs": [{"t": 0, "v": fx_cfg["vhs"]}, {"t": round(self.duration, 4), "v": fx_cfg["vhs"]}],
            "grain": [{"t": 0, "v": fx_cfg["grain"]}, {"t": round(self.duration, 4), "v": fx_cfg["grain"]}],
        }

        scene_html = f"""<template>
  <style>
    #root {{
      position: absolute;
      inset: 0;
      overflow: hidden;
      background: #000;
    }}
    #footage-stage {{
      position: absolute;
      inset: 0;
      overflow: hidden;
    }}
    .cut-slot {{
      position: absolute;
      inset: 0;
      overflow: hidden;
    }}
    .cut-img {{
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
      will-change: transform;
    }}
    #fx-scanlines {{
      position: absolute;
      inset: 0;
      pointer-events: none;
      z-index: 20;
      background: repeating-linear-gradient(
        to bottom,
        rgba(0,0,0,0) 0px,
        rgba(0,0,0,0) 4px,
        rgba(0,0,0,0.45) 4px,
        rgba(0,0,0,0.45) 6px
      );
      opacity: 0;
    }}
    #fx-tex-canvas {{
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
      z-index: 25;
      mix-blend-mode: screen;
    }}
  </style>
  <div id="root" data-composition-id="{section}" data-width="{W}" data-height="{H}">
    <!-- True Pixel-Level SVG Filter: real horizontal pixel tearing + VHS row warp + RGB channel split -->
    <svg width="0" height="0" style="position:absolute;pointer-events:none;" aria-hidden="true">
      <defs>
        <filter id="hf-pixel-fx-{section}" x="-10%" y="-5%" width="120%" height="110%" color-interpolation-filters="sRGB">
          <feImage id="fx-disp-img" result="disp" preserveAspectRatio="none" x="0" y="0" width="{W}" height="{H}" href="" />
          <feDisplacementMap id="fx-disp-map" in="SourceGraphic" in2="disp" scale="0" xChannelSelector="R" yChannelSelector="G" result="warped" />
          <feColorMatrix in="warped" type="matrix" values="1 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 1 0" result="rOnly" />
          <feOffset id="fx-r-off" in="rOnly" dx="0" dy="0" result="rShift" />
          <feColorMatrix in="warped" type="matrix" values="0 0 0 0 0  0 1 0 0 0  0 0 0 0 0  0 0 0 1 0" result="gOnly" />
          <feColorMatrix in="warped" type="matrix" values="0 0 0 0 0  0 0 0 0 0  0 0 1 0 0  0 0 0 1 0" result="bOnly" />
          <feOffset id="fx-b-off" in="bOnly" dx="0" dy="0" result="bShift" />
          <feBlend in="rShift" in2="gOnly" mode="screen" result="rg" />
          <feBlend in="rg" in2="bShift" mode="screen" />
        </filter>
      </defs>
    </svg>

    <div id="footage-stage" data-layout-allow-overflow="true">
{chr(10).join(clip_nodes)}
    </div>
    <div id="fx-scanlines"></div>
    <canvas id="fx-tex-canvas" width="270" height="480"></canvas>
  </div>
  <script>
    (function() {{
      const FX = {json.dumps(fx_cfg)};
      const FX_CURVES = {json.dumps(fx_curves)};
      const CUTS = {json.dumps(cuts_json)};
      const DUR = {self.duration:.4f};
      const FPS = {self.fps};

      const root = document.currentScript.parentElement;
      const stage = root.querySelector("#footage-stage");
      const dispImg = root.querySelector("#fx-disp-img");
      const dispMap = root.querySelector("#fx-disp-map");
      const rOff = root.querySelector("#fx-r-off");
      const bOff = root.querySelector("#fx-b-off");
      const scanEl = root.querySelector("#fx-scanlines");
      const texCan = root.querySelector("#fx-tex-canvas");
      const texCtx = texCan.getContext("2d");

      // Tiny 16x128 offscreen displacement map canvas for ultra-fast real pixel tearing & VHS row warp
      const dCan = document.createElement("canvas");
      dCan.width = 16;
      dCan.height = 128;
      const dCtx = dCan.getContext("2d");

      function hash01(n) {{
        const x = Math.sin(n * 127.1 + 311.7) * 43758.5453123;
        return x - Math.floor(x);
      }}

      function evalCurve(t, pts, fb) {{
        if (!pts || !pts.length) return fb;
        if (t <= pts[0].t) return pts[0].v;
        if (t >= pts[pts.length - 1].t) return pts[pts.length - 1].v;
        for (let i = 0; i < pts.length - 1; i++) {{
          const a = pts[i], b = pts[i + 1];
          if (a.t <= t && t <= b.t) {{
            const u = (t - a.t) / Math.max(1e-6, b.t - a.t);
            return a.v * (1 - u) + b.v * u;
          }}
        }}
        return pts[pts.length - 1].v;
      }}

      function speedNorm(span) {{
        const lf = Math.log(Math.max(2, Math.min(38, span)));
        return Math.max(0, Math.min(1, (Math.log(38) - lf) / (Math.log(38) - Math.log(2))));
      }}

      function fxMults(cutFrameIdx, span) {{
        const sn = speedNorm(span);
        if (FX.mode === "on-cut") {{
          if (cutFrameIdx === 0) return [1.25, 1.15];
          if (cutFrameIdx === 1) return [0.55, 0.75];
          return [0.08, 0.45];
        }}
        if (FX.mode === "constant") return [1.0, 1.0];
        const pop = cutFrameIdx === 0 ? 0.22 : 0.0;
        return [
          Math.min(1.35, 0.12 + 1.08 * Math.pow(sn, 1.25) + pop),
          Math.min(1.25, 0.38 + 0.68 * sn + pop * 0.5),
        ];
      }}

      function updatePixelFx(t) {{
        const fIdx = Math.floor(t * FPS);
        let cur = CUTS[0];
        for (let i = 0; i < CUTS.length; i++) {{
          if (t >= CUTS[i].st && t < CUTS[i].en) {{ cur = CUTS[i]; break; }}
        }}
        const cutFrameIdx = Math.max(0, Math.floor((t - cur.st) * FPS));
        const [grM, vgM] = fxMults(cutFrameIdx, cur.span);

        const gA = Math.min(1, evalCurve(t, FX_CURVES.glitch, FX.glitch) * grM);
        const rA = Math.min(1, evalCurve(t, FX_CURVES.rgb, FX.rgb) * grM);
        const vA = Math.min(1, evalCurve(t, FX_CURVES.vhs, FX.vhs) * vgM);
        const nA = Math.min(1, evalCurve(t, FX_CURVES.grain, FX.grain) * vgM);

        // 1. Apply true pixel-warping SVG filter directly to #footage-stage
        if (gA > 0.015 || rA > 0.015 || vA > 0.015) {{
          const rgbPx = (rA * 32 + vA * 6).toFixed(1);
          rOff.setAttribute("dx", "-" + rgbPx);
          bOff.setAttribute("dx", rgbPx);

          // Build deterministic horizontal displacement map (Red = X shift around neutral 128)
          dCtx.fillStyle = "rgb(128,128,128)";
          dCtx.fillRect(0, 0, dCan.width, dCan.height);
          if (gA > 0.02) {{
            const slices = Math.floor(2 + gA * 12);
            for (let s = 0; s < slices; s++) {{
              const seed = fIdx * 41 + s * 17;
              if (hash01(seed) > 0.38 + gA * 0.52) continue;
              const y = Math.floor(hash01(seed + 1) * dCan.height);
              const h = Math.max(1, Math.floor(hash01(seed + 2) * (3 + gA * 11)));
              const rVal = Math.max(0, Math.min(255, Math.round(128 + (hash01(seed + 3) * 2 - 1) * 127)));
              dCtx.fillStyle = `rgb(${{rVal}},128,128)`;
              dCtx.fillRect(0, y, dCan.width, h);
            }}
          }}
          if (vA > 0.02) {{
            const ty = (fIdx * dCan.height * 0.011) % dCan.height;
            const bh = 4 + vA * 8;
            for (let yy = Math.max(0, Math.floor(ty - bh)); yy < Math.min(dCan.height, Math.ceil(ty + bh)); yy++) {{
              const str = 1 - Math.abs(yy - ty) / Math.max(1, bh);
              const rVal = Math.max(0, Math.min(255, Math.round(128 + Math.sin(yy * 0.9 + fIdx) * str * vA * 95)));
              dCtx.fillStyle = `rgb(${{rVal}},128,128)`;
              dCtx.fillRect(0, yy, dCan.width, 1);
            }}
          }}
          dispImg.setAttribute("href", dCan.toDataURL("image/png"));
          dispMap.setAttribute("scale", String(Math.round(gA * 185 + vA * 55)));
          stage.style.filter = "url(#hf-pixel-fx-{section})";
        }} else {{
          stage.style.filter = "none";
        }}

        // 2. CRT scanlines + VHS snow + Grain/Static texture pass
        scanEl.style.opacity = (vA * 0.85).toFixed(3);
        const cw = texCan.width, ch = texCan.height;
        texCtx.clearRect(0, 0, cw, ch);
        if (vA > 0.02) {{
          const ty = (fIdx * ch * 0.011) % ch;
          const bh = 10 + vA * 20;
          texCtx.fillStyle = `rgba(220, 232, 255, ${{(vA * 0.18).toFixed(3)}})`;
          texCtx.fillRect(0, ty - bh / 2, cw, bh);
          const snow = Math.floor(25 + vA * 150);
          texCtx.fillStyle = `rgba(255,255,255,${{(vA * 0.45).toFixed(3)}})`;
          for (let s = 0; s < snow; s++) {{
            const seed = fIdx * 73 + s * 13;
            texCtx.fillRect(Math.floor(hash01(seed) * cw), Math.floor(ty - bh / 2 + hash01(seed + 1) * bh), 2 + Math.floor(hash01(seed + 2) * 5), 1);
          }}
        }}
        if (nA > 0.02) {{
          const specks = Math.floor(nA * 280);
          texCtx.fillStyle = `rgba(255,255,255,${{(nA * 0.30).toFixed(3)}})`;
          for (let s = 0; s < specks; s++) {{
            const seed = fIdx * 131 + s * 7;
            texCtx.fillRect(Math.floor(hash01(seed) * cw), Math.floor(hash01(seed + 1) * ch), 2, 2);
          }}
        }}
      }}

      const tl = gsap.timeline({{ paused: true }});
      for (const c of CUTS) {{
        const slot = root.querySelector("#" + c.id);
        if (!slot) continue;
        const img = slot.querySelector(".cut-img");
        const dur = Math.max(0.033, c.en - c.st);
        if (FX.motion === "punch") {{
          tl.fromTo(img, {{ scale: 1.11 }}, {{ scale: 1.02, duration: dur, ease: "power2.out" }}, c.st);
        }} else if (FX.motion === "zoom-out") {{
          const s0 = 1.14 - 0.12 * (c.st / DUR);
          const s1 = 1.14 - 0.12 * (c.en / DUR);
          tl.fromTo(img, {{ scale: s0 }}, {{ scale: s1, duration: dur, ease: "none" }}, c.st);
        }} else if (FX.motion === "zoom-in") {{
          const s0 = 1.02 + 0.12 * (c.st / DUR);
          const s1 = 1.02 + 0.12 * (c.en / DUR);
          tl.fromTo(img, {{ scale: s0 }}, {{ scale: s1, duration: dur, ease: "none" }}, c.st);
        }}
      }}
      const proxy = {{ t: 0 }};
      tl.to(proxy, {{ t: DUR, duration: DUR, ease: "none", onUpdate: () => updatePixelFx(proxy.t) }}, 0);
      updatePixelFx(0);

      window.__timelines = window.__timelines || {{}};
      window.__timelines["{section}"] = tl;
    }})();
  </script>
</template>
"""
        scene_file = comps_dir / f"{section}.html"
        scene_file.write_text(scene_html, encoding="utf-8")

        # Scaffold root index.html if this is a brand-new HyperFrames project folder
        index_file = proj_dir / "index.html"
        created_index = False
        if not index_file.exists():
            index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Beat Montage — {section}</title>
  <script src="https://cdn.jsdelivr.net/npm/gsap@3/dist/gsap.min.js"></script>
</head>
<body style="margin:0;background:#000;">
  <div id="root" data-composition-id="main" data-start="0" data-width="{W}" data-height="{H}" data-fps="{self.fps}" data-duration="{self.duration:.3f}">
    <div id="{section}" class="clip" data-track-index="0" data-track-kind="graphics"
         data-composition-src="compositions/{section}.html" data-composition-id="{section}"
         data-width="{W}" data-height="{H}"
         data-start="0" data-duration="{self.duration:.3f}"></div>
    <audio id="audio-{section}" class="clip" src="assets/{section}/audio.mp3"
           data-start="0" data-duration="{self.duration:.3f}"></audio>
  </div>
  <script>
    window.__timelines = window.__timelines || {{}};
    window.__timelines["main"] = gsap.timeline({{ paused: true }});
  </script>
</body>
</html>
"""
            index_file.write_text(index_html, encoding="utf-8")
            created_index = True

        # Save pacing + FX recipe sidecar for future reloading
        recipe_file = proj_dir / f"{section}.pacing.json"
        recipe_file.write_text(json.dumps({
            "section": section,
            "duration": round(self.duration, 4),
            "bpm": round(self.bpm, 2),
            "fps": self.fps,
            "keyframes": payload["keyframes"],
            "fx": fx_cfg,
            "cuts": len(cuts),
        }, indent=2), encoding="utf-8")

        return {
            "project_dir": str(proj_dir),
            "scene_file": str(scene_file),
            "index_file": str(index_file),
            "created_index": created_index,
            "cuts": len(cuts),
            "media_count": len(rel_media),
        }


def make_handler(state: StudioState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass  # keep terminal clean

        def send_json(self, code: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/" or path == "/index.html":
                body = STUDIO_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/config":
                self.send_json(200, {
                    "audio_name": state.audio_path.name,
                    "bpm": state.bpm,
                    "bar_seconds": state.bar_seconds,
                    "audio_start": state.audio_start,
                    "duration": state.duration,
                    "full_audio_duration": state.full_audio_duration,
                    "full_waveform": state.full_waveform,
                    "slice_version": state.slice_version,
                    "fps": state.fps,
                    "waveform": state.waveform,
                    "media": state.media_meta,
                    "has_video": bool(state.video_path and state.video_path.exists()),
                    "video_name": state.video_path.name if state.video_path else "",
                    "video_start": state.video_start,
                    "video_total_dur": state.video_total_dur,
                    "video_version": state.video_version,
                    "default_export_name": f"{state.audio_path.stem}-custom.mp4",
                })
                return

            if path == "/video-strip.jpg":
                with state.video_lock:
                    blob = state.video_filmstrip_bytes
                if not blob:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
                return

            if path == "/video" and state.video_path and state.video_path.exists():
                size = state.video_path.stat().st_size
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    parts = rng.replace("bytes=", "").split("-")
                    start = int(parts[0]) if parts[0] else 0
                    end = int(parts[1]) if len(parts) > 1 and parts[1] else size - 1
                    end = min(end, size - 1)
                    length = end - start + 1
                    self.send_response(206)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(length))
                    self.end_headers()
                    with open(state.video_path, "rb") as f:
                        f.seek(start)
                        rem = length
                        while rem > 0:
                            chunk = f.read(min(65536, rem))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            rem -= len(chunk)
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(size))
                    self.end_headers()
                    with open(state.video_path, "rb") as f:
                        while True:
                            chunk = f.read(65536)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                return

            if path == "/font/archivo" and FONT_ARCHIVO.exists():
                blob = FONT_ARCHIVO.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "font/ttf")
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
                return

            if path == "/audio":
                data = state.audio_bytes
                total = len(data)
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    parts = rng.replace("bytes=", "").split("-")
                    start = int(parts[0]) if parts[0] else 0
                    end = int(parts[1]) if len(parts) > 1 and parts[1] else total - 1
                    end = min(end, total - 1)
                    chunk = data[start:end + 1]
                    self.send_response(206)
                    self.send_header("Content-Type", "audio/mpeg")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/mpeg")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(total))
                    self.end_headers()
                    self.wfile.write(data)
                return

            if path.startswith("/thumb/") and path.endswith(".jpg"):
                try:
                    parts = path[len("/thumb/"):-4].split("/")
                    if len(parts) == 2:
                        aspect, idx = parts[0], int(parts[1])
                    else:
                        aspect, idx = "9x16", int(parts[0])
                    blob = state.get_thumb(idx, aspect)
                except Exception:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
                return

            if path.startswith("/api/export/"):
                job_id = path[len("/api/export/"):]
                with state.jobs_lock:
                    job = state.jobs.get(job_id)
                if not job:
                    self.send_json(404, {"error": "unknown job"})
                else:
                    self.send_json(200, job)
                return

            self.send_error(404)

        def do_POST(self):
            path = urlparse(self.path).path
            if path == "/api/export":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    if not payload.get("keyframes"):
                        raise ValueError("keyframes required")
                    job_id = state.start_export(payload)
                    self.send_json(200, {"job_id": job_id})
                except Exception as exc:
                    self.send_json(400, {"error": str(exc)})
                return
            if path == "/api/export-hyperframes":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    if not payload.get("keyframes"):
                        raise ValueError("keyframes required")
                    result = state.export_hyperframes(payload)
                    self.send_json(200, result)
                except Exception as exc:
                    self.send_json(400, {"error": str(exc)})
                return
            if path == "/api/upload-video":
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    self.send_json(400, {"error": "empty upload"})
                    return
                from urllib.parse import unquote
                raw_name = unquote(self.headers.get("X-Filename", "uploaded.mp4"))
                safe_name = re.sub(r"[^A-Za-z0-9._-]", "-", Path(raw_name).name).strip("-") or "uploaded.mp4"
                up_dir = state.tmp_dir / "uploads"
                up_dir.mkdir(parents=True, exist_ok=True)
                dest = up_dir / f"{uuid.uuid4().hex[:6]}-{safe_name}"
                try:
                    rem = length
                    with open(dest, "wb") as f:
                        while rem > 0:
                            chunk = self.rfile.read(min(131072, rem))
                            if not chunk:
                                break
                            f.write(chunk)
                            rem -= len(chunk)
                    info = state.set_video_asset(dest, 0.0)
                    self.send_json(200, info)
                except Exception as exc:
                    self.send_json(500, {"error": str(exc)})
                return

            if path == "/api/audio-range":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    result = state.set_audio_range(
                        float(payload.get("audio_start", state.audio_start)),
                        float(payload.get("duration", state.duration)),
                    )
                    self.send_json(200, result)
                except Exception as exc:
                    self.send_json(400, {"error": str(exc)})
                return
            self.send_error(404)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Interactive Beat-Montage, Continuous Video & Neon Text Studio")
    ap.add_argument("--images", default="", help="Folder of images / video snippets (optional if --video is given)")
    ap.add_argument("--video", default="", help="Optional single continuous video (.mp4/.mov) for Continuous Video mode")
    ap.add_argument("--video-start", type=float, default=0.0, help="Start offset into continuous video (seconds)")
    ap.add_argument("--audio", required=True, help="Audio track (.mp3/.wav/.m4a)")
    ap.add_argument("--audio-start", type=float, default=0.0, help="Start offset into audio (seconds)")
    ap.add_argument("--duration", type=float, default=30.968, help="Montage duration (seconds)")
    ap.add_argument("--bpm", type=float, default=0.0, help="Track BPM (auto-detected if 0)")
    ap.add_argument("--out-dir", default="exports/beat-montage", help="Directory for exported MP4s")
    ap.add_argument("--port", type=int, default=8765, help="Local HTTP port")
    args = ap.parse_args()

    bpm = args.bpm
    audio_start = args.audio_start
    if bpm <= 0:
        bpm, detected_beat0 = rm.detect_beat_grid(args.audio)
        if audio_start <= 0:
            audio_start = detected_beat0

    img_dir = Path(args.images) if args.images else None
    vid_path = Path(args.video) if args.video else None
    src_label = vid_path.name if vid_path else (img_dir.name if img_dir else "media")
    print(f"Preparing Pacing Studio ({src_label} + {Path(args.audio).name} @ {bpm:.1f} BPM)...")
    state = StudioState(
        images_dir=img_dir,
        audio_path=Path(args.audio),
        audio_start=audio_start,
        duration=args.duration,
        bpm=bpm,
        out_dir=Path(args.out_dir),
        video_path=vid_path,
        video_start=args.video_start,
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    url = f"http://localhost:{args.port}"
    print(f"Pacing Studio READY at {url} ({len(state.media_meta)} items, {state.duration:.2f}s)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
