#!/usr/bin/env python3
"""
Parallel Scene Stitcher Studio (A/B Beat-Synced Cross-Cut Editor).

Collate two parallel scenes (Track A & Track B) and interleave between them
cleanly synced to the music waveform & BPM beat grid:
  - Track A & Track B clip pickers + independent start offsets + Continuous vs. Resume clock
  - Per-track audio control (e.g. keep Real-Life clip audio on A, play Music on B, or Music on both)
  - Interactive A/B cut blocks right over the audio waveform & BPM grid:
      * Click a block to select it, or press F / click Flip to switch A <-> B
      * Drag any cut boundary left/right (with optional Beat Snap: Off / 1/4 / 1/2 / 1 beat)
      * Press Space to play & tap A / B (or C) live to drop beat-synced flips in real time!
      * Double-click a cut boundary to merge/delete it
      * Per-block clip & offset override (so A blocks can even cycle IMG_0975 -> IMG_0983 -> IMG_0988!)
      * 1-click Rhythm Presets: 1-Bar Flip, 2-Beat Flip, 1-Beat Flip, Accelerando
  - 2-finger swipe / Shift+Scroll scrubbing + Auto-Save (every 2s)
  - 1-click Export MP4 directly into hf-project/assets/clips/
"""
from __future__ import annotations

import argparse
import json
import mimetypes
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


def probe_has_audio(path: Path) -> bool:
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
             "-of", "csv=p=0", str(path)],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
        return bool(out)
    except Exception:
        return False


class StitcherState:
    def __init__(self, clips_dir: Path, audio_path: Path, state_file: Path, out_dir: Path):
        self.clips_dir = clips_dir.resolve()
        self.audio_path = audio_path.resolve()
        self.state_file = state_file.resolve()
        self.out_dir = out_dir.resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, dict] = {}

        print(f"Loading waveform ({self.audio_path.name})...")
        self.y_full, self.sr_full = librosa.load(str(self.audio_path), sr=8000, mono=True)

        # Pre-seed with the user's 17.99s -> 34.04s (16.05s) parallel A/B structure!
        self.data: dict = {
            "duration": 16.05,
            "audio_start": 20.923,
            "bpm": 155.0,
            "aspect": "9:16",
            "snap_div": 2,  # 0=off, 1=1 beat, 2=1/2 beat, 4=1/4 beat
            "music_mode": "b_only",  # "always" | "b_only" | "a_only" | "mute"
            "music_vol": 0.9,
            "out_name": "clip-stitched-17s-34s.mp4",
            "trackA": {
                "label": "Scene A (Real Life)",
                "clip": "IMG_0975.mp4",
                "offset": 0.0,
                "clock": "resume",  # "continuous" | "resume"
                "use_audio": True,
                "vol": 1.0,
            },
            "trackB": {
                "label": "Scene B (Race)",
                "clip": "clip-race-5m09-5m30.mp4",
                "offset": 0.0,
                "clock": "continuous",
                "use_audio": False,
                "vol": 1.0,
            },
            "segments": [
                {"start": 0.0,  "end": 4.01, "track": "A", "clip": "IMG_0975.mp4", "offset": 0.0},
                {"start": 4.01, "end": 5.74, "track": "B", "clip": "", "offset": None},
                {"start": 5.74, "end": 9.37, "track": "A", "clip": "IMG_0983.mp4", "offset": 5.92},
                {"start": 9.37, "end": 13.18, "track": "B", "clip": "", "offset": None},
                {"start": 13.18, "end": 16.05, "track": "A", "clip": "IMG_0988.mp4", "offset": 12.45},
            ],
        }
        if self.state_file.exists():
            try:
                saved = json.loads(self.state_file.read_text(encoding="utf-8"))
                self._merge(self.data, saved)
                print(f"Loaded stitcher state from {self.state_file.name}")
            except Exception as e:
                print(f"Warning loading state: {e}")

    def _merge(self, dst: dict, src: dict):
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                self._merge(dst[k], v)
            else:
                dst[k] = v

    def list_clips(self) -> list[str]:
        if not self.clips_dir.exists():
            return []
        return sorted([p.name for p in self.clips_dir.iterdir() if p.suffix.lower() in (".mp4", ".mov", ".webm")])

    def waveform_bins(self, n_bins: int = 420) -> list[float]:
        a0 = float(self.data.get("audio_start", 0.0))
        dur = max(0.5, float(self.data.get("duration", 16.0)))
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
            clean = {k: v for k, v in payload.items() if k not in ("waveform", "clips")}
            self._merge(self.data, clean)
        self.state_file.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

    def resolve_segment_media(self) -> list[dict]:
        """Compute exact source (clip, media_start, dur, track, use_clip_audio, use_music) for each segment."""
        d = self.data
        tA, tB = d["trackA"], d["trackB"]
        segs = sorted(d.get("segments") or [], key=lambda s: float(s["start"]))
        acc = {"A": 0.0, "B": 0.0}
        music_mode = d.get("music_mode", "b_only")
        resolved = []
        for s in segs:
            st = float(s["start"])
            en = float(s["end"])
            dur = max(0.03, en - st)
            trk = "B" if s.get("track") == "B" else "A"
            cfg = tB if trk == "B" else tA
            override_clip = str(s.get("clip") or "").strip()
            clip_name = override_clip if override_clip else str(cfg["clip"])
            if s.get("offset") is not None and s.get("offset") != "":
                m_start = float(s["offset"])
            else:
                base_off = float(cfg.get("offset", 0.0))
                if cfg.get("clock") == "resume":
                    m_start = base_off + acc[trk]
                else:
                    m_start = base_off + st
            acc[trk] += dur
            use_music = (
                music_mode == "always"
                or (music_mode == "b_only" and trk == "B")
                or (music_mode == "a_only" and trk == "A")
            )
            resolved.append({
                "start": st, "end": en, "dur": dur, "track": trk,
                "clip": clip_name, "media_start": max(0.0, m_start),
                "use_clip_audio": bool(cfg.get("use_audio", False)),
                "clip_vol": float(cfg.get("vol", 1.0)),
                "use_music": use_music,
            })
        return resolved

    def start_export(self, payload: dict | None = None) -> str:
        if payload:
            self.save(payload)
        job_id = f"stitch-{int(time.time()*1000)}"
        self.jobs[job_id] = {"status": "running", "progress": 5, "output": "", "error": ""}
        t = threading.Thread(target=self._run_export, args=(job_id,), daemon=True)
        t.start()
        return job_id

    def _run_export(self, job_id: str):
        try:
            d = self.data
            segs = self.resolve_segment_media()
            if not segs:
                raise RuntimeError("No segments to stitch")
            out_name = re.sub(r"[^a-zA-Z0-9._-]", "-", str(d.get("out_name") or "clip-stitched.mp4").strip())
            if not out_name.endswith(".mp4"):
                out_name += ".mp4"
            out_path = self.clips_dir / out_name
            tmp_dir = Path("/tmp/scene-stitcher-export")
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)

            # Render each segment cleanly at 1920x1080 30fps + 44.1kHz stereo audio, then concat
            music_start = float(d.get("audio_start", 0.0))
            music_vol = float(d.get("music_vol", 0.9))
            seg_files = []
            for idx, s in enumerate(segs):
                self.jobs[job_id]["progress"] = 10 + int(75 * (idx / max(1, len(segs))))
                src_vid = self.clips_dir / Path(s["clip"]).name
                if not src_vid.exists():
                    raise RuntimeError(f"Missing clip: {s['clip']}")
                seg_out = tmp_dir / f"seg_{idx:03d}.mp4"
                dur = s["dur"]
                has_a = s["use_clip_audio"] and probe_has_audio(src_vid)

                vf = (
                    "scale=1920:1080:force_original_aspect_ratio=decrease,"
                    "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black,fps=30,format=yuv420p"
                )
                cmd = [
                    "ffmpeg", "-y",
                    "-ss", f"{s['media_start']:.4f}", "-t", f"{dur:.4f}", "-i", str(src_vid),
                ]
                if s["use_music"]:
                    m_ss = music_start + s["start"]
                    cmd += ["-ss", f"{m_ss:.4f}", "-t", f"{dur:.4f}", "-i", str(self.audio_path)]

                if has_a and s["use_music"]:
                    fc = (
                        f"[0:a]volume={s['clip_vol']:.3f},aresample=44100,aformat=channel_layouts=stereo[a0];"
                        f"[1:a]volume={music_vol:.3f},aresample=44100,aformat=channel_layouts=stereo[a1];"
                        f"[a0][a1]amix=inputs=2:duration=first:normalize=0[aout]"
                    )
                    cmd += ["-vf", vf, "-filter_complex", fc, "-map", "0:v", "-map", "[aout]"]
                elif has_a:
                    cmd += ["-vf", vf, "-af", f"volume={s['clip_vol']:.3f},aresample=44100", "-map", "0:v", "-map", "0:a"]
                elif s["use_music"]:
                    cmd += ["-vf", vf, "-af", f"volume={music_vol:.3f},aresample=44100", "-map", "0:v", "-map", "1:a"]
                else:
                    cmd += ["-f", "lavfi", "-t", f"{dur:.4f}", "-i", "anullsrc=r=44100:cl=stereo",
                            "-vf", vf, "-map", "0:v", "-map", "1:a"]

                cmd += [
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2", "-shortest",
                    str(seg_out),
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                seg_files.append(seg_out)

            self.jobs[job_id]["progress"] = 90
            lst = tmp_dir / "concat.txt"
            lst.write_text("\n".join(f"file '{p}'" for p in seg_files) + "\n", encoding="utf-8")
            tmp_final = tmp_dir / out_name
            subprocess.run(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                 "-c", "copy", "-movflags", "+faststart", str(tmp_final)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            shutil.move(str(tmp_final), str(out_path))
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self.jobs[job_id].update({"status": "done", "progress": 100, "output": str(out_path)})
        except Exception as e:
            self.jobs[job_id].update({"status": "error", "error": str(e)})


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Parallel Scene Stitcher (A/B Beat Cross-Cut Studio)</title>
<style>
  :root { --bg:#080b12; --panel:#101522; --panel2:#161d2f; --border:#24304a; --cyan:#00f0ff; --pink:#ff2d95; --amber:#facc15; --txt:#e2e8f0; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--txt); font-family:Inter,system-ui,sans-serif; font-size:13px; }
  header { display:flex; align-items:center; justify-content:space-between; gap:10px; padding:10px 16px; background:var(--panel); border-bottom:1px solid var(--border); flex-wrap:wrap; }
  h1 { margin:0; font-size:15px; color:#fff; }
  button, select, input { background:#182035; color:#fff; border:1px solid #2b3957; border-radius:7px; padding:5px 10px; font-size:12px; cursor:pointer; }
  button:hover { border-color:var(--cyan); }
  button.primary { background:#0ea5e9; border-color:#38bdf8; color:#04101c; font-weight:700; }
  button.pink { background:#be185d; border-color:#f472b6; color:#fff; font-weight:700; }
  button.btnA { background:rgba(0,240,255,0.18); border-color:var(--cyan); color:#7ef9ff; font-weight:700; }
  button.btnB { background:rgba(255,45,149,0.22); border-color:var(--pink); color:#ff96c8; font-weight:700; }
  .main { display:grid; grid-template-columns: 400px 1fr; gap:14px; padding:14px; max-width:1700px; margin:0 auto; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:12px; margin-bottom:12px; }
  .card-head { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:9px; flex-wrap:wrap; }
  .card-title { font-weight:700; color:#fff; font-size:13px; }
  .stage-col { display:flex; flex-direction:column; align-items:center; gap:10px; }
  .stage { position:relative; width:360px; height:640px; background:#0b0d14; border:2px solid var(--border); border-radius:12px; overflow:hidden; }
  .frame-box { position:absolute; left:0; top:219px; width:360px; height:202px; background:#000; overflow:hidden; }
  .frame-box video { position:absolute; inset:0; width:100%; height:100%; object-fit:contain; }
  .badge-live { position:absolute; left:12px; top:12px; padding:4px 10px; border-radius:99px; font-weight:800; font-size:12px; z-index:10; }
  .wave-wrap { position:relative; width:100%; height:220px; border:1px solid var(--border); border-radius:10px; overflow:hidden; background:#080b12; user-select:none; }
  canvas.fill { position:absolute; inset:0; width:100%; height:100%; display:block; }
  .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
  .grid4 { display:grid; grid-template-columns:repeat(4, 1fr); gap:8px; }
  .field { display:flex; flex-direction:column; gap:3px; }
  .field label { font-size:11px; color:#94a3b8; }
  .track-box { background:var(--panel2); border:1px solid var(--border); border-radius:9px; padding:9px 11px; }
  .track-box.a { border-left:4px solid var(--cyan); }
  .track-box.b { border-left:4px solid var(--pink); }
  .tc { font-family:ui-monospace,monospace; font-size:13px; color:var(--cyan); }
  .status { font-size:12px; color:#94a3b8; }
</style>
</head>
<body>
<header>
  <h1>✂️ Parallel Scene Stitcher (A/B Beat Cross-Cut Studio)</h1>
  <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
    <span id="status" class="status">Ready</span>
    <button onclick="saveState()">Save</button>
    <input id="outName" type="text" value="clip-stitched-17s-34s.mp4" style="width:190px;" title="Output MP4 filename in hf-project/assets/clips/" />
    <button class="primary" onclick="exportMp4()">Export MP4 → Clips</button>
  </div>
</header>

<div class="main">
  <div class="stage-col">
    <div class="stage">
      <div id="liveBadge" class="badge-live" style="background:rgba(0,240,255,0.2);border:1px solid #00f0ff;color:#7ef9ff;">SCENE A</div>
      <div class="frame-box">
        <video id="vidA" playsinline preload="auto"></video>
        <video id="vidB" playsinline preload="auto" style="opacity:0;"></video>
      </div>
    </div>
    <div style="display:flex;align-items:center;gap:8px;width:360px;justify-content:space-between;">
      <button id="playBtn" class="primary" onclick="togglePlay()">▶ Play (Space)</button>
      <span id="tc" class="tc">0.00s / 16.05s</span>
    </div>
    <div style="display:flex;gap:8px;width:360px;">
      <button class="btnA" style="flex:1;" onclick="tapSwitch('A')" title="Hotkey: A">Cut → Scene A (Key: A)</button>
      <button class="btnB" style="flex:1;" onclick="tapSwitch('B')" title="Hotkey: B">Cut → Scene B (Key: B)</button>
    </div>
    <div style="font-size:11px;color:#94a3b8;text-align:center;max-width:360px;">
      Play &amp; tap <b>A</b> / <b>B</b> (or <b>F</b> to flip) live to the music beat! Drag any white cut line to fine-tune.
    </div>
  </div>

  <div>
    <!-- 1. Parallel Scene A & Scene B Setup -->
    <div class="card">
      <div class="card-head">
        <span class="card-title">1. Parallel Streams (Scene A &amp; Scene B)</span>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <span>Music:
            <select id="selMusicMode" onchange="STATE.music_mode=this.value; updatePlaybackMedia(curT); drawTimeline();">
              <option value="b_only">Music on Scene B Only</option>
              <option value="always">Music Continuous (A &amp; B)</option>
              <option value="a_only">Music on Scene A Only</option>
              <option value="mute">Mute Music</option>
            </select>
          </span>
          <span>Aud Start:<input id="numAudStart" type="number" step="0.1" style="width:66px;" onchange="applyAudioTiming()" /></span>
          <span>Dur:<input id="numDur" type="number" step="0.25" style="width:60px;" onchange="applyAudioTiming()" /></span>
          <span>BPM:<input id="numBpm" type="number" step="0.5" style="width:58px;" onchange="STATE.bpm=parseFloat(this.value)||155; drawTimeline();" /></span>
        </div>
      </div>
      <div class="grid2">
        <div class="track-box a">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
            <b style="color:var(--cyan);">SCENE A (Default Clip)</b>
            <label style="font-size:11.5px;cursor:pointer;"><input id="chkAudioA" type="checkbox" onchange="STATE.trackA.use_audio=this.checked;" /> Keep Clip Audio</label>
          </div>
          <div class="grid2">
            <div class="field"><label>Clip</label><select id="selClipA" onchange="STATE.trackA.clip=this.value; updatePlaybackMedia(curT);"></select></div>
            <div class="field"><label>Start Offset (s) · Clock</label>
              <div style="display:flex;gap:4px;">
                <input id="numOffA" type="number" step="0.1" style="width:64px;" onchange="STATE.trackA.offset=parseFloat(this.value)||0; updatePlaybackMedia(curT);" />
                <select id="selClkA" style="flex:1;" onchange="STATE.trackA.clock=this.value; updatePlaybackMedia(curT);">
                  <option value="resume">Resume where left off</option>
                  <option value="continuous">Continuous parallel</option>
                </select>
              </div>
            </div>
          </div>
        </div>
        <div class="track-box b">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
            <b style="color:var(--pink);">SCENE B (Default Clip)</b>
            <label style="font-size:11.5px;cursor:pointer;"><input id="chkAudioB" type="checkbox" onchange="STATE.trackB.use_audio=this.checked;" /> Keep Clip Audio</label>
          </div>
          <div class="grid2">
            <div class="field"><label>Clip</label><select id="selClipB" onchange="STATE.trackB.clip=this.value; updatePlaybackMedia(curT);"></select></div>
            <div class="field"><label>Start Offset (s) · Clock</label>
              <div style="display:flex;gap:4px;">
                <input id="numOffB" type="number" step="0.1" style="width:64px;" onchange="STATE.trackB.offset=parseFloat(this.value)||0; updatePlaybackMedia(curT);" />
                <select id="selClkB" style="flex:1;" onchange="STATE.trackB.clock=this.value; updatePlaybackMedia(curT);">
                  <option value="continuous">Continuous parallel</option>
                  <option value="resume">Resume where left off</option>
                </select>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- 2. Interactive A/B Beat Stitcher Timeline -->
    <div class="card">
      <div class="card-head">
        <span class="card-title">2. A/B Interleave Timeline over Music Waveform</span>
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
          <span>Snap:
            <select id="selSnap" onchange="STATE.snap_div=parseInt(this.value,10);">
              <option value="0">Free (No Snap)</option>
              <option value="4">1/4 Beat</option>
              <option value="2" selected>1/2 Beat</option>
              <option value="1">1 Beat</option>
            </select>
          </span>
          <button onclick="addCutAt(curT)">✂ Split at Playhead (C)</button>
          <button class="pink" onclick="applyRhythmPreset('bar')">1-Bar Flip</button>
          <button class="pink" onclick="applyRhythmPreset('2beat')">2-Beat Flip</button>
          <button class="pink" onclick="applyRhythmPreset('1beat')">1-Beat Flip</button>
          <button class="pink" onclick="applyRhythmPreset('accel')">Accelerando</button>
        </div>
      </div>
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
        <span style="font-size:11px;color:var(--cyan);font-weight:700;">PLAYHEAD</span>
        <input type="range" id="playheadScrub" min="0" max="16.05" step="0.01" value="0" style="flex:1;accent-color:#00f0ff;height:14px;cursor:ew-resize;" oninput="seekTo(parseFloat(this.value)||0)" />
        <span style="font-size:10.5px;color:#94a3b8;">Swipe ⇄ / Shift+Scroll</span>
        <span id="scrubTc" style="font-family:ui-monospace,monospace;font-size:11.5px;color:#fff;min-width:48px;text-align:right;">0.00s</span>
      </div>
      <div id="waveWrap" class="wave-wrap">
        <canvas id="waveCanvas" class="fill"></canvas>
      </div>
      <div style="font-size:11px;color:#94a3b8;margin-top:6px;">
        Click a block to select · <b>Double-click block</b> to flip A ⇄ B · <b>Drag white cut lines</b> to slide timing · <b>Double-click a cut line</b> to merge/remove
      </div>
    </div>

    <!-- 3. Selected Block Inspector -->
    <div class="card">
      <div class="card-head">
        <span class="card-title">3. Selected Cut Block Override</span>
        <div style="display:flex;gap:6px;">
          <button onclick="flipSelected()">⇄ Flip A/B</button>
          <button onclick="deleteSelectedSeg()">Merge / Remove Cut</button>
        </div>
      </div>
      <div id="segInsp" class="grid4"></div>
    </div>
  </div>
</div>

<audio id="aud" src="/media/audio" preload="auto"></audio>

<script>
let STATE = null;
let curT = 0;
let playing = false;
let rafId = null;
let selSegIdx = 0;
let dragCutIdx = -1;
let hoverCutIdx = -1;
let scrubDragging = false;
let loadedSrcA = "", loadedSrcB = "";

const vidA = document.getElementById("vidA");
const vidB = document.getElementById("vidB");
const aud = document.getElementById("aud");
const liveBadge = document.getElementById("liveBadge");
const waveWrap = document.getElementById("waveWrap");
const waveCanvas = document.getElementById("waveCanvas");
const waveCtx = waveCanvas.getContext("2d");

function snapTime(t) {
  const div = Number(STATE.snap_div || 0);
  if (!div) return Number(t.toFixed(3));
  const step = (60 / Math.max(40, STATE.bpm || 155)) / div;
  return Number((Math.round(t / step) * step).toFixed(3));
}

function resolveSegments() {
  const segs = STATE.segments || [];
  const acc = { A: 0, B: 0 };
  const mm = STATE.music_mode || "b_only";
  return segs.map((s, idx) => {
    const dur = Math.max(0.03, s.end - s.start);
    const trk = s.track === "B" ? "B" : "A";
    const cfg = trk === "B" ? STATE.trackB : STATE.trackA;
    const clip = (s.clip && s.clip.trim()) ? s.clip.trim() : cfg.clip;
    let mStart;
    if (s.offset !== null && s.offset !== undefined && s.offset !== "") {
      mStart = Number(s.offset);
    } else {
      mStart = Number(cfg.offset || 0) + (cfg.clock === "resume" ? acc[trk] : s.start);
    }
    acc[trk] += dur;
    const useMusic = mm === "always" || (mm === "b_only" && trk === "B") || (mm === "a_only" && trk === "A");
    return { ...s, idx, dur, track: trk, clip, media_start: Math.max(0, mStart), use_clip_audio: !!cfg.use_audio, use_music: useMusic };
  });
}

function segAt(t) {
  const res = resolveSegments();
  for (const s of res) if (t >= s.start && t <= s.end + 0.001) return s;
  return res[res.length - 1] || null;
}

function updatePlaybackMedia(t) {
  const s = segAt(t);
  if (!s) return;
  const isA = s.track === "A";
  const activeVid = isA ? vidA : vidB;
  const hiddenVid = isA ? vidB : vidA;
  const targetUrl = "/media/clip/" + encodeURIComponent(s.clip);

  if (isA) {
    if (loadedSrcA !== targetUrl) { loadedSrcA = targetUrl; vidA.src = targetUrl; }
    vidA.style.opacity = "1"; vidB.style.opacity = "0";
    liveBadge.textContent = `SCENE A · ${s.clip}`;
    liveBadge.style.background = "rgba(0,240,255,0.22)";
    liveBadge.style.borderColor = "#00f0ff"; liveBadge.style.color = "#7ef9ff";
  } else {
    if (loadedSrcB !== targetUrl) { loadedSrcB = targetUrl; vidB.src = targetUrl; }
    vidA.style.opacity = "0"; vidB.style.opacity = "1";
    liveBadge.textContent = `SCENE B · ${s.clip}`;
    liveBadge.style.background = "rgba(255,45,149,0.25)";
    liveBadge.style.borderColor = "#ff2d95"; liveBadge.style.color = "#ff96c8";
  }

  const localT = Math.max(0, t - s.start);
  const mediaT = s.media_start + localT;
  if (activeVid.readyState >= 1) {
    const tol = playing ? 0.14 : 0.03;
    if (Math.abs(activeVid.currentTime - mediaT) > tol) activeVid.currentTime = mediaT;
  }
  activeVid.muted = !s.use_clip_audio;
  hiddenVid.muted = true;
  aud.volume = s.use_music ? Number(STATE.music_vol ?? 0.9) : 0.0;

  if (playing) {
    if (activeVid.paused && activeVid.readyState >= 2) activeVid.play().catch(() => {});
    if (!hiddenVid.paused) hiddenVid.pause();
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
  updatePlaybackMedia(curT);
  drawTimeline();
}

function togglePlay() {
  if (playing) {
    playing = false; aud.pause(); vidA.pause(); vidB.pause();
    document.getElementById("playBtn").textContent = "▶ Play (Space)";
    if (rafId) cancelAnimationFrame(rafId);
  } else {
    if (curT >= STATE.duration - 0.05) curT = 0;
    aud.currentTime = STATE.audio_start + curT;
    playing = true; aud.play().catch(() => {});
    document.getElementById("playBtn").textContent = "⏸ Pause (Space)";
    tick();
  }
}

function tick() {
  if (!playing) return;
  curT = aud.currentTime - STATE.audio_start;
  if (curT >= STATE.duration) { togglePlay(); seekTo(0); return; }
  updatePlaybackMedia(curT);
  drawTimeline();
  rafId = requestAnimationFrame(tick);
}

function addCutAt(t, forceTrack) {
  const cut = Math.max(0.08, Math.min(STATE.duration - 0.08, snapTime(t)));
  const segs = STATE.segments;
  for (let i = 0; i < segs.length; i++) {
    const s = segs[i];
    if (cut > s.start + 0.06 && cut < s.end - 0.06) {
      const nextTrack = forceTrack || (s.track === "A" ? "B" : "A");
      const right = { start: cut, end: s.end, track: nextTrack, clip: "", offset: null };
      s.end = cut;
      segs.splice(i + 1, 0, right);
      selSegIdx = i + 1;
      renderInspector(); drawTimeline(); updatePlaybackMedia(curT);
      return;
    }
  }
}

function tapSwitch(targetTrack) {
  const s = segAt(curT);
  if (!s) return;
  if (s.track === targetTrack) return;
  addCutAt(curT, targetTrack);
}

function applyRhythmPreset(mode) {
  const D = STATE.duration;
  const beat = 60 / Math.max(40, STATE.bpm || 155);
  const segs = [];
  let t = 0, idx = 0;
  if (mode === "accel") {
    let step = beat * 4;
    while (t < D - 0.05) {
      const nxt = Math.min(D, Number((t + step).toFixed(3)));
      segs.push({ start: Number(t.toFixed(3)), end: nxt, track: idx % 2 === 0 ? "A" : "B", clip: "", offset: null });
      t = nxt; idx++;
      step = Math.max(beat * 0.5, step * 0.78);
    }
  } else {
    const step = mode === "bar" ? beat * 4 : (mode === "2beat" ? beat * 2 : beat);
    while (t < D - 0.05) {
      const nxt = Math.min(D, Number((t + step).toFixed(3)));
      segs.push({ start: Number(t.toFixed(3)), end: nxt, track: idx % 2 === 0 ? "A" : "B", clip: "", offset: null });
      t = nxt; idx++;
    }
  }
  STATE.segments = segs;
  selSegIdx = 0;
  renderInspector(); drawTimeline(); updatePlaybackMedia(curT);
}

function flipSelected() {
  const s = STATE.segments[selSegIdx]; if (!s) return;
  s.track = s.track === "A" ? "B" : "A";
  s.clip = ""; s.offset = null;
  renderInspector(); drawTimeline(); updatePlaybackMedia(curT);
}

function deleteSelectedSeg() {
  if (STATE.segments.length <= 1) return;
  if (selSegIdx > 0) {
    STATE.segments[selSegIdx - 1].end = STATE.segments[selSegIdx].end;
    STATE.segments.splice(selSegIdx, 1);
    selSegIdx = Math.max(0, selSegIdx - 1);
  } else {
    STATE.segments[1].start = 0;
    STATE.segments.splice(0, 1);
    selSegIdx = 0;
  }
  renderInspector(); drawTimeline(); updatePlaybackMedia(curT);
}

function renderInspector() {
  const el = document.getElementById("segInsp");
  const s = STATE.segments[selSegIdx];
  if (!s) { el.innerHTML = ""; return; }
  const clipsOpts = [`<option value="">(Use Scene ${s.track} Default)</option>`]
    .concat((STATE.clips || []).map(c => `<option value="${c}" ${s.clip===c?'selected':''}>${c}</option>`)).join("");
  el.innerHTML = `
    <div class="field"><label>Block #${selSegIdx+1} Track</label>
      <select onchange="STATE.segments[${selSegIdx}].track=this.value; renderInspector(); drawTimeline(); updatePlaybackMedia(curT);">
        <option value="A" ${s.track==='A'?'selected':''}>Scene A (Cyan)</option>
        <option value="B" ${s.track==='B'?'selected':''}>Scene B (Pink)</option>
      </select>
    </div>
    <div class="field"><label>Override Clip (Optional)</label>
      <select onchange="STATE.segments[${selSegIdx}].clip=this.value; drawTimeline(); updatePlaybackMedia(curT);">${clipsOpts}</select>
    </div>
    <div class="field"><label>Override Start Offset (s, blank=auto)</label>
      <input type="number" step="0.1" value="${s.offset ?? ''}" placeholder="auto" oninput="STATE.segments[${selSegIdx}].offset=this.value===''?null:parseFloat(this.value); updatePlaybackMedia(curT);" />
    </div>
    <div class="field"><label>Time Span</label>
      <div style="font-family:ui-monospace,monospace;padding:6px 8px;background:#0a0e18;border-radius:7px;border:1px solid #24304a;color:#fff;">
        ${s.start.toFixed(2)}s → ${s.end.toFixed(2)}s (${(s.end - s.start).toFixed(2)}s)
      </div>
    </div>
  `;
}

function drawTimeline() {
  const W = waveWrap.clientWidth || 800, H = waveWrap.clientHeight || 220;
  if (waveCanvas.width !== W || waveCanvas.height !== H) { waveCanvas.width = W; waveCanvas.height = H; }
  waveCtx.fillStyle = "#080b12"; waveCtx.fillRect(0, 0, W, H);
  const padT = 20, blockH = 74, waveTop = padT + blockH + 8, waveH = H - waveTop - 10;
  const xOf = (t) => (t / STATE.duration) * W;

  // Beat grid across full height
  const bd = 60 / Math.max(40, STATE.bpm || 155);
  for (let b = 0; b * bd <= STATE.duration; b++) {
    const x = xOf(b * bd);
    waveCtx.strokeStyle = (b % 4 === 0) ? "rgba(255,255,255,0.18)" : "rgba(255,255,255,0.05)";
    waveCtx.beginPath(); waveCtx.moveTo(x, padT); waveCtx.lineTo(x, H - 8); waveCtx.stroke();
  }

  // A/B Blocks
  const res = resolveSegments();
  for (let i = 0; i < res.length; i++) {
    const s = res[i];
    const x0 = xOf(s.start), x1 = xOf(s.end), bw = Math.max(4, x1 - x0);
    const isA = s.track === "A", sel = i === selSegIdx;
    waveCtx.fillStyle = isA ? (sel ? "rgba(0,240,255,0.34)" : "rgba(0,240,255,0.18)") : (sel ? "rgba(255,45,149,0.38)" : "rgba(255,45,149,0.20)");
    waveCtx.fillRect(x0 + 1, padT, bw - 2, blockH);
    waveCtx.strokeStyle = sel ? "#facc15" : (isA ? "#00f0ff" : "#ff2d95");
    waveCtx.lineWidth = sel ? 2.5 : 1.2;
    waveCtx.strokeRect(x0 + 1, padT, bw - 2, blockH);

    waveCtx.fillStyle = "#fff";
    waveCtx.font = "bold 12px Inter,sans-serif";
    if (bw > 34) {
      waveCtx.fillText(isA ? "A" : "B", x0 + 8, padT + 20);
      waveCtx.font = "10.5px ui-monospace,monospace";
      waveCtx.fillStyle = "#cbd5e1";
      waveCtx.fillText(`${s.dur.toFixed(2)}s`, x0 + 8, padT + 36);
      if (bw > 75) {
        waveCtx.fillText(s.clip.replace(/^clip-|\.mp4$/g, "").slice(0, 14), x0 + 8, padT + 52);
        waveCtx.fillStyle = s.use_music ? "#4ade80" : "#94a3b8";
        waveCtx.fillText(s.use_music ? "♪ Music" : "🎙 Clip", x0 + 8, padT + 66);
      }
    }
  }

  // Draggable cut handles between blocks
  for (let i = 0; i < res.length - 1; i++) {
    const cx = xOf(res[i].end);
    const hot = (i === dragCutIdx || i === hoverCutIdx);
    waveCtx.strokeStyle = hot ? "#facc15" : "#ffffff";
    waveCtx.lineWidth = hot ? 4 : 2;
    waveCtx.beginPath(); waveCtx.moveTo(cx, padT); waveCtx.lineTo(cx, H - 8); waveCtx.stroke();
    if (hot) {
      const tip = `${res[i].end.toFixed(2)}s`;
      waveCtx.font = "bold 10.5px ui-monospace,monospace";
      const tw = waveCtx.measureText(tip).width + 10;
      waveCtx.fillStyle = "#080b12"; waveCtx.fillRect(cx - tw/2, 2, tw, 16);
      waveCtx.strokeStyle = "#facc15"; waveCtx.lineWidth = 1; waveCtx.strokeRect(cx - tw/2, 2, tw, 16);
      waveCtx.fillStyle = "#fde047"; waveCtx.fillText(tip, cx - tw/2 + 5, 13);
    }
  }

  // Audio waveform underneath
  const wf = STATE.waveform || [], barW = W / Math.max(1, wf.length);
  waveCtx.fillStyle = "rgba(0,240,255,0.34)";
  for (let i = 0; i < wf.length; i++) {
    const h = wf[i] * waveH * 0.88;
    waveCtx.fillRect(i * barW, waveTop + (waveH - h) / 2, Math.max(1, barW - 1), h);
  }

  // Playhead
  const px = xOf(curT);
  waveCtx.strokeStyle = "#fff"; waveCtx.lineWidth = 2;
  waveCtx.beginPath(); waveCtx.moveTo(px, 0); waveCtx.lineTo(px, H); waveCtx.stroke();
  waveCtx.fillStyle = "#00f0ff";
  waveCtx.beginPath(); waveCtx.moveTo(px - 10, 0); waveCtx.lineTo(px + 10, 0); waveCtx.lineTo(px, 14); waveCtx.closePath(); waveCtx.fill();
}

// Mouse & Wheel interactions on timeline
function scrubWheel(deltaPx) {
  if (playing) togglePlay();
  const secPer100 = Math.max(0.12, Math.min(0.65, STATE.duration * 0.06));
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
  const xOf = (t) => (t / STATE.duration) * rect.width;
  const tClick = Math.max(0, Math.min(STATE.duration, (mx / rect.width) * STATE.duration));
  // Hit test cut boundaries first
  for (let i = 0; i < STATE.segments.length - 1; i++) {
    if (Math.abs(mx - xOf(STATE.segments[i].end)) <= 10) {
      dragCutIdx = i; hoverCutIdx = i;
      waveWrap.setPointerCapture(e.pointerId);
      waveWrap.style.cursor = "col-resize";
      drawTimeline(); return;
    }
  }
  // Top bar or bottom waveform scrubs playhead
  if (my < 20 || my > 96) {
    scrubDragging = true; waveWrap.setPointerCapture(e.pointerId); seekTo(tClick); return;
  }
  // Click inside A/B block selects it + seeks playhead
  for (let i = 0; i < STATE.segments.length; i++) {
    if (tClick >= STATE.segments[i].start && tClick <= STATE.segments[i].end) {
      selSegIdx = i; renderInspector(); seekTo(tClick); return;
    }
  }
});
waveWrap.addEventListener("pointermove", (e) => {
  const rect = waveWrap.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const xOf = (t) => (t / STATE.duration) * rect.width;
  if (scrubDragging) { seekTo((mx / rect.width) * STATE.duration); return; }
  if (dragCutIdx >= 0) {
    const segs = STATE.segments;
    const minT = segs[dragCutIdx].start + 0.08;
    const maxT = segs[dragCutIdx + 1].end - 0.08;
    const nt = Math.max(minT, Math.min(maxT, snapTime((mx / rect.width) * STATE.duration)));
    segs[dragCutIdx].end = nt;
    segs[dragCutIdx + 1].start = nt;
    renderInspector(); drawTimeline(); updatePlaybackMedia(curT); return;
  }
  let nh = -1;
  for (let i = 0; i < STATE.segments.length - 1; i++) {
    if (Math.abs(mx - xOf(STATE.segments[i].end)) <= 10) { nh = i; break; }
  }
  waveWrap.style.cursor = nh >= 0 ? "col-resize" : "pointer";
  if (nh !== hoverCutIdx) { hoverCutIdx = nh; drawTimeline(); }
});
waveWrap.addEventListener("pointerup", () => { dragCutIdx = -1; scrubDragging = false; });
waveWrap.addEventListener("dblclick", (e) => {
  const rect = waveWrap.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const xOf = (t) => (t / STATE.duration) * rect.width;
  for (let i = 0; i < STATE.segments.length - 1; i++) {
    if (Math.abs(mx - xOf(STATE.segments[i].end)) <= 12) {
      STATE.segments[i].end = STATE.segments[i + 1].end;
      STATE.segments.splice(i + 1, 1);
      selSegIdx = Math.min(selSegIdx, STATE.segments.length - 1);
      renderInspector(); drawTimeline(); updatePlaybackMedia(curT); return;
    }
  }
  if (my >= 20 && my <= 96) flipSelected();
});

// Hotkeys: Space=Play/Pause, A=Cut A, B=Cut B, C/F=Split & Flip
window.addEventListener("keydown", (e) => {
  const tag = (e.target?.tagName || "").toLowerCase();
  if (tag === "input" || tag === "select") return;
  if (e.code === "Space") { e.preventDefault(); togglePlay(); }
  else if (e.key.toLowerCase() === "a") tapSwitch("A");
  else if (e.key.toLowerCase() === "b") tapSwitch("B");
  else if (e.key.toLowerCase() === "c" || e.key.toLowerCase() === "f") addCutAt(curT);
});

async function applyAudioTiming() {
  STATE.audio_start = parseFloat(document.getElementById("numAudStart").value) || 0;
  const newDur = Math.max(1.0, parseFloat(document.getElementById("numDur").value) || 16.05);
  if (STATE.segments.length) STATE.segments[STATE.segments.length - 1].end = newDur;
  STATE.duration = newDur;
  await saveState();
  const r = await fetch("/api/state"); const d = await r.json();
  STATE.waveform = d.waveform;
  drawTimeline(); seekTo(Math.min(curT, STATE.duration));
}

let _lastSig = "";
function _payload() { if (!STATE) return null; const { waveform, clips, ...rest } = STATE; return JSON.stringify(rest); }
async function saveState() {
  STATE.out_name = document.getElementById("outName").value.trim() || "clip-stitched-17s-34s.mp4";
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

async function exportMp4() {
  STATE.out_name = document.getElementById("outName").value.trim() || "clip-stitched-17s-34s.mp4";
  document.getElementById("status").textContent = "Stitching MP4...";
  const r = await fetch("/api/export", { method: "POST", headers: { "Content-Type": "application/json" }, body: _payload() });
  const d = await r.json();
  const poll = setInterval(async () => {
    const jr = await fetch("/api/job/" + d.job_id);
    const j = await jr.json();
    if (j.status === "running") document.getElementById("status").textContent = `Stitching ${j.progress}%...`;
    else if (j.status === "done") { clearInterval(poll); document.getElementById("status").textContent = `✓ Saved to clips/${j.output.split("/").pop()}`; }
    else { clearInterval(poll); document.getElementById("status").textContent = "Error: " + j.error; }
  }, 500);
}

async function init() {
  const r = await fetch("/api/state");
  STATE = await r.json();
  document.getElementById("outName").value = STATE.out_name || "clip-stitched-17s-34s.mp4";
  document.getElementById("selMusicMode").value = STATE.music_mode || "b_only";
  document.getElementById("numAudStart").value = STATE.audio_start;
  document.getElementById("numDur").value = STATE.duration;
  document.getElementById("numBpm").value = STATE.bpm;
  document.getElementById("selSnap").value = STATE.snap_div ?? 2;
  document.getElementById("chkAudioA").checked = !!STATE.trackA.use_audio;
  document.getElementById("chkAudioB").checked = !!STATE.trackB.use_audio;
  document.getElementById("numOffA").value = STATE.trackA.offset;
  document.getElementById("numOffB").value = STATE.trackB.offset;
  document.getElementById("selClkA").value = STATE.trackA.clock;
  document.getElementById("selClkB").value = STATE.trackB.clock;

  const sA = document.getElementById("selClipA"), sB = document.getElementById("selClipB");
  for (const name of (STATE.clips || [])) {
    sA.add(new Option(name, name, false, name === STATE.trackA.clip));
    sB.add(new Option(name, name, false, name === STATE.trackB.clip));
  }
  renderInspector(); drawTimeline(); seekTo(0);
}
init();
</script>
</body>
</html>
"""


def make_handler(st: StitcherState):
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
                out["waveform"] = st.waveform_bins(420)
                out["clips"] = st.list_clips()
                self.send_json(200, out)
            elif p.startswith("/api/job/"):
                jid = p[len("/api/job/"):]
                self.send_json(200, st.jobs.get(jid, {"status": "error", "error": "unknown job"}))
            elif p == "/media/audio":
                self.send_file_range(st.audio_path)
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
            elif p == "/api/export":
                jid = st.start_export(body)
                self.send_json(200, {"ok": True, "job_id": jid})
            else:
                self.send_json(404, {"error": "not found"})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--state-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--port", type=int, default=8770)
    args = ap.parse_args()

    st = StitcherState(Path(args.clips_dir), Path(args.audio), Path(args.state_file), Path(args.out_dir))
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(st))
    print(f"Parallel Scene Stitcher READY at http://localhost:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
