#!/usr/bin/env python3
"""
Instant Browser Mic Booth & SFX Pad (runs on localhost:8771).
Record voice takes (e.g. "Oh shoot!") right from your mic, preview with live
level meter, optionally trim leading/trailing silence, normalize to -14 LUFS,
and save directly as .mp3 into hf-project/assets/audio/!
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import re
import subprocess
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>🎙 Voice Booth &amp; SFX Pad</title>
<style>
  :root { --bg:#080b12; --panel:#101522; --border:#24304a; --cyan:#00f0ff; --pink:#ff2d95; --red:#ef4444; --green:#4ade80; --txt:#e2e8f0; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--txt); font-family:Inter,system-ui,sans-serif; padding:20px; }
  .wrap { max-width:760px; margin:0 auto; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:18px; margin-bottom:16px; }
  h1 { margin:0 0 6px; font-size:20px; color:#fff; }
  h2 { margin:0 0 10px; font-size:14px; color:var(--cyan); text-transform:uppercase; letter-spacing:.06em; }
  button, input { background:#182035; color:#fff; border:1px solid #2b3957; border-radius:8px; padding:8px 14px; font-size:13px; cursor:pointer; }
  button:hover { border-color:var(--cyan); }
  button.rec { background:#dc2626; border-color:#f87171; font-weight:800; font-size:15px; padding:12px 22px; }
  button.rec.live { animation: pulse 1s infinite; }
  button.primary { background:#0ea5e9; border-color:#38bdf8; color:#04101c; font-weight:800; }
  @keyframes pulse { 0%,100%{box-shadow:0 0 0 0 rgba(239,68,68,.7)} 50%{box-shadow:0 0 0 12px rgba(239,68,68,0)} }
  .meter { width:100%; height:26px; background:#070a11; border:1px solid var(--border); border-radius:8px; overflow:hidden; margin:12px 0; }
  .meter-fill { height:100%; width:0%; background:linear-gradient(90deg, #22c55e, #facc15, #ef4444); transition:width 40ms linear; }
  .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
  .sfx-item { display:flex; align-items:center; justify-content:space-between; gap:10px; background:#141b2d; border:1px solid #24304a; border-radius:9px; padding:8px 12px; margin-bottom:8px; }
  .status { font-size:12.5px; color:#94a3b8; margin-top:8px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>🎙 Quick Voice Booth &amp; Alarm SFX Pad</h1>
    <div style="color:#94a3b8;font-size:13px;margin-bottom:14px;">
      Record right from your mic → preview → 1-click save as normalized <b>.mp3</b> straight into <code>hf-project/assets/audio/</code>.
    </div>

    <div class="row">
      <button id="btnRec" class="rec" onclick="toggleRec()">● Record Mic</button>
      <span id="recTime" style="font-family:ui-monospace,monospace;font-size:16px;color:#fff;min-width:60px;">0.0s</span>
      <input id="fileName" type="text" value="oh-shoot" style="width:160px;" placeholder="filename (no .mp3)" />
      <label style="font-size:12px;color:#cbd5e1;display:inline-flex;align-items:center;gap:5px;cursor:pointer;">
        <input id="chkTrim" type="checkbox" checked /> Auto-trim silence
      </label>
      <button id="btnSave" class="primary" onclick="saveTake()" disabled>Save .mp3 → Assets</button>
    </div>

    <div class="meter"><div id="meterFill" class="meter-fill"></div></div>
    <audio id="takePreview" controls style="width:100%;margin-top:6px;display:none;"></audio>
    <div id="status" class="status">Click ● Record Mic to grant mic access and record your "Oh shoot!" take.</div>
  </div>

  <div class="card">
    <h2>🔔 Ready Alarm &amp; Voice Audio Assets (hf-project/assets/audio/)</h2>
    <div id="sfxList">Loading...</div>
  </div>
</div>

<script>
let mediaRec = null, chunks = [], lastBlob = null, recStart = 0, timerId = null;
let audioCtx = null, analyser = null, rafId = null, stream = null;

async function toggleRec() {
  const btn = document.getElementById("btnRec");
  if (mediaRec && mediaRec.state === "recording") {
    mediaRec.stop();
    btn.textContent = "● Record Mic";
    btn.classList.remove("live");
    clearInterval(timerId);
    if (rafId) cancelAnimationFrame(rafId);
    document.getElementById("meterFill").style.width = "0%";
    return;
  }
  try {
    if (!stream) stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const src = audioCtx.createMediaStreamSource(stream);
      analyser = audioCtx.createAnalyser(); analyser.fftSize = 256;
      src.connect(analyser);
    }
    chunks = [];
    const mime = MediaRecorder.isTypeSupported("audio/webm;codecs=opus") ? "audio/webm;codecs=opus" : "audio/webm";
    mediaRec = new MediaRecorder(stream, { mimeType: mime });
    mediaRec.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
    mediaRec.onstop = () => {
      lastBlob = new Blob(chunks, { type: mime });
      const aud = document.getElementById("takePreview");
      aud.src = URL.createObjectURL(lastBlob);
      aud.style.display = "block";
      document.getElementById("btnSave").disabled = false;
      document.getElementById("status").textContent = "Take recorded! Play it back or click Save .mp3 → Assets.";
    };
    mediaRec.start();
    recStart = performance.now();
    btn.textContent = "■ Stop Recording";
    btn.classList.add("live");
    document.getElementById("status").textContent = "Recording... say it!";
    timerId = setInterval(() => {
      document.getElementById("recTime").textContent = ((performance.now() - recStart) / 1000).toFixed(1) + "s";
    }, 100);
    const data = new Uint8Array(analyser.frequencyBinCount);
    const loop = () => {
      if (!mediaRec || mediaRec.state !== "recording") return;
      analyser.getByteTimeDomainData(data);
      let peak = 0;
      for (let i = 0; i < data.length; i++) peak = Math.max(peak, Math.abs(data[i] - 128) / 128);
      document.getElementById("meterFill").style.width = Math.min(100, Math.round(peak * 180)) + "%";
      rafId = requestAnimationFrame(loop);
    };
    loop();
  } catch (err) {
    document.getElementById("status").textContent = "Mic error: " + err.message;
  }
}

async function saveTake() {
  if (!lastBlob) return;
  const name = (document.getElementById("fileName").value || "oh-shoot").trim();
  const trim = document.getElementById("chkTrim").checked ? "1" : "0";
  document.getElementById("status").textContent = "Converting & normalizing to .mp3...";
  const r = await fetch(`/api/save-mic?name=${encodeURIComponent(name)}&trim=${trim}`, { method: "POST", body: lastBlob });
  const d = await r.json();
  if (d.ok) {
    document.getElementById("status").textContent = `✓ Saved ${d.filename} (${d.duration}s) to hf-project/assets/audio/!`;
    loadList();
  } else {
    document.getElementById("status").textContent = "Error: " + d.error;
  }
}

async function loadList() {
  const r = await fetch("/api/audio-list");
  const d = await r.json();
  const box = document.getElementById("sfxList");
  box.innerHTML = (d.files || []).map(f => `
    <div class="sfx-item">
      <span style="font-family:ui-monospace,monospace;font-size:12.5px;">🎵 ${f}</span>
      <audio controls src="/audio/${encodeURIComponent(f)}" style="height:30px;"></audio>
    </div>
  `).join("") || "<span style='color:#64748b'>No audio files yet</span>";
}
loadList();
</script>
</body>
</html>
"""


def make_handler(audio_dir: Path):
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

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            if u.path in ("/", "/index.html"):
                b = HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            elif u.path == "/api/audio-list":
                files = sorted(
                    [p.name for p in audio_dir.iterdir() if p.suffix.lower() in (".mp3", ".m4a", ".wav")],
                    key=lambda n: (audio_dir / n).stat().st_mtime, reverse=True,
                )
                self.send_json(200, {"files": files})
            elif u.path.startswith("/audio/"):
                name = urllib.parse.unquote(u.path[len("/audio/"):])
                p = audio_dir / Path(name).name
                if not p.exists():
                    self.send_response(404); self.end_headers(); return
                data = p.read_bytes()
                ctype = mimetypes.guess_type(str(p))[0] or "audio/mpeg"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_response(404); self.end_headers()

        def do_POST(self):
            u = urllib.parse.urlparse(self.path)
            if u.path == "/api/save-mic":
                qs = urllib.parse.parse_qs(u.query)
                raw_name = (qs.get("name", ["oh-shoot"])[0] or "oh-shoot").strip()
                clean = re.sub(r"[^a-zA-Z0-9_-]", "-", raw_name).strip("-") or "oh-shoot"
                do_trim = qs.get("trim", ["1"])[0] == "1"
                n = int(self.headers.get("Content-Length", "0") or 0)
                raw_bytes = self.rfile.read(n)
                tmp_in = Path(f"/tmp/mic-take-{clean}.webm")
                tmp_in.write_bytes(raw_bytes)
                out_mp3 = audio_dir / f"{clean}.mp3"
                af = "highpass=f=80,loudnorm=I=-14:TP=-1.5:LRA=9"
                if do_trim:
                    af = "silenceremove=start_periods=1:start_silence=0.05:start_threshold=-40dB:stop_periods=-1:stop_silence=0.15:stop_threshold=-40dB," + af
                try:
                    subprocess.run(
                        ["ffmpeg", "-y", "-i", str(tmp_in), "-af", af, "-c:a", "libmp3lame", "-b:a", "192k", str(out_mp3)],
                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                    dur = subprocess.check_output(
                        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                         "-of", "default=noprint_wrappers=1:nokey=1", str(out_mp3)],
                        stderr=subprocess.DEVNULL, text=True,
                    ).strip()
                    tmp_in.unlink(missing_ok=True)
                    self.send_json(200, {"ok": True, "filename": out_mp3.name, "duration": f"{float(dur):.2f}"})
                except Exception as e:
                    self.send_json(500, {"ok": False, "error": str(e)})
            else:
                self.send_json(404, {"error": "not found"})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--port", type=int, default=8771)
    args = ap.parse_args()
    audio_dir = Path(args.audio_dir).resolve()
    audio_dir.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(audio_dir))
    print(f"Voice Booth & SFX Pad READY at http://localhost:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
