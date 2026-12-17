#!/usr/bin/env python3
"""Rhythmic Video & Neon Text Studio (Dedicated Host on :8766).

Focused single-video rhythmic editor:
  - Load / upload any continuous video asset + 16-frame Slip & Slide track
  - Draw Neon Brightness / Flash automation curves directly over the real audio waveform & BPM grid
  - Add & time on-screen text cues at the playhead with 6 neon colors & IG Safe Zone guide
  - Prominent 9:16 (Vertical Reels) | 16:9 (Horizontal) aspect toggle
  - Frame-exact MP4 export (1080x1920 or 1920x1080)
"""
import argparse
import json
import math
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2
import librosa
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONT_ARCHIVO = ROOT / "asset-library/fonts/ArchivoBlack-Regular.ttf"
FONT_INTER = ROOT / "asset-library/fonts/Inter[opsz,wght].ttf"
FONTS_MAP = {
    "ArchivoBlack": ROOT / "asset-library/fonts/ArchivoBlack-Regular.ttf",
    "SpaceGrotesk": ROOT / ".agents/skills/creator-vfx/fonts/SpaceGrotesk.ttf",
    "JetBrainsMono": ROOT / ".agents/skills/creator-vfx/fonts/JetBrainsMono-Bold.ttf",
    "Inter": ROOT / "asset-library/fonts/Inter[opsz,wght].ttf",
    "PermanentMarker": ROOT / "asset-library/fonts/PermanentMarker-Regular.ttf",
    "SpecialElite": ROOT / "asset-library/fonts/SpecialElite-Regular.ttf",
    "DMSerifDisplay": ROOT / "asset-library/fonts/DMSerifDisplay-Regular.ttf",
    "YoungSerif": ROOT / "asset-library/fonts/YoungSerif-Regular.ttf",
    "Bricolage": ROOT / "asset-library/fonts/BricolageGrotesque[opsz,wdth,wght].ttf",
    "Caveat": ROOT / "asset-library/fonts/Caveat[wght].ttf",
}


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = (h or "#00F0FF").lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except Exception:
        return (0, 240, 255)


def eval_curve(t_sec: float, pts: list[dict] | None, fallback: float = 0.85) -> float:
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


def compute_neon_intensity(cue: dict, t: float, bpm: float, neon_curve: list[dict] | None) -> float:
    mode = cue.get("neon_mode", "curve")
    dim = float(cue.get("dim_floor", 0.14))
    if mode in ("none", "clean_shadow", "steady"):
        return 1.0
    if mode == "curve":
        v = max(0.0, min(1.0, eval_curve(t, neon_curve, 0.85)))
        return dim + (1.0 - dim) * v
    lt = max(0.0, t - float(cue.get("start", 0.0)))
    if mode == "beat":
        bd = 60.0 / max(40.0, float(bpm or 155.0))
        phase = (lt % bd) / bd
        return dim + (1.0 - dim) * math.exp(-4.5 * phase)
    hz = max(0.5, float(cue.get("flash_hz", 5.0)))
    wave = 0.5 * (1.0 + math.cos(2.0 * math.pi * hz * lt))
    return dim + (1.0 - dim) * (wave ** 1.4)


def compute_opacity(cue: dict, t: float, bpm: float, neon_curve: list[dict] | None) -> float:
    oc = cue.get("opacity_curve")
    if oc and len(oc) >= 2:
        return max(0.0, min(1.0, eval_curve(t, oc, 1.0)))
    return 1.0


def compute_white_flash(cue: dict, t: float, neon_curve: list[dict] | None) -> float:
    mode = cue.get("neon_mode", "curve")
    if mode == "white_curve":
        return max(0.0, min(1.0, eval_curve(t, neon_curve, 0.0)))
    if mode == "white_flash":
        lt = max(0.0, t - float(cue.get("start", 0.0)))
        hz = max(0.5, float(cue.get("flash_hz", 5.0)))
        wave = 0.5 * (1.0 + math.cos(2.0 * math.pi * hz * lt))
        return wave ** 1.4
    return 0.0


def _catmull_rom(p0: float, p1: float, p2: float, p3: float, u: float) -> float:
    u2 = u * u
    u3 = u2 * u
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
    )


def compute_cue_pos(cue: dict, t: float) -> tuple[float, float]:
    """Deterministic (x_pct, y_pct) at time t supporting static, start->end tracking, Catmull-Rom contour path, and organic drift."""
    x0 = float(cue.get("x_pct", 50.0))
    y0 = float(cue.get("y_pct", 48.0))
    mm = cue.get("motion_mode", "static")
    st = float(cue.get("start", 0.0))
    en = max(st + 0.01, float(cue.get("end", st + 1.0)))
    u = max(0.0, min(1.0, (t - st) / (en - st)))
    x, y = x0, y0
    if mm in ("path", "path_drift") and cue.get("path"):
        pts = sorted(cue["path"], key=lambda p: float(p["t"]))
        if len(pts) == 1:
            x, y = float(pts[0]["x"]), float(pts[0]["y"])
        elif t <= float(pts[0]["t"]):
            x, y = float(pts[0]["x"]), float(pts[0]["y"])
        elif t >= float(pts[-1]["t"]):
            x, y = float(pts[-1]["x"]), float(pts[-1]["y"])
        else:
            for i in range(len(pts) - 1):
                t1, t2 = float(pts[i]["t"]), float(pts[i + 1]["t"])
                if t1 <= t <= t2:
                    seg_u = (t - t1) / max(1e-6, t2 - t1)
                    p0 = pts[max(0, i - 1)]
                    p1 = pts[i]
                    p2 = pts[i + 1]
                    p3 = pts[min(len(pts) - 1, i + 2)]
                    x = _catmull_rom(float(p0["x"]), float(p1["x"]), float(p2["x"]), float(p3["x"]), seg_u)
                    y = _catmull_rom(float(p0["y"]), float(p1["y"]), float(p2["y"]), float(p3["y"]), seg_u)
                    break
    elif mm in ("track", "track_drift"):
        x1 = float(cue.get("end_x_pct", x0))
        y1 = float(cue.get("end_y_pct", y0))
        x = x0 + (x1 - x0) * u
        y = y0 + (y1 - y0) * u
    if mm in ("drift", "track_drift", "path_drift"):
        amp = float(cue.get("motion_amp", 1.8))
        lt = max(0.0, t - st)
        seed = sum(ord(ch) for ch in str(cue.get("id", "c"))) * 0.37
        dx = amp * (0.55 * math.sin(lt * 7.3 + seed) + 0.30 * math.sin(lt * 13.7 + seed * 2.1) + 0.15 * math.cos(lt * 23.1 + seed))
        dy = amp * (0.50 * math.cos(lt * 6.1 + seed * 1.4) + 0.32 * math.sin(lt * 11.9 + seed * 0.7) + 0.18 * math.sin(lt * 19.3 + seed * 3.0))
        x += dx
        y += dy
    return x, y


def compute_cue_size(cue: dict, t: float) -> float:
    """Deterministic size (img_width_pct for image, font_size for text) at time t, interpolating per-keyframe 's' along path."""
    base = float(cue.get("img_width_pct", 34.0)) if cue.get("kind") == "image" else float(cue.get("font_size", 90.0))
    mm = cue.get("motion_mode", "static")
    if mm in ("path", "path_drift") and cue.get("path"):
        pts = sorted(cue["path"], key=lambda p: float(p["t"]))
        get_s = lambda p: float(p["s"]) if p.get("s") is not None else base
        if len(pts) == 1 or t <= float(pts[0]["t"]):
            return max(6.0, get_s(pts[0]))
        if t >= float(pts[-1]["t"]):
            return max(6.0, get_s(pts[-1]))
        for i in range(len(pts) - 1):
            t1, t2 = float(pts[i]["t"]), float(pts[i + 1]["t"])
            if t1 <= t <= t2:
                su = (t - t1) / max(1e-6, t2 - t1)
                s1, s2 = get_s(pts[i]), get_s(pts[i + 1])
                return max(6.0, s1 + (s2 - s1) * su)
    return base


def compute_cue_rot(cue: dict, t: float) -> float:
    """Deterministic rotation (degrees) at time t, interpolating per-keyframe 'r' along path for spin effects."""
    base = float(cue.get("rotation", 0.0))
    mm = cue.get("motion_mode", "static")
    if mm in ("path", "path_drift") and cue.get("path"):
        pts = sorted(cue["path"], key=lambda p: float(p["t"]))
        get_r = lambda p: float(p["r"]) if p.get("r") is not None else base
        if len(pts) == 1 or t <= float(pts[0]["t"]):
            return get_r(pts[0])
        if t >= float(pts[-1]["t"]):
            return get_r(pts[-1])
        for i in range(len(pts) - 1):
            t1, t2 = float(pts[i]["t"]), float(pts[i + 1]["t"])
            if t1 <= t <= t2:
                seg_u = (t - t1) / max(1e-6, t2 - t1)
                return get_r(pts[i]) + (get_r(pts[i + 1]) - get_r(pts[i])) * seg_u
    return base


def render_text_overlay_rgba(w: int, h: int, cues: list[dict], t: float, bpm: float, neon_curve: list[dict] | None, images_dir: Path | None = None):
    active = [
        c for c in cues
        if float(c.get("start", 0)) <= t <= float(c.get("end", 0))
        and (str(c.get("text", "")).strip() or (c.get("kind") == "image" and c.get("image_name")))
    ]
    if not active:
        return None
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ref_w = 1080.0 if h >= w else 1920.0
    for cue in active:
        intensity = compute_neon_intensity(cue, t, bpm, neon_curve)
        op_mult = compute_opacity(cue, t, bpm, neon_curve)
        wf = compute_white_flash(cue, t, neon_curve)
        mode = cue.get("neon_mode", "curve")
        is_neon = mode in ("curve", "flash", "beat", "steady")
        rgb = hex_to_rgb(cue.get("color", "#00F0FF"))
        xp, yp = compute_cue_pos(cue, t)
        cur_size = compute_cue_size(cue, t)
        cx = int((xp / 100.0) * w)
        cy = int((yp / 100.0) * h)

        if cue.get("kind") == "image" and cue.get("image_name") and images_dir is not None:
            img_path = images_dir / str(cue["image_name"])
            if not img_path.exists():
                continue
            im = Image.open(img_path).convert("RGBA")
            target_w = max(24, int((cur_size / 100.0) * w))
            scale = target_w / max(1, im.width)
            target_h = max(24, int(im.height * scale))
            im = im.resize((target_w, target_h), Image.Resampling.LANCZOS)
            rot = compute_cue_rot(cue, t)
            if abs(rot) > 0.1:
                im = im.rotate(-rot, expand=True, resample=Image.Resampling.BICUBIC)
            if wf > 0.01:
                # Arcade white hit-flash masked strictly to image alpha silhouette
                a_orig = im.split()[3]
                white_ov = Image.new("RGBA", im.size, (255, 255, 255, 255))
                white_ov.putalpha(a_orig.point(lambda px: int(px * min(0.92, wf * 0.92))))
                im = Image.alpha_composite(im, white_ov)
            alpha_mult = (intensity if is_neon else 1.0) * op_mult
            if alpha_mult < 0.999:
                r, g, b, a = im.split()
                a = a.point(lambda px: int(px * alpha_mult))
                im = Image.merge("RGBA", (r, g, b, a))
            px0 = cx - im.width // 2
            py0 = cy - im.height // 2
            if is_neon:
                # Soft colored neon aura behind image silhouette
                glow_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                a_ch = im.split()[3]
                tint = Image.new("RGBA", im.size, (*rgb, int(230 * min(1.0, intensity))))
                tint.putalpha(a_ch)
                glow_canvas.paste(tint, (px0, py0), tint)
                canvas = Image.alpha_composite(canvas, glow_canvas.filter(ImageFilter.GaussianBlur(radius=max(6, int(22 * (w / ref_w) * intensity)))))
            layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            layer.paste(im, (px0, py0), im)
            canvas = Image.alpha_composite(canvas, layer)
            continue

        text = str(cue.get("text", "")).replace("\\n", "\n")
        if cue.get("uppercase", False):
            text = text.upper()
        font_size = max(18, int(cur_size * (w / ref_w)))
        fk = str(cue.get("font", "ArchivoBlack"))
        fp = FONTS_MAP.get(fk, FONT_ARCHIVO)
        font_path = str(fp if fp.exists() else FONT_INTER)
        font = ImageFont.truetype(font_path, font_size)

        max_w = int(w * (0.72 if h >= w else 0.82))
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
        is_neon = mode in ("curve", "flash", "beat", "steady")
        is_wf = mode in ("white_curve", "white_flash")
        dim_f = float(cue.get("dim_floor", 0.14))

        if is_neon:
            glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            gd = ImageDraw.Draw(glow)
            ga = int(255 * min(1.0, intensity * 1.05) * op_mult)
            sw = max(2, int(font_size * 0.08))
            for i, line in enumerate(lines):
                bb = gd.textbbox((0, 0), line, font=font)
                x = cx - (bb[2] - bb[0]) // 2
                gd.text((x, start_y + i * lh), line, font=font, fill=(*rgb, ga), stroke_width=sw, stroke_fill=(*rgb, ga))
            canvas = Image.alpha_composite(canvas, glow.filter(ImageFilter.GaussianBlur(radius=max(6, int(26 * (w / ref_w) * intensity)))))
            canvas = Image.alpha_composite(canvas, glow.filter(ImageFilter.GaussianBlur(radius=max(2, int(9 * (w / ref_w) * intensity)))))
        elif is_wf and wf > 0.02:
            wglow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            wgd = ImageDraw.Draw(wglow)
            wga = int(255 * min(1.0, wf) * op_mult)
            sw = max(3, int(font_size * 0.09))
            for i, line in enumerate(lines):
                bb = wgd.textbbox((0, 0), line, font=font)
                x = cx - (bb[2] - bb[0]) // 2
                wgd.text((x, start_y + i * lh), line, font=font, fill=(255, 255, 255, wga), stroke_width=sw, stroke_fill=(255, 255, 255, wga))
            canvas = Image.alpha_composite(canvas, wglow.filter(ImageFilter.GaussianBlur(radius=max(8, int(36 * (w / ref_w) * wf)))))
            canvas = Image.alpha_composite(canvas, wglow.filter(ImageFilter.GaussianBlur(radius=max(3, int(12 * (w / ref_w) * wf)))))

        core = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        cd = ImageDraw.Draw(core)
        base_vis = intensity if is_neon else ((dim_f + (1.0 - dim_f) * wf) if is_wf else 1.0)
        ca = int(255 * max(0.0, min(1.0, base_vis)) * op_mult)
        sw = max(2, int(font_size * 0.07))
        if is_neon:
            cr, cg, cb = int(255 * 0.72 + rgb[0] * 0.28), int(255 * 0.72 + rgb[1] * 0.28), int(255 * 0.72 + rgb[2] * 0.28)
            fill_rgba, stroke_rgba = (cr, cg, cb, ca), (*rgb, int(ca * 0.85))
        elif is_wf:
            cr = int(rgb[0] * (1.0 - wf) + 255 * wf)
            cg = int(rgb[1] * (1.0 - wf) + 255 * wf)
            cb = int(rgb[2] * (1.0 - wf) + 255 * wf)
            sr = int(20 * (1.0 - wf) + 255 * wf)
            sg = int(19 * (1.0 - wf) + 255 * wf)
            sb = int(18 * (1.0 - wf) + 255 * wf)
            fill_rgba, stroke_rgba = (cr, cg, cb, ca), (sr, sg, sb, ca)
        elif mode == "clean_shadow":
            fill_rgba, stroke_rgba = (*rgb, ca), (14, 14, 16, int(ca * 0.65))
            sw = max(1, int(font_size * 0.03))
        else:
            # "none" = Clean Bold Stroke (non-neon)
            fill_rgba, stroke_rgba = (*rgb, ca), (20, 19, 18, ca)
        for i, line in enumerate(lines):
            bb = cd.textbbox((0, 0), line, font=font)
            x = cx - (bb[2] - bb[0]) // 2
            cd.text((x, start_y + i * lh), line, font=font, fill=fill_rgba, stroke_width=sw, stroke_fill=stroke_rgba)
        canvas = Image.alpha_composite(canvas, core)
    return canvas


class VideoStudioState:
    def __init__(self, video_path: Path | None, audio_path: Path, video_start: float,
                 audio_start: float, duration: float, bpm: float, out_dir: Path, state_file: Path):
        self.audio_path = audio_path.resolve()
        self.audio_start = float(audio_start)
        self.duration = float(duration)
        self.bpm = float(bpm)
        self.out_dir = out_dir.resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = state_file.resolve()
        self.images_dir = self.state_file.parent / "studio-images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="rhythmic_video_studio_"))
        self.lock = threading.Lock()
        self.jobs: dict[str, dict] = {}

        self.video_path: Path | None = None
        self.video_start = float(video_start)
        self.video_total_dur = 0.0
        self.video_version = 1
        self.video_strip = b""
        if video_path and video_path.exists():
            self.set_video_asset(video_path, self.video_start)

        print(f"Loading waveform ({self.audio_path.name})...")
        self.y_full, self.sr_full = librosa.load(str(self.audio_path), sr=8000, mono=True)
        self.audio_total_dur = float(len(self.y_full) / self.sr_full)

        # Load saved project or defaults
        self.aspect = "9:16"
        self.fit_mode = "contain"
        self.neon_curve = self._default_curve(self.duration)
        self.cues = [{
            "id": "cue-1", "text": "EPISODE 3\\nDHT BLOCKERS",
            "start": 0.0, "end": 2.0, "y_pct": 48, "font_size": 92,
            "color": "#00F0FF", "neon_mode": "curve", "flash_hz": 5.0, "dim_floor": 0.14, "uppercase": True
        }]
        if self.state_file.exists():
            try:
                saved = json.loads(self.state_file.read_text())
                self.video_start = float(saved.get("video_start", self.video_start))
                self.audio_start = float(saved.get("audio_start", self.audio_start))
                self.duration = float(saved.get("duration", self.duration))
                self.bpm = float(saved.get("bpm", self.bpm))
                self.aspect = saved.get("aspect", self.aspect)
                self.fit_mode = saved.get("fit_mode", self.fit_mode)
                if saved.get("neon_curve"):
                    self.neon_curve = saved["neon_curve"]
                if saved.get("cues") is not None:
                    self.cues = saved["cues"]
            except Exception:
                pass

    def _default_curve(self, dur: float) -> list[dict]:
        pts = []
        n = 16
        for i in range(n + 1):
            t = round((i / n) * dur, 3)
            v = round(0.12 + 0.88 * (0.5 + 0.5 * math.cos(i * math.pi)), 3)
            pts.append({"t": t, "v": v})
        return pts

    def set_video_asset(self, video_path: Path, video_start: float = 0.0) -> dict:
        vpath = video_path.resolve()
        cap = cv2.VideoCapture(str(vpath))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cnt = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        total_dur = float(cnt / fps) if fps > 0 and cnt > 0 else 60.0
        n_thumbs, tw, th = 18, 80, 64
        strip = np.zeros((th, tw * n_thumbs, 3), dtype=np.uint8)
        for i in range(n_thumbs):
            cap.set(cv2.CAP_PROP_POS_MSEC, ((i + 0.5) / n_thumbs) * total_dur * 1000.0)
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
        with self.lock:
            self.video_path = vpath
            self.video_start = float(video_start)
            self.video_total_dur = total_dur
            self.video_strip = blob
            self.video_version += 1
            ver = self.video_version
        return {"video_name": vpath.name, "video_total_dur": round(total_dur, 3), "video_version": ver}

    def get_waveform(self, bins: int = 420) -> list[float]:
        s0 = max(0, int(self.audio_start * self.sr_full))
        s1 = min(len(self.y_full), max(s0 + 1, int((self.audio_start + self.duration) * self.sr_full)))
        seg = self.y_full[s0:s1]
        if len(seg) < bins:
            return [0.0] * bins
        chunks = np.array_split(np.abs(seg), bins)
        vals = [float(np.max(c)) for c in chunks]
        mx = max(vals) or 1.0
        return [round(v / mx, 3) for v in vals]

    def save(self, payload: dict) -> dict:
        with self.lock:
            self.video_start = float(payload.get("video_start", self.video_start))
            self.audio_start = float(payload.get("audio_start", self.audio_start))
            self.duration = max(1.0, float(payload.get("duration", self.duration)))
            self.bpm = max(40.0, float(payload.get("bpm", self.bpm)))
            self.aspect = payload.get("aspect", self.aspect)
            self.fit_mode = payload.get("fit_mode", self.fit_mode)
            if payload.get("neon_curve"):
                self.neon_curve = payload["neon_curve"]
            if payload.get("cues") is not None:
                self.cues = payload["cues"]
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            self.state_file.write_text(json.dumps({
                "video_start": self.video_start, "audio_start": self.audio_start,
                "duration": self.duration, "bpm": self.bpm, "aspect": self.aspect,
                "fit_mode": self.fit_mode, "neon_curve": self.neon_curve, "cues": self.cues,
            }, indent=2))
            return {"ok": True, "waveform": self.get_waveform()}

    def start_export(self, payload: dict) -> str:
        self.save(payload)
        if not self.video_path or not self.video_path.exists():
            raise ValueError("Load or upload a video asset first")
        job_id = uuid.uuid4().hex[:8]
        out_name = re.sub(r"[^A-Za-z0-9._-]", "-", str(payload.get("out_name", "rhythmic-video-neon.mp4"))).strip("-") or "rhythmic-video-neon.mp4"
        if not out_name.lower().endswith(".mp4"):
            out_name += ".mp4"
        out_path = self.out_dir / out_name
        with self.lock:
            self.jobs[job_id] = {"status": "running", "progress": 0, "output": str(out_path), "error": None}

        W, H = (1920, 1080) if self.aspect == "16:9" else (1080, 1920)
        FPS = 30
        v_path = self.video_path
        v_start = self.video_start
        a_start = self.audio_start
        dur = self.duration
        bpm = self.bpm
        fit_mode = self.fit_mode
        cues = list(self.cues)
        neon_curve = list(self.neon_curve)

        def worker():
            try:
                total_frames = max(1, int(round(dur * FPS)))
                tmp_vid = self.tmp_dir / f"out_{job_id}.mp4"
                ff_cmd = [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "rawvideo", "-vcodec", "rawvideo",
                    "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", str(FPS),
                    "-i", "-",
                    "-ss", f"{a_start:.3f}", "-t", f"{dur:.3f}", "-i", str(self.audio_path),
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart", "-shortest",
                    str(tmp_vid),
                ]
                proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
                cap = cv2.VideoCapture(str(v_path))
                cap.set(cv2.CAP_PROP_POS_MSEC, v_start * 1000.0)
                last_bgr = np.zeros((H, W, 3), dtype=np.uint8)
                for f_idx in range(total_frames):
                    t = f_idx / float(FPS)
                    ok, frame = cap.read()
                    if not ok:
                        cap.set(cv2.CAP_PROP_POS_MSEC, v_start * 1000.0)
                        ok, frame = cap.read()
                    if ok:
                        fh, fw = frame.shape[:2]
                        if fit_mode == "contain":
                            sc = min(W / fw, H / fh)
                            nw, nh = int(fw * sc), int(fh * sc)
                            rz = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
                            c_bgr = np.zeros((H, W, 3), dtype=np.uint8)
                            x0, y0 = (W - nw) // 2, (H - nh) // 2
                            c_bgr[y0:y0 + nh, x0:x0 + nw] = rz
                        else:
                            sc = max(W / fw, H / fh)
                            nw, nh = int(fw * sc), int(fh * sc)
                            rz = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
                            x0, y0 = (nw - W) // 2, (nh - H) // 2
                            c_bgr = rz[y0:y0 + H, x0:x0 + W]
                        last_bgr = c_bgr
                    out_bgr = last_bgr
                    ov = render_text_overlay_rgba(W, H, cues, t, bpm, neon_curve, self.images_dir)
                    if ov is not None:
                        ov_np = np.array(ov)
                        alpha = ov_np[:, :, 3:4].astype(np.float32) / 255.0
                        ov_bgr = ov_np[:, :, [2, 1, 0]].astype(np.float32)
                        out_bgr = np.clip(out_bgr.astype(np.float32) * (1.0 - alpha) + ov_bgr * alpha, 0, 255).astype(np.uint8)
                    proc.stdin.write(out_bgr.tobytes())
                    if f_idx % 10 == 0:
                        with self.lock:
                            self.jobs[job_id]["progress"] = int((f_idx + 1) * 100 / total_frames)
                cap.release()
                proc.stdin.close()
                if proc.wait() != 0:
                    raise RuntimeError("FFmpeg render failed")
                shutil.move(str(tmp_vid), str(out_path))
                with self.lock:
                    self.jobs[job_id] = {"status": "done", "progress": 100, "output": str(out_path), "error": None}
            except Exception as e:
                with self.lock:
                    self.jobs[job_id] = {"status": "error", "progress": 0, "output": str(out_path), "error": str(e)}

        threading.Thread(target=worker, daemon=True).start()
        return job_id

    def next_free_comp_name(self, requested: str = "text-fx") -> str:
        comp_dir = self.out_dir.parent / "hf-project" / "compositions"
        comp_dir.mkdir(parents=True, exist_ok=True)
        existing = {p.stem for p in comp_dir.glob("*.html")}
        req = re.sub(r"[^a-z0-9_-]", "-", str(requested or "").strip().lower()).strip("-")
        if not req or req == "text-fx":
            nums = [int(m.group(1)) for name in existing if (m := re.fullmatch(r"text-fx-(\d+)", name))]
            n = (max(nums) + 1) if nums else 1
            while f"text-fx-{n}" in existing:
                n += 1
            return f"text-fx-{n}"
        if req not in existing:
            return req
        m = re.match(r"^(.*?)-(\d+)$", req)
        prefix = m.group(1) if m else req
        nums = [int(mm.group(1)) for name in existing if (mm := re.fullmatch(rf"{re.escape(prefix)}-(\d+)", name))]
        n = max((max(nums) + 1) if nums else 2, 2)
        while f"{prefix}-{n}" in existing:
            n += 1
        return f"{prefix}-{n}"

    def export_hf_text(self, payload: dict) -> dict:
        """Export timed custom Text Effects as a transparent HyperFrames sub-composition (never overwrites existing)."""
        self.save(payload)
        raw_comp = str(payload.get("comp_name", "")).strip()
        orig_id = re.sub(r"[^a-z0-9_-]", "-", raw_comp.lower()).strip("-") or "text-fx"
        comp_id = self.next_free_comp_name(orig_id)
        hf_proj = self.out_dir.parent / "hf-project"
        comp_dir = hf_proj / "compositions"
        fonts_dir = hf_proj / "assets/fonts"
        comp_dir.mkdir(parents=True, exist_ok=True)
        fonts_dir.mkdir(parents=True, exist_ok=True)

        font_faces = []
        used_fonts = {str(c.get("font", "ArchivoBlack")) for c in self.cues} or {"ArchivoBlack"}
        for fk in sorted(used_fonts):
            src = FONTS_MAP.get(fk, FONT_ARCHIVO)
            if src.exists():
                dst = fonts_dir / src.name
                if not dst.exists():
                    dst.write_bytes(src.read_bytes())
                font_faces.append(f"@font-face {{ font-family: '{fk}'; src: url('assets/fonts/{src.name}') format('truetype'); }}")

        # Copy any used overlay images into hf-project/assets/overlays/
        overlays_dir = hf_proj / "assets/overlays"
        overlays_dir.mkdir(parents=True, exist_ok=True)
        for c in self.cues:
            if c.get("kind") == "image" and c.get("image_name"):
                src_im = self.images_dir / str(c["image_name"])
                if src_im.exists():
                    dst_im = overlays_dir / src_im.name
                    if not dst_im.exists():
                        dst_im.write_bytes(src_im.read_bytes())

        W, H = (1920, 1080) if self.aspect == "16:9" else (1080, 1920)
        dur = round(float(self.duration), 3)
        cues_json = json.dumps(self.cues)
        curve_json = json.dumps(self.neon_curve)
        fonts_css = "\n      ".join(font_faces)

        comp_html = f"""<template>
  <style>
    {fonts_css}
    #root {{
      position: relative;
      width: {W}px;
      height: {H}px;
      overflow: hidden;
      background: transparent;
    }}
    #neon-canvas {{
      position: absolute;
      inset: 0;
      width: {W}px;
      height: {H}px;
      display: block;
    }}
  </style>
  <div id="root" data-composition-id="{comp_id}" data-start="0" data-duration="{dur}" data-width="{W}" data-height="{H}">
    <canvas id="neon-canvas" width="{W}" height="{H}"></canvas>
  </div>
  <script>
    (() => {{
      const CUES = {cues_json};
      const CURVE = {curve_json};
      const BPM = {float(self.bpm):.2f};
      const DUR = {dur};
      const W = {W}, H = {H};
      const canvas = document.getElementById("neon-canvas");
      const ctx = canvas.getContext("2d");

      function evalCurve(t) {{
        if (!CURVE || !CURVE.length) return 0.85;
        if (t <= CURVE[0].t) return CURVE[0].v;
        if (t >= CURVE[CURVE.length - 1].t) return CURVE[CURVE.length - 1].v;
        for (let i = 0; i < CURVE.length - 1; i++) {{
          const a = CURVE[i], b = CURVE[i + 1];
          if (t >= a.t && t <= b.t) {{
            const u = (t - a.t) / Math.max(1e-6, b.t - a.t);
            return a.v * (1 - u) + b.v * u;
          }}
        }}
        return CURVE[CURVE.length - 1].v;
      }}

      function neonVal(cue, t) {{
        const m = cue.neon_mode || "curve";
        const dim = Number(cue.dim_floor ?? 0.14);
        if (m === "none" || m === "clean_shadow" || m === "steady") return 1.0;
        if (m === "curve") return dim + (1 - dim) * Math.max(0, Math.min(1, evalCurve(t)));
        const lt = Math.max(0, t - Number(cue.start));
        if (m === "beat") {{
          const bd = 60 / Math.max(40, BPM);
          return dim + (1 - dim) * Math.exp(-4.5 * ((lt % bd) / bd));
        }}
        const hz = Math.max(0.5, Number(cue.flash_hz || 5));
        return dim + (1 - dim) * Math.pow(0.5 * (1 + Math.cos(2 * Math.PI * hz * lt)), 1.4);
      }}

      function catmull(p0, p1, p2, p3, u) {{
        const u2 = u * u, u3 = u2 * u;
        return 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u3);
      }}

      function cuePos(cue, t) {{
        const x0 = Number(cue.x_pct ?? 50), y0 = Number(cue.y_pct ?? 48);
        const mm = cue.motion_mode || "static";
        const st = Number(cue.start || 0), en = Math.max(st + 0.01, Number(cue.end || st + 1));
        const u = Math.max(0, Math.min(1, (t - st) / (en - st)));
        let x = x0, y = y0;
        if ((mm === "path" || mm === "path_drift") && cue.path && cue.path.length) {{
          const pts = [...cue.path].sort((a, b) => Number(a.t) - Number(b.t));
          if (pts.length === 1 || t <= pts[0].t) {{ x = Number(pts[0].x); y = Number(pts[0].y); }}
          else if (t >= pts[pts.length - 1].t) {{ x = Number(pts[pts.length - 1].x); y = Number(pts[pts.length - 1].y); }}
          else {{
            for (let i = 0; i < pts.length - 1; i++) {{
              if (t >= pts[i].t && t <= pts[i + 1].t) {{
                const su = (t - pts[i].t) / Math.max(1e-6, pts[i + 1].t - pts[i].t);
                const p0 = pts[Math.max(0, i - 1)], p1 = pts[i], p2 = pts[i + 1], p3 = pts[Math.min(pts.length - 1, i + 2)];
                x = catmull(Number(p0.x), Number(p1.x), Number(p2.x), Number(p3.x), su);
                y = catmull(Number(p0.y), Number(p1.y), Number(p2.y), Number(p3.y), su);
                break;
              }}
            }}
          }}
        }} else if (mm === "track" || mm === "track_drift") {{
          const x1 = Number(cue.end_x_pct ?? x0), y1 = Number(cue.end_y_pct ?? y0);
          x = x0 + (x1 - x0) * u;
          y = y0 + (y1 - y0) * u;
        }}
        if (mm === "drift" || mm === "track_drift" || mm === "path_drift") {{
          const amp = Number(cue.motion_amp ?? 1.8);
          const lt = Math.max(0, t - st);
          let seed = 0; for (const ch of String(cue.id || "c")) seed += ch.charCodeAt(0);
          seed *= 0.37;
          x += amp * (0.55 * Math.sin(lt * 7.3 + seed) + 0.30 * Math.sin(lt * 13.7 + seed * 2.1) + 0.15 * Math.cos(lt * 23.1 + seed));
          y += amp * (0.50 * Math.cos(lt * 6.1 + seed * 1.4) + 0.32 * Math.sin(lt * 11.9 + seed * 0.7) + 0.18 * Math.sin(lt * 19.3 + seed * 3.0));
        }}
        return [x, y];
      }}

      const IMG_CACHE = {{}};
      for (const c of CUES) {{
        if (c.kind === "image" && c.image_name && !IMG_CACHE[c.image_name]) {{
          const im = new Image();
          im.onload = () => drawAt(state.t);
          im.src = "assets/overlays/" + c.image_name;
          IMG_CACHE[c.image_name] = im;
        }}
      }}

      function cueSize(cue, t) {{
        const base = cue.kind === "image" ? (Number(cue.img_width_pct) || 34) : (Number(cue.font_size) || 90);
        const mm = cue.motion_mode || "static";
        if ((mm === "path" || mm === "path_drift") && cue.path && cue.path.length) {{
          const pts = [...cue.path].sort((a, b) => Number(a.t) - Number(b.t));
          const gs = (p) => (p.s !== undefined && p.s !== null) ? Number(p.s) : base;
          if (pts.length === 1 || t <= pts[0].t) return Math.max(6, gs(pts[0]));
          if (t >= pts[pts.length - 1].t) return Math.max(6, gs(pts[pts.length - 1]));
          for (let i = 0; i < pts.length - 1; i++) {{
            if (t >= pts[i].t && t <= pts[i + 1].t) {{
              const su = (t - pts[i].t) / Math.max(1e-6, pts[i + 1].t - pts[i].t);
              return Math.max(6, gs(pts[i]) + (gs(pts[i + 1]) - gs(pts[i])) * su);
            }}
          }}
        }}
        return base;
      }}

      function evalPts(pts, t, fallback) {{
        if (!pts || !pts.length) return fallback;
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

      function cueNeonCurveVal(cue, t) {{
        if (cue.neon_curve && cue.neon_curve.length >= 2) return evalPts(cue.neon_curve, t, 1.0);
        return evalCurve(t);
      }}

      function opacityVal(cue, t) {{
        if (cue.opacity_curve && cue.opacity_curve.length >= 2) {{
          return Math.max(0, Math.min(1, evalPts(cue.opacity_curve, t, 1.0)));
        }}
        return 1.0;
      }}

      function whiteFlashVal(cue, t) {{
        const m = cue.neon_mode || "curve";
        if (m === "white_curve") return Math.max(0, Math.min(1, cueNeonCurveVal(cue, t)));
        if (m === "white_flash") {{
          const lt = Math.max(0, t - Number(cue.start || 0));
          const hz = Math.max(0.5, Number(cue.flash_hz || 5));
          return Math.pow(0.5 * (1 + Math.cos(2 * Math.PI * hz * lt)), 1.4);
        }}
        return 0;
      }}

      function resolveSegFx(cue, t) {{
        const sfx = cue.seg_fx;
        if (!sfx) return {{ fx: null, u: 0 }};
        const kfs = (cue.path && cue.path.length >= 2) ? [...cue.path].sort((a, b) => Number(a.t) - Number(b.t)) : [];
        const segs = [];
        if (kfs.length >= 2) {{
          for (let i = 0; i < kfs.length - 1; i++) segs.push([i, Number(kfs[i].t), Number(kfs[i + 1].t)]);
          const lastT = Number(kfs[kfs.length - 1].t);
          if (Number(cue.end) > lastT + 0.05) segs.push([kfs.length - 1, lastT, Number(cue.end)]);
        }} else {{
          segs.push([0, Number(cue.start || 0), Number(cue.end || DUR)]);
        }}
        for (const [idx, t0, t1] of segs) {{
          if (t >= t0 - 1e-4 && t <= t1 + 1e-4) {{
            const f = sfx[String(idx)];
            if (f) return {{ fx: f, u: Math.max(0, Math.min(1, (t - t0) / Math.max(1e-5, t1 - t0))) }};
            return {{ fx: null, u: 0 }};
          }}
        }}
        return {{ fx: null, u: 0 }};
      }}

      function hash01(a, b, s) {{
        let h = (a * 374761393 + b * 668265263 + s * 1442695041) | 0;
        h = Math.imul(h ^ (h >>> 13), 1274126177);
        return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
      }}

      const disCanvas = document.createElement("canvas");
      const disCtx = disCanvas.getContext("2d", {{ willReadFrequently: true }});

      function drawDisintegrated(tCtx, srcCan, cx, cy, curRot, p, style, dir, seedStr) {{
        const bw = srcCan.width, bh = srcCan.height;
        if (bw < 2 || bh < 2) return;
        let seed = 17;
        for (let i = 0; i < seedStr.length; i++) seed = (seed * 31 + seedStr.charCodeAt(i)) | 0;
        tCtx.save();
        tCtx.translate(cx, cy);
        if (Math.abs(curRot) > 0.05) tCtx.rotate((curRot * Math.PI) / 180);
        if (style === "glitch") {{
          const sh = Math.max(3, Math.round(bh / 34));
          for (let y = 0; y < bh; y += sh) {{
            const r1 = hash01(y, 1, seed), r2 = hash01(y, 2, seed);
            const lp = Math.max(0, Math.min(1, (p * 1.35 - r1 * 0.35)));
            if (lp >= 0.99) continue;
            const sign = r2 > 0.5 ? 1 : -1;
            const dx = sign * lp * lp * bw * (0.45 + r1 * 0.95);
            const dy = (r2 - 0.5) * lp * 14;
            tCtx.globalAlpha = Math.max(0, 1 - lp);
            tCtx.drawImage(srcCan, 0, y, bw, sh, -bw / 2 + dx, -bh / 2 + y + dy, bw, sh);
          }}
        }} else if (style === "shatter") {{
          const step = Math.max(8, Math.round(Math.max(bw, bh) / 24));
          const maxD = Math.max(bw, bh);
          for (let y = 0; y < bh; y += step) {{
            for (let x = 0; x < bw; x += step) {{
              const r1 = hash01(x, y, seed), r2 = hash01(x + 7, y + 13, seed);
              const vx = (x + step / 2 - bw / 2) / Math.max(1, bw / 2) + (r1 - 0.5) * 0.9;
              const vy = (y + step / 2 - bh / 2) / Math.max(1, bh / 2) + (r2 - 0.5) * 0.9;
              const dist = p * maxD * (0.35 + r1 * 0.75);
              const ox = (x - bw / 2) + vx * dist;
              const oy = (y - bh / 2) + vy * dist + 0.55 * bh * p * p * (0.5 + r2);
              const alpha = Math.max(0, 1 - Math.pow(p, 1.35) * (0.85 + r2 * 0.4));
              if (alpha <= 0.02) continue;
              tCtx.save();
              tCtx.globalAlpha = alpha;
              tCtx.translate(ox + step / 2, oy + step / 2);
              tCtx.rotate((r2 - 0.5) * 7 * p);
              tCtx.drawImage(srcCan, x, y, step, step, -step / 2, -step / 2, step, step);
              tCtx.restore();
            }}
          }}
        }} else {{
          // Thanos Ash / Ember Dust
          const step = Math.max(4, Math.round(Math.max(bw, bh) / 46));
          const imgData = disCtx.getImageData(0, 0, bw, bh).data;
          const maxD = Math.max(bw, bh);
          for (let y = 0; y < bh; y += step) {{
            for (let x = 0; x < bw; x += step) {{
              const pi = ((Math.min(bh - 1, y + (step >> 1)) * bw) + Math.min(bw - 1, x + (step >> 1))) * 4;
              const a0 = imgData[pi + 3];
              if (a0 < 22) continue;
              const r1 = hash01(x, y, seed), r2 = hash01(x + 19, y + 5, seed);
              let coord = x / Math.max(1, bw);
              if (dir === "left") coord = 1 - coord;
              else if (dir === "up") coord = 1 - y / Math.max(1, bh);
              else if (dir === "explode") coord = Math.hypot((x - bw / 2) / (bw / 2), (y - bh / 2) / (bh / 2)) * 0.7;
              const lp = (p * 1.48 - (coord * 0.62 + r1 * 0.38)) / 0.46;
              if (lp >= 1) continue;
              if (lp <= 0) {{
                tCtx.globalAlpha = a0 / 255;
                tCtx.fillStyle = `rgb(${{imgData[pi]}},${{imgData[pi + 1]}},${{imgData[pi + 2]}})`;
                tCtx.fillRect(x - bw / 2, y - bh / 2, step + 0.5, step + 0.5);
              }} else {{
                const d = lp * lp * maxD * (0.45 + r2 * 0.75);
                let dx = 0, dy = 0;
                if (dir === "left") {{ dx = -d; dy = (r1 - 0.5) * d * 0.45 - lp * 18; }}
                else if (dir === "up") {{ dy = -d; dx = (r1 - 0.5) * d * 0.55; }}
                else if (dir === "explode") {{
                  const ang = Math.atan2(y - bh / 2, x - bw / 2) + (r1 - 0.5) * 0.7;
                  dx = Math.cos(ang) * d; dy = Math.sin(ang) * d;
                }} else {{ dx = d; dy = (r1 - 0.5) * d * 0.45 - lp * 18; }}
                const sz = Math.max(1.5, step * (1 - lp * 0.6));
                const ember = lp < 0.28 ? (1 - lp / 0.28) : 0;
                const rr = Math.min(255, Math.round(imgData[pi] * (1 - ember) + 255 * ember));
                const gg = Math.min(255, Math.round(imgData[pi + 1] * (1 - ember) + 185 * ember));
                const bb = Math.min(255, Math.round(imgData[pi + 2] * (1 - ember) + 65 * ember));
                tCtx.globalAlpha = (a0 / 255) * Math.max(0, 1 - lp);
                tCtx.fillStyle = `rgb(${{rr}},${{gg}},${{bb}})`;
                tCtx.fillRect(x - bw / 2 + dx, y - bh / 2 + dy, sz, sz);
              }}
            }}
          }}
        }}
        tCtx.restore();
      }}

      function cueRot(cue, t) {{
        const base = Number(cue.rotation || 0);
        const mm = cue.motion_mode || "static";
        if ((mm === "path" || mm === "path_drift") && cue.path && cue.path.length) {{
          const pts = [...cue.path].sort((a, b) => Number(a.t) - Number(b.t));
          const gr = (p) => (p.r !== undefined && p.r !== null) ? Number(p.r) : base;
          if (pts.length === 1 || t <= pts[0].t) return gr(pts[0]);
          if (t >= pts[pts.length - 1].t) return gr(pts[pts.length - 1]);
          for (let i = 0; i < pts.length - 1; i++) {{
            if (t >= pts[i].t && t <= pts[i + 1].t) {{
              const su = (t - pts[i].t) / Math.max(1e-6, pts[i + 1].t - pts[i].t);
              return gr(pts[i]) + (gr(pts[i + 1]) - gr(pts[i])) * su;
            }}
          }}
        }}
        return base;
      }}

      const wfCanvas = document.createElement("canvas");
      const wfCtx = wfCanvas.getContext("2d");

      function cueZ(cue, t) {{
        const base = Number(cue.z_index || 0);
        const mm = cue.motion_mode || "static";
        if ((mm === "path" || mm === "path_drift") && cue.path && cue.path.length) {{
          const pts = [...cue.path].sort((a, b) => Number(a.t) - Number(b.t));
          const gz = (p) => (p.z !== undefined && p.z !== null) ? Number(p.z) : base;
          if (pts.length === 1 || t <= pts[0].t) return gz(pts[0]);
          if (t >= pts[pts.length - 1].t) return gz(pts[pts.length - 1]);
          for (let i = 0; i < pts.length - 1; i++) {{
            if (t >= pts[i].t && t <= pts[i + 1].t) {{
              const su = (t - pts[i].t) / Math.max(1e-6, pts[i + 1].t - pts[i].t);
              return gz(pts[i]) + (gz(pts[i + 1]) - gz(pts[i])) * su;
            }}
          }}
        }}
        return base;
      }}

      function drawAt(t) {{
        ctx.clearRect(0, 0, W, H);
        const refW = H >= W ? 1080 : 1920;
        const ordered = CUES.map((c, idx) => ({{ c, idx, z: cueZ(c, t) }}))
          .sort((a, b) => (a.z - b.z) || (a.idx - b.idx));
        for (const {{ c: cue }} of ordered) {{
          if (t < cue.start || t > cue.end) continue;
          const segInfo = resolveSegFx(cue, t);
          const sfx = segInfo.fx || {{}};
          const intensity = (cue.neon_curve && cue.neon_curve.length >= 2 && (cue.neon_mode === "curve" || sfx.glow))
            ? Math.max(Number(cue.dim_floor ?? 0.14), cueNeonCurveVal(cue, t))
            : neonVal(cue, t);
          let opMult = opacityVal(cue, t);
          if (sfx.fade === "in") opMult *= segInfo.u;
          else if (sfx.fade === "out") opMult *= (1 - segInfo.u);
          let wf = whiteFlashVal(cue, t);
          if (sfx.flash) {{
            if (cue.flash_curve && cue.flash_curve.length >= 2) {{
              wf = Math.max(wf, Math.max(0, Math.min(1, evalPts(cue.flash_curve, t, 0))));
            }} else {{
              const lt = Math.max(0, t - Number(cue.start || 0));
              const hz = Math.max(0.5, Number(cue.flash_hz || 5));
              wf = Math.max(wf, Math.pow(0.5 * (1 + Math.cos(2 * Math.PI * hz * lt)), 1.4));
            }}
          }}
          let disP = 0, disStyle = sfx.disint_style || "ash", disDir = sfx.disint_dir || "right";
          if (sfx.disint) {{
            if (sfx.disint_mode === "reverse") disP = Math.max(0, Math.min(1, 1 - segInfo.u));
            else if (sfx.disint_mode === "wave") disP = Math.max(0, Math.min(1, evalPts(cue.disint_curve, t, 0)));
            else disP = Math.max(0, Math.min(1, Math.pow(segInfo.u, 1.1)));
          }} else if (cue.disint_curve && cue.disint_curve.length >= 2) {{
            disP = Math.max(0, Math.min(1, evalPts(cue.disint_curve, t, 0)));
          }}
          const m = cue.neon_mode || "curve";
          const isNeon = (m === "curve" || m === "flash" || m === "beat" || m === "steady") || Boolean(sfx.glow);
          const col = cue.color || "#00F0FF";
          const [xp, yp] = cuePos(cue, t);
          const curSz = cueSize(cue, t);
          const curRot = cueRot(cue, t);
          const cx = (xp / 100) * W, cy = (yp / 100) * H;

          if (cue.kind === "image" && cue.image_name) {{
            const im = IMG_CACHE[cue.image_name];
            if (!im || !im.complete || !im.naturalWidth) continue;
            const dw = (curSz / 100) * W;
            const dh = dw * (im.naturalHeight / Math.max(1, im.naturalWidth));
            const lblRaw = String(cue.label_text || "").trim();
            const lblLines = lblRaw ? lblRaw.replace(/\\\\n/g, "\\n").split("\\n") : [];
            const baseW = Number(cue.img_width_pct || 34);
            const lblScale = curSz / Math.max(8, baseW);
            const lblSize = Math.max(14, Math.round((Number(cue.label_size || 42) * lblScale) * (W / refW)));
            const lblLh = lblSize * 1.12;
            const lblExtraH = lblLines.length ? (lblLines.length * lblLh + 22) : 0;
            const useDis = disP > 0.005;
            const pad = 44;
            const tCtx = useDis ? disCtx : ctx;
            const tx = useDis ? Math.round(Math.max(dw, lblSize * 8) / 2 + pad) : cx;
            const ty = useDis ? Math.round(dh / 2 + lblExtraH + pad) : cy;
            if (useDis) {{
              const bw = Math.max(4, Math.round(Math.max(dw, lblSize * 8) + pad * 2));
              const bh = Math.max(4, Math.round(dh + lblExtraH * 2 + pad * 2));
              if (disCanvas.width !== bw || disCanvas.height !== bh) {{ disCanvas.width = bw; disCanvas.height = bh; }}
              disCtx.clearRect(0, 0, bw, bh);
            }}
            tCtx.save();
            tCtx.translate(tx, ty);
            if (!useDis) tCtx.rotate((curRot * Math.PI) / 180);
            tCtx.globalAlpha = (isNeon ? intensity : 1.0) * opMult;
            if (isNeon) {{ tCtx.shadowColor = col; tCtx.shadowBlur = 28 * intensity; }}
            else if (wf > 0.02) {{ tCtx.shadowColor = "#FFFFFF"; tCtx.shadowBlur = 26 * wf; }}
            else if (m === "clean_shadow") {{ tCtx.shadowColor = "rgba(0,0,0,0.85)"; tCtx.shadowBlur = 18; tCtx.shadowOffsetY = 6; }}
            tCtx.drawImage(im, -dw / 2, -dh / 2, dw, dh);
            if (wf > 0.02) {{
              const iw = Math.max(2, Math.round(dw)), ih = Math.max(2, Math.round(dh));
              if (wfCanvas.width !== iw || wfCanvas.height !== ih) {{ wfCanvas.width = iw; wfCanvas.height = ih; }}
              wfCtx.clearRect(0, 0, iw, ih);
              wfCtx.globalCompositeOperation = "source-over";
              wfCtx.drawImage(im, 0, 0, iw, ih);
              wfCtx.globalCompositeOperation = "source-in";
              wfCtx.fillStyle = "#FFFFFF";
              wfCtx.fillRect(0, 0, iw, ih);
              wfCtx.globalCompositeOperation = "source-over";
              tCtx.shadowBlur = 0;
              tCtx.globalAlpha = ((isNeon ? intensity : 1.0) * opMult) * Math.min(0.92, wf * 0.92);
              tCtx.drawImage(wfCanvas, -dw / 2, -dh / 2, dw, dh);
            }}
            if (lblLines.length) {{
              tCtx.font = `800 ${{lblSize}}px ${{cue.font || "ArchivoBlack"}}, Impact, sans-serif`;
              tCtx.textAlign = "center"; tCtx.textBaseline = "middle";
              const isAbove = (cue.label_pos || "above") === "above";
              const startY = isAbove
                ? (-dh / 2 - 14 - (lblLines.length - 0.5) * lblLh)
                : (dh / 2 + 14 + 0.5 * lblLh);
              tCtx.globalAlpha = (isNeon ? intensity : 1.0) * opMult;
              for (let li = 0; li < lblLines.length; li++) {{
                const ly = startY + li * lblLh;
                tCtx.shadowColor = isNeon ? col : "rgba(0,0,0,0.92)";
                tCtx.shadowBlur = isNeon ? 24 * intensity : 10;
                tCtx.lineWidth = Math.max(3, lblSize * 0.1);
                tCtx.strokeStyle = isNeon ? col : "#141312";
                tCtx.strokeText(lblLines[li], 0, ly);
                tCtx.fillStyle = wf > 0.25 ? "#FFFFFF" : (cue.color || "#FFFFFF");
                tCtx.fillText(lblLines[li], 0, ly);
              }}
            }}
            tCtx.restore();
            if (useDis) drawDisintegrated(ctx, disCanvas, cx, cy, curRot, disP, disStyle, disDir, String(cue.id || "img"));
            continue;
          }}
          if (!String(cue.text || "").trim()) continue;
          const raw = String(cue.text).replace(/\\\\n/g, "\\n");
          const txt = cue.uppercase ? raw.toUpperCase() : raw;
          const fSize = Math.round(curSz * (W / refW));
          const fFam = cue.font || "ArchivoBlack";
          ctx.font = `800 ${{fSize}}px ${{fFam}}, Impact, sans-serif`;
          const maxW = W * (H >= W ? 0.72 : 0.82);
          const lines = [];
          let maxLineW = 40;
          for (const rl of txt.split("\\n")) {{
            const words = rl.split(/\\s+/).filter(Boolean);
            if (!words.length) {{ lines.push(""); continue; }}
            let cur = words[0];
            for (let i = 1; i < words.length; i++) {{
              const test = cur + " " + words[i];
              if (ctx.measureText(test).width <= maxW) cur = test;
              else {{ lines.push(cur); cur = words[i]; }}
            }}
            lines.push(cur);
          }}
          for (const ln of lines) maxLineW = Math.max(maxLineW, ctx.measureText(ln).width);
          const lh = fSize * 1.12;
          const boxH = lines.length * lh;
          const useDis = disP > 0.005;
          const pad = 48;
          const tCtx = useDis ? disCtx : ctx;
          const tx = useDis ? Math.round(maxLineW / 2 + pad) : cx;
          const ty = useDis ? Math.round(boxH / 2 + pad) : cy;
          if (useDis) {{
            const bw = Math.max(4, Math.round(maxLineW + pad * 2)), bh = Math.max(4, Math.round(boxH + pad * 2));
            if (disCanvas.width !== bw || disCanvas.height !== bh) {{ disCanvas.width = bw; disCanvas.height = bh; }}
            disCtx.clearRect(0, 0, bw, bh);
          }}
          tCtx.save();
          if (!useDis && Math.abs(curRot) > 0.05) {{
            tCtx.translate(cx, cy);
            tCtx.rotate((curRot * Math.PI) / 180);
            tCtx.translate(-cx, -cy);
          }}
          tCtx.font = `800 ${{fSize}}px ${{fFam}}, Impact, sans-serif`;
          tCtx.textAlign = "center";
          tCtx.textBaseline = "middle";
          const y0 = ty - ((lines.length - 1) * lh) / 2;
          const isWf = (m === "white_curve" || m === "white_flash") || Boolean(sfx.flash);
          const dimF = Number(cue.dim_floor ?? 0.14);
          tCtx.globalAlpha = (isNeon ? intensity : (isWf ? (dimF + (1 - dimF) * wf) : 1.0)) * opMult;
          for (let i = 0; i < lines.length; i++) {{
            const y = y0 + i * lh;
            if (isNeon) {{
              tCtx.shadowColor = col; tCtx.shadowBlur = 32 * intensity;
              tCtx.lineWidth = Math.max(2, fSize * 0.08); tCtx.strokeStyle = col;
              tCtx.strokeText(lines[i], tx, y);
              tCtx.shadowBlur = 12 * intensity; tCtx.fillStyle = "#FFFFFF";
              tCtx.fillText(lines[i], tx, y);
            }} else if (m === "clean_shadow") {{
              tCtx.shadowColor = "rgba(0,0,0,0.92)"; tCtx.shadowBlur = 18; tCtx.shadowOffsetY = 6;
              tCtx.fillStyle = col; tCtx.fillText(lines[i], tx, y);
            }} else {{
              tCtx.shadowColor = "rgba(0,0,0,0.9)"; tCtx.shadowBlur = 10;
              tCtx.lineWidth = Math.max(3, fSize * 0.09); tCtx.strokeStyle = "#141312";
              tCtx.strokeText(lines[i], tx, y);
              tCtx.fillStyle = col; tCtx.fillText(lines[i], tx, y);
            }}
            if (isWf && wf > 0.02) {{
              tCtx.save();
              tCtx.globalAlpha = Math.min(1, wf) * opMult;
              tCtx.shadowColor = "#FFFFFF"; tCtx.shadowBlur = 44 * wf;
              tCtx.lineWidth = Math.max(3, fSize * 0.09); tCtx.strokeStyle = "#FFFFFF";
              tCtx.strokeText(lines[i], tx, y);
              tCtx.shadowBlur = 18 * wf; tCtx.fillStyle = "#FFFFFF";
              tCtx.fillText(lines[i], tx, y);
              tCtx.restore();
            }}
          }}
          tCtx.restore();
          if (useDis) drawDisintegrated(ctx, disCanvas, cx, cy, curRot, disP, disStyle, disDir, String(cue.id || "txt"));
        }}
      }}

      const state = {{ t: 0 }};
      const tl = gsap.timeline({{ paused: true }});
      tl.to(state, {{ t: DUR, duration: DUR, ease: "none", onUpdate: () => drawAt(state.t) }}, 0);
      drawAt(0);
      window.__timelines = window.__timelines || {{}};
      window.__timelines["{comp_id}"] = tl;
    }})();
  </script>
</template>
"""
        out_file = comp_dir / f"{comp_id}.html"
        out_file.write_text(comp_html, encoding="utf-8")
        return {
            "ok": True,
            "file": str(out_file),
            "comp_id": comp_id,
            "renamed_from": orig_id if comp_id != orig_id else None,
            "next_comp_name": self.next_free_comp_name("text-fx"),
            "mount_tag": f'<div id="{comp_id}-layer" class="clip" data-start="0" data-duration="{dur}" data-track-index="2" data-track-kind="graphics" data-composition-id="{comp_id}" data-composition-src="compositions/{comp_id}.html" style="position:absolute;inset:0;z-index:25;pointer-events:none;"></div>',
        }

    def start_export_text_alpha(self, payload: dict) -> str:
        """Render transparent text-only WebM (VP9 + alpha) for drag-and-drop into HyperFrames."""
        self.save(payload)
        job_id = uuid.uuid4().hex[:8]
        out_path = self.out_dir / "neon-text-alpha.webm"
        hf_copy = self.out_dir.parent / "hf-project/assets/neon-text-alpha.webm"
        with self.lock:
            self.jobs[job_id] = {"status": "running", "progress": 0, "output": str(out_path), "error": None}

        W, H = (1920, 1080) if self.aspect == "16:9" else (1080, 1920)
        FPS = 30
        dur = self.duration
        bpm = self.bpm
        cues = list(self.cues)
        neon_curve = list(self.neon_curve)

        def worker():
            try:
                total_frames = max(1, int(round(dur * FPS)))
                tmp_vid = self.tmp_dir / f"alpha_{job_id}.webm"
                ff_cmd = [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "rawvideo", "-vcodec", "rawvideo",
                    "-s", f"{W}x{H}", "-pix_fmt", "rgba", "-r", str(FPS),
                    "-i", "-",
                    "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-crf", "24", "-b:v", "0",
                    "-deadline", "realtime", "-cpu-used", "6", "-auto-alt-ref", "0",
                    str(tmp_vid),
                ]
                proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
                empty_bytes = np.zeros((H, W, 4), dtype=np.uint8).tobytes()
                for f_idx in range(total_frames):
                    t = f_idx / float(FPS)
                    ov = render_text_overlay_rgba(W, H, cues, t, bpm, neon_curve, self.images_dir)
                    proc.stdin.write(ov.tobytes() if ov is not None else empty_bytes)
                    if f_idx % 10 == 0:
                        with self.lock:
                            self.jobs[job_id]["progress"] = int((f_idx + 1) * 100 / total_frames)
                proc.stdin.close()
                if proc.wait() != 0:
                    raise RuntimeError("Alpha WebM render failed")
                shutil.move(str(tmp_vid), str(out_path))
                if hf_copy.parent.exists():
                    hf_copy.write_bytes(out_path.read_bytes())
                with self.lock:
                    self.jobs[job_id] = {"status": "done", "progress": 100, "output": str(out_path), "error": None}
            except Exception as e:
                with self.lock:
                    self.jobs[job_id] = {"status": "error", "progress": 0, "output": str(out_path), "error": str(e)}

        threading.Thread(target=worker, daemon=True).start()
        return job_id


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Rhythmic Video &amp; Neon Text Studio</title>
<style>
  @font-face { font-family: 'ArchivoBlack'; src: url('/font/ArchivoBlack') format('truetype'); }
  @font-face { font-family: 'SpaceGrotesk'; src: url('/font/SpaceGrotesk') format('truetype'); }
  @font-face { font-family: 'JetBrainsMono'; src: url('/font/JetBrainsMono') format('truetype'); }
  @font-face { font-family: 'Inter'; src: url('/font/Inter') format('truetype'); }
  @font-face { font-family: 'PermanentMarker'; src: url('/font/PermanentMarker') format('truetype'); }
  @font-face { font-family: 'SpecialElite'; src: url('/font/SpecialElite') format('truetype'); }
  @font-face { font-family: 'DMSerifDisplay'; src: url('/font/DMSerifDisplay') format('truetype'); }
  @font-face { font-family: 'YoungSerif'; src: url('/font/YoungSerif') format('truetype'); }
  @font-face { font-family: 'Bricolage'; src: url('/font/Bricolage') format('truetype'); }
  @font-face { font-family: 'Caveat'; src: url('/font/Caveat') format('truetype'); }
  :root {
    --bg:#0b0d14; --panel:#131826; --panel2:#0e121e; --border:#252e45;
    --text:#f1f5f9; --muted:#94a3b8; --cyan:#00f0ff; --pink:#ff2d95; --yellow:#f4eb76;
  }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--text); font-family:Inter,system-ui,sans-serif; height:100vh; display:flex; flex-direction:column; overflow:hidden; }
  header { display:flex; align-items:center; justify-content:space-between; padding:10px 18px; background:var(--panel); border-bottom:1px solid var(--border); gap:12px; }
  header h1 { font-size:15px; display:flex; align-items:center; gap:10px; letter-spacing:0.03em; }
  header h1 .tag { font-size:11px; color:var(--pink); background:rgba(255,45,149,0.14); border:1px solid rgba(255,45,149,0.4); padding:2px 8px; border-radius:99px; }
  .aspect-grp { display:inline-flex; background:#090c14; border:1px solid var(--border); border-radius:8px; padding:2px; gap:2px; }
  .aspect-grp button { border:none; background:transparent; color:var(--muted); padding:5px 11px; border-radius:6px; font-size:12px; font-weight:700; cursor:pointer; }
  .aspect-grp button.active { background:var(--cyan); color:#081018; }
  .top-right { display:flex; align-items:center; gap:10px; }
  button { background:#1e293b; color:#fff; border:1px solid #334155; padding:6px 12px; border-radius:7px; font-size:12.5px; font-weight:600; cursor:pointer; }
  button:hover { border-color:var(--cyan); }
  button.primary { background:var(--cyan); color:#081018; border-color:var(--cyan); }
  button.pink { background:rgba(255,45,149,0.16); border-color:var(--pink); color:#ff85c0; }
  button.danger { background:rgba(239,68,68,0.16); border-color:#ef4444; color:#fca5a5; }
  .main { flex:1; display:grid; grid-template-columns: 380px 1fr; min-height:0; }
  .left-col { background:#07090f; border-right:1px solid var(--border); display:flex; flex-direction:column; align-items:center; justify-content:center; padding:14px; gap:10px; }
  .stage { position:relative; width:306px; height:544px; background:#000; border-radius:14px; overflow:hidden; border:2px solid #26314a; box-shadow:0 20px 50px rgba(0,0,0,0.65); transition:width 0.15s, height 0.15s; }
  .stage.landscape { width:352px; height:198px; }
  .stage video { position:absolute; inset:0; width:100%; height:100%; object-fit:contain; }
  .stage canvas { position:absolute; inset:0; width:100%; height:100%; cursor:grab; touch-action:none; }
  .stage canvas.dragging { cursor:grabbing; }
  .safe-guide { position:absolute; inset:0; pointer-events:none; display:none; }
  .safe-guide.on { display:block; }
  .safe-box { position:absolute; left:11.1%; right:15.3%; top:11.7%; bottom:22.6%; border:1.5px dashed rgba(244,235,118,0.8); }
  .safe-lbl { position:absolute; left:12%; top:12.5%; font-size:9px; color:var(--yellow); background:rgba(0,0,0,0.65); padding:2px 5px; border-radius:3px; }
  .transport { display:flex; gap:8px; align-items:center; justify-content:space-between; width:340px; }
  .tc { font-family:ui-monospace,monospace; font-size:12.5px; color:var(--cyan); }
  .right-col { display:flex; flex-direction:column; gap:10px; padding:12px 16px; overflow-y:auto; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:12px 14px; }
  .card-head { display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap; margin-bottom:8px; }
  .card-title { font-size:12.5px; font-weight:700; letter-spacing:0.04em; text-transform:uppercase; color:#cbd5e1; }
  .slip-wrap { position:relative; width:100%; height:62px; background:#080b12; border:1px solid #26314a; border-radius:8px; overflow:hidden; cursor:grab; }
  .wave-wrap { position:relative; width:100%; height:175px; background:#080b12; border:1px solid #26314a; border-radius:8px; overflow:hidden; cursor:crosshair; }
  canvas.fill { width:100%; height:100%; display:block; }
  .inline { display:flex; align-items:center; gap:6px; flex-wrap:wrap; font-size:12px; color:var(--muted); }
  input[type="number"], input[type="text"], select { background:#090d16; color:#fff; border:1px solid #2b3650; border-radius:6px; padding:5px 8px; font-size:12.5px; }
  .chips { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:8px; }
  .chip { padding:5px 10px; border-radius:999px; background:#1b1e26; border:1px solid #2e3445; font-size:11.5px; cursor:pointer; color:#eef1f7; }
  .chip.active { border-color:var(--cyan); background:rgba(0,240,255,0.14); color:var(--cyan); }
  .grid3 { display:grid; grid-template-columns:repeat(3,1fr); gap:10px; }
  .field { display:flex; flex-direction:column; gap:4px; font-size:11.5px; color:var(--muted); font-weight:600; }
  .swatches { display:flex; gap:6px; align-items:center; margin-top:2px; }
  .swatch { width:20px; height:20px; border-radius:50%; border:2px solid transparent; cursor:pointer; }
  .swatch.active { border-color:#fff; transform:scale(1.15); }
  .status { font-size:12px; color:var(--yellow); font-family:ui-monospace,monospace; }
</style>
</head>
<body>
<header>
  <h1>RHYTHMIC VIDEO &amp; NEON TEXT STUDIO <span class="tag">DEDICATED VIDEO HOST</span></h1>
  <div class="aspect-grp">
    <button id="btnAsp916" class="active" onclick="setAspect('9:16')">9:16 Vertical</button>
    <button id="btnAsp169" onclick="setAspect('16:9')">16:9 Horizontal</button>
  </div>
  <div class="top-right">
    <span id="status" class="status">Ready</span>
    <button onclick="saveState()">Save</button>
    <input id="compName" type="text" value="" placeholder="auto" title="HyperFrames composition name (auto-numbered, never overwrites)" style="width:112px;font-size:12px;" />
    <button class="pink" onclick="exportHfText()" title="Instant transparent HyperFrames sub-composition">Export → HyperFrames</button>
    <button onclick="exportTextAlpha()" title="Transparent alpha WebM overlay video">Alpha WebM</button>
    <button class="primary" onclick="exportMp4()">Export MP4</button>
  </div>
</header>

<div class="main">
  <div class="left-col">
    <div id="stage" class="stage">
      <video id="vid" muted playsinline preload="auto"></video>
      <canvas id="ovCanvas" width="540" height="960"></canvas>
      <div id="safeGuide" class="safe-guide on">
        <div class="safe-box"></div>
        <div class="safe-lbl">IG REELS SAFE ZONE</div>
      </div>
    </div>
    <div class="transport">
      <button id="playBtn" class="primary" onclick="togglePlay()">▶ Play</button>
      <span id="tc" class="tc">0.00s / 31.00s</span>
      <div style="display:flex;gap:6px;">
        <button onclick="toggleSafe()">Safe Zone</button>
        <select id="fitMode" onchange="applyFit()">
          <option value="contain" selected>Contain (Black Bars)</option>
          <option value="cover">Cover (Fill 9:16)</option>
        </select>
      </div>
    </div>
  </div>

  <div class="right-col">
    <!-- 1. Video Asset + Slip & Slide Track -->
    <div class="card">
      <div class="card-head">
        <span class="card-title">1. Video Asset &amp; Slip-and-Slide Sync (<span id="vidName" style="color:var(--cyan)">none</span>)</span>
        <div class="inline">
          <input type="file" id="fileVid" accept="video/*" style="display:none;" onchange="uploadVideo(event)" />
          <button class="primary" id="btnUpVid" onclick="document.getElementById('fileVid').click()">⬆ Upload Video Asset</button>
          <button onclick="nudgeVideo(-1)">-1s</button>
          <button onclick="nudgeVideo(-0.1)">-0.1</button>
          <input type="number" id="numVStart" step="0.1" style="width:68px;text-align:center;" oninput="setVideoStart(parseFloat(this.value)||0)" />
          <button onclick="nudgeVideo(0.1)">+0.1</button>
          <button onclick="nudgeVideo(1)">+1s</button>
          <span id="slipReadout" style="color:var(--cyan);font-family:ui-monospace,monospace;">00:00.00</span>
        </div>
      </div>
      <div id="slipWrap" class="slip-wrap">
        <canvas id="slipCanvas" class="fill"></canvas>
      </div>
    </div>

    <!-- 2. Waveform Automation Curve (Neon Brightness & Transparency) -->
    <div class="card">
      <div class="card-head">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <span class="card-title" id="waveCardTitle">2. Wave over Waveform</span>
          <select id="waveScopeSel" onchange="setWaveScope(this.value)" title="Choose whether Section 2 focuses on the Whole Cue (Base Look), the Selected Keyframe Segment, or the Full Timeline" style="font-size:11px;padding:3px 7px;border-color:#00f0ff;color:#00f0ff;background:#0b1322;font-weight:700;">
            <option value="cue">🎯 Whole Cue (Base Look)</option>
            <option value="segment">✂️ Selected Segment</option>
            <option value="full">🌐 Full Timeline</option>
          </select>
          <div id="waveModeTabs" class="aspect-grp"></div>
          <button id="btnWaveSelect" onclick="toggleWaveSelectTool()" title="Drag across the waveform to select a time range (or Shift+Drag anytime)" style="border-color:#facc15;color:#fde047;">⬚ Select Range</button>
          <span id="waveRangeBadge" style="display:none;align-items:center;gap:6px;background:rgba(250,204,21,0.16);border:1px solid #facc15;border-radius:99px;padding:2px 8px;font-size:11px;color:#fde047;font-family:ui-monospace,monospace;">
            <span id="waveRangeTxt">0.00s → 1.00s</span>
            <button onclick="clearWaveRange()" style="padding:0 5px;font-size:10px;border:none;background:transparent;color:#fff;cursor:pointer;" title="Clear selected range">✕</button>
          </span>
          <span id="waveTargetLbl" style="font-size:11px;color:#94a3b8;">Click to Add · Drag Up/Down · Double-Click to Delete</span>
        </div>
        <div class="inline">
          <button class="pink" onclick="applyCurvePreset('strobe')">Strobe</button>
          <button class="pink" onclick="applyCurvePreset('wave')">Wave</button>
          <button class="pink" onclick="applyCurvePreset('ramp')">Ramp</button>
          <button class="pink" onclick="applyCurvePreset('drop')">Drop</button>
          <button class="pink" onclick="applyCurvePreset('flat')">Full 100%</button>
          <button class="pink" onclick="applyCurvePreset('zero')">Zero 0%</button>
          <span style="display:inline-flex;align-items:center;gap:6px;background:#090d16;border:1px solid rgba(255,45,149,0.45);padding:3px 9px;border-radius:99px;color:#ff85c0;">
            <b>Freq:</b>
            <input type="range" id="freqDial" min="0.5" max="20" step="0.5" value="5" style="width:92px;accent-color:#ff2d95;" oninput="onFreqDial(this.value)" />
            <span id="freqReadout" style="font-family:ui-monospace,monospace;min-width:46px;color:#fff;">5.0 Hz</span>
          </span>
          <span>Aud Start:<input type="number" id="aStart" step="0.1" style="width:64px;" onchange="applyAudioRange()" /></span>
          <span>Dur:<input type="number" id="aDur" step="0.5" style="width:58px;" onchange="applyAudioRange()" /></span>
          <span>BPM:<input type="number" id="aBpm" step="0.5" style="width:58px;" onchange="STATE.bpm=parseFloat(this.value)||155;drawWave();" /></span>
        </div>
      </div>
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
        <span style="font-size:11px;color:var(--cyan);font-weight:700;min-width:68px;">PLAYHEAD</span>
        <input type="range" id="playheadScrub" min="0" max="31" step="0.01" value="0" style="flex:1;accent-color:#00f0ff;height:14px;cursor:ew-resize;" oninput="seekTo(parseFloat(this.value)||0)" />
        <span style="font-size:10.5px;color:#94a3b8;white-space:nowrap;">Swipe ⇄ / Shift+Scroll</span>
        <span id="scrubTc" style="font-family:ui-monospace,monospace;font-size:11.5px;color:#fff;min-width:52px;text-align:right;">0.00s</span>
      </div>
      <div id="waveWrap" class="wave-wrap">
        <canvas id="waveCanvas" class="fill"></canvas>
      </div>
    </div>

    <!-- 3. Timed On-Screen Text & Image Overlays -->
    <div class="card">
      <div class="card-head">
        <span class="card-title">3. Timed Text &amp; Image Overlays (Drag on Preview · Bend Motion Contour)</span>
        <div class="inline">
          <button class="primary" onclick="addCue()">+ Add Text</button>
          <input type="file" id="fileImgOv" accept="image/*" style="display:none;" onchange="uploadImageOverlay(event)" />
          <button class="pink" id="btnAddImg" onclick="document.getElementById('fileImgOv').click()">+ Add Image</button>
          <button onclick="setCueBound('start')">Set Start</button>
          <button onclick="setCueBound('end')">Set End</button>
        </div>
      </div>
      <div id="chips" class="chips"></div>
      <div id="insp" style="background:var(--panel2);border:1px solid var(--border);border-radius:9px;padding:10px 12px;"></div>
    </div>
  </div>
</div>

<audio id="aud" src="/media/audio" preload="auto"></audio>

<script>
const SWATCHES = ["#00F0FF", "#FF2D95", "#F4EB76", "#6EE7B7", "#FF5A47", "#FFFFFF"];
let STATE = null;
let selectedId = null;
let selectedPathIdx = -1;
let playing = false;
let curT = 0;
let rafId = null;
let dragPtIdx = -1;
let scrubDragging = false;
let dragCueId = null;
let dragPathIdx = -1;
let resizeCueId = null, resizeOriginY = 0, resizeOriginSize = 90;
let lastCueBoxes = {}; // cueId -> {x0, y0, x1, y1, hx, hy}
let autoKeyPath = true;
const IMG_CACHE = {};
let slipDragging = false, slipOriginX = 0, slipOriginStart = 0;

function ensureImageLoaded(name) {
  if (!name) return null;
  if (!IMG_CACHE[name]) {
    const im = new Image();
    im.onload = () => drawOverlay(curT);
    im.src = "/media/img/" + encodeURIComponent(name);
    IMG_CACHE[name] = im;
  }
  return IMG_CACHE[name];
}

const vid = document.getElementById("vid");
const aud = document.getElementById("aud");
const ovCanvas = document.getElementById("ovCanvas");
const ovCtx = ovCanvas.getContext("2d");
const waveWrap = document.getElementById("waveWrap");
const waveCanvas = document.getElementById("waveCanvas");
const waveCtx = waveCanvas.getContext("2d");
const slipWrap = document.getElementById("slipWrap");
const slipCanvas = document.getElementById("slipCanvas");
const slipCtx = slipCanvas.getContext("2d");
const stripImg = new Image();

async function init() {
  const r = await fetch("/api/state");
  STATE = await r.json();
  document.getElementById("vidName").textContent = STATE.video_name || "none";
  document.getElementById("numVStart").value = STATE.video_start.toFixed(2);
  document.getElementById("aStart").value = STATE.audio_start.toFixed(2);
  document.getElementById("aDur").value = STATE.duration.toFixed(2);
  document.getElementById("aBpm").value = STATE.bpm.toFixed(1);
  document.getElementById("fitMode").value = STATE.fit_mode || "cover";
  if (STATE.next_comp_name) document.getElementById("compName").value = STATE.next_comp_name;
  setAspect(STATE.aspect || "9:16", true);
  applyFit();
  if (STATE.has_video) {
    vid.src = `/media/video?v=${STATE.video_version}`;
    vid.load();
    stripImg.onload = drawSlip;
    stripImg.src = `/media/strip.jpg?v=${STATE.video_version}`;
  }
  if (STATE.cues.length) selectedId = STATE.cues[0].id;
  renderCues();
  seekTo(0);
  window.addEventListener("resize", () => { drawWave(); drawSlip(); });
  window.addEventListener("keydown", (e) => {
    if (["INPUT","TEXTAREA","SELECT"].includes(document.activeElement.tagName)) return;
    if (e.code === "Escape") { selectedId = null; selectedPathIdx = -1; renderCues(); drawOverlay(curT); drawWave(); }
    if (e.code === "Space") { e.preventDefault(); togglePlay(); }
    if (e.code === "ArrowRight") { e.preventDefault(); seekTo(curT + 0.05); }
    if (e.code === "ArrowLeft") { e.preventDefault(); seekTo(curT - 0.05); }
  });
}

function setAspect(asp, skipSave) {
  STATE.aspect = asp;
  const st = document.getElementById("stage");
  st.classList.toggle("landscape", asp === "16:9");
  document.getElementById("btnAsp916").classList.toggle("active", asp === "9:16");
  document.getElementById("btnAsp169").classList.toggle("active", asp === "16:9");
  ovCanvas.width = asp === "16:9" ? 960 : 540;
  ovCanvas.height = asp === "16:9" ? 540 : 960;
  if (asp === "16:9") document.getElementById("safeGuide").classList.remove("on");
  drawOverlay(curT);
}

function applyFit() {
  STATE.fit_mode = document.getElementById("fitMode").value;
  vid.style.objectFit = STATE.fit_mode;
}
function toggleSafe() { document.getElementById("safeGuide").classList.toggle("on"); }

function seekTo(t) {
  curT = Math.max(0, Math.min(STATE.duration, t));
  const ta = STATE.audio_start + curT;
  if (Math.abs(aud.currentTime - ta) > 0.04) aud.currentTime = ta;
  if (STATE.has_video) {
    const tv = (STATE.video_start + curT) % Math.max(0.5, STATE.video_total_dur);
    if (Math.abs(vid.currentTime - tv) > 0.06) vid.currentTime = tv;
  }
  document.getElementById("tc").textContent = `${curT.toFixed(2)}s / ${STATE.duration.toFixed(2)}s`;
  const sc = document.getElementById("playheadScrub");
  if (sc) { sc.max = STATE.duration; sc.value = curT; }
  const stc = document.getElementById("scrubTc");
  if (stc) stc.textContent = `${curT.toFixed(2)}s`;
  drawOverlay(curT); drawWave(); drawSlip();
}

function togglePlay() {
  if (playing) {
    playing = false; aud.pause(); vid.pause();
    document.getElementById("playBtn").textContent = "▶ Play";
    if (rafId) cancelAnimationFrame(rafId);
  } else {
    if (curT >= STATE.duration - 0.05) curT = 0;
    aud.currentTime = STATE.audio_start + curT;
    if (STATE.has_video) vid.currentTime = (STATE.video_start + curT) % Math.max(0.5, STATE.video_total_dur);
    playing = true; aud.play(); if (STATE.has_video) vid.play();
    document.getElementById("playBtn").textContent = "⏸ Pause";
    tick();
  }
}

function tick() {
  if (!playing) return;
  curT = aud.currentTime - STATE.audio_start;
  if (curT >= STATE.duration) { togglePlay(); seekTo(0); return; }
  if (STATE.has_video) {
    const tv = (STATE.video_start + curT) % Math.max(0.5, STATE.video_total_dur);
    if (Math.abs(vid.currentTime - tv) > 0.15) vid.currentTime = tv;
  }
  document.getElementById("tc").textContent = `${curT.toFixed(2)}s / ${STATE.duration.toFixed(2)}s`;
  const sc = document.getElementById("playheadScrub");
  if (sc) { sc.max = STATE.duration; sc.value = curT; }
  const stc = document.getElementById("scrubTc");
  if (stc) stc.textContent = `${curT.toFixed(2)}s`;
  drawOverlay(curT); drawWave(); drawSlip();
  rafId = requestAnimationFrame(tick);
}

function evalCurveJS(t, pts) {
  if (!pts || !pts.length) return 0.85;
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

function neonVal(cue, t) {
  const m = cue.neon_mode || "curve";
  const dim = Number(cue.dim_floor ?? 0.14);
  if (m === "none" || m === "clean_shadow" || m === "steady") return 1.0;
  if (m === "curve") return dim + (1 - dim) * Math.max(0, Math.min(1, evalCurveJS(t, STATE.neon_curve)));
  const lt = Math.max(0, t - Number(cue.start));
  if (m === "beat") {
    const bd = 60 / Math.max(40, STATE.bpm || 155);
    return dim + (1 - dim) * Math.exp(-4.5 * ((lt % bd) / bd));
  }
  const hz = Math.max(0.5, Number(cue.flash_hz || 5));
  return dim + (1 - dim) * Math.pow(0.5 * (1 + Math.cos(2 * Math.PI * hz * lt)), 1.4);
}

function catmullJS(p0, p1, p2, p3, u) {
  const u2 = u * u, u3 = u2 * u;
  return 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u3);
}

function cuePosJS(cue, t) {
  const x0 = Number(cue.x_pct ?? 50), y0 = Number(cue.y_pct ?? 48);
  const mm = cue.motion_mode || "static";
  const st = Number(cue.start || 0), en = Math.max(st + 0.01, Number(cue.end || st + 1));
  const u = Math.max(0, Math.min(1, (t - st) / (en - st)));
  let x = x0, y = y0;
  if ((mm === "path" || mm === "path_drift") && cue.path && cue.path.length) {
    const pts = [...cue.path].sort((a, b) => Number(a.t) - Number(b.t));
    if (pts.length === 1 || t <= pts[0].t) { x = Number(pts[0].x); y = Number(pts[0].y); }
    else if (t >= pts[pts.length - 1].t) { x = Number(pts[pts.length - 1].x); y = Number(pts[pts.length - 1].y); }
    else {
      for (let i = 0; i < pts.length - 1; i++) {
        if (t >= pts[i].t && t <= pts[i + 1].t) {
          const su = (t - pts[i].t) / Math.max(1e-6, pts[i + 1].t - pts[i].t);
          const p0 = pts[Math.max(0, i - 1)], p1 = pts[i], p2 = pts[i + 1], p3 = pts[Math.min(pts.length - 1, i + 2)];
          x = catmullJS(Number(p0.x), Number(p1.x), Number(p2.x), Number(p3.x), su);
          y = catmullJS(Number(p0.y), Number(p1.y), Number(p2.y), Number(p3.y), su);
          break;
        }
      }
    }
  } else if (mm === "track" || mm === "track_drift") {
    const x1 = Number(cue.end_x_pct ?? x0), y1 = Number(cue.end_y_pct ?? y0);
    x = x0 + (x1 - x0) * u;
    y = y0 + (y1 - y0) * u;
  }
  if (mm === "drift" || mm === "track_drift" || mm === "path_drift") {
    const amp = Number(cue.motion_amp ?? 1.8);
    const lt = Math.max(0, t - st);
    let seed = 0; for (const ch of String(cue.id || "c")) seed += ch.charCodeAt(0);
    seed *= 0.37;
    x += amp * (0.55 * Math.sin(lt * 7.3 + seed) + 0.30 * Math.sin(lt * 13.7 + seed * 2.1) + 0.15 * Math.cos(lt * 23.1 + seed));
    y += amp * (0.50 * Math.cos(lt * 6.1 + seed * 1.4) + 0.32 * Math.sin(lt * 11.9 + seed * 0.7) + 0.18 * Math.sin(lt * 19.3 + seed * 3.0));
  }
  return [x, y];
}

function cueSizeJS(cue, t) {
  const base = cue.kind === "image" ? (Number(cue.img_width_pct) || 34) : (Number(cue.font_size) || 90);
  const mm = cue.motion_mode || "static";
  if ((mm === "path" || mm === "path_drift") && cue.path && cue.path.length) {
    const pts = [...cue.path].sort((a, b) => Number(a.t) - Number(b.t));
    const gs = (p) => (p.s !== undefined && p.s !== null) ? Number(p.s) : base;
    if (pts.length === 1 || t <= pts[0].t) return Math.max(6, gs(pts[0]));
    if (t >= pts[pts.length - 1].t) return Math.max(6, gs(pts[pts.length - 1]));
    for (let i = 0; i < pts.length - 1; i++) {
      if (t >= pts[i].t && t <= pts[i + 1].t) {
        const su = (t - pts[i].t) / Math.max(1e-6, pts[i + 1].t - pts[i].t);
        return Math.max(6, gs(pts[i]) + (gs(pts[i + 1]) - gs(pts[i])) * su);
      }
    }
  }
  return base;
}

function evalPtsJS(pts, t, fallback) {
  if (!pts || !pts.length) return fallback;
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

function cueNeonCurveValJS(cue, t) {
  if (cue.neon_curve && cue.neon_curve.length >= 2) return evalPtsJS(cue.neon_curve, t, 1.0);
  return evalCurveJS(t, STATE.neon_curve);
}

function opacityValJS(cue, t) {
  if (cue.opacity_curve && cue.opacity_curve.length >= 2) {
    return Math.max(0, Math.min(1, evalPtsJS(cue.opacity_curve, t, 1.0)));
  }
  return 1.0;
}

function whiteFlashValJS(cue, t) {
  const m = cue.neon_mode || "curve";
  if (m === "white_curve") return Math.max(0, Math.min(1, cueNeonCurveValJS(cue, t)));
  if (m === "white_flash") {
    const lt = Math.max(0, t - Number(cue.start || 0));
    const hz = Math.max(0.5, Number(cue.flash_hz || 5));
    return Math.pow(0.5 * (1 + Math.cos(2 * Math.PI * hz * lt)), 1.4);
  }
  return 0;
}

function resolveSegFxJS(cue, t) {
  const sfx = cue.seg_fx;
  if (!sfx) return { fx: null, u: 0 };
  const segs = getCueSegments(cue);
  for (const s of segs) {
    if (t >= s.t0 - 1e-4 && t <= s.t1 + 1e-4) {
      const f = sfx[String(s.idx)];
      if (f) return { fx: f, u: Math.max(0, Math.min(1, (t - s.t0) / Math.max(1e-5, s.t1 - s.t0))) };
      return { fx: null, u: 0 };
    }
  }
  return { fx: null, u: 0 };
}

function hash01JS(a, b, s) {
  let h = (a * 374761393 + b * 668265263 + s * 1442695041) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}

const disCanvasJS = document.createElement("canvas");
const disCtxJS = disCanvasJS.getContext("2d", { willReadFrequently: true });

function drawDisintegratedJS(tCtx, srcCan, cx, cy, curRot, p, style, dir, seedStr) {
  const bw = srcCan.width, bh = srcCan.height;
  if (bw < 2 || bh < 2) return;
  let seed = 17;
  for (let i = 0; i < seedStr.length; i++) seed = (seed * 31 + seedStr.charCodeAt(i)) | 0;
  tCtx.save();
  tCtx.translate(cx, cy);
  if (Math.abs(curRot) > 0.05) tCtx.rotate((curRot * Math.PI) / 180);
  if (style === "glitch") {
    const sh = Math.max(3, Math.round(bh / 34));
    for (let y = 0; y < bh; y += sh) {
      const r1 = hash01JS(y, 1, seed), r2 = hash01JS(y, 2, seed);
      const lp = Math.max(0, Math.min(1, (p * 1.35 - r1 * 0.35)));
      if (lp >= 0.99) continue;
      const sign = r2 > 0.5 ? 1 : -1;
      const dx = sign * lp * lp * bw * (0.45 + r1 * 0.95);
      const dy = (r2 - 0.5) * lp * 14;
      tCtx.globalAlpha = Math.max(0, 1 - lp);
      tCtx.drawImage(srcCan, 0, y, bw, sh, -bw / 2 + dx, -bh / 2 + y + dy, bw, sh);
    }
  } else if (style === "shatter") {
    const step = Math.max(7, Math.round(Math.max(bw, bh) / 24));
    const maxD = Math.max(bw, bh);
    for (let y = 0; y < bh; y += step) {
      for (let x = 0; x < bw; x += step) {
        const r1 = hash01JS(x, y, seed), r2 = hash01JS(x + 7, y + 13, seed);
        const vx = (x + step / 2 - bw / 2) / Math.max(1, bw / 2) + (r1 - 0.5) * 0.9;
        const vy = (y + step / 2 - bh / 2) / Math.max(1, bh / 2) + (r2 - 0.5) * 0.9;
        const dist = p * maxD * (0.35 + r1 * 0.75);
        const ox = (x - bw / 2) + vx * dist;
        const oy = (y - bh / 2) + vy * dist + 0.55 * bh * p * p * (0.5 + r2);
        const alpha = Math.max(0, 1 - Math.pow(p, 1.35) * (0.85 + r2 * 0.4));
        if (alpha <= 0.02) continue;
        tCtx.save();
        tCtx.globalAlpha = alpha;
        tCtx.translate(ox + step / 2, oy + step / 2);
        tCtx.rotate((r2 - 0.5) * 7 * p);
        tCtx.drawImage(srcCan, x, y, step, step, -step / 2, -step / 2, step, step);
        tCtx.restore();
      }
    }
  } else {
    const step = Math.max(3, Math.round(Math.max(bw, bh) / 46));
    const imgData = disCtxJS.getImageData(0, 0, bw, bh).data;
    const maxD = Math.max(bw, bh);
    for (let y = 0; y < bh; y += step) {
      for (let x = 0; x < bw; x += step) {
        const pi = ((Math.min(bh - 1, y + (step >> 1)) * bw) + Math.min(bw - 1, x + (step >> 1))) * 4;
        const a0 = imgData[pi + 3];
        if (a0 < 22) continue;
        const r1 = hash01JS(x, y, seed), r2 = hash01JS(x + 19, y + 5, seed);
        let coord = x / Math.max(1, bw);
        if (dir === "left") coord = 1 - coord;
        else if (dir === "up") coord = 1 - y / Math.max(1, bh);
        else if (dir === "explode") coord = Math.hypot((x - bw / 2) / (bw / 2), (y - bh / 2) / (bh / 2)) * 0.7;
        const lp = (p * 1.48 - (coord * 0.62 + r1 * 0.38)) / 0.46;
        if (lp >= 1) continue;
        if (lp <= 0) {
          tCtx.globalAlpha = a0 / 255;
          tCtx.fillStyle = `rgb(${imgData[pi]},${imgData[pi + 1]},${imgData[pi + 2]})`;
          tCtx.fillRect(x - bw / 2, y - bh / 2, step + 0.5, step + 0.5);
        } else {
          const d = lp * lp * maxD * (0.45 + r2 * 0.75);
          let dx = 0, dy = 0;
          if (dir === "left") { dx = -d; dy = (r1 - 0.5) * d * 0.45 - lp * 14; }
          else if (dir === "up") { dy = -d; dx = (r1 - 0.5) * d * 0.55; }
          else if (dir === "explode") {
            const ang = Math.atan2(y - bh / 2, x - bw / 2) + (r1 - 0.5) * 0.7;
            dx = Math.cos(ang) * d; dy = Math.sin(ang) * d;
          } else { dx = d; dy = (r1 - 0.5) * d * 0.45 - lp * 14; }
          const sz = Math.max(1.5, step * (1 - lp * 0.6));
          const ember = lp < 0.28 ? (1 - lp / 0.28) : 0;
          const rr = Math.min(255, Math.round(imgData[pi] * (1 - ember) + 255 * ember));
          const gg = Math.min(255, Math.round(imgData[pi + 1] * (1 - ember) + 185 * ember));
          const bb = Math.min(255, Math.round(imgData[pi + 2] * (1 - ember) + 65 * ember));
          tCtx.globalAlpha = (a0 / 255) * Math.max(0, 1 - lp);
          tCtx.fillStyle = `rgb(${rr},${gg},${bb})`;
          tCtx.fillRect(x - bw / 2 + dx, y - bh / 2 + dy, sz, sz);
        }
      }
    }
  }
  tCtx.restore();
}

function cueRotJS(cue, t) {
  const base = Number(cue.rotation || 0);
  const mm = cue.motion_mode || "static";
  if ((mm === "path" || mm === "path_drift") && cue.path && cue.path.length) {
    const pts = [...cue.path].sort((a, b) => Number(a.t) - Number(b.t));
    const gr = (p) => (p.r !== undefined && p.r !== null) ? Number(p.r) : base;
    if (pts.length === 1 || t <= pts[0].t) return gr(pts[0]);
    if (t >= pts[pts.length - 1].t) return gr(pts[pts.length - 1]);
    for (let i = 0; i < pts.length - 1; i++) {
      if (t >= pts[i].t && t <= pts[i + 1].t) {
        const su = (t - pts[i].t) / Math.max(1e-6, pts[i + 1].t - pts[i].t);
        return gr(pts[i]) + (gr(pts[i + 1]) - gr(pts[i])) * su;
      }
    }
  }
  return base;
}

const wfCanvasJS = document.createElement("canvas");
const wfCtxJS = wfCanvasJS.getContext("2d");

function cueZJS(cue, t) {
  const base = Number(cue.z_index || 0);
  const mm = cue.motion_mode || "static";
  if ((mm === "path" || mm === "path_drift") && cue.path && cue.path.length) {
    const pts = [...cue.path].sort((a, b) => Number(a.t) - Number(b.t));
    const gz = (p) => (p.z !== undefined && p.z !== null) ? Number(p.z) : base;
    if (pts.length === 1 || t <= pts[0].t) return gz(pts[0]);
    if (t >= pts[pts.length - 1].t) return gz(pts[pts.length - 1]);
    for (let i = 0; i < pts.length - 1; i++) {
      if (t >= pts[i].t && t <= pts[i + 1].t) {
        const su = (t - pts[i].t) / Math.max(1e-6, pts[i + 1].t - pts[i].t);
        return gz(pts[i]) + (gz(pts[i + 1]) - gz(pts[i])) * su;
      }
    }
  }
  return base;
}

function drawOverlay(t) {
  const W = ovCanvas.width, H = ovCanvas.height;
  ovCtx.clearRect(0, 0, W, H);
  lastCueBoxes = {};
  const refW = H >= W ? 1080 : 1920;
  const ordered = STATE.cues.map((c, idx) => ({ c, idx, z: cueZJS(c, t) }))
    .sort((a, b) => (a.z - b.z) || (a.idx - b.idx));
  for (const { c: cue } of ordered) {
    if (t < cue.start || t > cue.end) continue;
    const segInfo = resolveSegFxJS(cue, t);
    const sfx = segInfo.fx || {};
    const intensity = (cue.neon_curve && cue.neon_curve.length >= 2 && (cue.neon_mode === "curve" || sfx.glow))
      ? Math.max(Number(cue.dim_floor ?? 0.14), cueNeonCurveValJS(cue, t))
      : neonVal(cue, t);
    let opMult = opacityValJS(cue, t);
    if (sfx.fade === "in") opMult *= segInfo.u;
    else if (sfx.fade === "out") opMult *= (1 - segInfo.u);
    let wf = whiteFlashValJS(cue, t);
    if (sfx.flash) {
      if (cue.flash_curve && cue.flash_curve.length >= 2) {
        wf = Math.max(wf, Math.max(0, Math.min(1, evalPtsJS(cue.flash_curve, t, 0))));
      } else {
        const lt = Math.max(0, t - Number(cue.start || 0));
        const hz = Math.max(0.5, Number(cue.flash_hz || 5));
        wf = Math.max(wf, Math.pow(0.5 * (1 + Math.cos(2 * Math.PI * hz * lt)), 1.4));
      }
    }
    let disP = 0, disStyle = sfx.disint_style || "ash", disDir = sfx.disint_dir || "right";
    if (sfx.disint) {
      if (sfx.disint_mode === "reverse") disP = Math.max(0, Math.min(1, 1 - segInfo.u));
      else if (sfx.disint_mode === "wave") disP = Math.max(0, Math.min(1, evalPtsJS(cue.disint_curve, t, 0)));
      else disP = Math.max(0, Math.min(1, Math.pow(segInfo.u, 1.1)));
    } else if (cue.disint_curve && cue.disint_curve.length >= 2) {
      disP = Math.max(0, Math.min(1, evalPtsJS(cue.disint_curve, t, 0)));
    }
    const m = cue.neon_mode || "curve";
    const isNeon = (m === "curve" || m === "flash" || m === "beat" || m === "steady") || Boolean(sfx.glow);
    const col = cue.color || "#00F0FF";
    const [xp, yp] = cuePosJS(cue, t);
    const curSz = cueSizeJS(cue, t);
    const curRot = cueRotJS(cue, t);
    const cx = (xp / 100) * W, cy = (yp / 100) * H;
    let bx0, by0, bx1, by1;

    if (cue.kind === "image" && cue.image_name) {
      const im = ensureImageLoaded(cue.image_name);
      if (!im || !im.complete || !im.naturalWidth) continue;
      const dw = (curSz / 100) * W;
      const dh = dw * (im.naturalHeight / Math.max(1, im.naturalWidth));
      const lblRaw = String(cue.label_text || "").trim();
      const lblLines = lblRaw ? lblRaw.replace(/\\n/g, "\n").split("\n") : [];
      const baseW = Number(cue.img_width_pct || 34);
      const lblScale = curSz / Math.max(8, baseW);
      const lblSize = Math.max(11, Math.round((Number(cue.label_size || 42) * lblScale) * (W / refW)));
      const lblLh = lblSize * 1.12;
      const lblExtraH = lblLines.length ? (lblLines.length * lblLh + 18) : 0;
      bx0 = cx - dw / 2 - 8; by0 = cy - dh / 2 - 8 - ((cue.label_pos || "above") === "above" ? lblExtraH : 0);
      bx1 = cx + dw / 2 + 8; by1 = cy + dh / 2 + 8 + ((cue.label_pos || "above") === "below" ? lblExtraH : 0);
      lastCueBoxes[cue.id] = { x0: bx0, y0: by0, x1: bx1, y1: by1, hx: bx1, hy: by1 };
      const useDis = disP > 0.005;
      const pad = 28;
      const tCtx = useDis ? disCtxJS : ovCtx;
      const tx = useDis ? Math.round(Math.max(dw, lblSize * 8) / 2 + pad) : cx;
      const ty = useDis ? Math.round(dh / 2 + lblExtraH + pad) : cy;
      if (useDis) {
        const bw = Math.max(4, Math.round(Math.max(dw, lblSize * 8) + pad * 2));
        const bh = Math.max(4, Math.round(dh + lblExtraH * 2 + pad * 2));
        if (disCanvasJS.width !== bw || disCanvasJS.height !== bh) { disCanvasJS.width = bw; disCanvasJS.height = bh; }
        disCtxJS.clearRect(0, 0, bw, bh);
      }
      tCtx.save();
      tCtx.translate(tx, ty);
      if (!useDis) tCtx.rotate((curRot * Math.PI) / 180);
      tCtx.globalAlpha = (isNeon ? intensity : 1.0) * opMult;
      if (isNeon) { tCtx.shadowColor = col; tCtx.shadowBlur = 28 * intensity; }
      else if (wf > 0.02) { tCtx.shadowColor = "#FFFFFF"; tCtx.shadowBlur = 24 * wf; }
      else if (m === "clean_shadow") { tCtx.shadowColor = "rgba(0,0,0,0.85)"; tCtx.shadowBlur = 16; tCtx.shadowOffsetY = 5; }
      tCtx.drawImage(im, -dw / 2, -dh / 2, dw, dh);
      if (wf > 0.02) {
        const iw = Math.max(2, Math.round(dw)), ih = Math.max(2, Math.round(dh));
        if (wfCanvasJS.width !== iw || wfCanvasJS.height !== ih) { wfCanvasJS.width = iw; wfCanvasJS.height = ih; }
        wfCtxJS.clearRect(0, 0, iw, ih);
        wfCtxJS.globalCompositeOperation = "source-over";
        wfCtxJS.drawImage(im, 0, 0, iw, ih);
        wfCtxJS.globalCompositeOperation = "source-in";
        wfCtxJS.fillStyle = "#FFFFFF";
        wfCtxJS.fillRect(0, 0, iw, ih);
        wfCtxJS.globalCompositeOperation = "source-over";
        tCtx.shadowBlur = 0;
        tCtx.globalAlpha = ((isNeon ? intensity : 1.0) * opMult) * Math.min(0.92, wf * 0.92);
        tCtx.drawImage(wfCanvasJS, -dw / 2, -dh / 2, dw, dh);
      }
      if (lblLines.length) {
        tCtx.font = `800 ${lblSize}px ${cue.font || "ArchivoBlack"}, Impact, sans-serif`;
        tCtx.textAlign = "center"; tCtx.textBaseline = "middle";
        const isAbove = (cue.label_pos || "above") === "above";
        const startY = isAbove
          ? (-dh / 2 - 10 - (lblLines.length - 0.5) * lblLh)
          : (dh / 2 + 10 + 0.5 * lblLh);
        tCtx.globalAlpha = (isNeon ? intensity : 1.0) * opMult;
        for (let li = 0; li < lblLines.length; li++) {
          const ly = startY + li * lblLh;
          tCtx.shadowColor = isNeon ? col : "rgba(0,0,0,0.92)";
          tCtx.shadowBlur = isNeon ? 24 * intensity : 8;
          tCtx.lineWidth = Math.max(2.5, lblSize * 0.1);
          tCtx.strokeStyle = isNeon ? col : "#141312";
          tCtx.strokeText(lblLines[li], 0, ly);
          tCtx.fillStyle = wf > 0.25 ? "#FFFFFF" : (cue.color || "#FFFFFF");
          tCtx.fillText(lblLines[li], 0, ly);
        }
      }
      tCtx.restore();
      if (useDis) drawDisintegratedJS(ovCtx, disCanvasJS, cx, cy, curRot, disP, disStyle, disDir, String(cue.id || "img"));
    } else {
      if (!String(cue.text || "").trim()) continue;
      const raw = cue.text.replace(/\\n/g, "\n");
      const txt = cue.uppercase ? raw.toUpperCase() : raw;
      const fSize = Math.round(curSz * (W / refW));
      const fFam = cue.font || "ArchivoBlack";
      ovCtx.font = `800 ${fSize}px ${fFam}, Impact, sans-serif`;
      const maxW = W * (H >= W ? 0.72 : 0.82);
      const lines = [];
      let maxLineW = 40;
      for (const rl of txt.split("\n")) {
        const words = rl.split(/\s+/).filter(Boolean);
        if (!words.length) { lines.push(""); continue; }
        let cur = words[0];
        for (let i = 1; i < words.length; i++) {
          const test = cur + " " + words[i];
          if (ovCtx.measureText(test).width <= maxW) cur = test;
          else { lines.push(cur); cur = words[i]; }
        }
        lines.push(cur);
      }
      for (const ln of lines) maxLineW = Math.max(maxLineW, ovCtx.measureText(ln).width);
      const lh = fSize * 1.12;
      const boxH = lines.length * lh;
      bx0 = cx - maxLineW / 2 - 12; by0 = cy - boxH / 2 - 8; bx1 = cx + maxLineW / 2 + 12; by1 = cy + boxH / 2 + 8;
      lastCueBoxes[cue.id] = { x0: bx0, y0: by0, x1: bx1, y1: by1, hx: bx1, hy: by1 };

      const useDis = disP > 0.005;
      const pad = 32;
      const tCtx = useDis ? disCtxJS : ovCtx;
      const tx = useDis ? Math.round(maxLineW / 2 + pad) : cx;
      const ty = useDis ? Math.round(boxH / 2 + pad) : cy;
      if (useDis) {
        const bw = Math.max(4, Math.round(maxLineW + pad * 2)), bh = Math.max(4, Math.round(boxH + pad * 2));
        if (disCanvasJS.width !== bw || disCanvasJS.height !== bh) { disCanvasJS.width = bw; disCanvasJS.height = bh; }
        disCtxJS.clearRect(0, 0, bw, bh);
      }
      tCtx.save();
      if (!useDis && Math.abs(curRot) > 0.05) {
        tCtx.translate(cx, cy);
        tCtx.rotate((curRot * Math.PI) / 180);
        tCtx.translate(-cx, -cy);
      }
      tCtx.font = `800 ${fSize}px ${fFam}, Impact, sans-serif`;
      tCtx.textAlign = "center"; tCtx.textBaseline = "middle";
      const y0 = ty - ((lines.length - 1) * lh) / 2;

      const isWf = (m === "white_curve" || m === "white_flash") || Boolean(sfx.flash);
      const dimF = Number(cue.dim_floor ?? 0.14);
      tCtx.globalAlpha = (isNeon ? intensity : (isWf ? (dimF + (1 - dimF) * wf) : 1.0)) * opMult;
      for (let i = 0; i < lines.length; i++) {
        const y = y0 + i * lh;
        if (isNeon) {
          tCtx.shadowColor = col; tCtx.shadowBlur = 30 * intensity;
          tCtx.lineWidth = Math.max(2, fSize * 0.08); tCtx.strokeStyle = col;
          tCtx.strokeText(lines[i], tx, y);
          tCtx.shadowBlur = 10 * intensity; tCtx.fillStyle = "#FFFFFF";
          tCtx.fillText(lines[i], tx, y);
        } else if (m === "clean_shadow") {
          tCtx.shadowColor = "rgba(0,0,0,0.92)"; tCtx.shadowBlur = 16; tCtx.shadowOffsetY = 5;
          tCtx.fillStyle = col; tCtx.fillText(lines[i], tx, y);
        } else {
          tCtx.shadowColor = "rgba(0,0,0,0.9)"; tCtx.shadowBlur = 8;
          tCtx.lineWidth = Math.max(3, fSize * 0.09); tCtx.strokeStyle = "#141312";
          tCtx.strokeText(lines[i], tx, y);
          tCtx.fillStyle = col; tCtx.fillText(lines[i], tx, y);
        }
        if (isWf && wf > 0.02) {
          tCtx.save();
          tCtx.globalAlpha = Math.min(1, wf) * opMult;
          tCtx.shadowColor = "#FFFFFF"; tCtx.shadowBlur = 42 * wf;
          tCtx.lineWidth = Math.max(3, fSize * 0.09); tCtx.strokeStyle = "#FFFFFF";
          tCtx.strokeText(lines[i], tx, y);
          tCtx.shadowBlur = 16 * wf; tCtx.fillStyle = "#FFFFFF";
          tCtx.fillText(lines[i], tx, y);
          tCtx.restore();
        }
      }
      tCtx.restore();
      if (useDis) drawDisintegratedJS(ovCtx, disCanvasJS, cx, cy, curRot, disP, disStyle, disDir, String(cue.id || "txt"));
    }

    if (!playing && cue.id === selectedId) {
      ovCtx.save();
      // Draw smooth Catmull-Rom contour curve + numbered draggable dots
      if ((cue.motion_mode === "path" || cue.motion_mode === "path_drift") && cue.path && cue.path.length) {
        const pts = [...cue.path].sort((a, b) => Number(a.t) - Number(b.t));
        if (pts.length >= 2) {
          ovCtx.strokeStyle = "rgba(244,235,118,0.88)"; ovCtx.lineWidth = 2.5;
          ovCtx.beginPath();
          const steps = 48;
          for (let s = 0; s <= steps; s++) {
            const st = pts[0].t + (s / steps) * (pts[pts.length - 1].t - pts[0].t);
            const [kx, ky] = cuePosJS({ ...cue, motion_mode: "path" }, st);
            const px = (kx / 100) * W, py = (ky / 100) * H;
            if (s === 0) ovCtx.moveTo(px, py); else ovCtx.lineTo(px, py);
          }
          ovCtx.stroke();
        }
        for (let i = 0; i < pts.length; i++) {
          const px = (pts[i].x / 100) * W, py = (pts[i].y / 100) * H;
          const isSelPt = (i === selectedPathIdx);
          ovCtx.fillStyle = isSelPt ? "#ffffff" : (i === 0 ? "#6ee7b7" : (i === pts.length - 1 ? "#ff2d95" : "#f4eb76"));
          ovCtx.beginPath(); ovCtx.arc(px, py, isSelPt ? 11 : 9, 0, Math.PI * 2); ovCtx.fill();
          ovCtx.strokeStyle = isSelPt ? "#00f0ff" : "#091018"; ovCtx.lineWidth = isSelPt ? 3 : 2; ovCtx.stroke();
          ovCtx.fillStyle = "#091018"; ovCtx.font = "bold 10px Inter,sans-serif"; ovCtx.textAlign = "center"; ovCtx.textBaseline = "middle";
          ovCtx.fillText(String(i + 1), px, py);
        }
      } else if (cue.motion_mode === "track" || cue.motion_mode === "track_drift") {
        const sx = ((cue.x_pct ?? 50) / 100) * W, sy = ((cue.y_pct ?? 48) / 100) * H;
        const ex = ((cue.end_x_pct ?? cue.x_pct ?? 50) / 100) * W, ey = ((cue.end_y_pct ?? cue.y_pct ?? 48) / 100) * H;
        ovCtx.strokeStyle = "rgba(244,235,118,0.75)"; ovCtx.lineWidth = 2; ovCtx.setLineDash([6, 4]);
        ovCtx.beginPath(); ovCtx.moveTo(sx, sy); ovCtx.lineTo(ex, ey); ovCtx.stroke();
        ovCtx.setLineDash([]);
        ovCtx.fillStyle = "#6ee7b7"; ovCtx.beginPath(); ovCtx.arc(sx, sy, 6, 0, Math.PI * 2); ovCtx.fill();
        ovCtx.fillStyle = "#ff2d95"; ovCtx.beginPath(); ovCtx.arc(ex, ey, 6, 0, Math.PI * 2); ovCtx.fill();
      }
      ovCtx.strokeStyle = "rgba(0,240,255,0.55)"; ovCtx.lineWidth = 1.5; ovCtx.setLineDash([5, 4]);
      ovCtx.strokeRect(bx0, by0, bx1 - bx0, by1 - by0);
      ovCtx.setLineDash([]);
      ovCtx.fillStyle = "#00f0ff";
      ovCtx.beginPath(); ovCtx.arc(bx1, by1, 9, 0, Math.PI * 2); ovCtx.fill();
      ovCtx.strokeStyle = "#091018"; ovCtx.lineWidth = 2; ovCtx.stroke();
      ovCtx.restore();
    }
  }
}

// Drag to Move, Drag Contour Keyframe Dots, OR Drag Corner Handle / Scroll Wheel to Resize
ovCanvas.addEventListener("pointerdown", (e) => {
  const rect = ovCanvas.getBoundingClientRect();
  const sx = ovCanvas.width / rect.width, sy = ovCanvas.height / rect.height;
  const cx = (e.clientX - rect.left) * sx, cy = (e.clientY - rect.top) * sy;

  // 1. Check draggable contour keyframe dots on selected cue
  const selC = getSel();
  if (selC && (selC.motion_mode === "path" || selC.motion_mode === "path_drift") && selC.path && selC.path.length) {
    for (let i = 0; i < selC.path.length; i++) {
      const px = (selC.path[i].x / 100) * ovCanvas.width, py = (selC.path[i].y / 100) * ovCanvas.height;
      if (Math.hypot(cx - px, cy - py) <= 18) {
        dragPathIdx = i;
        selectedPathIdx = i;
        seekTo(Number(selC.path[i].t));
        ovCanvas.setPointerCapture(e.pointerId);
        renderCues();
        return;
      }
    }
  }

  // 2. Check corner resize handle on selected cue
  const sb = lastCueBoxes[selectedId];
  if (sb && Math.hypot(cx - sb.hx, cy - sb.hy) <= 22) {
    if (selC) {
      resizeCueId = selC.id;
      resizeOriginY = e.clientY;
      resizeOriginSize = cueSizeJS(selC, curT);
      ovCanvas.setPointerCapture(e.pointerId);
      return;
    }
  }

  // 3. Pick cue ONLY if clicked inside its bounding box (otherwise UNSELECT!)
  let hit = null;
  for (let i = STATE.cues.length - 1; i >= 0; i--) {
    const c = STATE.cues[i];
    const b = lastCueBoxes[c.id];
    if (b && cx >= b.x0 && cx <= b.x1 && cy >= b.y0 && cy <= b.y1) { hit = c; break; }
  }
  if (!hit) {
    selectedId = null;
    selectedPathIdx = -1;
    renderCues();
    drawOverlay(curT);
    drawWave();
    return;
  }
  dragCueId = hit.id;
  if (selectedId !== hit.id) selectedPathIdx = -1;
  selectedId = hit.id;
  ovCanvas.classList.add("dragging");
  ovCanvas.setPointerCapture(e.pointerId);
  renderCues();
});
ovCanvas.addEventListener("pointermove", (e) => {
  const rect = ovCanvas.getBoundingClientRect();
  if (dragPathIdx >= 0) {
    const c = getSel();
    if (!c || !c.path || !c.path[dragPathIdx]) return;
    c.path[dragPathIdx].x = Math.max(4, Math.min(96, Math.round(((e.clientX - rect.left) / rect.width) * 100)));
    c.path[dragPathIdx].y = Math.max(4, Math.min(96, Math.round(((e.clientY - rect.top) / rect.height) * 100)));
    drawOverlay(curT);
    return;
  }
  if (resizeCueId) {
    const c = STATE.cues.find(x => x.id === resizeCueId);
    if (!c) return;
    const dy = e.clientY - resizeOriginY;
    const newSz = c.kind === "image"
      ? Math.max(6, Math.min(95, Math.round(resizeOriginSize + dy * 0.35)))
      : Math.max(16, Math.min(220, Math.round(resizeOriginSize + dy * 0.9)));
    if (c.kind === "image") c.img_width_pct = newSz;
    else c.font_size = newSz;
    if ((c.motion_mode === "path" || c.motion_mode === "path_drift") && autoKeyPath) {
      const [xp, yp] = cuePosJS(c, curT);
      upsertPathKey(c, curT, Math.round(xp), Math.round(yp), newSz);
    }
    drawOverlay(curT);
    return;
  }
  if (!dragCueId) return;
  const c = STATE.cues.find(x => x.id === dragCueId);
  if (!c) return;
  let nx = ((e.clientX - rect.left) / rect.width) * 100;
  let ny = ((e.clientY - rect.top) / rect.height) * 100;
  if (Math.abs(nx - 50) < 2.2) nx = 50;
  const rx = Math.max(6, Math.min(94, Math.round(nx)));
  const ry = Math.max(6, Math.min(94, Math.round(ny)));
  if ((c.motion_mode === "path" || c.motion_mode === "path_drift") && autoKeyPath) {
    upsertPathKey(c, curT, rx, ry);
  } else {
    const mid = (Number(c.start) + Number(c.end)) * 0.5;
    if ((c.motion_mode === "track" || c.motion_mode === "track_drift") && curT > mid) {
      c.end_x_pct = rx; c.end_y_pct = ry;
    } else {
      c.x_pct = rx; c.y_pct = ry;
    }
  }
  drawOverlay(curT);
});
ovCanvas.addEventListener("pointerup", () => {
  if (dragPathIdx >= 0) { dragPathIdx = -1; renderCues(); }
  if (resizeCueId) { resizeCueId = null; renderCues(); }
  if (dragCueId) { dragCueId = null; ovCanvas.classList.remove("dragging"); renderCues(); }
});
ovCanvas.addEventListener("wheel", (e) => {
  // Shift+Scroll or 2-finger horizontal trackpad swipe scrubs the playhead!
  if (e.shiftKey || (Math.abs(e.deltaX) > Math.abs(e.deltaY) && Math.abs(e.deltaX) > 1)) {
    return; // handled by global playhead scrub wheel listener
  }
  const c = getSel();
  if (!c || curT < c.start || curT > c.end) return;
  e.preventDefault();
  const baseSz = cueSizeJS(c, curT);
  const newSz = c.kind === "image"
    ? Math.max(6, Math.min(95, Math.round(baseSz + (e.deltaY < 0 ? 2 : -2))))
    : Math.max(16, Math.min(220, Math.round(baseSz + (e.deltaY < 0 ? 4 : -4))));
  if (c.kind === "image") c.img_width_pct = newSz;
  else c.font_size = newSz;
  if ((c.motion_mode === "path" || c.motion_mode === "path_drift") && autoKeyPath) {
    const [xp, yp] = cuePosJS(c, curT);
    upsertPathKey(c, curT, Math.round(xp), Math.round(yp), newSz);
  }
  drawOverlay(curT); renderCues();
}, { passive: false });

function upsertPathKey(c, t, x, y, sOpt) {
  if (!c.path) c.path = [];
  const sVal = sOpt !== undefined ? sOpt : Math.round(cueSizeJS(c, t));
  const existing = c.path.find(p => Math.abs(Number(p.t) - t) < 0.08);
  if (existing) { existing.x = x; existing.y = y; existing.s = sVal; }
  else {
    c.path.push({ t: Number(t.toFixed(2)), x, y, s: sVal });
    c.path.sort((a, b) => a.t - b.t);
  }
}
function addPathKeyHere() {
  const c = getSel(); if (!c) return;
  if (c.motion_mode !== "path" && c.motion_mode !== "path_drift") c.motion_mode = "path";
  const [xp, yp] = cuePosJS(c, curT);
  const sz = Math.round(cueSizeJS(c, curT));
  upsertPathKey(c, curT, Math.round(xp), Math.round(yp), sz);
  renderCues(); drawOverlay(curT);
}
function clearPathKeys() {
  const c = getSel(); if (!c) return;
  c.path = [];
  selectedPathIdx = -1;
  renderCues(); drawOverlay(curT);
}
function selectPathKey(idx) {
  const c = getSel(); if (!c || !c.path || !c.path[idx]) return;
  selectedPathIdx = (selectedPathIdx === idx) ? -1 : idx;
  if (selectedPathIdx >= 0) seekTo(Number(c.path[selectedPathIdx].t));
  renderCues(); drawOverlay(curT);
}
function deletePathKey(idx) {
  const c = getSel(); if (!c || !c.path || idx < 0 || idx >= c.path.length) return;
  c.path.splice(idx, 1);
  if (selectedPathIdx >= c.path.length) selectedPathIdx = c.path.length - 1;
  renderCues(); drawOverlay(curT);
}
function updatePathKeyField(idx, field, val) {
  const c = getSel(); if (!c || !c.path || !c.path[idx]) return;
  c.path[idx][field] = Number(val);
  if (field === "t") {
    const pt = c.path[idx];
    c.path.sort((a, b) => Number(a.t) - Number(b.t));
    selectedPathIdx = c.path.indexOf(pt);
    seekTo(Number(pt.t));
  }
  drawOverlay(curT);
}
async function uploadImageOverlay(e) {
  const f = e.target.files && e.target.files[0]; if (!f) return;
  const btn = document.getElementById("btnAddImg"); btn.textContent = "Uploading..."; btn.disabled = true;
  try {
    const r = await fetch("/api/upload-image", { method:"POST", headers:{"X-Filename":encodeURIComponent(f.name)}, body:f });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "Image upload failed");
    const id = "img-" + Date.now().toString(36);
    const s = Number(curT.toFixed(2)), en = Number(Math.min(STATE.duration, s + 2.0).toFixed(2));
    STATE.cues.push({
      id, kind: "image", image_name: d.image_name, text: f.name.replace(/\.[^.]+$/, ""),
      start: s, end: en, x_pct: 50, y_pct: 48, end_x_pct: 50, end_y_pct: 48,
      img_width_pct: 34, rotation: 0, color: "#00F0FF", neon_mode: "none",
      motion_mode: "path", motion_amp: 1.4, path: [{ t: s, x: 50, y: 48 }],
      flash_hz: 5.0, dim_floor: 0.14, uppercase: false
    });
    ensureImageLoaded(d.image_name);
    selectedId = id; renderCues(); drawOverlay(curT); drawWave();
  } catch (err) { alert(err.message); }
  finally { btn.textContent = "+ Add Image"; btn.disabled = false; e.target.value = ""; }
}

// --- Video Slip & Slide Track ---
function fmtMS(s) { const m = Math.floor(Math.max(0, s) / 60); return `${String(m).padStart(2,"0")}:${(Math.max(0,s)-m*60).toFixed(2).padStart(5,"0")}`; }
function setVideoStart(s) {
  const tot = Math.max(1, STATE.video_total_dur || 60);
  STATE.video_start = Math.max(0, Math.min(tot - 0.5, s));
  document.getElementById("numVStart").value = STATE.video_start.toFixed(2);
  seekTo(curT);
}
function nudgeVideo(d) { setVideoStart(STATE.video_start + d); }

function drawSlip() {
  const W = slipWrap.clientWidth || 700, H = slipWrap.clientHeight || 62;
  if (slipCanvas.width !== W || slipCanvas.height !== H) { slipCanvas.width = W; slipCanvas.height = H; }
  slipCtx.fillStyle = "#080b12"; slipCtx.fillRect(0, 0, W, H);
  if (!STATE.has_video) return;
  const tot = Math.max(1, STATE.video_total_dur || 60);
  const clipD = Math.min(tot, STATE.duration);
  if (stripImg.complete && stripImg.naturalWidth > 0) {
    slipCtx.save(); slipCtx.globalAlpha = 0.4; slipCtx.drawImage(stripImg, 0, 0, W, H); slipCtx.restore();
  }
  const x0 = (STATE.video_start / tot) * W, wWin = Math.max(16, (clipD / tot) * W);
  if (stripImg.complete && stripImg.naturalWidth > 0) {
    slipCtx.save(); slipCtx.beginPath(); slipCtx.rect(x0, 0, wWin, H); slipCtx.clip();
    slipCtx.globalAlpha = 0.92; slipCtx.drawImage(stripImg, 0, 0, W, H); slipCtx.restore();
  }
  slipCtx.fillStyle = "rgba(0,240,255,0.16)"; slipCtx.fillRect(x0, 0, wWin, H);
  slipCtx.strokeStyle = "#00f0ff"; slipCtx.lineWidth = 2.5; slipCtx.strokeRect(x0 + 1, 1, Math.max(4, wWin - 2), H - 2);
  const px = (((STATE.video_start + curT) % tot) / tot) * W;
  slipCtx.strokeStyle = "#f4eb76"; slipCtx.lineWidth = 2; slipCtx.beginPath(); slipCtx.moveTo(px, 0); slipCtx.lineTo(px, H); slipCtx.stroke();
  document.getElementById("slipReadout").textContent = `${fmtMS(STATE.video_start)} → ${fmtMS(Math.min(tot, STATE.video_start + clipD))} / ${fmtMS(tot)}`;
}

slipWrap.addEventListener("pointerdown", (e) => {
  if (!STATE.has_video) return;
  const rect = slipWrap.getBoundingClientRect();
  const tot = Math.max(1, STATE.video_total_dur || 60), clipD = Math.min(tot, STATE.duration);
  const mx = e.clientX - rect.left, x0 = (STATE.video_start / tot) * rect.width, wWin = Math.max(16, (clipD / tot) * rect.width);
  slipDragging = true; slipWrap.style.cursor = "grabbing"; slipWrap.setPointerCapture(e.pointerId);
  if (mx < x0 || mx > x0 + wWin) setVideoStart((mx / rect.width) * tot - clipD * 0.5);
  slipOriginX = e.clientX; slipOriginStart = STATE.video_start;
});
slipWrap.addEventListener("pointermove", (e) => {
  if (!slipDragging) return;
  const rect = slipWrap.getBoundingClientRect();
  const tot = Math.max(1, STATE.video_total_dur || 60);
  setVideoStart(slipOriginStart + ((e.clientX - slipOriginX) / Math.max(1, rect.width)) * tot);
});
slipWrap.addEventListener("pointerup", () => { slipDragging = false; slipWrap.style.cursor = "grab"; });

// --- Waveform + Per-Cue Neon / Transparency / Disintegrate Wave Editor ---
let waveMode = "none"; // "none" | "neon" | "flash" | "opacity" | "disint"
let waveScope = "cue"; // "cue" (Whole Cue / Base Look) | "segment" (Selected KF Segment) | "full" (Full Timeline)
let selectedSegIdx = 0;
let activeCurveShape = "wave";
let globalFreqHz = 5.0;
let waveSelectTool = false;
let waveSelT0 = null;
let waveSelT1 = null;
let waveSelDragging = false;
let hoverPtIdx = -1;

function getWaveView() {
  const D = Math.max(0.5, Number(STATE?.duration || 10));
  const c = getSel();
  if (c && waveScope === "segment") {
    const segs = getCueSegments(c);
    const seg = segs[selectedSegIdx] || segs[0];
    if (seg) {
      const t0 = Math.max(0, Number(seg.t0));
      const t1 = Math.min(D, Math.max(t0 + 0.1, Number(seg.t1)));
      return { t0, t1, span: Math.max(0.1, t1 - t0), scoped: true, scope: "segment", cue: c, seg };
    }
  }
  if (c && waveScope === "cue") {
    const t0 = Math.max(0, Number(c.start || 0));
    const t1 = Math.min(D, Math.max(t0 + 0.15, Number(c.end || D)));
    return { t0, t1, span: Math.max(0.15, t1 - t0), scoped: true, scope: "cue", cue: c, seg: null };
  }
  return { t0: 0, t1: D, span: D, scoped: false, scope: "full", cue: c, seg: null };
}

function setWaveScope(sc) {
  waveScope = (sc === "segment" || sc === "full") ? sc : "cue";
  clearWaveRange();
  const sel = document.getElementById("waveScopeSel");
  if (sel) sel.value = waveScope;
  drawWave();
}

function toggleWaveSelectTool() {
  waveSelectTool = !waveSelectTool;
  const b = document.getElementById("btnWaveSelect");
  if (b) {
    b.style.background = waveSelectTool ? "#facc15" : "";
    b.style.color = waveSelectTool ? "#0b0d14" : "#fde047";
    b.style.fontWeight = waveSelectTool ? "800" : "";
  }
  waveWrap.style.cursor = waveSelectTool ? "col-resize" : "crosshair";
}

function clearWaveRange() {
  waveSelT0 = null; waveSelT1 = null; waveSelDragging = false;
  updateWaveRangeBadge();
  drawWave();
}

function getWaveRange() {
  if (waveSelT0 === null || waveSelT1 === null) return null;
  const a = Math.min(waveSelT0, waveSelT1), b = Math.max(waveSelT0, waveSelT1);
  if (b - a < 0.02) return null;
  return [a, b];
}

function updateWaveRangeBadge() {
  const badge = document.getElementById("waveRangeBadge");
  const txt = document.getElementById("waveRangeTxt");
  if (!badge || !txt) return;
  const r = getWaveRange();
  if (!r) { badge.style.display = "none"; return; }
  badge.style.display = "inline-flex";
  txt.textContent = `Range: ${r[0].toFixed(2)}s → ${r[1].toFixed(2)}s`;
}

function getAvailableWaveModes(c) {
  if (!c) return [];
  const modes = [];
  const segs = getCueSegments(c);
  const seg = segs[selectedSegIdx] || segs[0];
  const sfx = (c.seg_fx && seg && c.seg_fx[String(seg.idx)]) ? c.seg_fx[String(seg.idx)] : {};
  const m = c.neon_mode || "none";
  if (sfx.glow || m === "curve" || m === "flash" || m === "beat" || m === "steady") modes.push("neon");
  if (sfx.flash || m === "white_curve" || m === "white_flash") modes.push("flash");
  if (sfx.opacity || (sfx.fade && sfx.fade !== "none") || (c.opacity_curve && c.opacity_curve.length >= 2)) modes.push("opacity");
  if (sfx.disint || (c.disint_curve && c.disint_curve.length >= 2)) modes.push("disint");
  return modes;
}

function syncWaveTabs(preferMode) {
  const c = getSel();
  const avail = getAvailableWaveModes(c);
  if (preferMode && avail.includes(preferMode)) waveMode = preferMode;
  else if (!avail.includes(waveMode)) waveMode = avail[0] || "none";
  const box = document.getElementById("waveModeTabs");
  if (box) {
    const meta = {
      neon:    { lbl: "✨ Neon Glow",   col: "#ff85c0" },
      flash:   { lbl: "⚡ White Flash", col: "#facc15" },
      opacity: { lbl: "👁 Transparency",col: "#c084fc" },
      disint:  { lbl: "💨 Disintegrate",col: "#fb923c" },
    };
    box.innerHTML = avail.length
      ? avail.map(k => `<button class="${waveMode===k?'active':''}" style="${waveMode===k?('border-color:'+meta[k].col+';color:#fff;'):('color:'+meta[k].col+';')}" onclick="setWaveMode('${k}')">${meta[k].lbl}</button>`).join("")
      : `<span style="font-size:11px;color:#64748b;padding:2px 6px;">No active wave effects on this segment</span>`;
  }
  updateWaveTargetLabel();
}

function setWaveMode(mode) {
  const avail = getAvailableWaveModes(getSel());
  waveMode = avail.includes(mode) ? mode : (avail[0] || "none");
  dragPtIdx = -1; hoverPtIdx = -1;
  syncWaveTabs(waveMode);
  drawWave();
}

function updateWaveTargetLabel() {
  const lbl = document.getElementById("waveTargetLbl");
  if (!lbl) return;
  const c = getSel();
  const view = getWaveView();
  const selEl = document.getElementById("waveScopeSel");
  if (selEl) {
    selEl.value = waveScope;
    const segOpt = selEl.querySelector('option[value="segment"]');
    if (segOpt && c) {
      const segs = getCueSegments(c);
      const sg = segs[selectedSegIdx] || segs[0];
      segOpt.textContent = sg ? `✂️ Segment (${sg.label})` : "✂️ Selected Segment";
    }
  }
  const scopeTag = view.scope === "segment" && view.seg
    ? `${view.seg.label} (${view.t0.toFixed(2)}–${view.t1.toFixed(2)}s)`
    : (c ? `"${(c.text || c.image_name || "cue").replace(/\\n|\n/g, " ").slice(0, 18)}" (${Number(c.start).toFixed(1)}–${Number(c.end).toFixed(1)}s)` : "No cue selected");
  if (waveMode === "none") {
    lbl.style.color = "#94a3b8";
    lbl.textContent = c ? `${scopeTag} · Check an effect below to edit its wave` : "Select a text or image cue below";
  } else if (waveMode === "neon") {
    lbl.style.color = "#ff85c0";
    lbl.textContent = `Neon Glow · ${scopeTag}`;
  } else if (waveMode === "flash") {
    lbl.style.color = "#facc15";
    lbl.textContent = `White Flash · ${scopeTag}`;
  } else if (waveMode === "opacity") {
    lbl.style.color = "#c084fc";
    lbl.textContent = `Transparency · ${scopeTag}`;
  } else {
    lbl.style.color = "#fb923c";
    lbl.textContent = `Disintegrate (0%=Solid, 100%=Gone) · ${scopeTag}`;
  }
}

function getActiveWavePts(createIfMissing) {
  const c = getSel();
  if (!c || waveMode === "none") return null;
  const t0 = Number(Math.max(0, Number(c.start || 0)).toFixed(3));
  const t1 = Number(Math.max(t0 + 0.1, Number(c.end || STATE.duration)).toFixed(3));
  if (waveMode === "neon") {
    if (!c.neon_curve || c.neon_curve.length < 2) {
      if (!createIfMissing) {
        if (c.neon_mode === "curve" && STATE.neon_curve && STATE.neon_curve.length >= 2) {
          return STATE.neon_curve.filter(p => p.t >= t0 - 0.5 && p.t <= t1 + 0.5);
        }
        return [{ t: t0, v: 1 }, { t: t1, v: 1 }];
      }
      c.neon_curve = [{ t: t0, v: 1 }, { t: t1, v: 1 }];
    }
    return c.neon_curve;
  }
  if (waveMode === "flash") {
    if (!c.flash_curve || c.flash_curve.length < 2) {
      if (!createIfMissing) {
        if (c.neon_mode === "white_curve" && STATE.neon_curve && STATE.neon_curve.length >= 2) {
          return STATE.neon_curve.filter(p => p.t >= t0 - 0.5 && p.t <= t1 + 0.5);
        }
        return [{ t: t0, v: 0 }, { t: t1, v: 0 }];
      }
      c.flash_curve = [{ t: t0, v: 0 }, { t: t1, v: 0 }];
    }
    return c.flash_curve;
  }
  if (waveMode === "opacity") {
    if (!c.opacity_curve || c.opacity_curve.length < 2) {
      if (!createIfMissing) return [{ t: t0, v: 1 }, { t: t1, v: 1 }];
      c.opacity_curve = [{ t: t0, v: 1 }, { t: t1, v: 1 }];
    }
    return c.opacity_curve;
  }
  if (waveMode === "disint") {
    if (!c.disint_curve || c.disint_curve.length < 2) {
      if (!createIfMissing) return [{ t: t0, v: 0 }, { t: t1, v: 0 }];
      c.disint_curve = [{ t: t0, v: 0 }, { t: t1, v: 0 }];
    }
    return c.disint_curve;
  }
  return null;
}

function setActiveWavePts(pts) {
  const c = getSel();
  if (!c || waveMode === "none") return;
  if (waveMode === "neon") c.neon_curve = pts;
  else if (waveMode === "flash") c.flash_curve = pts;
  else if (waveMode === "opacity") c.opacity_curve = pts;
  else if (waveMode === "disint") c.disint_curve = pts;
}

function onFreqDial(val) {
  globalFreqHz = Math.max(0.5, parseFloat(val) || 5.0);
  document.getElementById("freqReadout").textContent = `${globalFreqHz.toFixed(1)} Hz`;
  const c = getSel();
  if (c) {
    c.flash_hz = globalFreqHz;
    const cueHzEl = document.getElementById("cueHzVal");
    if (cueHzEl) cueHzEl.textContent = `${globalFreqHz.toFixed(1)} Hz`;
    const cueHzRng = document.getElementById("cueHzRng");
    if (cueHzRng) cueHzRng.value = globalFreqHz;
  }
  if (activeCurveShape === "strobe" || activeCurveShape === "wave") {
    applyCurvePreset(activeCurveShape);
  } else {
    drawOverlay(curT);
  }
}

function buildPresetSegment(name, t0, t1) {
  const span = Math.max(0.02, t1 - t0);
  const seg = [];
  if (name === "flat") {
    seg.push({ t: Number(t0.toFixed(3)), v: 1.0 }, { t: Number(t1.toFixed(3)), v: 1.0 });
  } else if (name === "zero") {
    seg.push({ t: Number(t0.toFixed(3)), v: 0.0 }, { t: Number(t1.toFixed(3)), v: 0.0 });
  } else if (name === "ramp") {
    seg.push(
      { t: Number(t0.toFixed(3)), v: 0.05 },
      { t: Number((t0 + span * 0.4).toFixed(3)), v: 0.3 },
      { t: Number((t0 + span * 0.8).toFixed(3)), v: 0.95 },
      { t: Number(t1.toFixed(3)), v: 0.2 }
    );
  } else if (name === "drop") {
    seg.push(
      { t: Number(t0.toFixed(3)), v: 0.1 },
      { t: Number((t0 + span * 0.48).toFixed(3)), v: 0.15 },
      { t: Number((t0 + span * 0.52).toFixed(3)), v: 1.0 },
      { t: Number((t0 + span * 0.85).toFixed(3)), v: 0.85 },
      { t: Number(t1.toFixed(3)), v: 0.1 }
    );
  } else if (name === "strobe") {
    const n = Math.max(2, Math.min(160, Math.round(span * globalFreqHz * 2)));
    for (let i = 0; i <= n; i++) {
      seg.push({ t: Number((t0 + (i / n) * span).toFixed(3)), v: i % 2 === 0 ? 1.0 : 0.02 });
    }
  } else {
    const n = Math.max(2, Math.min(120, Math.round(span * globalFreqHz * 2)));
    for (let i = 0; i <= n; i++) {
      seg.push({ t: Number((t0 + (i / n) * span).toFixed(3)), v: Number((0.05 + 0.95 * (0.5 + 0.5 * Math.cos(i * Math.PI))).toFixed(3)) });
    }
  }
  return seg;
}

function applyCurvePreset(name) {
  activeCurveShape = name;
  const view = getWaveView();
  const D = STATE.duration;
  const rng = getWaveRange();
  if (!rng) {
    if (view.scoped) {
      setActiveWavePts(buildPresetSegment(name, view.t0, view.t1));
    } else {
      setActiveWavePts(buildPresetSegment(name, 0, D));
    }
  } else {
    const [t0, t1] = rng;
    const defV = waveMode === "disint" ? 0 : 1;
    const cur = getActiveWavePts(true) || [{ t: view.t0, v: defV }, { t: view.t1, v: defV }];
    const eps = 0.005;
    const vBefore = Number(evalCurveJS(Math.max(0, t0 - eps), cur).toFixed(3));
    const vAfter = Number(evalCurveJS(Math.min(D, t1 + eps), cur).toFixed(3));
    const before = cur.filter(p => p.t < t0 - eps);
    const after = cur.filter(p => p.t > t1 + eps);
    const seg = buildPresetSegment(name, t0, t1);
    const merged = [];
    if (before.length) merged.push(...before);
    else if (t0 > view.t0 + eps) merged.push({ t: Number(view.t0.toFixed(3)), v: vBefore });
    if (t0 > view.t0 + eps) merged.push({ t: Number((t0 - eps).toFixed(3)), v: vBefore });
    merged.push(...seg);
    if (t1 < view.t1 - eps) merged.push({ t: Number((t1 + eps).toFixed(3)), v: vAfter });
    if (after.length) merged.push(...after);
    else if (t1 < view.t1 - eps) merged.push({ t: Number(view.t1.toFixed(3)), v: vAfter });
    merged.sort((a, b) => a.t - b.t);
    setActiveWavePts(merged);
  }
  drawWave(); drawOverlay(curT);
}

function drawWave() {
  syncWaveTabs();
  updateWaveRangeBadge();
  const W = waveWrap.clientWidth || 700, H = waveWrap.clientHeight || 175;
  if (waveCanvas.width !== W || waveCanvas.height !== H) { waveCanvas.width = W; waveCanvas.height = H; }
  waveCtx.fillStyle = "#080b12"; waveCtx.fillRect(0, 0, W, H);
  const padT = 26, padB = 14, innerH = H - padT - padB;
  const view = getWaveView();
  const xOf = (t) => ((t - view.t0) / view.span) * W;
  const yOf = (v) => padT + (1 - v) * innerH;

  // Beat grid within current view
  const bd = 60 / Math.max(40, STATE.bpm || 155);
  const bStart = Math.max(0, Math.floor(view.t0 / bd));
  const bEnd = Math.ceil(view.t1 / bd);
  for (let b = bStart; b <= bEnd; b++) {
    const tBeat = b * bd;
    if (tBeat < view.t0 - 0.001 || tBeat > view.t1 + 0.001) continue;
    const x = xOf(tBeat);
    waveCtx.strokeStyle = (b % 4 === 0) ? "rgba(255,255,255,0.18)" : "rgba(255,255,255,0.06)";
    waveCtx.beginPath(); waveCtx.moveTo(x, padT); waveCtx.lineTo(x, H - padB); waveCtx.stroke();
  }
  // Zoomed audio waveform
  const wf = STATE.waveform || [];
  if (wf.length > 0) {
    const i0 = Math.max(0, Math.floor((view.t0 / Math.max(0.1, STATE.duration)) * wf.length));
    const i1 = Math.min(wf.length, Math.ceil((view.t1 / Math.max(0.1, STATE.duration)) * wf.length));
    const sliceLen = Math.max(1, i1 - i0);
    const bw = W / sliceLen;
    waveCtx.fillStyle = "rgba(0,240,255,0.28)";
    for (let i = i0; i < i1; i++) {
      const h = wf[i] * innerH * 0.8;
      waveCtx.fillRect((i - i0) * bw, padT + (innerH - h) / 2, Math.max(1, bw - 1), h);
    }
  }
  // Keyframe vertical markers & active segment band for selected cue!
  const selCue = getSel();
  if (selCue && selCue.path && selCue.path.length >= 2) {
    const kfs = [...selCue.path].sort((a, b) => Number(a.t) - Number(b.t));
    if (selectedSegIdx >= 0 && selectedSegIdx < kfs.length - 1) {
      const sx0 = Math.max(0, xOf(kfs[selectedSegIdx].t)), sx1 = Math.min(W, xOf(kfs[selectedSegIdx + 1].t));
      if (sx1 > sx0) {
        waveCtx.fillStyle = "rgba(56, 189, 248, 0.10)";
        waveCtx.fillRect(sx0, padT, sx1 - sx0, innerH);
      }
    }
    waveCtx.save();
    waveCtx.setLineDash([4, 4]);
    for (let ki = 0; ki < kfs.length; ki++) {
      const kx = xOf(Number(kfs[ki].t));
      if (kx < -2 || kx > W + 2) continue;
      waveCtx.strokeStyle = (ki === selectedPathIdx) ? "#00f0ff" : "rgba(244,235,118,0.65)";
      waveCtx.lineWidth = (ki === selectedPathIdx) ? 2 : 1.2;
      waveCtx.beginPath(); waveCtx.moveTo(kx, padT); waveCtx.lineTo(kx, H - padB); waveCtx.stroke();
      waveCtx.fillStyle = "#f4eb76";
      waveCtx.font = "bold 9.5px ui-monospace,monospace";
      waveCtx.fillText(`KF${ki + 1}`, Math.min(W - 26, Math.max(2, kx + 3)), padT + 11);
    }
    waveCtx.restore();
  }
  // Selected Range Highlight Band
  const rng = getWaveRange();
  if (rng) {
    const rx0 = xOf(rng[0]), rx1 = xOf(rng[1]);
    waveCtx.fillStyle = "rgba(250, 204, 21, 0.16)";
    waveCtx.fillRect(rx0, padT, Math.max(2, rx1 - rx0), innerH);
    waveCtx.strokeStyle = "#facc15";
    waveCtx.lineWidth = 2;
    waveCtx.beginPath();
    waveCtx.moveTo(rx0, padT); waveCtx.lineTo(rx0, H - padB);
    waveCtx.moveTo(rx1, padT); waveCtx.lineTo(rx1, H - padB);
    waveCtx.stroke();
  }
  // Cue bars along top strip (only selected cue when Focused, all cues when Full Timeline)
  const cuesToShow = view.scoped && view.cue ? [view.cue] : STATE.cues;
  for (const c of cuesToShow) {
    const x0 = Math.max(0, xOf(c.start)), x1 = Math.min(W, xOf(c.end)), sel = c.id === selectedId;
    if (x1 < 0 || x0 > W) continue;
    waveCtx.fillStyle = sel ? "rgba(244,235,118,0.35)" : "rgba(0,240,255,0.18)";
    waveCtx.fillRect(x0, 3, Math.max(6, x1 - x0), 19);
    waveCtx.strokeStyle = sel ? "#f4eb76" : (c.color || "#00f0ff");
    waveCtx.lineWidth = sel ? 1.8 : 1; waveCtx.strokeRect(x0, 3, Math.max(6, x1 - x0), 19);
    waveCtx.fillStyle = "#fff"; waveCtx.font = "bold 10px Inter,sans-serif";
    waveCtx.fillText((c.text || c.image_name || "cue").replace(/\\n|\n/g, " ").slice(0, 28), x0 + 4, 16);
  }
  // Active automation curve — strictly clipped to selected cue/segment lifespan!
  const ptsRaw = getActiveWavePts(false) || [];
  const clipT0 = view.scope === "segment" ? view.t0 : (view.cue ? Number(view.cue.start || 0) : view.t0);
  const clipT1 = view.scope === "segment" ? view.t1 : (view.cue ? Number(view.cue.end || STATE.duration) : view.t1);
  const clipX0 = Math.max(0, xOf(clipT0));
  const clipX1 = Math.min(W, xOf(clipT1));
  const pts = ptsRaw;
  const isOp = waveMode === "opacity";
  const isDis = waveMode === "disint";
  const isFl = waveMode === "flash";
  const fillCol = isDis ? "rgba(251,146,60,0.22)" : (isOp ? "rgba(192,132,252,0.20)" : (isFl ? "rgba(250,204,21,0.20)" : "rgba(255,45,149,0.18)"));
  const lineCol = isDis ? "#fb923c" : (isOp ? "#c084fc" : (isFl ? "#facc15" : "#ff2d95"));
  const dotCol  = isDis ? "#fed7aa" : (isOp ? "#e9d5ff" : (isFl ? "#fef08a" : "#ff85c0"));
  if (pts.length >= 2 && clipX1 > clipX0) {
    waveCtx.save();
    waveCtx.beginPath();
    waveCtx.rect(clipX0, padT - 4, clipX1 - clipX0, innerH + 8);
    waveCtx.clip();

    waveCtx.beginPath();
    waveCtx.moveTo(xOf(pts[0].t), H - padB);
    for (const p of pts) waveCtx.lineTo(xOf(p.t), yOf(p.v));
    waveCtx.lineTo(xOf(pts[pts.length - 1].t), H - padB);
    waveCtx.closePath();
    waveCtx.fillStyle = fillCol;
    waveCtx.fill();

    waveCtx.beginPath();
    for (let i = 0; i < pts.length; i++) {
      const x = xOf(pts[i].t), y = yOf(pts[i].v);
      if (i === 0) waveCtx.moveTo(x, y); else waveCtx.lineTo(x, y);
    }
    waveCtx.strokeStyle = lineCol; waveCtx.lineWidth = 2.5; waveCtx.stroke();
    waveCtx.restore();

    for (let i = 0; i < pts.length; i++) {
      if (pts[i].t < clipT0 - 0.005 || pts[i].t > clipT1 + 0.005) continue;
      const pxDot = xOf(pts[i].t), pyDot = yOf(pts[i].v);
      if (pxDot < -12 || pxDot > W + 12) continue;
      const isHot = (i === dragPtIdx || i === hoverPtIdx);
      if (isHot) {
        waveCtx.beginPath();
        waveCtx.arc(pxDot, pyDot, 12, 0, Math.PI * 2);
        waveCtx.fillStyle = isDis ? "rgba(251,146,60,0.34)" : (isOp ? "rgba(192,132,252,0.30)" : "rgba(255,45,149,0.32)");
        waveCtx.fill();
      }
      waveCtx.beginPath();
      waveCtx.arc(pxDot, pyDot, isHot ? 7.5 : 5, 0, Math.PI * 2);
      waveCtx.fillStyle = isHot ? "#ffffff" : dotCol; waveCtx.fill();
      waveCtx.strokeStyle = isHot ? lineCol : "#fff"; waveCtx.lineWidth = isHot ? 2.5 : 1.5; waveCtx.stroke();
      if (isHot) {
        const tip = `${pts[i].t.toFixed(2)}s · ${Math.round(pts[i].v * 100)}%`;
        waveCtx.font = "bold 10.5px ui-monospace,monospace";
        const tw = waveCtx.measureText(tip).width + 10;
        const tx = Math.max(4, Math.min(W - tw - 4, pxDot - tw / 2));
        const ty = Math.max(padT + 2, pyDot - 26);
        waveCtx.fillStyle = "rgba(8,11,18,0.92)";
        waveCtx.fillRect(tx, ty, tw, 18);
        waveCtx.strokeStyle = lineCol; waveCtx.lineWidth = 1;
        waveCtx.strokeRect(tx, ty, tw, 18);
        waveCtx.fillStyle = "#ffffff";
        waveCtx.fillText(tip, tx + 5, ty + 13);
      }
    }
  }
  // Bottom time ruler (shows exact start/mid/end of focused cue or timeline)
  waveCtx.fillStyle = "#64748b";
  waveCtx.font = "10px ui-monospace,monospace";
  waveCtx.fillText(`${view.t0.toFixed(2)}s`, 4, H - 2);
  waveCtx.fillText(`${((view.t0 + view.t1) / 2).toFixed(2)}s`, W / 2 - 16, H - 2);
  waveCtx.fillText(`${view.t1.toFixed(2)}s`, W - 40, H - 2);
  // Playhead with draggable top handle triangle
  const px = xOf(curT);
  if (px >= -2 && px <= W + 2) {
    waveCtx.strokeStyle = "#ffffff"; waveCtx.lineWidth = 2;
    waveCtx.beginPath(); waveCtx.moveTo(px, 0); waveCtx.lineTo(px, H); waveCtx.stroke();
    waveCtx.fillStyle = "#00f0ff";
    waveCtx.beginPath(); waveCtx.moveTo(px - 12, 0); waveCtx.lineTo(px + 12, 0); waveCtx.lineTo(px, 16); waveCtx.closePath(); waveCtx.fill();
  }
}

function scrubByWheelDelta(deltaPx) {
  if (!STATE || !STATE.duration) return;
  if (playing) togglePlay();
  const secPer100px = Math.max(0.10, Math.min(0.65, STATE.duration * 0.08));
  const dt = (deltaPx / 100) * secPer100px;
  const next = Math.max(0, Math.min(STATE.duration, curT + dt));
  seekTo(Number(next.toFixed(3)));
}

waveWrap.addEventListener("wheel", (e) => {
  e.preventDefault();
  e.stopPropagation();
  const raw = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
  scrubByWheelDelta(raw);
}, { passive: false });

window.addEventListener("wheel", (e) => {
  const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
  if (tag === "input" || tag === "textarea" || tag === "select") return;
  const isHorizSwipe = Math.abs(e.deltaX) > Math.abs(e.deltaY) && Math.abs(e.deltaX) > 1;
  if (e.shiftKey || isHorizSwipe) {
    e.preventDefault();
    const raw = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
    scrubByWheelDelta(raw);
  }
}, { passive: false });

waveWrap.addEventListener("pointerdown", (e) => {
  const rect = waveWrap.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const padT = 26, padB = 14, innerH = rect.height - padT - padB;
  const view = getWaveView();
  const xOf = (t) => ((t - view.t0) / view.span) * rect.width;
  const yOf = (v) => padT + (1 - v) * innerH;
  const clickT = Math.max(view.t0, Math.min(view.t1, view.t0 + (mx / rect.width) * view.span));

  // Range selection mode (button toggled OR Shift+Drag / Alt+Drag)
  if (my >= padT && (waveSelectTool || e.shiftKey || e.altKey)) {
    waveSelDragging = true;
    waveSelT0 = clickT;
    waveSelT1 = clickT;
    waveWrap.setPointerCapture(e.pointerId);
    waveWrap.style.cursor = "col-resize";
    drawWave();
    return;
  }

  // Dragging top bar OR near playhead line smoothly scrubs the playhead!
  if (my < padT || Math.abs(mx - xOf(curT)) <= 16) {
    scrubDragging = true;
    waveWrap.setPointerCapture(e.pointerId);
    waveWrap.style.cursor = "ew-resize";
    seekTo(clickT);
    return;
  }
  const pts = getActiveWavePts(true);
  if (!pts) return;
  // Hit test existing curve point (generous 15px radius!)
  for (let i = 0; i < pts.length; i++) {
    if (Math.hypot(mx - xOf(pts[i].t), my - yOf(pts[i].v)) <= 15) {
      dragPtIdx = i; hoverPtIdx = i;
      waveWrap.setPointerCapture(e.pointerId);
      waveWrap.style.cursor = "grabbing";
      drawWave();
      return;
    }
  }
  // Add new curve point right where clicked + seek there!
  const t = clickT;
  const v = Math.max(0, Math.min(1, 1 - (my - padT) / Math.max(1, innerH)));
  pts.push({ t: Number(t.toFixed(3)), v: Number(v.toFixed(3)) });
  pts.sort((a, b) => a.t - b.t);
  dragPtIdx = pts.findIndex(p => Math.abs(p.t - t) < 0.002);
  hoverPtIdx = dragPtIdx;
  waveWrap.setPointerCapture(e.pointerId);
  waveWrap.style.cursor = "grabbing";
  seekTo(t);
});

waveWrap.addEventListener("pointermove", (e) => {
  const rect = waveWrap.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const padT = 26, padB = 14, innerH = rect.height - padT - padB;
  const view = getWaveView();
  const xOf = (t) => ((t - view.t0) / view.span) * rect.width;
  const yOf = (v) => padT + (1 - v) * innerH;
  const hoverT = Math.max(view.t0, Math.min(view.t1, view.t0 + (mx / rect.width) * view.span));

  if (waveSelDragging) {
    waveSelT1 = hoverT;
    waveWrap.style.cursor = "col-resize";
    drawWave();
    return;
  }
  if (scrubDragging) {
    waveWrap.style.cursor = "ew-resize";
    seekTo(hoverT);
    return;
  }
  if (dragPtIdx >= 0) {
    const pts = getActiveWavePts(true);
    if (!pts || !pts[dragPtIdx]) return;
    const v = Math.max(0, Math.min(1, 1 - (my - padT) / Math.max(1, innerH)));
    pts[dragPtIdx].v = Number(v.toFixed(3));
    if (dragPtIdx > 0 && dragPtIdx < pts.length - 1) {
      const tMin = pts[dragPtIdx - 1].t + 0.02, tMax = pts[dragPtIdx + 1].t - 0.02;
      pts[dragPtIdx].t = Number(Math.max(tMin, Math.min(tMax, hoverT)).toFixed(3));
    }
    waveWrap.style.cursor = "grabbing";
    drawWave(); drawOverlay(curT);
    return;
  }

  // Hover state: dynamic cursor + dot highlight!
  let nextHover = -1;
  if (my >= padT && (waveSelectTool || e.shiftKey || e.altKey)) {
    waveWrap.style.cursor = "col-resize";
  } else if (my < padT || Math.abs(mx - xOf(curT)) <= 16) {
    waveWrap.style.cursor = "ew-resize";
  } else {
    const pts = getActiveWavePts(false) || [];
    for (let i = 0; i < pts.length; i++) {
      if (Math.hypot(mx - xOf(pts[i].t), my - yOf(pts[i].v)) <= 15) {
        nextHover = i; break;
      }
    }
    waveWrap.style.cursor = nextHover >= 0 ? "grab" : "crosshair";
  }
  if (nextHover !== hoverPtIdx) {
    hoverPtIdx = nextHover;
    drawWave();
  }
});

waveWrap.addEventListener("pointerup", () => {
  if (waveSelDragging) {
    waveSelDragging = false;
    if (!getWaveRange()) { waveSelT0 = null; waveSelT1 = null; }
    updateWaveRangeBadge();
    drawWave();
  }
  dragPtIdx = -1; scrubDragging = false;
  waveWrap.style.cursor = waveSelectTool ? "col-resize" : "crosshair";
});
waveWrap.addEventListener("pointerleave", () => {
  if (hoverPtIdx !== -1) { hoverPtIdx = -1; drawWave(); }
});
waveWrap.addEventListener("dblclick", (e) => {
  const rect = waveWrap.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const padT = 26, padB = 14, innerH = rect.height - padT - padB;
  const view = getWaveView();
  const xOf = (t) => ((t - view.t0) / view.span) * rect.width, yOf = (v) => padT + (1 - v) * innerH;
  const pts = getActiveWavePts(false);
  if (!pts) return;
  for (let i = 1; i < pts.length - 1; i++) {
    if (Math.hypot(mx - xOf(pts[i].t), my - yOf(pts[i].v)) <= 15) {
      pts.splice(i, 1); hoverPtIdx = -1; drawWave(); drawOverlay(curT); return;
    }
  }
});

// --- Text Cues ---
function getSel() { return STATE.cues.find(c => c.id === selectedId); }
function addCue() {
  const id = "cue-" + Date.now().toString(36);
  const s = Number(curT.toFixed(2)), e = Number(Math.min(STATE.duration, s + 1.3).toFixed(2));
  STATE.cues.push({ id, text: "New Text", start: s, end: e, x_pct: 50, y_pct: 48, end_x_pct: 50, end_y_pct: 48, font_size: 90, font: "ArchivoBlack", color: "#FFFFFF", neon_mode: "none", motion_mode: "drift", motion_amp: 1.4, flash_hz: 5.0, dim_floor: 0.14, uppercase: false });
  selectedId = id; renderCues(); drawOverlay(curT); drawWave();
}
function pinTrackPos(which) {
  const c = getSel(); if (!c) return;
  const [xp, yp] = cuePosJS(c, curT);
  if (which === "start") { c.x_pct = Math.round(xp); c.y_pct = Math.round(yp); seekTo(c.start); }
  else { c.end_x_pct = Math.round(xp); c.end_y_pct = Math.round(yp); seekTo(c.end); }
  if (!c.motion_mode || c.motion_mode === "static") c.motion_mode = "track";
  renderCues(); drawOverlay(curT);
}
function setCueBound(k) {
  const c = getSel(); if (!c) return;
  c[k] = Number(curT.toFixed(2));
  if (c.end <= c.start) c.end = Number(Math.min(STATE.duration, c.start + 0.5).toFixed(2));
  renderCues(); drawOverlay(curT); drawWave();
}
let copiedPos = null;
function copyCuePos() {
  const c = getSel(); if (!c) return;
  const isImg = c.kind === "image";
  copiedPos = { x: Number(c.x_pct ?? 50), y: Number(c.y_pct ?? 48), sz: Number(isImg ? (c.img_width_pct || 34) : (c.font_size || 90)), isImg };
  try { localStorage.setItem("rvs_copied_pos", JSON.stringify(copiedPos)); } catch (e) {}
  document.getElementById("status").textContent = `Copied Pos: X=${copiedPos.x.toFixed(1)}%, Y=${copiedPos.y.toFixed(1)}%, Size=${copiedPos.sz}`;
}
function pasteCuePos() {
  const c = getSel(); if (!c) return;
  let p = copiedPos;
  if (!p) { try { p = JSON.parse(localStorage.getItem("rvs_copied_pos") || "null"); } catch (e) {} }
  if (!p) { document.getElementById("status").textContent = "Copy a position first!"; return; }
  c.x_pct = p.x; c.y_pct = p.y;
  if (c.kind === "image" && p.isImg) c.img_width_pct = p.sz;
  else if (c.kind !== "image" && !p.isImg) c.font_size = p.sz;
  renderCues(); drawOverlay(curT);
  document.getElementById("status").textContent = `Pasted Pos: X=${p.x.toFixed(1)}%, Y=${p.y.toFixed(1)}%`;
}

function updCue(k, v) {
  const c = getSel(); if (!c) return;
  c[k] = v;
  if ((k === "img_width_pct" || k === "font_size") && (c.motion_mode === "path" || c.motion_mode === "path_drift") && autoKeyPath) {
    const [xp, yp] = cuePosJS(c, curT);
    upsertPathKey(c, curT, Math.round(xp), Math.round(yp), v);
  }
  renderCues(true); drawOverlay(curT); drawWave();
}
function getCueSegments(c) {
  if (!c) return [];
  const kfs = (c.path && c.path.length >= 2) ? [...c.path].sort((a, b) => Number(a.t) - Number(b.t)) : [];
  if (kfs.length >= 2) {
    const segs = [];
    for (let i = 0; i < kfs.length - 1; i++) {
      segs.push({ idx: i, label: `KF ${i + 1}→${i + 2}`, t0: Number(kfs[i].t), t1: Number(kfs[i + 1].t) });
    }
    const lastT = Number(kfs[kfs.length - 1].t);
    if (Number(c.end) > lastT + 0.05) {
      segs.push({ idx: kfs.length - 1, label: `KF ${kfs.length}→End`, t0: lastT, t1: Number(c.end) });
    }
    return segs;
  }
  return [{ idx: 0, label: "Start→End", t0: Number(c.start || 0), t1: Number(c.end || STATE.duration) }];
}

function selectSeg(idx) {
  selectedSegIdx = idx;
  const c = getSel();
  const segs = getCueSegments(c);
  const seg = segs[idx];
  renderCues();
  if (seg) seekTo(seg.t0);
  else drawWave();
}

function setSegFxField(idx, field, val) {
  const c = getSel();
  if (!c) return;
  if (!c.seg_fx) c.seg_fx = {};
  const k = String(idx);
  if (!c.seg_fx[k]) c.seg_fx[k] = {};
  c.seg_fx[k][field] = val;
  if (field === "disint" && val && !c.seg_fx[k].disint_style) {
    c.seg_fx[k].disint_style = "ash";
    c.seg_fx[k].disint_dir = "right";
    c.seg_fx[k].disint_mode = "auto";
  }
  let prefer = null;
  if (field === "glow" && val) prefer = "neon";
  else if (field === "flash" && val) prefer = "flash";
  else if ((field === "opacity" && val) || (field === "fade" && val && val !== "none")) prefer = "opacity";
  else if (field === "disint" && val) prefer = "disint";
  syncWaveTabs(prefer);
  renderCues();
  drawOverlay(curT);
  drawWave();
  _autoSaveTick();
}

function clearSegFx(idx) {
  const c = getSel();
  if (!c || !c.seg_fx) return;
  delete c.seg_fx[String(idx)];
  syncWaveTabs();
  renderCues();
  drawOverlay(curT);
  drawWave();
  _autoSaveTick();
}

function delCue() { STATE.cues = STATE.cues.filter(c => c.id !== selectedId); selectedId = STATE.cues[0]?.id || null; renderCues(); drawOverlay(curT); drawWave(); }

function renderCues(chipsOnly) {
  const ch = document.getElementById("chips"); ch.innerHTML = "";
  for (const c of STATE.cues) {
    const b = document.createElement("button");
    b.className = "chip" + (c.id === selectedId ? " active" : "");
    b.textContent = `${c.text.replace(/\\n|\n/g, " / ").slice(0, 20) || "(empty)"} (${c.start.toFixed(1)}–${c.end.toFixed(1)}s)`;
    b.onclick = () => {
      if (selectedId === c.id) { selectedId = null; selectedPathIdx = -1; selectedSegIdx = 0; clearWaveRange(); renderCues(); drawOverlay(curT); drawWave(); return; }
      selectedId = c.id; selectedPathIdx = -1; selectedSegIdx = 0; clearWaveRange(); renderCues(); seekTo(c.start);
    };
    ch.appendChild(b);
  }
  if (chipsOnly) return;
  const el = document.getElementById("insp"), c = getSel();
  if (!c) { el.innerHTML = "<span style='color:#94a3b8;font-size:12px;'>Click '+ Add Text at Playhead' to add a timed neon text cue.</span>"; return; }
  const isImg = c.kind === "image";
  const pathPts = c.path || [];
  const pathCount = pathPts.length;
  const selPt = (selectedPathIdx >= 0 && selectedPathIdx < pathCount) ? pathPts[selectedPathIdx] : null;
  const pathEditorHtml = (c.motion_mode === "path" || c.motion_mode === "path_drift") ? `
    <div style="margin-bottom:8px;padding:8px 10px;background:#0a0e18;border:1px solid #28324a;border-radius:8px;">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
        <span style="font-size:11px;color:#f4eb76;font-weight:700;">CONTOUR KEYFRAMES (${pathCount}) — Click to Jump &amp; Edit, Click Again to Unselect</span>
        <div style="display:flex;gap:5px;flex-wrap:wrap;">
          ${pathPts.map((p, i) => `
            <span style="display:inline-flex;align-items:center;background:${i===selectedPathIdx?'rgba(0,240,255,0.18)':'#171c2b'};border:1px solid ${i===selectedPathIdx?'#00f0ff':'#2f3a56'};border-radius:999px;overflow:hidden;">
              <button style="border:none;background:transparent;padding:3px 7px;font-size:11px;color:${i===selectedPathIdx?'#00f0ff':'#e2e8f0'};" onclick="selectPathKey(${i})">#${i+1} · ${Number(p.t).toFixed(2)}s</button>
              <button style="border:none;background:transparent;padding:3px 6px 3px 2px;font-size:11px;color:#f87171;" title="Remove keyframe #${i+1}" onclick="deletePathKey(${i})">✕</button>
            </span>
          `).join("") || "<span style='color:#64748b;font-size:11px;'>No keyframes yet — scrub &amp; drag on preview or click + Keyframe Here</span>"}
        </div>
      </div>
      ${selPt ? `
      <div style="display:grid;grid-template-columns:repeat(6,1fr) auto;gap:8px;align-items:end;padding-top:6px;border-top:1px solid #1e263b;">
        <div class="field"><label>KF #${selectedPathIdx+1} Time (s)</label><input type="number" step="0.05" value="${selPt.t}" onchange="updatePathKeyField(${selectedPathIdx},'t',this.value);renderCues();" /></div>
        <div class="field"><label>X (%)</label><input type="number" step="1" min="0" max="100" value="${selPt.x}" oninput="updatePathKeyField(${selectedPathIdx},'x',this.value)" /></div>
        <div class="field"><label>Y (%)</label><input type="number" step="1" min="0" max="100" value="${selPt.y}" oninput="updatePathKeyField(${selectedPathIdx},'y',this.value)" /></div>
        <div class="field"><label>Size (${isImg?'%':'px'})</label><input type="number" step="1" value="${selPt.s ?? (isImg?(c.img_width_pct||34):(c.font_size||90))}" oninput="updatePathKeyField(${selectedPathIdx},'s',this.value)" /></div>
        <div class="field"><label>Spin (°) <button style="padding:0 5px;font-size:10px;margin-left:3px;border-color:#00f0ff;color:#00f0ff;" onclick="updatePathKeyField(${selectedPathIdx},'r', (Number(${selPt.r ?? (c.rotation||0)})+360)); renderCues();">+360°</button></label><input type="number" step="15" value="${selPt.r ?? (c.rotation||0)}" oninput="updatePathKeyField(${selectedPathIdx},'r',this.value)" /></div>
        <div class="field"><label title="Layer depth at this keyframe (higher = in front, lower = behind)">Layer Z</label><input type="number" step="1" value="${selPt.z ?? (c.z_index||0)}" oninput="updatePathKeyField(${selectedPathIdx},'z',this.value)" /></div>
        <button class="danger" style="height:30px;padding:0 10px;" onclick="deletePathKey(${selectedPathIdx})">Remove #${selectedPathIdx+1}</button>
      </div>` : ""}
    </div>` : "";

  el.innerHTML = `
    <div class="grid3" style="margin-bottom:8px;">
      <div class="field" style="grid-column:span 2;">
        ${isImg
          ? `<label>Image Overlay Asset + Group Label (Moves Together)</label>
             <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
               <span style="color:var(--cyan);font-size:12px;font-family:ui-monospace,monospace;">🖼 ${c.image_name}</span>
               <input type="text" placeholder="Group label (e.g. Reddit Warnings)" value="${(c.label_text||'').replace(/"/g, '&quot;')}" style="flex:1;min-width:140px;font-size:11.5px;" oninput="updCue('label_text', this.value)" />
               <select style="font-size:11px;padding:2px 5px;" onchange="updCue('label_pos', this.value)">
                 <option value="above" ${(c.label_pos||'above')==='above'?'selected':''}>Label Above</option>
                 <option value="below" ${c.label_pos==='below'?'selected':''}>Label Below</option>
               </select>
               <input type="number" min="16" max="120" step="2" value="${c.label_size||42}" title="Label font size (px)" style="width:54px;font-size:11px;" oninput="updCue('label_size', parseFloat(this.value)||42)" />
             </div>`
          : `<label>Text (use \\n for 2 lines)</label><input type="text" value="${(c.text||'').replace(/"/g, '&quot;')}" oninput="updCue('text', this.value)" />`
        }
      </div>
      <div class="field"><label title="Applies across the entire cue; stack per-keyframe effects in the Segment Effects panel below">Base Look (Whole Cue)</label>
        <select onchange="updCue('neon_mode', this.value); syncWaveTabs(); drawWave();">
          <option value="none" ${c.neon_mode==='none'?'selected':''}>Clean Stroke (Default)</option>
          <option value="clean_shadow" ${c.neon_mode==='clean_shadow'?'selected':''}>Clean + Soft Shadow</option>
          <option value="white_flash" ${c.neon_mode==='white_flash'?'selected':''}>Whole Cue: ⚡ White Flash (Auto Hz)</option>
          <option value="white_curve" ${c.neon_mode==='white_curve'?'selected':''}>Whole Cue: ⚡ White Flash (Wave)</option>
          <option value="curve" ${c.neon_mode==='curve'?'selected':''}>Whole Cue: ✨ Neon Glow (Wave)</option>
          <option value="flash" ${c.neon_mode==='flash'?'selected':''}>Whole Cue: ✨ Neon Flash (Auto Hz)</option>
          <option value="beat" ${c.neon_mode==='beat'?'selected':''}>Whole Cue: ✨ Neon Beat Pulse</option>
          <option value="steady" ${c.neon_mode==='steady'?'selected':''}>Whole Cue: ✨ Neon Steady</option>
        </select>
      </div>
    </div>
    <div class="grid3" style="margin-bottom:8px;">
      <div class="field"><label>Motion / Contour Path</label>
        <select onchange="updCue('motion_mode', this.value); renderCues();">
          <option value="static" ${(c.motion_mode||'static')==='static'?'selected':''}>Static</option>
          <option value="drift" ${c.motion_mode==='drift'?'selected':''}>Organic Drift (Slight Random Motion)</option>
          <option value="track" ${c.motion_mode==='track'?'selected':''}>Start → End Linear Track</option>
          <option value="track_drift" ${c.motion_mode==='track_drift'?'selected':''}>Start → End Track + Drift</option>
          <option value="path" ${c.motion_mode==='path'?'selected':''}>Motion Contour Path (Multi-Point Curve)</option>
          <option value="path_drift" ${c.motion_mode==='path_drift'?'selected':''}>Motion Contour Path + Drift</option>
        </select>
      </div>
      <div class="field"><label>Contour Keyframes (${pathCount} pts · Scrub &amp; Drag!)</label>
        <div style="display:flex;gap:5px;align-items:center;">
          <button style="flex:1;font-size:11px;padding:4px 6px;border-color:#f4eb76;color:#f4eb76;" onclick="addPathKeyHere()">+ Keyframe Here</button>
          <button style="font-size:11px;padding:4px 6px;" onclick="clearPathKeys()">Clear</button>
          <label style="flex-direction:row;align-items:center;gap:4px;font-size:11px;cursor:pointer;" title="Automatically record contour keyframe whenever you drag at a new time">
            <input type="checkbox" ${autoKeyPath?'checked':''} onchange="autoKeyPath=this.checked" /> Auto
          </label>
        </div>
      </div>
      <div class="field"><label>Drift Amount (${Number(c.motion_amp??1.6).toFixed(1)}%)</label>
        <input type="range" min="0.2" max="5.0" step="0.2" value="${c.motion_amp??1.6}" oninput="updCue('motion_amp', parseFloat(this.value)); this.previousElementSibling.textContent='Drift Amount ('+parseFloat(this.value).toFixed(1)+'%)';" />
      </div>
    </div>
    ${pathEditorHtml}
    ${(() => {
      const segs = getCueSegments(c);
      if (selectedSegIdx >= segs.length) selectedSegIdx = 0;
      const activeSeg = segs[selectedSegIdx] || segs[0];
      const fx = (c.seg_fx && c.seg_fx[String(activeSeg.idx)]) ? c.seg_fx[String(activeSeg.idx)] : {};
      const segBadges = (idx) => {
        const f = (c.seg_fx && c.seg_fx[String(idx)]) || {};
        return (f.glow ? "✨" : "") + (f.flash ? "⚡" : "") + ((f.opacity || (f.fade && f.fade !== "none")) ? "👁" : "") + (f.disint ? "💨" : "");
      };
      return `
      <div style="margin-bottom:8px;padding:8px 10px;background:#0a0e18;border:1px solid #2b3856;border-radius:8px;">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
          <span style="font-size:11px;color:#38bdf8;font-weight:700;">✨ SEGMENT EFFECTS — Editing <span style="color:#fff;background:rgba(56,189,248,0.22);padding:1px 6px;border-radius:4px;">${activeSeg.label} (${activeSeg.t0.toFixed(2)}s–${activeSeg.t1.toFixed(2)}s)</span> ONLY</span>
          <div style="display:flex;gap:4px;flex-wrap:wrap;">
            ${segs.map((s) => {
              const bd = segBadges(s.idx);
              const isA = s.idx === activeSeg.idx;
              return `<button style="font-size:11px;padding:3px 8px;border-radius:999px;border-color:${isA?'#38bdf8':(bd?'#fb923c':'#2f3a56')};background:${isA?'rgba(56,189,248,0.18)':'#171c2b'};color:${isA?'#7dd3fc':'#e2e8f0'};" onclick="selectSeg(${s.idx})">${s.label} (${s.t0.toFixed(1)}–${s.t1.toFixed(1)}s)${bd ? ' ' + bd : ''}</button>`;
            }).join("")}
          </div>
        </div>
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding-top:6px;border-top:1px solid #1e263b;font-size:11.5px;">
          <label style="display:inline-flex;align-items:center;gap:4px;cursor:pointer;color:#ff85c0;">
            <input type="checkbox" ${fx.glow?'checked':''} onchange="setSegFxField(${activeSeg.idx},'glow',this.checked)" /> ✨ Neon Glow
          </label>
          <label style="display:inline-flex;align-items:center;gap:4px;cursor:pointer;color:#facc15;">
            <input type="checkbox" ${fx.flash?'checked':''} onchange="setSegFxField(${activeSeg.idx},'flash',this.checked)" /> ⚡ White Flash
          </label>
          <label style="display:inline-flex;align-items:center;gap:4px;cursor:pointer;color:#c084fc;">
            <input type="checkbox" ${(fx.opacity || (fx.fade && fx.fade !== 'none'))?'checked':''} onchange="setSegFxField(${activeSeg.idx},'opacity',this.checked)" /> 👁 Transparency
          </label>
          ${(fx.opacity || (fx.fade && fx.fade !== 'none')) ? `
          <select style="font-size:11px;padding:2px 5px;border-color:#c084fc;" onchange="setSegFxField(${activeSeg.idx},'fade',this.value)">
            <option value="none" ${(!fx.fade||fx.fade==='none')?'selected':''}>Use Wave</option>
            <option value="in" ${fx.fade==='in'?'selected':''}>Fade In (0→100%)</option>
            <option value="out" ${fx.fade==='out'?'selected':''}>Fade Out (100→0%)</option>
          </select>` : ""}
          <label style="display:inline-flex;align-items:center;gap:4px;cursor:pointer;color:#fb923c;font-weight:700;">
            <input type="checkbox" ${fx.disint?'checked':''} onchange="setSegFxField(${activeSeg.idx},'disint',this.checked)" /> 💨 Disintegrate
          </label>
          ${fx.disint ? `
          <select style="font-size:11px;padding:2px 6px;border-color:#fb923c;" onchange="setSegFxField(${activeSeg.idx},'disint_style',this.value)">
            <option value="ash" ${(fx.disint_style||'ash')==='ash'?'selected':''}>Thanos Ash / Ember</option>
            <option value="shatter" ${fx.disint_style==='shatter'?'selected':''}>Impact Shatter</option>
            <option value="glitch" ${fx.disint_style==='glitch'?'selected':''}>Glitch Slice</option>
          </select>
          <select style="font-size:11px;padding:2px 6px;" onchange="setSegFxField(${activeSeg.idx},'disint_dir',this.value)">
            <option value="right" ${(fx.disint_dir||'right')==='right'?'selected':''}>Drift Right →</option>
            <option value="left" ${fx.disint_dir==='left'?'selected':''}>← Drift Left</option>
            <option value="up" ${fx.disint_dir==='up'?'selected':''}>↑ Float Up</option>
            <option value="explode" ${fx.disint_dir==='explode'?'selected':''}>💥 Explode Out</option>
          </select>
          <select style="font-size:11px;padding:2px 6px;" onchange="setSegFxField(${activeSeg.idx},'disint_mode',this.value)">
            <option value="auto" ${(fx.disint_mode||'auto')==='auto'?'selected':''}>Auto (0→100%)</option>
            <option value="reverse" ${fx.disint_mode==='reverse'?'selected':''}>Reverse Assemble (100→0%)</option>
            <option value="wave" ${fx.disint_mode==='wave'?'selected':''}>Use Disintegrate Wave</option>
          </select>` : ""}
          <button style="margin-left:auto;font-size:10.5px;padding:2px 7px;color:#94a3b8;" onclick="clearSegFx(${activeSeg.idx})">Reset Seg</button>
        </div>
      </div>`;
    })()}
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;background:#0a0e18;border:1px solid #263147;border-radius:8px;padding:6px 10px;margin-bottom:8px;">
      <span style="font-size:11px;color:var(--cyan);font-weight:700;">POSITION</span>
      <label style="display:inline-flex;align-items:center;gap:4px;font-size:11.5px;color:#cbd5e1;">X%:
        <input id="cueXIn" type="number" step="0.5" value="${Number(c.x_pct ?? 50).toFixed(1)}" style="width:62px;font-family:ui-monospace,monospace;" oninput="updCue('x_pct', parseFloat(this.value)||0)" />
      </label>
      <label style="display:inline-flex;align-items:center;gap:4px;font-size:11.5px;color:#cbd5e1;">Y%:
        <input id="cueYIn" type="number" step="0.5" value="${Number(c.y_pct ?? 48).toFixed(1)}" style="width:62px;font-family:ui-monospace,monospace;" oninput="updCue('y_pct', parseFloat(this.value)||0)" />
      </label>
      <label style="display:inline-flex;align-items:center;gap:4px;font-size:11.5px;color:#cbd5e1;">${isImg ? 'Width%:' : 'Size px:'}
        <input id="cueSzIn" type="number" step="1" value="${Math.round(isImg ? (c.img_width_pct||34) : (c.font_size||90))}" style="width:62px;font-family:ui-monospace,monospace;" oninput="updCue('${isImg ? 'img_width_pct' : 'font_size'}', parseFloat(this.value)||20)" />
      </label>
      <button style="font-size:11px;padding:3px 8px;" onclick="copyCuePos()">Copy Pos</button>
      <button style="font-size:11px;padding:3px 8px;" onclick="pasteCuePos()">Paste Pos</button>
      <span style="margin-left:6px;border-left:1px solid #263147;padding-left:8px;display:inline-flex;align-items:center;gap:4px;font-size:11.5px;color:#cbd5e1;" title="Layer Z-Order: higher values render in front, lower values pass behind other elements">
        <b style="color:#f4eb76;">Z:</b>
        <button style="font-size:10.5px;padding:2px 6px;" onclick="updCue('z_index', Number(getSel()?.z_index||0)-1); renderCues();" title="Send Behind (-1)">⬇ Back</button>
        <input type="number" step="1" value="${Number(c.z_index || 0)}" style="width:48px;text-align:center;font-family:ui-monospace,monospace;" oninput="updCue('z_index', parseFloat(this.value)||0)" />
        <button style="font-size:10.5px;padding:2px 6px;" onclick="updCue('z_index', Number(getSel()?.z_index||0)+1); renderCues();" title="Bring Forward (+1)">⬆ Front</button>
      </span>
    </div>
    <div class="grid3" style="margin-bottom:8px;">
      <div class="field"><label>Start (s)</label><input type="number" step="0.05" value="${c.start}" oninput="updCue('start', parseFloat(this.value)||0)" /></div>
      <div class="field"><label>End (s)</label><input type="number" step="0.05" value="${c.end}" oninput="updCue('end', parseFloat(this.value)||0)" /></div>
      <div class="field"><label>Flash Freq: <span id="cueHzVal">${Number(c.flash_hz||5).toFixed(1)} Hz</span> · Dim: <span>${Math.round(c.dim_floor*100)}%</span></label>
        <div style="display:flex;gap:6px;">
          <input id="cueHzRng" type="range" min="0.5" max="20" step="0.5" value="${c.flash_hz||5}" style="flex:1;accent-color:#ff2d95;" oninput="updCue('flash_hz', parseFloat(this.value)); document.getElementById('cueHzVal').textContent=parseFloat(this.value).toFixed(1)+' Hz'; document.getElementById('freqDial').value=this.value; document.getElementById('freqReadout').textContent=parseFloat(this.value).toFixed(1)+' Hz';" />
          <input type="range" min="0.05" max="0.7" step="0.05" value="${c.dim_floor}" style="flex:1;" oninput="updCue('dim_floor', parseFloat(this.value)); this.parentElement.previousElementSibling.lastElementChild.textContent=Math.round(this.value*100)+'%';" />
        </div>
      </div>
    </div>
    <div class="grid3">
      <div class="field">${isImg
        ? `<label>Image Width (${c.img_width_pct||34}% · Drag Cyan Dot / Scroll)</label><input type="range" min="8" max="95" step="1" value="${c.img_width_pct||34}" oninput="updCue('img_width_pct', parseFloat(this.value)); this.previousElementSibling.textContent='Image Width ('+this.value+'% · Drag Cyan Dot / Scroll)';" />`
        : `<label>Font Family</label><select onchange="updCue('font', this.value)">
          <option value="ArchivoBlack" ${(c.font||'ArchivoBlack')==='ArchivoBlack'?'selected':''}>Archivo Black (Bold Block)</option>
          <option value="SpaceGrotesk" ${c.font==='SpaceGrotesk'?'selected':''}>Space Grotesk (Tech)</option>
          <option value="JetBrainsMono" ${c.font==='JetBrainsMono'?'selected':''}>JetBrains Mono (HUD)</option>
          <option value="PermanentMarker" ${c.font==='PermanentMarker'?'selected':''}>Permanent Marker (Anime)</option>
          <option value="Inter" ${c.font==='Inter'?'selected':''}>Inter (Clean Sans)</option>
          <option value="SpecialElite" ${c.font==='SpecialElite'?'selected':''}>Special Elite (Typewriter)</option>
          <option value="DMSerifDisplay" ${c.font==='DMSerifDisplay'?'selected':''}>DM Serif Display</option>
          <option value="YoungSerif" ${c.font==='YoungSerif'?'selected':''}>Young Serif</option>
          <option value="Bricolage" ${c.font==='Bricolage'?'selected':''}>Bricolage Grotesque</option>
          <option value="Caveat" ${c.font==='Caveat'?'selected':''}>Caveat (Handwritten)</option>
        </select>`}
      </div>
      <div class="field">${isImg
        ? `<label>Quick Path Jumps</label><div style="display:flex;gap:4px;flex-wrap:wrap;">${(c.path||[]).map((p,i)=>`<button style="font-size:10.5px;padding:3px 6px;" onclick="seekTo(${p.t})">#${i+1} (${p.t}s)</button>`).join("") || "<span style='color:#64748b;font-size:11px;'>Scrub &amp; drag to plot curve</span>"}</div>`
        : `<label>Size (${c.font_size}px · Drag Cyan Dot / Scroll)</label>
        <div style="display:flex;gap:8px;align-items:center;">
          <input type="range" min="20" max="220" step="2" value="${c.font_size}" style="flex:1;" oninput="updCue('font_size', parseFloat(this.value)); this.parentElement.previousElementSibling.textContent='Size ('+this.value+'px · Drag Cyan Dot / Scroll)';" />
          <label style="flex-direction:row;align-items:center;gap:4px;font-size:11px;white-space:nowrap;cursor:pointer;">
            <input type="checkbox" ${c.uppercase?'checked':''} onchange="updCue('uppercase', this.checked)" /> CAPS
          </label>
        </div>`}
      </div>
      <div class="field"><label>Color / Glow Tint</label>
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <div class="swatches">${SWATCHES.map(s => `<div class="swatch ${c.color===s?'active':''}" style="background:${s}" onclick="updCue('color','${s}');renderCues();"></div>`).join("")}</div>
          <button class="danger" onclick="delCue()">Delete</button>
        </div>
      </div>
    </div>`;
}

async function applyAudioRange() {
  STATE.audio_start = parseFloat(document.getElementById("aStart").value) || 0;
  STATE.duration = Math.max(2, parseFloat(document.getElementById("aDur").value) || 30);
  const r = await fetch("/api/save", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(STATE) });
  const d = await r.json();
  if (d.waveform) STATE.waveform = d.waveform;
  seekTo(Math.min(curT, STATE.duration));
}

async function uploadVideo(e) {
  const f = e.target.files && e.target.files[0]; if (!f) return;
  const btn = document.getElementById("btnUpVid"); btn.textContent = "Uploading..."; btn.disabled = true;
  try {
    const r = await fetch("/api/upload-video", { method:"POST", headers:{"X-Filename":encodeURIComponent(f.name)}, body:f });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "Upload failed");
    STATE.has_video = true; STATE.video_name = d.video_name; STATE.video_total_dur = d.video_total_dur; STATE.video_version = d.video_version;
    STATE.video_start = 0;
    document.getElementById("vidName").textContent = d.video_name;
    document.getElementById("numVStart").value = "0.00";
    vid.src = `/media/video?v=${d.video_version}`; vid.load();
    stripImg.onload = drawSlip; stripImg.src = `/media/strip.jpg?v=${d.video_version}`;
    drawSlip();
  } catch (err) { alert(err.message); }
  finally { btn.textContent = "⬆ Upload Video Asset"; btn.disabled = false; e.target.value = ""; }
}

async function saveState() {
  document.getElementById("status").textContent = "Saving...";
  await fetch("/api/save", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(STATE) });
  document.getElementById("status").textContent = "Saved!";
}

async function exportHfText() {
  const compName = (document.getElementById("compName")?.value || "").trim();
  document.getElementById("status").textContent = "Writing HyperFrames text comp...";
  const r = await fetch("/api/export-hf-text", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({ ...STATE, comp_name: compName }) });
  const d = await r.json();
  if (!r.ok) { document.getElementById("status").textContent = "Error: " + d.error; return; }
  if (d.next_comp_name) document.getElementById("compName").value = d.next_comp_name;
  const note = d.renamed_from ? ` (auto-numbered to protect ${d.renamed_from})` : "";
  document.getElementById("status").textContent = `✓ Saved hf-project/compositions/${d.comp_id}.html${note}`;
}

async function exportTextAlpha() {
  document.getElementById("status").textContent = "Rendering transparent text WebM...";
  const r = await fetch("/api/export-text-alpha", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(STATE) });
  const d = await r.json();
  if (!r.ok) { document.getElementById("status").textContent = "Error: " + d.error; return; }
  const poll = setInterval(async () => {
    const jr = await fetch("/api/job/" + d.job_id);
    const j = await jr.json();
    if (j.status === "running") document.getElementById("status").textContent = `Text Alpha ${j.progress}%...`;
    else if (j.status === "done") { clearInterval(poll); document.getElementById("status").textContent = "✓ Exported: neon-text-alpha.webm (also in hf-project/assets/)"; }
    else { clearInterval(poll); document.getElementById("status").textContent = "Error: " + j.error; }
  }, 500);
}

async function exportMp4() {
  document.getElementById("status").textContent = "Starting export...";
  const r = await fetch("/api/export", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({ ...STATE, out_name: "rhythmic-video-neon.mp4" }) });
  const d = await r.json();
  if (!r.ok) { document.getElementById("status").textContent = "Error: " + d.error; return; }
  const poll = setInterval(async () => {
    const jr = await fetch("/api/job/" + d.job_id);
    const j = await jr.json();
    if (j.status === "running") document.getElementById("status").textContent = `Rendering ${j.progress}%...`;
    else if (j.status === "done") { clearInterval(poll); document.getElementById("status").textContent = "✓ Exported: " + j.output.split("/").pop(); }
    else { clearInterval(poll); document.getElementById("status").textContent = "Error: " + j.error; }
  }, 500);
}

// --- Automatic Background State Saver (every 2s on change + on tab close/refresh) ---
let _lastSavedSig = "";
function _statePayload() {
  if (!STATE) return null;
  const { waveform, ...rest } = STATE;
  return JSON.stringify(rest);
}
async function _autoSaveTick() {
  const sig = _statePayload();
  if (!sig || sig === _lastSavedSig) return;
  if (!_lastSavedSig) { _lastSavedSig = sig; return; }
  _lastSavedSig = sig;
  try {
    await fetch("/api/save", { method: "POST", headers: { "Content-Type": "application/json" }, body: sig });
    const st = document.getElementById("status");
    if (st && (st.textContent === "Ready" || st.textContent.startsWith("Auto-saved") || st.textContent === "Saved!")) {
      st.textContent = "Auto-saved ✓";
    }
  } catch (e) {}
}
setInterval(_autoSaveTick, 2000);
window.addEventListener("beforeunload", () => {
  const sig = _statePayload();
  if (sig && sig !== _lastSavedSig && navigator.sendBeacon) {
    navigator.sendBeacon("/api/save", new Blob([sig], { type: "application/json" }));
  }
});

init();
</script>
</body>
</html>
"""


def make_handler(state: VideoStudioState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def send_json(self, code: int, obj: dict):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def stream_file(self, path: Path, ct: str):
            size = path.stat().st_size
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                parts = rng.replace("bytes=", "").split("-")
                s = int(parts[0]) if parts[0] else 0
                e = min(size - 1, int(parts[1]) if len(parts) > 1 and parts[1] else size - 1)
                ln = e - s + 1
                self.send_response(206)
                self.send_header("Content-Type", ct)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {s}-{e}/{size}")
                self.send_header("Content-Length", str(ln))
                self.end_headers()
                try:
                    with open(path, "rb") as f:
                        f.seek(s)
                        rem = ln
                        while rem > 0:
                            chunk = f.read(min(65536, rem))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            rem -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_response(200)
                self.send_header("Content-Type", ct)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(size))
                self.end_headers()
                with open(path, "rb") as f:
                    while True:
                        chunk = f.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)

        def do_GET(self):
            p = urlparse(self.path).path
            if p == "/":
                data = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif p == "/api/state":
                self.send_json(200, {
                    "has_video": bool(state.video_path and state.video_path.exists()),
                    "video_name": state.video_path.name if state.video_path else "",
                    "video_start": state.video_start,
                    "video_total_dur": state.video_total_dur,
                    "video_version": state.video_version,
                    "audio_start": state.audio_start,
                    "duration": state.duration,
                    "bpm": state.bpm,
                    "aspect": state.aspect,
                    "fit_mode": state.fit_mode,
                    "neon_curve": state.neon_curve,
                    "cues": state.cues,
                    "waveform": state.get_waveform(),
                    "next_comp_name": state.next_free_comp_name("text-fx"),
                })
            elif p == "/api/schema":
                avail_imgs = sorted([f.name for f in state.images_dir.glob("*") if f.is_file()]) if state.images_dir.exists() else []
                self.send_json(200, {
                    "studio": "rhythmic_video_studio",
                    "endpoints": {
                        "GET /api/state": "Read full studio state (duration, bpm, cues, next_comp_name)",
                        "GET /api/schema": "Read this agent-friendly schema + available images & fonts",
                        "POST /api/save": "Replace & persist full studio state",
                        "POST /api/cues/upsert": "Upsert a single cue by id (merges fields if id exists, appends if new) and persist",
                        "POST /api/cues/delete": "Delete a cue by {id} and persist",
                        "POST /api/export-hf-text": "Export transparent HyperFrames GSAP composition (auto-numbered, never overwrites)",
                    },
                    "cue_schema": {
                        "id": "string (unique)",
                        "kind": "'text' | 'image'",
                        "text": "string (supports \\n for multiline)",
                        "image_name": "filename inside images_dir (for kind='image')",
                        "label_text": "optional grouped caption moving with image",
                        "label_pos": "'above' | 'below'",
                        "label_size": "number (px)",
                        "start": "number (seconds)",
                        "end": "number (seconds)",
                        "x_pct": "number (0-100)",
                        "y_pct": "number (0-100)",
                        "z_index": "number (layer order: higher=front, lower=behind)",
                        "motion_mode": "'static' | 'drift' | 'track' | 'track_drift' | 'path' | 'path_drift'",
                        "path": "[{t, x, y, s?, r?, z?}] (Catmull-Rom contour keyframes with optional size s, spin r deg, depth z)",
                        "neon_mode": "'none' | 'clean_shadow' | 'white_flash' | 'white_curve' | 'curve' | 'flash' | 'beat' | 'steady'",
                        "seg_fx": "dict keyed by segment index ('0','1',...) -> {glow?, flash?, opacity?, fade?: 'none'|'in'|'out', disint?, disint_style?: 'ash'|'shatter'|'glitch', disint_dir?: 'right'|'left'|'up'|'explode', disint_mode?: 'auto'|'reverse'|'wave'}",
                        "neon_curve": "[{t, v}] (per-cue 0..1)",
                        "flash_curve": "[{t, v}] (per-cue 0..1)",
                        "opacity_curve": "[{t, v}] (per-cue 0..1)",
                        "disint_curve": "[{t, v}] (per-cue 0..1)",
                    },
                    "available_images": avail_imgs,
                    "available_fonts": sorted(list(FONTS_MAP.keys())),
                })
            elif p.startswith("/api/job/"):
                self.send_json(200, state.jobs.get(p.split("/")[-1], {"status": "unknown"}))
            elif p == "/media/video" and state.video_path and state.video_path.exists():
                self.stream_file(state.video_path, "video/mp4")
            elif p == "/media/strip.jpg" and state.video_strip:
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(state.video_strip)))
                self.end_headers()
                self.wfile.write(state.video_strip)
            elif p == "/media/audio":
                ct = "audio/mp4" if state.audio_path.suffix == ".m4a" else "audio/mpeg"
                self.stream_file(state.audio_path, ct)
            elif p.startswith("/media/img/"):
                name = Path(unquote(p[len("/media/img/"):])).name
                fp = state.images_dir / name
                if fp.exists():
                    ext = fp.suffix.lower()
                    ct = "image/png" if ext == ".png" else ("image/webp" if ext == ".webp" else ("image/gif" if ext == ".gif" else "image/jpeg"))
                    self.stream_file(fp, ct)
                else:
                    self.send_error(404)
            elif p.startswith("/font/"):
                fk = p.split("/")[-1]
                fp = FONTS_MAP.get(fk, FONT_ARCHIVO)
                if fp.exists():
                    self.stream_file(fp, "font/ttf")
                else:
                    self.send_error(404)
            else:
                self.send_error(404)

        def do_POST(self):
            p = urlparse(self.path).path
            ln = int(self.headers.get("Content-Length", "0"))
            if p == "/api/upload-image":
                raw_name = unquote(self.headers.get("X-Filename", "overlay.png"))
                safe = re.sub(r"[^A-Za-z0-9._-]", "-", Path(raw_name).name).strip("-") or "overlay.png"
                dest = state.images_dir / f"{uuid.uuid4().hex[:6]}-{safe}"
                rem = ln
                with open(dest, "wb") as f:
                    while rem > 0:
                        chunk = self.rfile.read(min(131072, rem))
                        if not chunk:
                            break
                        f.write(chunk)
                        rem -= len(chunk)
                self.send_json(200, {"ok": True, "image_name": dest.name, "url": f"/media/img/{dest.name}"})
                return
            if p == "/api/upload-video":
                raw_name = unquote(self.headers.get("X-Filename", "uploaded.mp4"))
                safe = re.sub(r"[^A-Za-z0-9._-]", "-", Path(raw_name).name).strip("-") or "uploaded.mp4"
                up = state.tmp_dir / "uploads"
                up.mkdir(parents=True, exist_ok=True)
                dest = up / f"{uuid.uuid4().hex[:6]}-{safe}"
                rem = ln
                with open(dest, "wb") as f:
                    while rem > 0:
                        chunk = self.rfile.read(min(131072, rem))
                        if not chunk:
                            break
                        f.write(chunk)
                        rem -= len(chunk)
                self.send_json(200, state.set_video_asset(dest, 0.0))
                return
            payload = json.loads(self.rfile.read(ln).decode("utf-8")) if ln else {}
            if p == "/api/save":
                self.send_json(200, state.save(payload))
            elif p == "/api/cues/upsert":
                cue = payload if isinstance(payload, dict) else {}
                cid = str(cue.get("id") or f"cue-{uuid.uuid4().hex[:8]}")
                cue["id"] = cid
                with state.lock:
                    idx = next((i for i, c in enumerate(state.cues) if c.get("id") == cid), None)
                    if idx is not None:
                        state.cues[idx] = {**state.cues[idx], **cue}
                    else:
                        state.cues.append(cue)
                state.save({"cues": state.cues})
                self.send_json(200, {"ok": True, "id": cid, "total_cues": len(state.cues)})
            elif p == "/api/cues/delete":
                cid = str(payload.get("id", ""))
                with state.lock:
                    before = len(state.cues)
                    state.cues = [c for c in state.cues if c.get("id") != cid]
                state.save({"cues": state.cues})
                self.send_json(200, {"ok": True, "deleted": before - len(state.cues), "total_cues": len(state.cues)})
            elif p == "/api/export-hf-text":
                try:
                    self.send_json(200, state.export_hf_text(payload))
                except Exception as e:
                    self.send_json(400, {"error": str(e)})
            elif p == "/api/export-text-alpha":
                try:
                    self.send_json(200, {"job_id": state.start_export_text_alpha(payload)})
                except Exception as e:
                    self.send_json(400, {"error": str(e)})
            elif p == "/api/export":
                try:
                    self.send_json(200, {"job_id": state.start_export(payload)})
                except Exception as e:
                    self.send_json(400, {"error": str(e)})
            else:
                self.send_error(404)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Rhythmic Video & Neon Text Studio")
    ap.add_argument("--video", default="")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--video-start", type=float, default=3.354)
    ap.add_argument("--audio-start", type=float, default=2.933)
    ap.add_argument("--duration", type=float, default=31.0)
    ap.add_argument("--bpm", type=float, default=155.0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--state-file", required=True)
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args()

    state = VideoStudioState(
        video_path=Path(args.video) if args.video else None,
        audio_path=Path(args.audio),
        video_start=args.video_start,
        audio_start=args.audio_start,
        duration=args.duration,
        bpm=args.bpm,
        out_dir=Path(args.out_dir),
        state_file=Path(args.state_file),
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    print(f"Rhythmic Video & Neon Text Studio READY at http://localhost:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
