#!/usr/bin/env python3
"""Generic, style-agnostic beat-synced rapid montage renderer (/beat-montage).

Supports:
  - Pacing curves: ramp (accelerando like Marvel intro), steady (beat/8th/16th), burst
  - Beat detection from any audio track via audio-and-music/scripts/fit-beat-grid.py, or manual --bpm
  - Motion presets: zoom-out, zoom-in, punch, none
  - Optional grading: none (default), warm-editorial, bw-contrast, wash:#HEX:ALPHA
  - Optional behind-the-speaker MediaPipe cutout mode (--behind-video)
  - Optional beat-synced Earshot tick/pop + riser + downbeat sub-hit SFX (--sfx)
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = ROOT / ".venv/bin/python"
EARSHOT = ROOT / ".venv/bin/earshot"
FIT_BEAT_GRID = ROOT / ".agents/skills/audio-and-music/scripts/fit-beat-grid.py"
SEG_MODEL = ROOT / ".agents/skills/creator-vfx/models/selfie_segmenter.tflite"
VALID_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VALID_VID_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}
VALID_EXTS = VALID_IMG_EXTS | VALID_VID_EXTS


def detect_beat_grid(audio_path: str):
    """Run existing fit-beat-grid.py to extract exact BPM and first downbeat."""
    res = subprocess.run(
        [str(VENV_PY), str(FIT_BEAT_GRID), audio_path, "--json"],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(res.stdout)
    return float(data["bpm"]), float(data.get("beat0", 0.0))


def eval_linear_curve(t_sec: float, keyframes: list, default_val: float = 0.0) -> float:
    """Evaluate a 0..1 intensity curve at time t_sec using linear interpolation."""
    if not keyframes:
        return default_val
    if t_sec <= keyframes[0]["t"]:
        return float(keyframes[0]["v"])
    if t_sec >= keyframes[-1]["t"]:
        return float(keyframes[-1]["v"])
    for i in range(len(keyframes) - 1):
        a, b = keyframes[i], keyframes[i + 1]
        if a["t"] <= t_sec <= b["t"]:
            u = (t_sec - a["t"]) / max(1e-6, b["t"] - a["t"])
            return float(a["v"]) * (1.0 - u) + float(b["v"]) * u
    return float(keyframes[-1]["v"])


def eval_keyframe_span(t_sec: float, keyframes: list, min_frames: int = 2, max_frames: int = 60) -> int:
    """Evaluate target frame span at time t_sec using perceptual log-space interpolation."""
    if not keyframes:
        return 10
    if t_sec <= keyframes[0]["t"]:
        val = float(keyframes[0]["frames"])
    elif t_sec >= keyframes[-1]["t"]:
        val = float(keyframes[-1]["frames"])
    else:
        val = float(keyframes[-1]["frames"])
        for i in range(len(keyframes) - 1):
            a, b = keyframes[i], keyframes[i + 1]
            if a["t"] <= t_sec <= b["t"]:
                u = (t_sec - a["t"]) / max(1e-6, b["t"] - a["t"])
                fa = max(float(min_frames), float(a["frames"]))
                fb = max(float(min_frames), float(b["frames"]))
                val = math.exp(math.log(fa) * (1.0 - u) + math.log(fb) * u)
                break
    return max(min_frames, min(max_frames, int(round(val))))


def build_custom_curve_schedule(duration: float, keyframes: list, fps: int, min_frames: int = 2):
    """Build cut schedule from arbitrary user-defined (t, frames) pacing keyframes."""
    total_frames = max(1, int(round(duration * fps)))
    kfs = sorted(
        [{"t": float(k["t"]), "frames": float(k["frames"])} for k in keyframes],
        key=lambda x: x["t"],
    )
    cuts = []
    f = 0
    while f < total_frames:
        t_cur = f / fps
        span = eval_keyframe_span(t_cur, kfs, min_frames=min_frames)
        f_end = min(total_frames, f + span)
        if total_frames - f_end < min_frames and f_end < total_frames:
            f_end = total_frames
        cuts.append((f / fps, f_end / fps, f, f_end))
        f = f_end
    return cuts


def build_cut_schedule(duration: float, bpm: float, curve: str, subdiv: int, fps: int,
                       min_frames: int = 2, max_frames: int = 12):
    """Return list of (start_sec, end_sec, start_frame, end_frame) cuts."""
    total_frames = max(1, int(round(duration * fps)))
    beat_sec = 60.0 / max(40.0, bpm)
    cuts = []

    if curve == "steady":
        step_sec = beat_sec / max(1, subdiv)
        step_frames = max(min_frames, int(round(step_sec * fps)))
        f = 0
        while f < total_frames:
            f_end = min(total_frames, f + step_frames)
            cuts.append((f / fps, f_end / fps, f, f_end))
            f = f_end

    elif curve == "burst":
        # Tight high-speed flash (3 frames/image at 30fps, snapped near 16th-note)
        step_frames = max(min_frames, min(4, int(round((beat_sec / 4.0) * fps))))
        f = 0
        while f < total_frames:
            f_end = min(total_frames, f + step_frames)
            cuts.append((f / fps, f_end / fps, f, f_end))
            f = f_end

    elif curve == "ramp":
        # Accelerando: starts readable (~0.5 beat, capped at max_frames) and speeds up
        # quadratically to rapid-fire min_frames (2 frames/image) right into the finale!
        start_f = max(min_frames + 2, min(max_frames, int(round((beat_sec * 0.5) * fps))))
        f = 0
        while f < total_frames:
            prog = f / max(1, total_frames)
            span = int(round(start_f - (start_f - min_frames) * (prog ** 1.25)))
            span = max(min_frames, span)
            f_end = min(total_frames, f + span)
            if total_frames - f_end < min_frames and f_end < total_frames:
                f_end = total_frames
            cuts.append((f / fps, f_end / fps, f, f_end))
            f = f_end

    elif curve == "build-ramp":
        # Two-act montage: heavy on-beat stomps for the first 45% (1 beat per cut),
        # then rapid Marvel-style accelerando down to 2-frame flashes, finishing on a
        # 1-beat hero landing frame!
        beat_f = max(min_frames + 4, int(round(beat_sec * fps)))
        half_f = max(min_frames + 2, int(round((beat_sec * 0.5) * fps)))
        hero_end = max(min_frames, min(beat_f, total_frames // 5))
        ramp_limit = max(1, total_frames - hero_end)
        stomp_end = int(ramp_limit * 0.45)

        f = 0
        while f < stomp_end:
            f_end = min(stomp_end, f + beat_f)
            if stomp_end - f_end < half_f:
                f_end = stomp_end
            cuts.append((f / fps, f_end / fps, f, f_end))
            f = f_end
        while f < ramp_limit:
            prog = (f - stomp_end) / max(1, ramp_limit - stomp_end)
            span = int(round(half_f - (half_f - min_frames) * (prog ** 1.15)))
            span = max(min_frames, span)
            f_end = min(ramp_limit, f + span)
            if ramp_limit - f_end < min_frames and f_end < ramp_limit:
                f_end = ramp_limit
            cuts.append((f / fps, f_end / fps, f, f_end))
            f = f_end
        if f < total_frames:
            cuts.append((f / fps, total_frames / fps, f, total_frames))

    elif curve == "rising":
        # Strictly monotonic continuous acceleration (never slows back down!):
        #   - Opening 1 bar (4 beats): heavy 1-beat stomps to anchor the track
        #   - Remainder up to final 1-beat hero landing: smooth continuous exponential
        #     acceleration from 1-beat down to min_frames (2f) through the drop!
        beat_f = max(min_frames + 4, int(round(beat_sec * fps)))
        hero_end = max(min_frames, min(beat_f, total_frames // 8))
        ramp_limit = max(1, total_frames - hero_end)
        open_end = min(ramp_limit, beat_f * 4)

        f = 0
        while f < open_end:
            f_next = min(open_end, f + beat_f)
            cuts.append((f / fps, f_next / fps, f, f_next))
            f = f_next

        ramp_len = max(1, ramp_limit - f)
        prev_span = beat_f
        while f < ramp_limit:
            prog = (f - open_end) / ramp_len
            # Exponential decay from (beat_f - 1) down to min_frames, hitting ~3f by 65% and 2f by 78%
            raw = min_frames + (beat_f - 1 - min_frames) * ((1.0 - prog) ** 2.35)
            span = max(min_frames, min(prev_span, int(round(raw))))
            prev_span = span
            f_next = min(ramp_limit, f + span)
            if ramp_limit - f_next < min_frames and f_next < ramp_limit:
                f_next = ramp_limit
            cuts.append((f / fps, f_next / fps, f, f_next))
            f = f_next

        if f < total_frames:
            cuts.append((f / fps, total_frames / fps, f, total_frames))

    elif curve == "multi-act":
        # Full multi-act song montage synced to 4-bar musical phrases (ideal for 20-45s clips):
        #   Act 1 (Bars 0-3): heavy 1-beat stomps -> accelerando ramp into Bar 4
        #   Act 2 (Bars 4-7): drum-lift 1-beat stomps -> relentless hyper-ramp crashing into Bar 8 drop
        #   Act 3+ (Bar 8+):  2-beat Hero Impact Hold on the drop -> rhythmic kick/snare groove ->
        #                     final flash burst -> 2-beat Closing Hero Hold!
        bar_f = max(16, int(round(4.0 * beat_sec * fps)))
        beat_f = max(min_frames + 4, int(round(beat_sec * fps)))
        half_f = max(min_frames + 2, int(round((beat_sec * 0.5) * fps)))

        def add_ramp(start_f_pos, end_f_pos, start_span, end_span, power=1.18):
            f_cur = start_f_pos
            while f_cur < end_f_pos:
                prog = (f_cur - start_f_pos) / max(1, end_f_pos - start_f_pos)
                span = int(round(start_span - (start_span - end_span) * (prog ** power)))
                span = max(end_span, span)
                f_next = min(end_f_pos, f_cur + span)
                if end_f_pos - f_next < end_span and f_next < end_f_pos:
                    f_next = end_f_pos
                cuts.append((f_cur / fps, f_next / fps, f_cur, f_next))
                f_cur = f_next

        def add_stomps(start_f_pos, end_f_pos, step_f):
            f_cur = start_f_pos
            while f_cur < end_f_pos:
                f_next = min(end_f_pos, f_cur + step_f)
                if end_f_pos - f_next < half_f and f_next < end_f_pos:
                    f_next = end_f_pos
                cuts.append((f_cur / fps, f_next / fps, f_cur, f_next))
                f_cur = f_next

        act1_end = min(total_frames, 4 * bar_f)
        act2_end = min(total_frames, 8 * bar_f)

        # Act 1 (Bars 0-3): 7 heavy 1-beat stomps -> ramp down to 2-frame flashes into Bar 4
        a1_stomp_end = min(act1_end, int(act1_end * 0.44))
        add_stomps(0, a1_stomp_end, beat_f)
        add_ramp(a1_stomp_end, act1_end, half_f, min_frames, power=1.15)

        # Act 2 (Bars 4-7): drum-entry 1-beat stomps -> relentless hyper-ramp into Bar 8 drop
        if act2_end > act1_end:
            a2_stomp_end = act1_end + int((act2_end - act1_end) * 0.48)
            add_stomps(act1_end, a2_stomp_end, beat_f)
            add_ramp(a2_stomp_end, act2_end, half_f + 1, min_frames, power=1.22)

        # Act 3 (Bar 8 to end): 2-beat DROP Hero Impact Hold -> kick/snare groove -> final burst -> 2-beat Hero Close
        if total_frames > act2_end:
            rem = total_frames - act2_end
            drop_hold = min(rem, beat_f * 2)
            cuts.append((act2_end / fps, (act2_end + drop_hold) / fps, act2_end, act2_end + drop_hold))
            f_cur = act2_end + drop_hold

            close_hold = min(max(0, total_frames - f_cur), beat_f * 2)
            burst_end = total_frames - close_hold
            burst_len = min(max(0, burst_end - f_cur), bar_f)
            groove_end = burst_end - burst_len

            # Rhythmic 1-beat / half-beat / half-beat groove (feels like kick -> snare-snare!)
            pattern = [beat_f, half_f, half_f]
            pi = 0
            while f_cur < groove_end:
                step = pattern[pi % len(pattern)]
                pi += 1
                f_next = min(groove_end, f_cur + step)
                if groove_end - f_next < min_frames + 2 and f_next < groove_end:
                    f_next = groove_end
                cuts.append((f_cur / fps, f_next / fps, f_cur, f_next))
                f_cur = f_next

            if burst_end > f_cur:
                add_ramp(f_cur, burst_end, half_f, min_frames, power=1.15)
                f_cur = burst_end

            if total_frames > f_cur:
                cuts.append((f_cur / fps, total_frames / fps, f_cur, total_frames))

    return cuts


def load_video_snippet_frames(vid_path: Path, W: int, H: int, max_frames: int = 36,
                              grade: str = "none", rng=None):
    """Extract a crisp mid-clip burst of moving frames from a video snippet, focal-cropped."""
    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    # Jump ~25% in so we skip static camera startup
    start_f = max(0, min(max(0, total - max_frames), int(total * 0.25)))
    if start_f > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    frames = []
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        cropped = cover_crop_focal(fr, W, H)
        if grade != "none":
            cropped = apply_grade(cropped, grade, 0.0, rng)
        frames.append(cropped)
    cap.release()
    return frames


def cover_crop_focal(img_bgr: np.ndarray, W: int, H: int) -> np.ndarray:
    """Resize and smartly center-anchor crop to fill WxH with zero distortion.
    Uses lightweight gradient energy weighted toward center so focal subjects stay centered.
    """
    ih, iw = img_bgr.shape[:2]
    # Add 16% zoom headroom so motion transforms never reveal black borders
    pad_scale = 1.16
    tw, th = int(round(W * pad_scale)), int(round(H * pad_scale))
    scale = max(tw / iw, th / ih)
    rw, rh = max(tw, int(round(iw * scale))), max(th, int(round(ih * scale)))
    resized = cv2.resize(img_bgr, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)

    # Compute center-biased gradient focal point
    small = cv2.cvtColor(cv2.resize(resized, (160, 160)), cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    yy, xx = np.mgrid[0:160, 0:160]
    prior = np.exp(-(((xx - 80) / 48.0) ** 2 + ((yy - 76) / 48.0) ** 2))
    weight = mag * prior + 1e-4
    fx = float(np.sum(xx * weight) / np.sum(weight)) / 160.0
    fy = float(np.sum(yy * weight) / np.sum(weight)) / 160.0

    # Blend 55% center + 45% focal energy for hypnotic alignment
    cx = int((0.55 * 0.5 + 0.45 * fx) * rw)
    cy = int((0.55 * 0.5 + 0.45 * fy) * rh)
    x0 = max(0, min(rw - tw, cx - tw // 2))
    y0 = max(0, min(rh - th, cy - th // 2))
    return resized[y0:y0 + th, x0:x0 + tw]


def apply_grade(img_bgr: np.ndarray, grade: str, grain: float, rng: np.random.Generator) -> np.ndarray:
    out = img_bgr.astype(np.float32)
    if grade == "warm-editorial":
        # Subtle warm lift + crisp contrast
        out = np.clip((out - 128.0) * 1.10 + 128.0, 0, 255)
        out[..., 2] = np.clip(out[..., 2] * 1.05, 0, 255)  # R
        out[..., 0] = np.clip(out[..., 0] * 0.94, 0, 255)  # B
    elif grade == "bw-contrast":
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray = np.clip((gray - 128.0) * 1.24 + 128.0, 0, 255)
        out = np.stack([gray, gray, gray], axis=-1)
    elif grade.startswith("wash:"):
        parts = grade.split(":")
        hx = parts[1].lstrip("#")
        alpha = float(parts[2]) if len(parts) > 2 else 0.28
        r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
        tint = np.array([b, g, r], dtype=np.float32)
        out = out * (1.0 - alpha) + tint * alpha

    if grain > 0.0:
        noise = rng.normal(0.0, 18.0 * grain, size=out.shape[:2]).astype(np.float32)[..., None]
        out = np.clip(out + noise, 0, 255)

    return out.astype(np.uint8)


def compute_fx_multipliers(cut_frame_idx: int, cut_span: int, fx_mode: str):
    """Return (glitch_rgb_mult, vhs_grain_mult) for the current frame based on FX mode."""
    # Perceptual speed score: 0.0 = slow hold (38f), 1.0 = max barrage (2f)
    lf = math.log(max(2.0, min(38.0, float(cut_span))))
    speed_norm = max(0.0, min(1.0, (math.log(38.0) - lf) / (math.log(38.0) - math.log(2.0))))

    if fx_mode == "on-cut":
        if cut_frame_idx == 0:
            return 1.25, 1.15
        elif cut_frame_idx == 1:
            return 0.55, 0.75
        return 0.08, 0.45
    elif fx_mode == "constant":
        return 1.0, 1.0
    else:
        # "speed-linked" (default): ramps smoothly with barrage speed + crisp pop on cut frame 0
        cut_pop = 0.22 if cut_frame_idx == 0 else 0.0
        gr_mult = min(1.35, 0.12 + 1.08 * (speed_norm ** 1.25) + cut_pop)
        vg_mult = min(1.25, 0.38 + 0.68 * speed_norm + cut_pop * 0.5)
        return gr_mult, vg_mult


def apply_procedural_fx(
    fr: np.ndarray,
    frame_idx: int,
    cut_frame_idx: int,
    cut_span: int,
    fx_glitch: float,
    fx_rgb: float,
    fx_vhs: float,
    fx_grain: float,
    fx_mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply procedural Digital Glitch, RGB Split, VHS/CRT Scanlines, and Grain/Static."""
    if fx_glitch <= 0.005 and fx_rgb <= 0.005 and fx_vhs <= 0.005 and fx_grain <= 0.005:
        return fr

    H, W = fr.shape[:2]
    gr_mult, vg_mult = compute_fx_multipliers(cut_frame_idx, cut_span, fx_mode)
    g_amt = min(1.0, max(0.0, fx_glitch) * gr_mult)
    r_amt = min(1.0, max(0.0, fx_rgb) * gr_mult)
    v_amt = min(1.0, max(0.0, fx_vhs) * vg_mult)
    n_amt = min(1.0, max(0.0, fx_grain) * vg_mult)

    out = fr.copy()

    # 1. Digital Screen Glitch & Pixel Tearing (horizontal displaced slices + corrupt tint strips)
    if g_amt > 0.02:
        slice_count = int(2 + g_amt * 14)
        for _ in range(slice_count):
            if rng.random() > (0.35 + g_amt * 0.55):
                continue
            y0 = int(rng.integers(0, H))
            sh = int(rng.integers(max(2, H // 180), max(6, int(H * (0.018 + g_amt * 0.065)))))
            y1 = min(H, y0 + sh)
            shift = int(rng.uniform(-1.0, 1.0) * W * (0.025 + g_amt * 0.16))
            if shift != 0:
                out[y0:y1] = np.roll(out[y0:y1], shift, axis=1)
            # Occasional cyan/magenta channel corruption strip
            if rng.random() < g_amt * 0.28:
                strip = out[y0:y1]
                b_ch = strip[:, :, 0].copy()
                r_ch = strip[:, :, 2].copy()
                strip[:, :, 0] = np.clip(r_ch.astype(np.int16) + 35, 0, 255).astype(np.uint8)
                strip[:, :, 2] = b_ch

    # 2. RGB Split & Chromatic Aberration (edge-clamped channel shift)
    rgb_px = int(round((r_amt * 0.032 + v_amt * 0.006) * W))
    if rgb_px >= 1:
        b_ch = out[:, :, 0]
        r_ch = out[:, :, 2]
        # Shift Red left, Blue right (edge-clamped)
        r_shifted = np.empty_like(r_ch)
        r_shifted[:, :-rgb_px] = r_ch[:, rgb_px:]
        r_shifted[:, -rgb_px:] = r_ch[:, -1:]

        b_shifted = np.empty_like(b_ch)
        b_shifted[:, rgb_px:] = b_ch[:, :-rgb_px]
        b_shifted[:, :rgb_px] = b_ch[:, :1]

        out[:, :, 2] = r_shifted
        out[:, :, 0] = b_shifted

    # 3. VHS Tracking Band & CRT Scanlines
    if v_amt > 0.02:
        # Slowly rolling horizontal tracking tear + snow band
        track_y = int((frame_idx * H * 0.011) % H)
        band_h = max(8, int(H * (0.035 + v_amt * 0.055)))
        y0 = max(0, track_y - band_h // 2)
        y1 = min(H, track_y + band_h // 2)
        if y1 > y0:
            for yy in range(y0, y1):
                strength = 1.0 - abs(yy - track_y) / max(1.0, band_h / 2.0)
                wob = int(round(math.sin(yy * 0.25 + frame_idx) * strength * v_amt * W * 0.055))
                if wob != 0:
                    out[yy] = np.roll(out[yy], wob, axis=0)
            # Analog snow flecks inside the tracking band
            bh = y1 - y0
            snow_mask = rng.random((bh, W)) < (v_amt * 0.35)
            snow_vals = rng.integers(150, 255, size=(bh, W), dtype=np.uint8)
            band = out[y0:y1]
            for c in range(3):
                band[:, :, c] = np.where(
                    snow_mask,
                    (band[:, :, c].astype(np.uint16) * 4 + snow_vals.astype(np.uint16) * 6) // 10,
                    band[:, :, c],
                ).astype(np.uint8)

        # CRT horizontal scanlines (scaled to resolution so visible at 1080x1920)
        stride = max(3, int(round(H / 320)))
        dark_mult = np.float32(1.0 - v_amt * 0.38)
        out[::stride] = (out[::stride].astype(np.float32) * dark_mult).astype(np.uint8)
        if stride >= 5:
            out[1::stride] = (out[1::stride].astype(np.float32) * (0.5 + 0.5 * dark_mult)).astype(np.uint8)

    # 4. Grainy Noise & Film Static
    if n_amt > 0.01:
        # Half-res grain upscaled for authentic organic 35mm clumping + speed
        gh, gw = max(64, H // 2), max(64, W // 2)
        sigma = 46.0 * n_amt
        noise_small = rng.normal(0.0, sigma, size=(gh, gw)).astype(np.float32)
        noise = cv2.resize(noise_small, (W, H), interpolation=cv2.INTER_NEAREST)[..., None]
        work = out.astype(np.float32) + noise
        # White static specks at higher intensity (>50%)
        if n_amt > 0.50:
            speck_prob = (n_amt - 0.50) * 0.03
            speck_small = (rng.random((gh, gw)) < speck_prob).astype(np.float32) * 145.0
            speck = cv2.resize(speck_small, (W, H), interpolation=cv2.INTER_NEAREST)[..., None]
            work += speck
        out = np.clip(work, 0, 255).astype(np.uint8)

    return out


def extract_motion_frame(padded_bgr: np.ndarray, W: int, H: int, zoom: float, tilt_deg: float = 0.0) -> np.ndarray:
    ph, pw = padded_bgr.shape[:2]
    # Desired crop size inside padded buffer
    cw = max(16, int(round(W / zoom)))
    ch = max(16, int(round(H / zoom)))
    cw = min(pw, cw)
    ch = min(ph, ch)
    if abs(tilt_deg) > 0.05:
        M = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), tilt_deg, 1.0)
        work = cv2.warpAffine(padded_bgr, M, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    else:
        work = padded_bgr
    x0 = (pw - cw) // 2
    y0 = (ph - ch) // 2
    crop = work[y0:y0 + ch, x0:x0 + cw]
    if crop.shape[1] != W or crop.shape[0] != H:
        return cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR)
    return crop


def synth_sfx_track(cuts, duration: float, sr: int, work_dir: Path, out_wav: Path):
    """Build beat-synced Earshot tick/shutter clicks + final downbeat sub-hit."""
    tick_wav = work_dir / "tick.wav"
    hit_wav = work_dir / "hit.wav"
    subprocess.run([str(EARSHOT), "make", "crisp soft UI click", "-o", str(tick_wav)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([str(EARSHOT), "make", "deep sub bass drop", "-o", str(hit_wav)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def load_norm(path: Path):
        tmp48 = work_dir / f"{path.stem}_48k.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-ar", str(sr), "-ac", "2", "-c:a", "pcm_f32le", str(tmp48)], check=True)
        w, _ = sf.read(str(tmp48), dtype="float32")
        if w.ndim == 1:
            w = np.stack([w, w], axis=-1)
        pk_i = int(np.argmax(np.max(np.abs(w), axis=1)))
        pk_v = float(np.max(np.abs(w))) or 1.0
        return w / pk_v, pk_i

    tick, tick_pk = load_norm(tick_wav)
    hit, hit_pk = load_norm(hit_wav)

    n_samples = int(round(duration * sr))
    bus = np.zeros((n_samples, 2), dtype=np.float32)

    # Subtle tick on each image flip (skipping ultra-close <70ms overlaps to prevent harsh buzzing)
    last_t = -1.0
    for idx, (st, _, _, _) in enumerate(cuts):
        if st - last_t < 0.08:
            continue
        last_t = st
        prog = st / max(0.01, duration)
        # Gently build energy toward end (-22 dB -> -17 dB)
        db = -22.0 + 4.5 * prog
        gain = 10.0 ** (db / 20.0)
        start_i = int(round(st * sr)) - tick_pk
        src_s = max(0, -start_i)
        dst_s = max(0, start_i)
        take = min(len(tick) - src_s, n_samples - dst_s)
        if take > 0:
            bus[dst_s:dst_s + take] += tick[src_s:src_s + take] * gain

    # Crisp sub-hit landing right near the final beat
    hit_t = max(0.0, duration - 0.35)
    gain_h = 10.0 ** (-14.5 / 20.0)
    start_i = int(round(hit_t * sr)) - hit_pk
    src_s = max(0, -start_i)
    dst_s = max(0, start_i)
    take = min(len(hit) - src_s, n_samples - dst_s)
    if take > 0:
        bus[dst_s:dst_s + take] += hit[src_s:src_s + take] * gain_h

    sf.write(str(out_wav), np.clip(bus, -0.98, 0.98), sr, subtype="PCM_16")


def main():
    ap = argparse.ArgumentParser(description="Render a generic beat-synced rapid image montage")
    ap.add_argument("--images", required=True, help="Folder of images (from fetch_images.py or local)")
    ap.add_argument("--out", required=True, help="Output .mp4 path")
    ap.add_argument("--audio", help="Optional BGM track for automatic BPM detection + muxing")
    ap.add_argument("--audio-start", type=float, default=0.0, help="Start offset inside --audio (seconds)")
    ap.add_argument("--bpm", type=float, default=0.0, help="Manual BPM (used if --audio omitted)")
    ap.add_argument("--duration", type=float, default=4.0, help="Montage duration in seconds (ignored if --behind-video set)")
    ap.add_argument("--curve", choices=["ramp", "build-ramp", "rising", "multi-act", "steady", "burst", "custom"], default="ramp", help="Beat pacing curve")
    ap.add_argument("--curve-json", help="Path to JSON file (or inline JSON array) of [{t, frames}, ...] custom pacing keyframes")
    ap.add_argument("--subdiv", type=int, default=4, help="Beat subdivision for steady curve (1=beat, 2=8th, 4=16th)")
    ap.add_argument("--min-frames", type=int, default=2, help="Minimum frames per image at peak speed (default: 2)")
    ap.add_argument("--width", type=int, default=1080, help="Output width (default: 1080)")
    ap.add_argument("--height", type=int, default=1920, help="Output height (default: 1920)")
    ap.add_argument("--fps", type=int, default=30, help="Output FPS (default: 30)")
    ap.add_argument("--motion", choices=["zoom-out", "zoom-in", "punch", "none"], default="zoom-out",
                    help="Camera motion across/per cut")
    ap.add_argument("--jitter", type=float, default=0.0, help="Optional subtle random tilt degrees per cut (e.g. 1.5)")
    ap.add_argument("--grade", default="none", help="Optional grade: none | warm-editorial | bw-contrast | wash:#HEX:ALPHA")
    ap.add_argument("--grain", type=float, default=0.0, help="Optional subtle film grain strength 0..1 (legacy alias for --fx-grain)")
    ap.add_argument("--fx-glitch", type=float, default=0.0, help="Digital screen glitch & pixel tearing intensity 0..1")
    ap.add_argument("--fx-rgb", type=float, default=0.0, help="RGB split & chromatic aberration intensity 0..1")
    ap.add_argument("--fx-vhs", type=float, default=0.0, help="VHS tracking & CRT scanlines intensity 0..1")
    ap.add_argument("--fx-grain", type=float, default=-1.0, help="Grainy noise & film static intensity 0..1")
    ap.add_argument("--fx-mode", choices=["speed-linked", "on-cut", "constant"], default="speed-linked",
                    help="How FX intensity reacts to cuts/pacing (default: speed-linked)")
    ap.add_argument("--fx-curves-json", help="Optional JSON file mapping {glitch,rgb,vhs,grain} to [{t,v}, ...] 0..1 curves")
    ap.add_argument("--behind-video", help="Optional talking-head .mp4 to place montage BEHIND the speaker")
    ap.add_argument("--sfx", action="store_true", help="Layer beat-synced Earshot tick + downbeat hit SFX")
    args = ap.parse_args()

    img_dir = Path(args.images)
    img_paths = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS)
    if not img_paths:
        raise SystemExit(f"Error: no images found in {img_dir}")

    W, H, fps = args.width, args.height, args.fps
    duration = args.duration

    # Optional behind-the-speaker video source
    bg_frames = None
    if args.behind_video:
        cap = cv2.VideoCapture(args.behind_video)
        if not cap.isOpened():
            raise SystemExit(f"Error: could not open --behind-video {args.behind_video}")
        fps = int(round(cap.get(cv2.CAP_PROP_FPS) or 30))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        bg_frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            bg_frames.append(fr)
        cap.release()
        duration = len(bg_frames) / fps
        print(f"Behind-video mode: {W}x{H} @ {fps}fps, {len(bg_frames)} frames ({duration:.2f}s)")

    # Determine BPM
    bpm = args.bpm
    beat0 = 0.0
    if args.audio and bpm <= 0:
        bpm, beat0 = detect_beat_grid(args.audio)
        print(f"Detected BGM grid: {bpm:.2f} BPM (beat0={beat0:.3f}s)")
    elif bpm <= 0:
        bpm = 110.0

    if args.curve_json:
        cj = args.curve_json.strip()
        kfs = json.loads(cj) if cj.startswith("[") else json.loads(Path(cj).read_text(encoding="utf-8"))
        cuts = build_custom_curve_schedule(duration, kfs, fps, min_frames=args.min_frames)
        curve_label = "custom"
    else:
        cuts = build_cut_schedule(duration, bpm, args.curve, args.subdiv, fps, min_frames=args.min_frames)
        curve_label = args.curve
    total_frames = cuts[-1][3]
    print(f"Schedule: {len(cuts)} cuts over {duration:.2f}s ({total_frames} frames) | curve={curve_label}, bpm={bpm:.1f}")

    fx_curves = {}
    if args.fx_curves_json:
        fcj = args.fx_curves_json.strip()
        raw_fc = json.loads(fcj) if fcj.startswith("{") else json.loads(Path(fcj).read_text(encoding="utf-8"))
        for k in ("glitch", "rgb", "vhs", "grain"):
            pts = raw_fc.get(k)
            if pts:
                fx_curves[k] = sorted([{"t": float(p["t"]), "v": float(p["v"])} for p in pts], key=lambda x: x["t"])

    # Pre-load & focal-crop all unique images AND live video snippets once
    rng = np.random.default_rng(42)
    media_items = []
    for p in img_paths:
        if p.suffix.lower() in VALID_VID_EXTS:
            vframes = load_video_snippet_frames(p, W, H, max_frames=36, grade=args.grade, rng=rng)
            if vframes:
                media_items.append((p.name, "video", vframes))
        else:
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            bgr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
            cropped = cover_crop_focal(bgr, W, H)
            if args.grade != "none":
                cropped = apply_grade(cropped, args.grade, 0.0, rng)
            media_items.append((p.name, "image", [cropped]))
    if not media_items:
        raise SystemExit(f"Error: failed to decode any media in {img_dir}")

    # Optional MediaPipe segmenter for --behind-video
    seg_det = None
    if bg_frames is not None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        seg_opts = mp_vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(SEG_MODEL)),
            running_mode=mp_vision.RunningMode.IMAGE,
            output_confidence_masks=True,
        )
        seg_det = mp_vision.ImageSegmenter.create_from_options(seg_opts)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="beat_montage_") as tmpdir:
        tmp = Path(tmpdir)
        raw_vid = tmp / "video_only.mp4"

        cmd_v = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
            str(raw_vid),
        ]
        proc = subprocess.Popen(cmd_v, stdin=subprocess.PIPE)

        timeline_meta = []
        frame_idx = 0
        for cut_i, (st, en, f0, f1) in enumerate(cuts):
            img_name, kind, bufs = media_items[cut_i % len(media_items)]
            tilt = float(rng.uniform(-args.jitter, args.jitter)) if args.jitter > 0 else 0.0
            timeline_meta.append({
                "cut": cut_i,
                "media": img_name,
                "kind": kind,
                "start": round(st, 3),
                "end": round(en, 3),
                "frames": f1 - f0,
            })

            for f in range(f0, f1):
                global_p = f / max(1, total_frames - 1)
                local_p = (f - f0) / max(1, (f1 - f0) - 1) if (f1 - f0) > 1 else 0.0
                buf = bufs[(f - f0) % len(bufs)]

                if args.motion == "zoom-out":
                    z = 1.15 - 0.14 * global_p
                elif args.motion == "zoom-in":
                    z = 1.01 + 0.14 * global_p
                elif args.motion == "punch":
                    z = 1.09 - 0.07 * (1.0 - (1.0 - local_p) ** 2)
                else:
                    z = 1.01

                fr = extract_motion_frame(buf, W, H, z, tilt)
                t_now = f / fps
                eff_glitch = eval_linear_curve(t_now, fx_curves.get("glitch"), args.fx_glitch)
                eff_rgb = eval_linear_curve(t_now, fx_curves.get("rgb"), args.fx_rgb)
                eff_vhs = eval_linear_curve(t_now, fx_curves.get("vhs"), args.fx_vhs)
                base_grain = args.fx_grain if args.fx_grain >= 0.0 else args.grain
                eff_grain = eval_linear_curve(t_now, fx_curves.get("grain"), base_grain)
                fr = apply_procedural_fx(
                    fr,
                    frame_idx=frame_idx,
                    cut_frame_idx=(f - f0),
                    cut_span=(f1 - f0),
                    fx_glitch=eff_glitch,
                    fx_rgb=eff_rgb,
                    fx_vhs=eff_vhs,
                    fx_grain=eff_grain,
                    fx_mode=args.fx_mode,
                    rng=rng,
                )

                if bg_frames is not None and f < len(bg_frames):
                    sp = bg_frames[f]
                    rgb = cv2.cvtColor(sp, cv2.COLOR_BGR2RGB)
                    mp_im = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    sres = seg_det.segment(mp_im)
                    m = sres.confidence_masks[0].numpy_view().copy()
                    m = cv2.GaussianBlur(m, (5, 5), 0)
                    m = np.clip((m - 0.38) / 0.30, 0.0, 1.0)[..., None]
                    fr = np.clip(sp.astype(np.float32) * m + fr.astype(np.float32) * (1.0 - m), 0, 255).astype(np.uint8)

                proc.stdin.write(fr.tobytes())
                frame_idx += 1

        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("FFmpeg video encode failed")

        # Assemble audio layer
        audio_inputs = []
        if args.behind_video:
            # Keep original speaker audio from behind-video
            sp_wav = tmp / "speaker.wav"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", args.behind_video, "-vn", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(sp_wav)], check=True)
            audio_inputs.append(("speaker", sp_wav, 0.0))

        if args.audio:
            bgm_wav = tmp / "bgm.wav"
            fade_out = max(0.0, duration - 0.55)
            bgm_gain = "-14dB" if args.behind_video else "-3dB"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{args.audio_start:.3f}", "-t", f"{duration:.3f}", "-i", args.audio,
                "-af", f"volume={bgm_gain},afade=t=in:st=0:d=0.06,afade=t=out:st={fade_out:.3f}:d=0.55,alimiter=limit=0.92",
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(bgm_wav),
            ], check=True)
            audio_inputs.append(("bgm", bgm_wav, 0.0))

        if args.sfx:
            sfx_wav = tmp / "sfx.wav"
            synth_sfx_track(cuts, duration, 48000, tmp, sfx_wav)
            audio_inputs.append(("sfx", sfx_wav, 0.0))

        if audio_inputs:
            if len(audio_inputs) == 1:
                final_a = audio_inputs[0][1]
            else:
                final_a = tmp / "mixed.wav"
                ff = ["ffmpeg", "-y", "-v", "error"]
                for _, p, _ in audio_inputs:
                    ff.extend(["-i", str(p)])
                fc = "".join(f"[{i}:a]" for i in range(len(audio_inputs))) + f"amix=inputs={len(audio_inputs)}:duration=longest:normalize=0,alimiter=limit=0.92[a]"
                ff.extend(["-filter_complex", fc, "-map", "[a]", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(final_a)])
                subprocess.run(ff, check=True)

            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-i", str(raw_vid), "-i", str(final_a),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                "-shortest", "-movflags", "+faststart", str(out_path),
            ], check=True)
        else:
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-i", str(raw_vid),
                "-c:v", "copy", "-movflags", "+faststart", str(out_path),
            ], check=True)

    # Save sidecar timeline metadata
    meta_path = out_path.with_suffix(".timeline.json")
    meta_path.write_text(json.dumps({
        "output": str(out_path),
        "width": W,
        "height": H,
        "fps": fps,
        "duration": round(duration, 3),
        "bpm": round(bpm, 2),
        "curve": args.curve,
        "motion": args.motion,
        "grade": args.grade,
        "fx": {
            "mode": args.fx_mode,
            "glitch": round(args.fx_glitch, 3),
            "rgb": round(args.fx_rgb, 3),
            "vhs": round(args.fx_vhs, 3),
            "grain": round(args.fx_grain if args.fx_grain >= 0.0 else args.grain, 3),
        },
        "total_cuts": len(timeline_meta),
        "cuts": timeline_meta,
    }, indent=2), encoding="utf-8")

    print(f"Rendered {out_path} ({len(timeline_meta)} cuts, {duration:.2f}s) -> sidecar {meta_path.name}")


if __name__ == "__main__":
    main()
