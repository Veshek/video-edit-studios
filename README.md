# Video Edit Studios

A modular suite of **local, browser-based Python + HTML5 Canvas video editing studios** built for fast, beat-synced short-form reels (9:16 vertical & 16:9 horizontal), custom kinetic typography, multi-effect keyframe animation, and transparent [HyperFrames](https://hyperframes.studio) sub-composition exports.

Zero cloud lock-in. Runs locally with Python + FFmpeg.

---

## Included Studios (`studios/`)

| Command | Script | What It Does |
|---|---|---|
| `motion` | [`studios/rhythmic_video_studio.py`](studios/rhythmic_video_studio.py) | **Rhythmic Motion, Text & Image FX Studio** — multi-point Catmull-Rom contour paths with per-keyframe scale & spin (`+360°`), grouped **Image + Label** overlays, per-cue zoomed audio waveform (`🎯 Selected Cue Only`), **multi-effect keyframe segments** (stack Neon Glow + White Hit Flash + Transparency + Disintegration simultaneously), 3 deterministic particle disintegration styles (**Thanos Ash / Ember**, **Impact Shatter**, **Glitch Slice**), auto-save, and no-overwrite HyperFrames GSAP export. |
| `pacing` | [`studios/pacing_studio.py`](studios/pacing_studio.py) | **Beat Montage & Image Barrage Pacing Studio** — Marvel-intro accelerando ramps, beat-synced flash montages, interactive tempo/curve controls, and live audio preview. |
| `reveal` | [`studios/reveal_studio.py`](studios/reveal_studio.py) | **Reveal & Focus Compositor Studio** — foreground subject cutout over fading background video with focus-blur curve, zoom curve, audio riser, and draggable yellow multiply highlighter. |
| `stitcher` | [`studios/scene_stitcher_studio.py`](studios/scene_stitcher_studio.py) | **Parallel Scene Stitcher** — 2-track A/B beat-synced cross-cut editor with live tap-to-cut (`Space` + `A`/`B`/`F`), draggable beat-snapped cut lines, and Continuous vs. Resume clocks. |
| `booth` | [`studios/voice_sfx_booth.py`](studios/voice_sfx_booth.py) | **Browser Mic Recorder & SFX Pad** — record voiceovers/reactions straight from the browser mic with live level meter, automatic FFmpeg silence trim, and `-14 LUFS` loudness normalization. |
| `render` | [`studios/render_montage.py`](studios/render_montage.py) | **Beat-Synced Montage Renderer** — headless FFmpeg/Python renderer for rapid-fire image sequences synced to BPM. |
| `fetch` | [`studios/fetch_images.py`](studios/fetch_images.py) | **Image Asset Fetcher** — batch-fetch reference images from Wikimedia Commons / Openverse (or Gemini API when configured). |

---

## Quick Start

### 1. Prerequisites
- **Python 3.10+**
- **FFmpeg** (`ffmpeg` and `ffprobe` on `PATH`)

### 2. Install Python dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Launch any studio
```bash
# List all studios
python studio.py list

# Motion, Text & Image FX Studio (opens at http://localhost:8767)
python studio.py motion \
  --video path/to/clip.mp4 \
  --audio path/to/music.m4a \
  --duration 15.0 \
  --bpm 155.0 \
  --out-dir ./exports \
  --port 8767

# Parallel Scene Stitcher (opens at http://localhost:8770)
python studio.py stitcher --help

# Browser Mic Booth (opens at http://localhost:8771)
python studio.py booth --help
```

---

## Highlights of the Motion, Text & Image FX Studio (`motion`)

- **Contour Keyframe Paths:** Scrub and drag elements directly on the canvas to plot smooth Catmull-Rom motion paths with per-keyframe **position (`X%`, `Y%`)**, **size**, and **spin/rotation (`°`)**.
- **Grouped Image + Label:** Attach a label above or below any transparent PNG logo/icon so both move, scale, spin, flash, and disintegrate as a single unit.
- **Per-Cue Zoomed Waveform:** Clicking any text or image cue automatically zooms the waveform editor to that cue's lifecycle with vertical keyframe dividers (`KF1`, `KF2`, ...), showing wave tabs only for effects toggled on that segment.
- **Multi-Effect Keyframe Segments:** Between any two keyframes (`KF 1→2`, `KF 2→3`, ...), stack **Neon Glow**, **White Hit Flash**, **Transparency / Fade**, and **Disintegration** (**Thanos Ash**, **Impact Shatter**, **Glitch Slice**) simultaneously.
- **Frame-Accurate HyperFrames Export:** Exports deterministic transparent HTML5 Canvas + GSAP sub-compositions with automatic sequential naming (never overwrites prior compositions).
