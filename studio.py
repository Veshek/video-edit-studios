#!/usr/bin/env python3
"""Unified CLI launcher for the Video Edit Studios suite."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

STUDIOS_DIR = Path(__file__).resolve().parent / "studios"

TOOLS = {
    "motion": ("rhythmic_video_studio.py", "Motion, Text & Image FX Studio (contour paths, segment FX, disintegration, grouped labels)"),
    "pacing": ("pacing_studio.py", "Beat Montage & Image Barrage Pacing Studio (accelerando ramps & beat-synced flash cuts)"),
    "reveal": ("reveal_studio.py", "Reveal & Focus Compositor Studio (cutout foreground, bg fade-in, blur/zoom curves, highlighter)"),
    "stitcher": ("scene_stitcher_studio.py", "Parallel Scene Stitcher (2-track A/B beat-synced cross-cut editor)"),
    "booth": ("voice_sfx_booth.py", "Browser Mic Recorder & SFX Pad (live mic -> FFmpeg trim & -14 LUFS normalize)"),
    "render": ("render_montage.py", "Headless Beat-Synced Montage Renderer"),
    "fetch": ("fetch_images.py", "Stock / Wikimedia / Openverse / Gemini Image Fetcher"),
}


def print_help() -> None:
    print("Video Edit Studios — Local Browser-Based Motion & Short-Form Video Tools\n")
    print("Usage:")
    print("  python studio.py list")
    print("  python studio.py <tool> [tool-args...]\n")
    print("Available tools:")
    for key, (fname, desc) in TOOLS.items():
        print(f"  {key:<10} {desc}")
        print(f"             -> studios/{fname}")
    print("\nTip: pass --help after any tool name to see its exact CLI flags, e.g.:")
    print("  python studio.py motion --help")


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help", "list"):
        print_help()
        return 0
    key = sys.argv[1].lower()
    if key not in TOOLS:
        print(f"Unknown tool: {key}\n", file=sys.stderr)
        print_help()
        return 2
    script = STUDIOS_DIR / TOOLS[key][0]
    cmd = [sys.executable, str(script), *sys.argv[2:]]
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
