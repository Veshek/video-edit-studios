#!/usr/bin/env python3
"""Unified 3-source image gatherer for /beat-montage.

Sources:
  --source local   Scan & validate images from a local folder
  --source stock   Free zero-API fetch via Wikimedia Commons + Openverse APIs
  --source gemini  Parallel batch image generation via Gemini API (GEMINI_API_KEY)
"""
import argparse
import base64
import concurrent.futures
import io
import json
import os
import random
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from PIL import Image, ImageOps

USER_AGENT = "VideoEditsBeatMontage/1.0 (local-creator-tool; contact: local)"
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def save_clean_image(img: Image.Image, dst: Path, max_side: int = 1600):
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    img.save(dst, "JPEG", quality=92, optimize=True)
    return img.size


def fetch_local(input_dir: str, out_dir: Path, count: int, shuffle: bool):
    src_dir = Path(input_dir)
    if not src_dir.is_dir():
        raise SystemExit(f"Error: local input directory not found: {src_dir}")
    paths = sorted(p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS)
    if not paths:
        raise SystemExit(f"Error: no valid images found in {src_dir}")
    if shuffle:
        random.shuffle(paths)
    selected = paths[:count] if count > 0 else paths

    items = []
    for idx, p in enumerate(selected, 1):
        try:
            with Image.open(p) as im:
                if min(im.size) < 200:
                    continue
                dst = out_dir / f"{idx:03d}.jpg"
                w, h = save_clean_image(im, dst)
                items.append({
                    "index": idx,
                    "file": dst.name,
                    "source": "local",
                    "origin": str(p),
                    "width": w,
                    "height": h,
                    "license": "user-provided",
                })
        except Exception as exc:
            print(f"  [skip] {p.name}: {exc}", file=sys.stderr)
    return items


def http_json(url: str, timeout: int = 20):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_bytes(url: str, timeout: int = 25):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def search_wikimedia(query: str, per_query: int = 6):
    params = urllib.parse.urlencode({
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrnamespace": "6",
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrlimit": str(max(per_query * 3, 12)),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": "1280",
    })
    url = f"https://commons.wikimedia.org/w/api.php?{params}"
    try:
        data = http_json(url)
    except Exception as exc:
        print(f"  [warn] Wikimedia search failed for '{query}': {exc}", file=sys.stderr)
        return []

    pages = data.get("query", {}).get("pages", {})
    results = []
    for page in pages.values():
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = info.get("mime", "")
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            continue
        w = info.get("width", 0)
        h = info.get("height", 0)
        if min(w, h) < 480:
            continue
        dl_url = info.get("thumburl") or info.get("url")
        if not dl_url:
            continue
        meta = info.get("extmetadata") or {}
        lic = (meta.get("LicenseShortName") or {}).get("value", "Wikimedia Commons")
        artist_raw = (meta.get("Artist") or {}).get("value", "Unknown")
        artist = re.sub(r"<[^>]+>", "", artist_raw).strip()
        results.append({
            "query": query,
            "title": page.get("title", "").replace("File:", ""),
            "url": dl_url,
            "page_url": info.get("descriptionurl", ""),
            "artist": artist[:80],
            "license": lic,
            "provider": "wikimedia",
        })
        if len(results) >= per_query:
            break
    return results


def search_openverse(query: str, per_query: int = 6):
    params = urllib.parse.urlencode({
        "q": query,
        "page_size": str(max(per_query * 2, 10)),
        "license_type": "commercial,modification",
    })
    url = f"https://api.openverse.org/v1/images/?{params}"
    try:
        data = http_json(url, timeout=15)
    except Exception as exc:
        print(f"  [warn] Openverse search failed for '{query}': {exc}", file=sys.stderr)
        return []

    results = []
    for item in data.get("results", []):
        w = item.get("width") or 0
        h = item.get("height") or 0
        if min(w, h) < 480:
            continue
        dl_url = item.get("url")
        if not dl_url:
            continue
        results.append({
            "query": query,
            "title": item.get("title") or query,
            "url": dl_url,
            "page_url": item.get("foreign_landing_url") or dl_url,
            "artist": (item.get("creator") or "Unknown")[:80],
            "license": f"CC {item.get('license', '').upper()} {item.get('license_version', '')}".strip(),
            "provider": "openverse",
        })
        if len(results) >= per_query:
            break
    return results


def fetch_stock(queries: list[str], out_dir: Path, count: int):
    per_q = max(2, (count + len(queries) - 1) // len(queries) + 2)
    candidates = []
    seen_urls = set()

    print(f"Searching free stock/Wikimedia across {len(queries)} query(s)...")
    for q in queries:
        found = search_wikimedia(q, per_query=per_q)
        if len(found) < per_q:
            found.extend(search_openverse(q, per_query=per_q - len(found)))
        for c in found:
            if c["url"] not in seen_urls:
                seen_urls.add(c["url"])
                candidates.append(c)

    if not candidates:
        raise SystemExit("Error: no stock images returned for those queries.")

    # Interleave across queries so rapid montage has high visual variety
    by_q = {q: [c for c in candidates if c["query"] == q] for q in queries}
    ordered = []
    while len(ordered) < count * 2:
        added = False
        for q in queries:
            if by_q[q]:
                ordered.append(by_q[q].pop(0))
                added = True
        if not added:
            break

    def download_one(cand):
        try:
            raw = http_bytes(cand["url"], timeout=20)
            im = Image.open(io.BytesIO(raw))
            if min(im.size) < 350:
                return None
            return (cand, im)
        except Exception:
            return None

    downloaded = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(download_one, ordered[: count * 2]):
            if res is not None:
                downloaded.append(res)
                if len(downloaded) >= count:
                    break

    if not downloaded:
        raise SystemExit("Error: failed to download any valid stock images.")

    items = []
    credits_lines = ["# Image Credits (Stock / Wikimedia Commons)\n"]
    for idx, (cand, im) in enumerate(downloaded, 1):
        dst = out_dir / f"{idx:03d}.jpg"
        w, h = save_clean_image(im, dst)
        items.append({
            "index": idx,
            "file": dst.name,
            "source": cand["provider"],
            "query": cand["query"],
            "title": cand["title"],
            "artist": cand["artist"],
            "license": cand["license"],
            "page_url": cand["page_url"],
            "width": w,
            "height": h,
        })
        credits_lines.append(
            f"- `{dst.name}` — *{cand['title']}* by {cand['artist']} ({cand['license']}) — {cand['page_url']}"
        )

    (out_dir / "CREDITS.md").write_text("\n".join(credits_lines) + "\n", encoding="utf-8")
    return items


DEFAULT_VARIATIONS = [
    "close-up studio detail shot",
    "overhead flat-lay composition",
    "dramatic side-lit macro view",
    "clean minimalist wide frame",
    "architectural geometric angle",
    "hands interacting in natural light",
    "high-contrast documentary frame",
    "editorial still life composition",
    "dynamic low-angle perspective",
    "crisp studio object isolation",
    "cinematic shallow depth of field",
    "textured surface detail",
]


def expand_prompts(topic: str, style: str, count: int) -> list[str]:
    style_clause = f", {style}" if style else ", clean editorial photography, crisp natural lighting, no text, no watermarks"
    out = []
    for i in range(count):
        var = DEFAULT_VARIATIONS[i % len(DEFAULT_VARIATIONS)]
        out.append(f"{topic} — {var}, distinct subject angle #{i+1}{style_clause}")
    return out


def fetch_gemini(prompts: list[str], out_dir: Path, model: str, aspect: str, workers: int):
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit(
            "Error: GEMINI_API_KEY (or GOOGLE_API_KEY) is not set.\n"
            "To use --source gemini:\n"
            "  1. Claim your Google AI Pro $10/mo developer credit in https://aistudio.google.com/\n"
            "  2. Create an API key and export GEMINI_API_KEY='your_key'\n"
            "  3. Re-run with --source gemini (or use --source stock / --source local right now with zero key)."
        )

    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={urllib.parse.quote(api_key)}"

    def gen_one(args):
        idx, prompt = args
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "imageConfig": {"aspectRatio": aspect},
            },
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            msg = err.read().decode("utf-8", errors="ignore")[:300]
            print(f"  [error] prompt #{idx}: HTTP {err.code}: {msg}", file=sys.stderr)
            return None
        except Exception as exc:
            print(f"  [error] prompt #{idx}: {exc}", file=sys.stderr)
            return None

        for cand in data.get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    raw = base64.b64decode(inline["data"])
                    im = Image.open(io.BytesIO(raw))
                    return (idx, prompt, im)
        return None

    print(f"Generating {len(prompts)} image(s) in parallel via Gemini ({model}, {aspect})...")
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(gen_one, list(enumerate(prompts, 1))):
            if res is not None:
                results.append(res)

    results.sort(key=lambda x: x[0])
    if not results:
        raise SystemExit("Error: Gemini API returned no images. Check your model name, key, and billing quota.")

    items = []
    for new_idx, (_, prompt, im) in enumerate(results, 1):
        dst = out_dir / f"{new_idx:03d}.jpg"
        w, h = save_clean_image(im, dst)
        items.append({
            "index": new_idx,
            "file": dst.name,
            "source": "gemini",
            "model": model,
            "prompt": prompt,
            "width": w,
            "height": h,
            "license": "generated",
        })
    return items


def main():
    ap = argparse.ArgumentParser(description="Gather a barrage of images for /beat-montage")
    ap.add_argument("--source", required=True, choices=["local", "stock", "gemini"],
                    help="Image source: local folder, free stock/Wikimedia, or Gemini API batch")
    ap.add_argument("--out-dir", required=True, help="Output folder for numbered montage frames")
    ap.add_argument("--count", type=int, default=16, help="Number of images to gather (default: 16)")
    # local options
    ap.add_argument("--input", help="Local input image directory (for --source local)")
    ap.add_argument("--shuffle", action="store_true", help="Shuffle local images")
    # stock options
    ap.add_argument("--queries", help="Comma-separated search keywords (for --source stock)")
    # gemini options
    ap.add_argument("--topic", help="Single topic auto-expanded into varied prompts (for --source gemini)")
    ap.add_argument("--style", default="", help="Optional style suffix for Gemini prompts")
    ap.add_argument("--prompts", help="Pipe-separated explicit prompts: 'prompt1|prompt2|...'")
    ap.add_argument("--prompts-file", help="Text file with one prompt per line (for --source gemini)")
    ap.add_argument("--model", default="gemini-2.5-flash-image", help="Gemini image model ID")
    ap.add_argument("--aspect", default="9:16", help="Aspect ratio for Gemini images (default: 9:16)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel Gemini requests (default: 4)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Clear old numbered jpgs so stale images don't leak into new runs
    for old in out_dir.glob("*.jpg"):
        old.unlink()

    if args.source == "local":
        if not args.input:
            raise SystemExit("Error: --input <dir> is required for --source local")
        items = fetch_local(args.input, out_dir, args.count, args.shuffle)
    elif args.source == "stock":
        if not args.queries:
            raise SystemExit("Error: --queries 'term1,term2,...' is required for --source stock")
        queries = [q.strip() for q in args.queries.split(",") if q.strip()]
        items = fetch_stock(queries, out_dir, args.count)
    else:
        prompts = []
        if args.prompts_file:
            prompts = [ln.strip() for ln in Path(args.prompts_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
        elif args.prompts:
            prompts = [p.strip() for p in args.prompts.split("|") if p.strip()]
        elif args.topic:
            prompts = expand_prompts(args.topic, args.style, args.count)
        else:
            raise SystemExit("Error: provide --topic, --prompts, or --prompts-file for --source gemini")
        items = fetch_gemini(prompts[: args.count] if args.prompts_file or args.prompts else prompts,
                             out_dir, args.model, args.aspect, args.workers)

    manifest = {"source": args.source, "count": len(items), "items": items}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Gathered {len(items)} images ({args.source}) -> {out_dir}")


if __name__ == "__main__":
    main()
