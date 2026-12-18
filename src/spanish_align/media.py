"""Local video download and file management.

One-off downloads with yt-dlp (cached: never downloaded twice), deletion
after processing so no copyrighted videos pile up on disk, and utilities
to manage the media folder.
"""

import json
import re
import subprocess
import urllib.parse
from pathlib import Path

from .config import CACHE_DIR, MEDIA_DIR, ensure_dirs

MAX_CAROUSEL_INDEX = 9         # slides of a multi-video post that are looked at
INDEX_SEP = "~"                # not in Instagram's alphabet: 'POST~4' is slide 4
_PATH = re.compile(r"^/(?:(?!p/|reels?/|tv/)[^/]+/)?(p|reels?|tv)/([^/?#]+)")
POSTS_CACHE = CACHE_DIR / "ig_posts"


def parse_post_url(url: str) -> tuple[str, str, int | None]:
    """(kind, post id, slide) of an Instagram URL; kind is 'p', 'reel' or 'tv'
    ('' if the URL has none of them). Both forms are accepted, with or without
    the account:  /reel/ID/,  /p/ID/?img_index=4,  /account/p/ID/."""
    parts = urllib.parse.urlparse(url)
    m = _PATH.match(parts.path)
    if not m:
        return "", parts.path.rstrip("/").rsplit("/", 1)[-1] or "unknown", None
    raw = urllib.parse.parse_qs(parts.query).get("img_index", [""])[0]
    index = int(raw) if raw.isdigit() and int(raw) > 0 else None
    return m.group(1).rstrip("s"), m.group(2), index


def shortcode_from_url(url: str) -> str:
    """Clip id: .../reel/CXYZ123/ -> CXYZ123. A slide of a multi-video post
    gets its own id: .../p/CXYZ123/?img_index=4 -> CXYZ123~4."""
    _, post_id, index = parse_post_url(url)
    return f"{post_id}{INDEX_SEP}{index}" if index else post_id


def url_from_shortcode(clip_id: str) -> str:
    """Inverse of shortcode_from_url, for clips that are in no registry."""
    post_id, sep, index = clip_id.partition(INDEX_SEP)
    if sep and index.isdigit():
        return f"https://www.instagram.com/p/{post_id}/?img_index={index}"
    return f"https://www.instagram.com/reel/{clip_id}/"


def embed_url(ig_url: str) -> str:
    """Address of the embeddable player of a clip."""
    kind, post_id, index = parse_post_url(ig_url)
    if kind == "p":
        return f"https://www.instagram.com/p/{post_id}/embed/" + (
            f"?img_index={index}" if index else "")
    return f"https://www.instagram.com/reel/{post_id}/embed"


def _has_video(info) -> bool:
    return bool(info) and any(f.get("vcodec") != "none" for f in info.get("formats") or [])


def expand_post(url: str, max_index: int = MAX_CAROUSEL_INDEX, run=subprocess.run) -> list[str]:
    """URLs of the VIDEOS of a post, one per slide (images are left out).

    yt-dlp ignores ?img_index and lists a carousel as a playlist with one entry
    per slide, in the same order, so a single call tells which slides are
    videos and where the post ends (the slide after the last one does not
    exist). Looks at most at slides 1..max_index. A post that is not a
    carousel gives its own URL (or [] if it is an image). Reels are returned as
    they are, without asking Instagram. The result is cached by post."""
    kind, post_id, _ = parse_post_url(url)
    if kind != "p":
        return [url]
    base = f"https://www.instagram.com/p/{post_id}/"
    POSTS_CACHE.mkdir(parents=True, exist_ok=True)
    cache = POSTS_CACHE / f"{post_id}.json"
    if cache.exists():
        slides = json.loads(cache.read_text(encoding="utf-8"))
    else:
        res = run(["yt-dlp", "-J", "--ignore-errors", "--ignore-no-formats-error",
                   "--no-warnings", base], capture_output=True, text=True)
        if not res.stdout.strip():
            raise RuntimeError(f"yt-dlp could not read {base}: {res.stderr.strip()[-300:]}")
        info = json.loads(res.stdout)
        entries = info.get("entries")
        if entries is None:                             # a post with a single item
            slides = {"single": True, "videos": [1] if _has_video(info) else []}
        else:
            slides = {"single": False,
                      "videos": [i for i, e in enumerate(entries, 1) if _has_video(e)]}
        cache.write_text(json.dumps(slides), encoding="utf-8")
    if slides["single"]:
        return [base] if slides["videos"] else []
    return [f"{base}?img_index={i}" for i in slides["videos"] if i <= max_index]


def local_path(url: str) -> Path:
    ensure_dirs()
    return MEDIA_DIR / f"{shortcode_from_url(url)}.mp4"


def has_local(url: str) -> bool:
    return local_path(url).exists()


def download_clip(url: str) -> Path:
    """Download the clip unless it is already cached. Returns local path."""
    out = local_path(url)
    if out.exists():
        return out
    kind, _, index = parse_post_url(url)
    pick = ["--playlist-items", str(index)] if kind == "p" and index else []
    subprocess.run(
        ["yt-dlp", "-f", "mp4", *pick, "-o", str(out), url],
        check=True,
    )
    return out


def delete_clip(url: str) -> None:
    """Delete the local video (e.g. after transcription; the transcript
    stays cached as JSON, the video is no longer needed)."""
    p = local_path(url)
    if p.exists():
        p.unlink()


def media_stats() -> dict:
    """Total size of the video cache, for periodic cleanup."""
    files = list(MEDIA_DIR.glob("*.mp4")) if MEDIA_DIR.exists() else []
    return {
        "count": len(files),
        "total_mb": round(sum(f.stat().st_size for f in files) / 1e6, 1),
    }
