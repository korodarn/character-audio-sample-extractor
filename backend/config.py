from __future__ import annotations

import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = Path(os.environ.get("EXTRACTOR_CACHE_DIR", str(PROJECT_ROOT / "cache"))).resolve()

_YT_PATTERNS = [
    re.compile(r"(?:v=|\/v\/|\/embed\/|\/shorts\/|\/live\/|youtu\.be\/)([A-Za-z0-9_-]{11})"),
    re.compile(r"^([A-Za-z0-9_-]{11})$"),
]

SUPPORTED_AUDIO_EXTENSIONS = {
    ".wav",
    ".flac",
    ".mp3",
    ".m4a",
    ".ogg",
    ".opus",
    ".aac",
    ".webm",
    ".aiff",
    ".aif",
    ".wma",
}

_SOURCE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$")


def validate_source_id(source_id: str) -> str:
    """Validate a cached source ID (YouTube video ID or local_<stem>_<hash8>)."""
    value = source_id.strip()
    if not value or not _SOURCE_ID_PATTERN.match(value):
        raise ValueError(f"Invalid source ID: {source_id}")
    return value


def make_local_source_id(filename: str, content_hash_hex: str) -> str:
    """Build a deterministic, path-safe source ID for a local uploaded audio file."""
    stem = sanitize_name(Path(filename).stem, fallback="recording")[:40].strip("_-") or "recording"
    return f"local_{stem}_{content_hash_hex[:8]}"


def extract_video_id(url_or_id: str) -> str:
    """Extract the 11-character YouTube video ID from a URL or raw ID."""
    value = url_or_id.strip()
    if not value:
        raise ValueError("YouTube URL or video ID cannot be empty.")

    for pattern in _YT_PATTERNS:
        match = pattern.search(value)
        if match:
            return match.group(1)

    raise ValueError(f"Could not extract a valid YouTube video ID from: {url_or_id}")


def sanitize_name(name: str, fallback: str = "unnamed") -> str:
    """Sanitize a character or segment name for safe filesystem paths."""
    cleaned = name.strip()
    cleaned = re.sub(r"[\\/:*?\"<>|]+", "_", cleaned)
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._ ")
    return cleaned or fallback


def format_timecode(seconds: float) -> str:
    """Format seconds as MM:SS.d (or HH:MM:SS.d if >= 1 hour)."""
    seconds = max(0.0, float(seconds))
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60.0
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:04.1f}"
    return f"{minutes:02d}:{secs:04.1f}"
