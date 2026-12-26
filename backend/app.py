from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any

import anyio
import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from backend.audio_pipeline import (
    download_youtube_audio,
    extract_and_clean_samples,
    ingest_local_audio,
    list_cached_videos,
    merge_character_clusters,
    recluster_video,
    scan_audio_for_characters,
)
from backend.config import (
    CACHE_DIR,
    SUPPORTED_AUDIO_EXTENSIONS,
    extract_video_id,
    make_local_source_id,
    sanitize_name,
    validate_source_id,
)


async def health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "cache_dir": str(CACHE_DIR)})


async def get_cache(request: Request) -> JSONResponse:
    videos = await anyio.to_thread.run_sync(list_cached_videos, CACHE_DIR)
    return JSONResponse({"cache_dir": str(CACHE_DIR), "videos": videos})


_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()


def _update_job(job_id: str, **updates: Any) -> None:
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id].update(updates)


def _run_process_job(job_id: str, url: str, force_rescan: bool) -> None:
    try:
        _update_job(job_id, status="downloading", message="Downloading audio via yt-dlp...")
        metadata = download_youtube_audio(url, CACHE_DIR)
        _update_job(
            job_id,
            status="scanning",
            video_id=metadata["video_id"],
            message="Preparing audio scan...",
        )
        scan = scan_audio_for_characters(
            metadata["video_id"],
            CACHE_DIR,
            force_rescan,
            progress_cb=lambda status, message: _update_job(
                job_id, status=status, message=message
            ),
        )
        _update_job(
            job_id,
            status="completed",
            message="Done",
            result={"metadata": metadata, "scan": scan},
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=str(exc))


async def process_video(request: Request) -> JSONResponse:
    try:
        body: dict[str, Any] = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    url = (body.get("url") or "").strip()
    force_rescan = bool(body.get("force_rescan", False))
    if not url:
        return JSONResponse({"error": "Field 'url' is required."}, status_code=400)

    try:
        video_id = extract_video_id(url)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    job_id = uuid.uuid4().hex[:12]
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "video_id": video_id,
            "status": "queued",
            "message": "Starting job...",
            "result": None,
            "error": None,
        }

    thread = threading.Thread(
        target=_run_process_job, args=(job_id, url, force_rescan), daemon=True
    )
    thread.start()

    return JSONResponse({"job_id": job_id, "video_id": video_id, "status": "queued"}, status_code=202)


def _run_upload_job(
    job_id: str,
    temp_path: Path,
    filename: str,
    source_id: str,
    force_rescan: bool,
) -> None:
    try:
        _update_job(job_id, status="converting", message="Converting uploaded audio to WAV...")
        metadata = ingest_local_audio(temp_path, filename, source_id, CACHE_DIR)
        _update_job(
            job_id,
            status="scanning",
            video_id=source_id,
            message="Preparing audio scan...",
        )
        scan = scan_audio_for_characters(
            source_id,
            CACHE_DIR,
            force_rescan,
            progress_cb=lambda status, message: _update_job(
                job_id, status=status, message=message
            ),
        )
        _update_job(
            job_id,
            status="completed",
            message="Done",
            result={"metadata": metadata, "scan": scan},
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=str(exc))
    finally:
        temp_path.unlink(missing_ok=True)


async def upload_audio(request: Request) -> JSONResponse:
    filename = Path(request.query_params.get("filename") or "recording.wav").name
    force_rescan = request.query_params.get("force_rescan", "false").lower() in (
        "1",
        "true",
        "yes",
    )
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        return JSONResponse(
            {"error": f"Unsupported audio format '{ext or 'none'}'. Supported formats: {supported}"},
            status_code=400,
        )

    uploads_dir = CACHE_DIR / "_uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    temp_path = uploads_dir / f"{uuid.uuid4().hex}{ext}"

    hasher = hashlib.sha256()
    total_bytes = 0
    try:
        with temp_path.open("wb") as out_file:
            async for chunk in request.stream():
                if not chunk:
                    continue
                total_bytes += len(chunk)
                hasher.update(chunk)
                out_file.write(chunk)
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        return JSONResponse({"error": f"Failed to read uploaded audio: {exc}"}, status_code=400)

    if total_bytes == 0:
        temp_path.unlink(missing_ok=True)
        return JSONResponse({"error": "Uploaded audio file is empty."}, status_code=400)

    source_id = make_local_source_id(filename, hasher.hexdigest())
    job_id = uuid.uuid4().hex[:12]
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "video_id": source_id,
            "status": "queued",
            "message": "Starting upload processing...",
            "result": None,
            "error": None,
        }

    thread = threading.Thread(
        target=_run_upload_job,
        args=(job_id, temp_path, filename, source_id, force_rescan),
        daemon=True,
    )
    thread.start()

    return JSONResponse({"job_id": job_id, "video_id": source_id, "status": "queued"}, status_code=202)


async def get_job(request: Request) -> JSONResponse:
    job_id = request.path_params["job_id"]
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return JSONResponse({"error": "Job not found."}, status_code=404)
        return JSONResponse(dict(job))


async def get_video(request: Request) -> JSONResponse:
    try:
        video_id = validate_source_id(request.path_params["video_id"])
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    video_dir = CACHE_DIR / video_id
    meta_path = video_dir / "metadata.json"
    if not meta_path.exists():
        return JSONResponse({"error": f"Video '{video_id}' is not cached yet."}, status_code=404)

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    scan_path = video_dir / "scan_result.json"
    if scan_path.exists():
        scan = json.loads(scan_path.read_text(encoding="utf-8"))
    else:
        scan = await anyio.to_thread.run_sync(scan_audio_for_characters, video_id, CACHE_DIR, False)

    return JSONResponse({"metadata": metadata, "scan": scan})


async def serve_preview(request: Request) -> FileResponse | JSONResponse:
    try:
        video_id = validate_source_id(request.path_params["video_id"])
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    filename = Path(request.path_params["filename"]).name
    path = CACHE_DIR / video_id / "previews" / filename
    if not path.exists():
        return JSONResponse({"error": "Preview file not found."}, status_code=404)
    return FileResponse(str(path), media_type="audio/wav", filename=filename)


def _ensure_slice(video_id: str, start: float, end: float, source: str = "vocals") -> Path:
    video_dir = CACHE_DIR / video_id
    vocals_wav = video_dir / "vocals.wav"
    initial_audio = video_dir / "initial_audio.wav"

    if source == "vocals" and vocals_wav.exists():
        audio_path = vocals_wav
        prefix = "slice_vocals"
    elif initial_audio.exists():
        audio_path = initial_audio
        prefix = "slice_orig"
    else:
        raise FileNotFoundError("Initial audio not found.")

    previews_dir = video_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)
    slice_name = f"{prefix}_{start:.2f}_{end:.2f}.wav"
    slice_path = previews_dir / slice_name
    if not slice_path.exists():
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(audio_path),
                "-ss",
                str(start),
                "-to",
                str(end),
                "-ar",
                "48000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(slice_path),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr or "ffmpeg slice failed")
    return slice_path


async def serve_slice(request: Request) -> FileResponse | JSONResponse:
    try:
        video_id = validate_source_id(request.path_params["video_id"])
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    source = request.query_params.get("source", "vocals")
    if source not in ("vocals", "original"):
        source = "vocals"
    try:
        start = float(request.query_params["start"])
        end = float(request.query_params["end"])
    except (KeyError, ValueError):
        return JSONResponse({"error": "Valid 'start' and 'end' query params required."}, status_code=400)

    if end <= start:
        return JSONResponse({"error": "'end' must be greater than 'start'."}, status_code=400)

    try:
        slice_path = await anyio.to_thread.run_sync(_ensure_slice, video_id, start, end, source)
    except FileNotFoundError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)

    return FileResponse(str(slice_path), media_type="audio/wav", filename=slice_path.name)


async def recluster(request: Request) -> JSONResponse:
    try:
        video_id = validate_source_id(request.path_params["video_id"])
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    try:
        body: dict[str, Any] = await request.json()
        threshold = float(body["similarity_threshold"])
    except Exception:
        return JSONResponse({"error": "Valid numeric 'similarity_threshold' required."}, status_code=400)

    meta_path = CACHE_DIR / video_id / "metadata.json"
    if not meta_path.exists():
        return JSONResponse({"error": f"Video '{video_id}' is not cached yet."}, status_code=404)

    try:
        scan = await anyio.to_thread.run_sync(recluster_video, video_id, threshold, CACHE_DIR)
    except FileNotFoundError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return JSONResponse({"metadata": metadata, "scan": scan})


async def merge_clusters(request: Request) -> JSONResponse:
    try:
        video_id = validate_source_id(request.path_params["video_id"])
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    try:
        body: dict[str, Any] = await request.json()
        source_id = int(body["source_cluster_id"])
        target_id = int(body["target_cluster_id"])
    except Exception:
        return JSONResponse(
            {"error": "Valid integer 'source_cluster_id' and 'target_cluster_id' required."},
            status_code=400,
        )

    meta_path = CACHE_DIR / video_id / "metadata.json"
    if not meta_path.exists():
        return JSONResponse({"error": f"Video '{video_id}' is not cached yet."}, status_code=404)

    try:
        scan = await anyio.to_thread.run_sync(
            merge_character_clusters, video_id, source_id, target_id, CACHE_DIR
        )
    except FileNotFoundError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return JSONResponse({"metadata": metadata, "scan": scan})


async def export_samples(request: Request) -> JSONResponse:
    try:
        video_id = validate_source_id(request.path_params["video_id"])
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    try:
        body: dict[str, Any] = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    selections = body.get("selections")
    if not isinstance(selections, list) or not selections:
        return JSONResponse({"error": "Field 'selections' must be a non-empty list."}, status_code=400)

    try:
        exported = await anyio.to_thread.run_sync(
            extract_and_clean_samples, video_id, selections, CACHE_DIR
        )
    except FileNotFoundError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)

    return JSONResponse({
        "video_id": video_id,
        "cache_folder": str(CACHE_DIR / video_id),
        "exported_count": len(exported),
        "files": exported,
    })


async def serve_exported_file(request: Request) -> FileResponse | JSONResponse:
    try:
        video_id = validate_source_id(request.path_params["video_id"])
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    character = sanitize_name(request.path_params["character"])
    filename = Path(request.path_params["filename"]).name
    path = CACHE_DIR / video_id / character / filename
    if not path.exists():
        return JSONResponse({"error": "Exported audio file not found."}, status_code=404)
    return FileResponse(str(path), media_type="audio/wav", filename=filename)


routes = [
    Route("/api/health", health, methods=["GET"]),
    Route("/api/cache", get_cache, methods=["GET"]),
    Route("/api/videos/process", process_video, methods=["POST"]),
    Route("/api/videos/upload", upload_audio, methods=["POST"]),
    Route("/api/jobs/{job_id}", get_job, methods=["GET"]),
    Route("/api/videos/{video_id}", get_video, methods=["GET"]),
    Route("/api/videos/{video_id}/recluster", recluster, methods=["POST"]),
    Route("/api/videos/{video_id}/merge", merge_clusters, methods=["POST"]),
    Route("/api/videos/{video_id}/preview/{filename}", serve_preview, methods=["GET"]),
    Route("/api/videos/{video_id}/slice", serve_slice, methods=["GET"]),
    Route("/api/videos/{video_id}/export", export_samples, methods=["POST"]),
    Route("/api/videos/{video_id}/files/{character}/{filename}", serve_exported_file, methods=["GET"]),
]

app = Starlette(
    routes=routes,
    middleware=[
        Middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )
    ],
)


if __name__ == "__main__":
    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, reload=True)
