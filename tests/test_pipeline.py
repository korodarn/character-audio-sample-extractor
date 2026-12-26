from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile
from starlette.testclient import TestClient

import backend.app as app_module
import backend.audio_pipeline as pipeline
from backend.config import (
    extract_video_id,
    make_local_source_id,
    sanitize_name,
    validate_source_id,
)


def _make_synthetic_dialogue(wav_path: Path) -> None:
    """Create a 48kHz stereo WAV with two distinct voice-like tones separated by silence."""
    sr = 48000
    t_seg = np.linspace(0, 2.5, int(sr * 2.5), endpoint=False)
    t_sil = np.zeros(int(sr * 0.8), dtype=np.float32)

    # Speaker A: lower fundamental (~130 Hz + harmonics)
    spk_a = (
        0.35 * np.sin(2 * np.pi * 130 * t_seg)
        + 0.20 * np.sin(2 * np.pi * 260 * t_seg)
        + 0.10 * np.sin(2 * np.pi * 390 * t_seg)
    )
    # Speaker B: higher fundamental (~280 Hz + higher formants)
    spk_b = (
        0.35 * np.sin(2 * np.pi * 280 * t_seg)
        + 0.20 * np.sin(2 * np.pi * 560 * t_seg)
        + 0.15 * np.sin(2 * np.pi * 1400 * t_seg)
    )

    mono = np.concatenate([t_sil, spk_a, t_sil, spk_b, t_sil, spk_a, t_sil]).astype(np.float32)
    rng = np.random.default_rng(42)
    noise = 0.005 * rng.standard_normal(len(mono)).astype(np.float32)
    stereo = np.stack([mono + noise, mono - noise], axis=1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(wav_path), sr, pcm)


def test_extract_video_id_and_sanitize() -> None:
    assert extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("https://youtu.be/dQw4w9WgXcQ?t=12") == "dQw4w9WgXcQ"
    assert extract_video_id("https://youtube.com/shorts/abcDEF12345") == "abcDEF12345"
    assert extract_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    assert sanitize_name("Alice / Bob: 01") == "Alice_Bob_01"
    assert sanitize_name("   ", fallback="default") == "default"


def test_scan_and_export_cache_layout(tmp_path: Path, monkeypatch) -> None:
    video_id = "testVid1234"
    video_dir = tmp_path / video_id
    initial_audio = video_dir / "initial_audio.wav"
    _make_synthetic_dialogue(initial_audio)

    metadata = {
        "video_id": video_id,
        "title": "Synthetic Dialogue",
        "uploader": "Tester",
        "duration": 10.7,
        "webpage_url": f"https://www.youtube.com/watch?v={video_id}",
        "source_file": "source.webm",
        "initial_audio": "initial_audio.wav",
        "downloaded_at": "2026-12-25T00:00:00Z",
        "cached": False,
    }
    (video_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    scan = pipeline.scan_audio_for_characters(video_id, cache_dir=tmp_path)
    assert scan["video_id"] == video_id
    assert len(scan["characters"]) >= 1
    assert len(scan["sections"]) >= 2

    for char in scan["characters"]:
        preview_file = video_dir / "previews" / char["sample_file"]
        assert preview_file.exists()
        assert char["sample_duration"] > 0

    # Export only the first labeled section, leave others unlabeled
    first = scan["sections"][0]
    exported = pipeline.extract_and_clean_samples(
        video_id,
        [
            {
                "section_id": first["section_id"],
                "start": first["start"],
                "end": first["end"],
                "character_name": "Hero Alice",
                "segment_name": "opening line",
            },
            {
                "section_id": "ignored",
                "start": 0.0,
                "end": 1.0,
                "character_name": "",
                "segment_name": "should_skip",
            },
        ],
        cache_dir=tmp_path,
    )

    assert len(exported) == 1
    out_wav = video_dir / "Hero_Alice" / "opening_line.wav"
    assert out_wav.exists()
    sr, data = wavfile.read(str(out_wav))
    assert sr == 48000
    assert len(data) > 0

    # Verify API endpoints with TestClient
    monkeypatch.setattr(app_module, "CACHE_DIR", tmp_path)
    client = TestClient(app_module.app)

    res = client.get(f"/api/videos/{video_id}")
    assert res.status_code == 200
    assert res.json()["metadata"]["video_id"] == video_id

    file_res = client.get(f"/api/videos/{video_id}/files/Hero_Alice/opening_line.wav")
    assert file_res.status_code == 200
    assert len(file_res.content) > 44


def test_cluster_single_speaker_and_two_speakers() -> None:
    rng = np.random.default_rng(123)
    base_a = rng.standard_normal(512).astype(np.float32)
    base_a /= np.linalg.norm(base_a)

    # 50 noisy samples from one speaker -> must collapse to 1 cluster (regression for 53-cluster bug)
    single_embs = base_a[None, :] + 0.015 * rng.standard_normal((50, 512)).astype(np.float32)
    single_labels = pipeline.cluster_speaker_embeddings(
        single_embs, durations=[4.0] * 50, similarity_threshold=0.83
    )
    assert len(set(single_labels)) == 1

    # Two distinct speakers -> must split into 2 clusters
    base_b = rng.standard_normal(512).astype(np.float32)
    base_b -= np.dot(base_b, base_a) * base_a
    base_b /= np.linalg.norm(base_b)

    embs_a = base_a[None, :] + 0.01 * rng.standard_normal((6, 512)).astype(np.float32)
    embs_b = base_b[None, :] + 0.01 * rng.standard_normal((5, 512)).astype(np.float32)
    both_embs = np.vstack([embs_a, embs_b])
    both_labels = pipeline.cluster_speaker_embeddings(
        both_embs, durations=[4.0] * 11, similarity_threshold=0.83
    )
    assert len(set(both_labels)) == 2
    assert len(set(both_labels[:6])) == 1
    assert len(set(both_labels[6:])) == 1
    assert both_labels[0] != both_labels[6]


def test_recluster_and_merge_endpoints(tmp_path: Path, monkeypatch) -> None:
    video_id = "testRecl123"
    video_dir = tmp_path / video_id
    initial_audio = video_dir / "initial_audio.wav"
    _make_synthetic_dialogue(initial_audio)

    metadata = {
        "video_id": video_id,
        "title": "Recluster Merge Test",
        "uploader": "Tester",
        "duration": 10.7,
        "webpage_url": f"https://www.youtube.com/watch?v={video_id}",
        "source_file": "source.webm",
        "initial_audio": "initial_audio.wav",
        "downloaded_at": "2026-12-25T00:00:00Z",
        "cached": False,
    }
    (video_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    # Build deterministic embeddings representing two distinct voices across 4 segments
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    np.savez(
        str(video_dir / "embeddings.npz"),
        starts=np.array([0.8, 3.6, 6.4, 8.8], dtype=np.float32),
        ends=np.array([2.8, 5.6, 8.4, 10.3], dtype=np.float32),
        embeddings=np.vstack([v1, v2, v1, v2]),
        consistencies=np.ones(4, dtype=np.float32),
        backend=np.array(["wavlm"]),
        has_vocals=np.array([False]),
    )

    monkeypatch.setattr(app_module, "CACHE_DIR", tmp_path)
    client = TestClient(app_module.app)

    res = client.post(f"/api/videos/{video_id}/recluster", json={"similarity_threshold": 0.85})
    assert res.status_code == 200
    data = res.json()
    assert len(data["scan"]["characters"]) == 2
    assert len(data["scan"]["sections"]) == 4

    merge_res = client.post(
        f"/api/videos/{video_id}/merge",
        json={"source_cluster_id": 2, "target_cluster_id": 1},
    )
    assert merge_res.status_code == 200
    merged = merge_res.json()
    assert len(merged["scan"]["characters"]) == 1
    assert merged["scan"]["characters"][0]["segment_count"] == 4


def test_validate_source_id_and_make_local_source_id() -> None:
    assert validate_source_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    local_id = make_local_source_id("My Voice Take 01.flac", "abcdef1234567890")
    assert local_id == "local_My_Voice_Take_01_abcdef12"
    assert validate_source_id(local_id) == local_id

    for bad in ("", "../evil", "a/b", "bad id!", ".hidden"):
        with pytest.raises(ValueError):
            validate_source_id(bad)


def _poll_job(client: TestClient, job_id: str, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200
        job = res.json()
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def test_upload_local_wav_and_flac(tmp_path: Path, monkeypatch) -> None:
    wav_path = tmp_path / "src.wav"
    flac_path = tmp_path / "src.flac"
    _make_synthetic_dialogue(wav_path)

    proc = subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path), str(flac_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(app_module, "CACHE_DIR", cache_dir)
    client = TestClient(app_module.app)

    # Unsupported extension rejected
    bad_ext = client.post("/api/videos/upload?filename=notes.txt", content=b"hello")
    assert bad_ext.status_code == 400

    # Empty upload rejected
    empty_res = client.post("/api/videos/upload?filename=empty.wav", content=b"")
    assert empty_res.status_code == 400

    # Valid FLAC upload
    flac_bytes = flac_path.read_bytes()
    upload_res = client.post(
        "/api/videos/upload?filename=my_voice_take.flac",
        content=flac_bytes,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert upload_res.status_code == 202
    job_id = upload_res.json()["job_id"]
    job = _poll_job(client, job_id)
    assert job["status"] == "completed", job.get("error")

    meta = job["result"]["metadata"]
    scan = job["result"]["scan"]
    source_id = meta["video_id"]
    assert meta["source_type"] == "local"
    assert meta["cached"] is False
    assert source_id.startswith("local_my_voice_take_")
    assert (cache_dir / source_id / "initial_audio.wav").exists()
    assert len(scan["sections"]) >= 1

    # _uploads dir must not show up in cache listing
    cache_res = client.get("/api/cache")
    assert cache_res.status_code == 200
    assert [v["video_id"] for v in cache_res.json()["videos"]] == [source_id]

    # GET video, recluster, and export all work for local source IDs
    get_res = client.get(f"/api/videos/{source_id}")
    assert get_res.status_code == 200
    assert get_res.json()["metadata"]["source_type"] == "local"

    recluster_res = client.post(
        f"/api/videos/{source_id}/recluster",
        json={"similarity_threshold": 0.85},
    )
    assert recluster_res.status_code == 200

    first = scan["sections"][0]
    export_res = client.post(
        f"/api/videos/{source_id}/export",
        json={
            "selections": [
                {
                    "section_id": first["section_id"],
                    "start": first["start"],
                    "end": first["end"],
                    "character_name": "Speaker One",
                    "segment_name": "flac_clip",
                }
            ]
        },
    )
    assert export_res.status_code == 200
    out_wav = cache_dir / source_id / "Speaker_One" / "flac_clip.wav"
    assert out_wav.exists()

    # Re-uploading identical FLAC hits the cache
    upload_again = client.post(
        "/api/videos/upload?filename=my_voice_take.flac",
        content=flac_bytes,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert upload_again.status_code == 202
    job_again = _poll_job(client, upload_again.json()["job_id"])
    assert job_again["status"] == "completed", job_again.get("error")
    assert job_again["result"]["metadata"]["cached"] is True
    assert job_again["result"]["metadata"]["video_id"] == source_id

    # WAV upload works too
    wav_bytes = wav_path.read_bytes()
    wav_upload = client.post(
        "/api/videos/upload?filename=take_two.wav",
        content=wav_bytes,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert wav_upload.status_code == 202
    wav_job = _poll_job(client, wav_upload.json()["job_id"])
    assert wav_job["status"] == "completed", wav_job.get("error")
    assert wav_job["result"]["metadata"]["source_type"] == "local"
    assert wav_job["result"]["metadata"]["video_id"].startswith("local_take_two_")

    # _uploads directory should have no leftover temp files
    uploads_dir = cache_dir / "_uploads"
    assert not list(uploads_dir.iterdir())
