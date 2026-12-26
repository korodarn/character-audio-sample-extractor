from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.io import wavfile
from scipy.spatial.distance import pdist

from backend import ml_audio
from backend.config import CACHE_DIR, extract_video_id, format_timecode, sanitize_name

ProgressCallback = Callable[[str, str], None]

SIMILARITY_PRESETS: dict[str, dict[str, float]] = {
    "wespeaker": {"loose": 0.40, "balanced": 0.48, "strict": 0.56},
    "wavlm": {"loose": 0.78, "balanced": 0.83, "strict": 0.88},
    "dsp": {"loose": 0.75, "balanced": 0.85, "strict": 0.92},
}

SLIDER_BOUNDS: dict[str, tuple[float, float]] = {
    "wespeaker": (0.25, 0.75),
    "wavlm": (0.70, 0.92),
    "dsp": (0.60, 0.95),
}

WESPEAKER_OVERLAP_CONSISTENCY_THRESHOLD = 0.22


def _run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        stdout = (proc.stdout or "").strip()
        raise RuntimeError(f"Command failed ({' '.join(cmd[:3])}): {stderr or stdout}")
    return proc


def get_audio_duration(wav_path: Path) -> float:
    """Read WAV duration using scipy without loading the full file into memory if possible."""
    sr, data = wavfile.read(str(wav_path), mmap=True)
    return float(len(data)) / float(sr)


def download_youtube_audio(url: str, cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    """Download audio-only from YouTube via yt-dlp and cache under cache/<video_id>/."""
    video_id = extract_video_id(url)
    video_dir = cache_dir / video_id
    video_dir.mkdir(parents=True, exist_ok=True)

    initial_audio = video_dir / "initial_audio.wav"
    metadata_path = video_dir / "metadata.json"

    if initial_audio.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["cached"] = True
        return metadata

    # Download best audio-only stream and metadata via yt-dlp
    source_template = str(video_dir / "source.%(ext)s")
    yt_cmd = [
        "yt-dlp",
        "--no-playlist",
        "-f",
        "bestaudio/best",
        "--write-info-json",
        "-o",
        source_template,
        url,
    ]
    _run_cmd(yt_cmd)

    # Locate downloaded source audio & info json
    info_files = sorted(video_dir.glob("source*.info.json"))
    raw_info: dict[str, Any] = {}
    if info_files:
        raw_info = json.loads(info_files[0].read_text(encoding="utf-8"))

    audio_candidates = [
        p
        for p in sorted(video_dir.glob("source.*"))
        if not p.name.endswith(".info.json") and not p.name.endswith(".part")
    ]
    if not audio_candidates:
        raise RuntimeError("yt-dlp completed but no source audio file was found.")

    source_audio = audio_candidates[0]

    # Convert to 48kHz 16-bit PCM WAV as initial_audio.wav
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(source_audio),
        "-vn",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-c:a",
        "pcm_s16le",
        str(initial_audio),
    ]
    _run_cmd(ffmpeg_cmd)

    duration = get_audio_duration(initial_audio)
    metadata = {
        "video_id": video_id,
        "source_type": "youtube",
        "title": raw_info.get("title") or video_id,
        "uploader": raw_info.get("uploader") or raw_info.get("channel") or "Unknown",
        "duration": round(duration, 2),
        "webpage_url": raw_info.get("webpage_url") or url,
        "source_file": source_audio.name,
        "initial_audio": initial_audio.name,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "cached": False,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def ingest_local_audio(
    temp_file: Path,
    original_filename: str,
    source_id: str,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, Any]:
    """Convert an uploaded local audio file to 48kHz stereo WAV and cache under cache/<source_id>/."""
    video_dir = cache_dir / source_id
    video_dir.mkdir(parents=True, exist_ok=True)

    initial_audio = video_dir / "initial_audio.wav"
    metadata_path = video_dir / "metadata.json"

    try:
        if initial_audio.exists() and metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["cached"] = True
            return metadata

        ext = Path(original_filename).suffix.lower() or ".wav"
        source_audio = video_dir / f"source{ext}"
        shutil.move(str(temp_file), str(source_audio))

        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(source_audio),
            "-vn",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(initial_audio),
        ]
        _run_cmd(ffmpeg_cmd)

        duration = get_audio_duration(initial_audio)
        metadata = {
            "video_id": source_id,
            "source_type": "local",
            "title": Path(original_filename).name,
            "uploader": "Local Upload",
            "duration": round(duration, 2),
            "webpage_url": "",
            "source_file": source_audio.name,
            "initial_audio": initial_audio.name,
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
            "cached": False,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return metadata
    finally:
        temp_file.unlink(missing_ok=True)


def _load_mono_16k(wav_path: Path) -> tuple[int, np.ndarray]:
    """Load WAV as 16kHz mono float32 in [-1, 1] using ffmpeg pipe."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(wav_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed to decode {wav_path}: {proc.stderr.decode(errors='ignore')}")
    samples = np.frombuffer(proc.stdout, dtype=np.float32)
    return 16000, samples


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return arr / norms


def _detect_speech_segments(samples: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """DSP fallback speech detector using frame energy, returning (start, end) in seconds."""
    frame_len = int(0.03 * sr)  # 30ms
    hop_len = int(0.01 * sr)    # 10ms
    if len(samples) < frame_len:
        return []

    n_frames = 1 + (len(samples) - frame_len) // hop_len
    frames = np.lib.stride_tricks.as_strided(
        samples,
        shape=(n_frames, frame_len),
        strides=(samples.strides[0] * hop_len, samples.strides[0]),
    )

    # RMS energy per frame
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms + 1e-9)

    # Adaptive threshold: noise floor + 7.5 dB, clamped to reasonable bounds
    noise_floor = float(np.percentile(db, 20))
    peak_level = float(np.percentile(db, 95))
    if peak_level - noise_floor < 4.0:
        threshold = float(np.percentile(db, 40))
    else:
        threshold = max(noise_floor + 7.5, peak_level - 26.0)

    active = db >= threshold

    # Smooth natural pauses within a spoken line (< 0.55s = 55 frames)
    max_gap_frames = 55
    i = 0
    while i < len(active):
        if not active[i]:
            j = i
            while j < len(active) and not active[j]:
                j += 1
            if i > 0 and j < len(active) and (j - i) <= max_gap_frames:
                active[i:j] = True
            i = j
        else:
            i += 1

    # Extract whole lines of spoken dialogue (skip tiny < 1.6s fragments, no artificial max split)
    final_intervals: list[tuple[float, float]] = []
    in_seg = False
    start_idx = 0
    for idx, val in enumerate(active):
        if val and not in_seg:
            in_seg = True
            start_idx = idx
        elif not val and in_seg:
            in_seg = False
            s_t = (start_idx * hop_len) / sr
            e_t = (idx * hop_len + frame_len) / sr
            if e_t - s_t >= 1.6:
                final_intervals.append((round(s_t, 2), round(e_t, 2)))
    if in_seg:
        s_t = (start_idx * hop_len) / sr
        e_t = len(samples) / sr
        if e_t - s_t >= 1.6:
            final_intervals.append((round(s_t, 2), round(e_t, 2)))

    return final_intervals


def _is_clean_single_speaker(seg: np.ndarray, sr: int) -> bool:
    """DSP fallback filter: True if segment looks like clean single-speaker dialogue."""
    if len(seg) < int(1.0 * sr):
        return False

    frame_len = int(0.025 * sr)
    hop_len = int(0.015 * sr)
    min_lag = int(sr / 400.0)
    max_lag = int(sr / 75.0)
    voiced_count = 0
    total_frames = 0

    for start in range(0, len(seg) - frame_len, hop_len):
        f = seg[start : start + frame_len]
        energy = float(np.sum(f ** 2))
        if energy < 1e-6:
            continue
        total_frames += 1
        ac = np.correlate(f, f, mode="full")[frame_len - 1 :]
        if max_lag < len(ac) and ac[0] > 0:
            peak = float(np.max(ac[min_lag:max_lag]))
            if peak > 0.25 * float(ac[0]):
                voiced_count += 1

    if total_frames == 0 or (voiced_count / total_frames) < 0.15:
        return False

    win_len = int(1.0 * sr)
    step = int(0.6 * sr)
    if len(seg) >= int(2.6 * sr):
        sub_vecs: list[np.ndarray] = []
        for pos in range(0, len(seg) - win_len + 1, step):
            sub = seg[pos : pos + win_len]
            if float(np.sqrt(np.mean(sub ** 2))) < 1e-4:
                continue
            vec = _extract_speaker_features(sub, sr)[:16]
            norm = float(np.linalg.norm(vec))
            if norm > 1e-6:
                sub_vecs.append(vec / norm)

        if len(sub_vecs) >= 3:
            sims = [
                float(np.dot(sub_vecs[a], sub_vecs[b]))
                for a in range(len(sub_vecs))
                for b in range(a + 1, len(sub_vecs))
            ]
            if float(np.percentile(sims, 20)) < 0.55:
                return False

    return True


def _extract_speaker_features(seg: np.ndarray, sr: int) -> np.ndarray:
    """DSP fallback acoustic speaker feature vector (log-spectral bands, pitch F0, centroid)."""
    frame_len = int(0.025 * sr)
    hop_len = int(0.010 * sr)
    if len(seg) < frame_len:
        return np.zeros(20, dtype=np.float32)

    window = np.hanning(frame_len).astype(np.float32)
    n_frames = 1 + (len(seg) - frame_len) // hop_len
    frames = np.lib.stride_tricks.as_strided(
        seg,
        shape=(n_frames, frame_len),
        strides=(seg.strides[0] * hop_len, seg.strides[0]),
    )
    windowed = frames * window
    spec = np.abs(np.fft.rfft(windowed, axis=1)) + 1e-9
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)

    edges = np.geomspace(80.0, 7500.0, 17)
    band_energies = np.zeros((n_frames, 16), dtype=np.float32)
    for b in range(16):
        mask = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if np.any(mask):
            band_energies[:, b] = np.log10(np.mean(spec[:, mask] ** 2, axis=1) + 1e-9)

    band_norm = band_energies - np.mean(band_energies, axis=1, keepdims=True)
    band_mean = np.mean(band_norm, axis=0)

    centroid = np.sum(spec * freqs[None, :], axis=1) / (np.sum(spec, axis=1) + 1e-9)
    centroid_mean = float(np.mean(centroid)) / 1000.0
    centroid_std = float(np.std(centroid)) / 1000.0

    min_lag = int(sr / 400.0)
    max_lag = int(sr / 80.0)
    pitches = []
    for f in windowed[::3]:
        energy = np.sum(f ** 2)
        if energy < 1e-5:
            continue
        ac = np.correlate(f, f, mode="full")[len(f) - 1 :]
        if max_lag < len(ac):
            ac_slice = ac[min_lag:max_lag]
            best_lag = min_lag + int(np.argmax(ac_slice))
            if ac[best_lag] > 0.25 * ac[0]:
                pitches.append(sr / float(best_lag))

    f0_med = float(np.median(pitches)) / 200.0 if pitches else 0.75
    f0_iqr = float(np.percentile(pitches, 75) - np.percentile(pitches, 25)) / 100.0 if len(pitches) >= 4 else 0.1

    return np.concatenate([band_mean, np.array([centroid_mean, centroid_std, f0_med, f0_iqr], dtype=np.float32)])


def _weighted_centroid(embs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    w = np.maximum(weights, 0.1).astype(np.float32)
    vec = np.sum(embs * w[:, None], axis=0, keepdims=True)
    return _l2_normalize_rows(vec)[0]


def _cluster_average_cosine(embs: np.ndarray, similarity_threshold: float) -> list[int]:
    n = len(embs)
    if n == 0:
        return []
    if n == 1:
        return [1]
    dists = np.clip(pdist(embs, metric="cosine"), 0.0, 2.0)
    dists = np.nan_to_num(dists, nan=1.0)
    Z = linkage(dists, method="average")
    dist_thresh = max(0.01, 1.0 - similarity_threshold)
    return [int(x) for x in fcluster(Z, t=dist_thresh, criterion="distance")]


def cluster_speaker_embeddings(
    embeddings: np.ndarray,
    durations: list[float],
    similarity_threshold: float,
) -> list[int]:
    """Cluster L2-normalized speaker embeddings using core-then-assign cosine clustering.

    Avoids per-video z-scoring and percentile distance cuts so single-speaker videos
    naturally collapse to 1 cluster while distinct voices remain separated.
    """
    n = len(embeddings)
    if n == 0:
        return []
    if n == 1:
        return [1]

    embs = _l2_normalize_rows(embeddings)
    durs = np.asarray(durations, dtype=np.float32)
    sim_t = float(np.clip(similarity_threshold, 0.1, 0.99))

    # Pass 1: Cluster reliable core segments (duration >= 2.5s)
    core_idx = [i for i, d in enumerate(durs) if d >= 2.5]
    if len(core_idx) < 2:
        core_idx = list(range(n))
    core_set = set(core_idx)
    short_idx = [i for i in range(n) if i not in core_set]

    core_embs = embs[core_idx]
    core_raw_labels = _cluster_average_cosine(core_embs, sim_t)

    labels = np.zeros(n, dtype=np.int32)
    for pos, orig_i in enumerate(core_idx):
        labels[orig_i] = core_raw_labels[pos]

    # Pass 2: Iterative duration-weighted centroid merge
    merge_thresh = sim_t - 0.02
    while True:
        unique_ids = sorted(int(c) for c in set(labels[core_idx]))
        if len(unique_ids) <= 1:
            break
        centroids = {
            cid: _weighted_centroid(embs[labels == cid], durs[labels == cid])
            for cid in unique_ids
        }
        best_sim = -1.0
        best_pair: tuple[int, int] | None = None
        for a_i in range(len(unique_ids)):
            for b_i in range(a_i + 1, len(unique_ids)):
                ca, cb = unique_ids[a_i], unique_ids[b_i]
                sim = float(np.dot(centroids[ca], centroids[cb]))
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (ca, cb)
        if best_pair is None or best_sim < merge_thresh:
            break
        ca, cb = best_pair
        labels[labels == cb] = ca

    # Pass 3: Assign short segments (< 2.5s) to closest core centroid if similar enough
    if short_idx:
        core_ids = sorted(int(c) for c in set(labels[core_idx]))
        centroids = {
            cid: _weighted_centroid(embs[labels == cid], durs[labels == cid])
            for cid in core_ids
        }
        assign_thresh = sim_t - 0.08
        unassigned: list[int] = []
        for idx in short_idx:
            best_cid = -1
            best_sim = -1.0
            for cid, cent in centroids.items():
                sim = float(np.dot(embs[idx], cent))
                if sim > best_sim:
                    best_sim = sim
                    best_cid = cid
            if best_sim >= assign_thresh and best_cid >= 0:
                labels[idx] = best_cid
            else:
                unassigned.append(idx)

        if unassigned:
            next_id = int(np.max(labels)) + 1
            sub_labels = _cluster_average_cosine(embs[unassigned], sim_t)
            for pos, idx in enumerate(unassigned):
                labels[idx] = next_id + sub_labels[pos]

    # Pass 4: Absorb tiny outlier clusters (<= 2 segs) into similar larger clusters (>= 3 segs)
    absorb_thresh = sim_t - 0.05
    while True:
        unique_ids = sorted(int(c) for c in set(labels))
        counts = {cid: int(np.sum(labels == cid)) for cid in unique_ids}
        large_ids = [cid for cid in unique_ids if counts[cid] >= 3]
        small_ids = [cid for cid in unique_ids if counts[cid] <= 2]
        if not large_ids or not small_ids:
            break

        centroids = {
            cid: _weighted_centroid(embs[labels == cid], durs[labels == cid])
            for cid in unique_ids
        }
        merged_any = False
        for scid in small_ids:
            best_lcid = -1
            best_sim = -1.0
            for lcid in large_ids:
                sim = float(np.dot(centroids[scid], centroids[lcid]))
                if sim > best_sim:
                    best_sim = sim
                    best_lcid = lcid
            if best_sim >= absorb_thresh and best_lcid >= 0:
                labels[labels == scid] = best_lcid
                merged_any = True
        if not merged_any:
            break

    # Relabel final clusters 1..K ordered by total speech duration descending
    unique_ids = sorted(int(c) for c in set(labels))
    unique_ids.sort(key=lambda cid: float(np.sum(durs[labels == cid])), reverse=True)
    mapping = {cid: rank for rank, cid in enumerate(unique_ids, start=1)}
    return [mapping[int(lbl)] for lbl in labels]


def _clear_character_previews(previews_dir: Path) -> None:
    if not previews_dir.exists():
        return
    for old in previews_dir.glob("character_*_10s.wav"):
        old.unlink(missing_ok=True)


def _build_10s_sample(
    audio_source: Path,
    cluster_segments: list[dict[str, Any]],
    out_path: Path,
) -> float:
    """Create an up-to-10-second representative sample WAV for a detected character cluster."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ranked = sorted(cluster_segments, key=lambda s: s["duration"], reverse=True)

    chosen: list[tuple[float, float]] = []
    total = 0.0
    for seg in ranked:
        if total >= 10.0:
            break
        remaining = 10.0 - total
        seg_dur = seg["end"] - seg["start"]
        take_dur = min(seg_dur, remaining)
        if take_dur >= 0.8:
            chosen.append((seg["start"], round(seg["start"] + take_dur, 2)))
            total += take_dur

    if not chosen:
        chosen = [(ranked[0]["start"], min(ranked[0]["end"], ranked[0]["start"] + 10.0))]

    if len(chosen) == 1:
        s, e = chosen[0]
        _run_cmd([
            "ffmpeg", "-y", "-i", str(audio_source),
            "-ss", str(s), "-to", str(e),
            "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le",
            str(out_path),
        ])
    else:
        filter_parts = []
        concat_inputs = []
        for idx, (s, e) in enumerate(chosen):
            filter_parts.append(f"[0:a]atrim=start={s}:end={e},asetpts=PTS-STARTPTS[a{idx}]")
            concat_inputs.append(f"[a{idx}]")
        filter_complex = ";".join(filter_parts) + f";{''.join(concat_inputs)}concat=n={len(chosen)}:v=0:a=1[out]"
        _run_cmd([
            "ffmpeg", "-y", "-i", str(audio_source),
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le",
            str(out_path),
        ])

    return round(sum(e - s for s, e in chosen), 2)


def _preview_source_audio(video_dir: Path, has_vocals: bool) -> Path:
    vocals_wav = video_dir / "vocals.wav"
    if has_vocals and vocals_wav.exists():
        return vocals_wav
    return video_dir / "initial_audio.wav"


def _build_scan_result_from_embeddings(
    video_id: str,
    video_dir: Path,
    starts: np.ndarray,
    ends: np.ndarray,
    embeddings: np.ndarray,
    backend_name: str,
    has_vocals: bool,
    similarity_threshold: float | None = None,
) -> dict[str, Any]:
    presets = SIMILARITY_PRESETS.get(backend_name, SIMILARITY_PRESETS["dsp"])
    slider_min, slider_max = SLIDER_BOUNDS.get(backend_name, (0.25, 0.75))
    if similarity_threshold is None:
        similarity_threshold = presets["balanced"]

    intervals = [(round(float(s), 2), round(float(e), 2)) for s, e in zip(starts, ends)]
    durations = [round(e - s, 2) for s, e in intervals]
    cluster_ids = cluster_speaker_embeddings(embeddings, durations, similarity_threshold)

    sections: list[dict[str, Any]] = []
    by_cluster: dict[int, list[dict[str, Any]]] = {}
    for idx, ((s, e), c_id) in enumerate(zip(intervals, cluster_ids), start=1):
        sec = {
            "section_id": f"sec_{idx:03d}",
            "cluster_id": c_id,
            "cluster_label": f"Character {c_id}",
            "start": s,
            "end": e,
            "duration": round(e - s, 2),
            "start_tc": format_timecode(s),
            "end_tc": format_timecode(e),
        }
        sections.append(sec)
        by_cluster.setdefault(c_id, []).append(sec)

    previews_dir = video_dir / "previews"
    _clear_character_previews(previews_dir)
    audio_source = _preview_source_audio(video_dir, has_vocals)

    characters: list[dict[str, Any]] = []
    for c_id in sorted(by_cluster.keys()):
        c_segs = by_cluster[c_id]
        sample_filename = f"character_{c_id}_10s.wav"
        sample_path = previews_dir / sample_filename
        sample_dur = _build_10s_sample(audio_source, c_segs, sample_path)
        characters.append({
            "cluster_id": c_id,
            "default_label": f"Character {c_id}",
            "segment_count": len(c_segs),
            "total_speech_seconds": round(sum(s["duration"] for s in c_segs), 2),
            "sample_duration": sample_dur,
            "sample_file": sample_filename,
            "sample_url": f"/api/videos/{video_id}/preview/{sample_filename}",
        })

    result = {
        "video_id": video_id,
        "embedding_backend": backend_name,
        "has_vocals": has_vocals,
        "similarity_threshold": round(float(similarity_threshold), 3),
        "similarity_presets": presets,
        "slider_min": slider_min,
        "slider_max": slider_max,
        "characters": characters,
        "sections": sections,
        "scanned_at": datetime.now(timezone.utc).isoformat(),
    }
    (video_dir / "scan_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def scan_audio_for_characters(
    video_id: str,
    cache_dir: Path = CACHE_DIR,
    force: bool = False,
    similarity_threshold: float | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Scan audio to isolate vocals, detect clean speech lines, embed voices, and cluster characters."""
    video_dir = cache_dir / video_id
    initial_audio = video_dir / "initial_audio.wav"
    if not initial_audio.exists():
        raise FileNotFoundError(f"Initial audio not found for video_id={video_id}")

    scan_path = video_dir / "scan_result.json"
    if scan_path.exists() and not force:
        return json.loads(scan_path.read_text(encoding="utf-8"))

    use_ml = ml_audio.ml_available()

    if use_ml:
        vocals_wav = video_dir / "vocals.wav"
        if progress_cb:
            progress_cb("separating", "Separating vocals from background music (Demucs)...")
        ml_audio.separate_vocals(initial_audio, vocals_wav, force=False)

        if progress_cb:
            progress_cb("vad", "Detecting clean speech lines (Silero VAD)...")
        raw_intervals = ml_audio.detect_speech_silero(vocals_wav)

        sr, samples = _load_mono_16k(vocals_wav)
        if not raw_intervals:
            total_dur = len(samples) / float(sr)
            raw_intervals = [(0.0, round(min(total_dur, 10.0), 2))]

        if progress_cb:
            progress_cb("embedding", "Extracting neural voice embeddings (WeSpeaker)...")
        all_embs, all_consistencies = ml_audio.extract_wespeaker_embeddings(samples, sr, raw_intervals)

        # Filter segments with clear multi-speaker overlap while never dropping everything
        keep_indices = [
            i
            for i, ((s, e), cons) in enumerate(zip(raw_intervals, all_consistencies))
            if not ((e - s) >= 3.2 and cons < WESPEAKER_OVERLAP_CONSISTENCY_THRESHOLD)
        ]
        if not keep_indices:
            keep_indices = list(range(len(raw_intervals)))

        intervals = [raw_intervals[i] for i in keep_indices]
        embeddings = all_embs[keep_indices]
        consistencies = np.array([all_consistencies[i] for i in keep_indices], dtype=np.float32)
        backend_name = "wespeaker"
        has_vocals = True
    else:
        if progress_cb:
            progress_cb("vad", "Detecting speech segments (DSP fallback)...")
        sr, samples = _load_mono_16k(initial_audio)
        raw_intervals = _detect_speech_segments(samples, sr)

        intervals = []
        for s, e in raw_intervals:
            s_idx = max(0, int(s * sr))
            e_idx = min(len(samples), int(e * sr))
            if _is_clean_single_speaker(samples[s_idx:e_idx], sr):
                intervals.append((s, e))

        if not intervals and raw_intervals:
            intervals = raw_intervals
        elif not intervals:
            total_dur = len(samples) / float(sr)
            intervals = [(0.0, round(min(total_dur, 10.0), 2))]

        if progress_cb:
            progress_cb("embedding", "Extracting acoustic speaker features (DSP fallback)...")
        feats = []
        for s, e in intervals:
            s_idx = max(0, int(s * sr))
            e_idx = min(len(samples), int(e * sr))
            feats.append(_extract_speaker_features(samples[s_idx:e_idx], sr))
        embeddings = _l2_normalize_rows(np.vstack(feats))
        consistencies = np.ones(len(intervals), dtype=np.float32)
        backend_name = "dsp"
        has_vocals = False

    starts = np.array([s for s, _ in intervals], dtype=np.float32)
    ends = np.array([e for _, e in intervals], dtype=np.float32)

    np.savez(
        str(video_dir / "embeddings.npz"),
        starts=starts,
        ends=ends,
        embeddings=embeddings,
        consistencies=consistencies,
        backend=np.array([backend_name]),
        has_vocals=np.array([has_vocals]),
    )

    if progress_cb:
        progress_cb("clustering", "Grouping segments into distinct characters...")

    return _build_scan_result_from_embeddings(
        video_id=video_id,
        video_dir=video_dir,
        starts=starts,
        ends=ends,
        embeddings=embeddings,
        backend_name=backend_name,
        has_vocals=has_vocals,
        similarity_threshold=similarity_threshold,
    )


def recluster_video(
    video_id: str,
    similarity_threshold: float,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, Any]:
    """Instantly re-cluster cached embeddings at a new similarity threshold."""
    video_dir = cache_dir / video_id
    emb_path = video_dir / "embeddings.npz"
    if not emb_path.exists():
        raise FileNotFoundError(
            f"Cached embeddings not found for video_id={video_id}. Run Force Rescan first."
        )

    data = np.load(str(emb_path), allow_pickle=False)
    starts = data["starts"]
    ends = data["ends"]
    embeddings = data["embeddings"]
    backend_name = str(data["backend"][0]) if "backend" in data else "dsp"
    has_vocals = bool(data["has_vocals"][0]) if "has_vocals" in data else (video_dir / "vocals.wav").exists()

    return _build_scan_result_from_embeddings(
        video_id=video_id,
        video_dir=video_dir,
        starts=starts,
        ends=ends,
        embeddings=embeddings,
        backend_name=backend_name,
        has_vocals=has_vocals,
        similarity_threshold=similarity_threshold,
    )


def merge_character_clusters(
    video_id: str,
    source_cluster_id: int,
    target_cluster_id: int,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, Any]:
    """Merge source_cluster_id into target_cluster_id, renumber clusters, and rebuild previews."""
    video_dir = cache_dir / video_id
    scan_path = video_dir / "scan_result.json"
    if not scan_path.exists():
        raise FileNotFoundError(f"Scan result not found for video_id={video_id}")

    if source_cluster_id == target_cluster_id:
        raise ValueError("Source and target cluster IDs must be different.")

    scan = json.loads(scan_path.read_text(encoding="utf-8"))
    sections: list[dict[str, Any]] = scan.get("sections", [])
    existing_ids = {int(sec["cluster_id"]) for sec in sections}
    if source_cluster_id not in existing_ids:
        raise ValueError(f"Cluster {source_cluster_id} does not exist.")
    if target_cluster_id not in existing_ids:
        raise ValueError(f"Cluster {target_cluster_id} does not exist.")

    # Reassign sections from source to target
    durations_by_cid: dict[int, float] = {}
    for sec in sections:
        cid = int(sec["cluster_id"])
        if cid == source_cluster_id:
            cid = target_cluster_id
        sec["cluster_id"] = cid
        durations_by_cid[cid] = durations_by_cid.get(cid, 0.0) + float(sec["duration"])

    # Renumber clusters 1..K ordered by total speech duration descending
    ordered_cids = sorted(durations_by_cid.keys(), key=lambda c: durations_by_cid[c], reverse=True)
    mapping = {old_cid: new_cid for new_cid, old_cid in enumerate(ordered_cids, start=1)}

    by_cluster: dict[int, list[dict[str, Any]]] = {}
    for sec in sections:
        new_cid = mapping[int(sec["cluster_id"])]
        sec["cluster_id"] = new_cid
        sec["cluster_label"] = f"Character {new_cid}"
        by_cluster.setdefault(new_cid, []).append(sec)

    has_vocals = bool(scan.get("has_vocals", False))
    previews_dir = video_dir / "previews"
    _clear_character_previews(previews_dir)
    audio_source = _preview_source_audio(video_dir, has_vocals)

    characters: list[dict[str, Any]] = []
    for c_id in sorted(by_cluster.keys()):
        c_segs = by_cluster[c_id]
        sample_filename = f"character_{c_id}_10s.wav"
        sample_path = previews_dir / sample_filename
        sample_dur = _build_10s_sample(audio_source, c_segs, sample_path)
        characters.append({
            "cluster_id": c_id,
            "default_label": f"Character {c_id}",
            "segment_count": len(c_segs),
            "total_speech_seconds": round(sum(s["duration"] for s in c_segs), 2),
            "sample_duration": sample_dur,
            "sample_file": sample_filename,
            "sample_url": f"/api/videos/{video_id}/preview/{sample_filename}",
        })

    scan["characters"] = characters
    scan["sections"] = sections
    scan["scanned_at"] = datetime.now(timezone.utc).isoformat()
    scan_path.write_text(json.dumps(scan, indent=2), encoding="utf-8")
    return scan


def extract_and_clean_samples(
    video_id: str,
    selections: list[dict[str, Any]],
    cache_dir: Path = CACHE_DIR,
) -> list[dict[str, Any]]:
    """Extract labeled sections, clean background audio/music, and save to cache/<video_id>/<character>/<segment>.wav."""
    video_dir = cache_dir / video_id
    vocals_wav = video_dir / "vocals.wav"
    initial_audio = video_dir / "initial_audio.wav"
    if not initial_audio.exists() and not vocals_wav.exists():
        raise FileNotFoundError(f"Initial audio not found for video_id={video_id}")

    using_vocals = vocals_wav.exists()
    source_wav = vocals_wav if using_vocals else initial_audio

    if using_vocals:
        # Lighter mastering chain when Demucs has already stripped background music/SFX
        af_chain = ",".join([
            "pan=mono|c0=0.5*c0+0.5*c1",
            "highpass=f=85",
            "afftdn=nf=-30:tn=1",
            "loudnorm=I=-16:TP=-1.5:LRA=11",
        ])
    else:
        af_chain = ",".join([
            "pan=mono|c0=0.5*c0+0.5*c1",
            "highpass=f=85",
            "lowpass=f=11000",
            "afftdn=nf=-25:tn=1",
            "acompressor=threshold=-20dB:ratio=3:attack=5:release=50",
            "loudnorm=I=-16:TP=-1.5:LRA=11",
        ])

    exported: list[dict[str, Any]] = []
    for idx, item in enumerate(selections, start=1):
        char_raw = (item.get("character_name") or "").strip()
        if not char_raw:
            continue

        seg_raw = (item.get("segment_name") or "").strip() or f"segment_{idx:03d}"
        start = float(item["start"])
        end = float(item["end"])
        if end <= start:
            continue

        safe_char = sanitize_name(char_raw, fallback="character")
        safe_seg = sanitize_name(seg_raw, fallback=f"segment_{idx:03d}")

        char_dir = video_dir / safe_char
        char_dir.mkdir(parents=True, exist_ok=True)
        out_path = char_dir / f"{safe_seg}.wav"

        _run_cmd([
            "ffmpeg",
            "-y",
            "-i",
            str(source_wav),
            "-ss",
            str(start),
            "-to",
            str(end),
            "-af",
            af_chain,
            "-ar",
            "48000",
            "-c:a",
            "pcm_s16le",
            str(out_path),
        ])

        dur = get_audio_duration(out_path)
        exported.append({
            "character_name": safe_char,
            "segment_name": safe_seg,
            "filename": out_path.name,
            "relative_path": f"{video_id}/{safe_char}/{out_path.name}",
            "absolute_path": str(out_path),
            "url": f"/api/videos/{video_id}/files/{safe_char}/{out_path.name}",
            "duration": round(dur, 2),
            "size_bytes": out_path.stat().st_size,
        })

    return exported


def list_cached_videos(cache_dir: Path = CACHE_DIR) -> list[dict[str, Any]]:
    """List all cached video_id folders and their extracted character subfolders."""
    if not cache_dir.exists():
        return []

    videos: list[dict[str, Any]] = []
    for entry in sorted(cache_dir.iterdir()):
        if not entry.is_dir():
            continue
        meta_path = entry / "metadata.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        characters: dict[str, list[dict[str, Any]]] = {}
        for sub in sorted(entry.iterdir()):
            if not sub.is_dir() or sub.name == "previews":
                continue
            wavs = []
            for wav in sorted(sub.glob("*.wav")):
                wavs.append({
                    "filename": wav.name,
                    "url": f"/api/videos/{entry.name}/files/{sub.name}/{wav.name}",
                    "size_bytes": wav.stat().st_size,
                })
            if wavs:
                characters[sub.name] = wavs
        meta["extracted_characters"] = characters
        videos.append(meta)

    return videos
