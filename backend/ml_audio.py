from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np

_MODEL_LOCK = threading.Lock()
_DEMUCS_MODEL: Any = None
_SILERO_MODEL: Any = None
_WESPEAKER_SESSION: Any = None

WESPEAKER_REPO_ID = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
WESPEAKER_FILENAME = "voxceleb_resnet34_LM.onnx"


def ml_available() -> bool:
    """Return True if the GPU/CPU ML audio stack is enabled and importable."""
    if os.environ.get("EXTRACTOR_DISABLE_ML") == "1":
        return False
    try:
        import demucs.pretrained  # noqa: F401
        import huggingface_hub  # noqa: F401
        import onnxruntime  # noqa: F401
        import silero_vad  # noqa: F401
        import soundfile  # noqa: F401
        import torch  # noqa: F401
        import torchaudio.compliance.kaldi  # noqa: F401

        return True
    except Exception:
        return False


def get_device() -> str:
    """Return 'cuda' if CUDA is available, else 'cpu'."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_audio_ffmpeg(audio_path: Path, sample_rate: int, channels: int) -> np.ndarray:
    """Decode audio via ffmpeg pipe to float32 array of shape (channels, samples) or (samples,)."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        stderr = proc.stderr.decode(errors="ignore").strip()
        raise RuntimeError(f"ffmpeg failed decoding {audio_path}: {stderr}")

    data = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if channels == 1:
        return data
    n_frames = len(data) // channels
    return data[: n_frames * channels].reshape(n_frames, channels).T


def _get_demucs_model() -> Any:
    global _DEMUCS_MODEL
    with _MODEL_LOCK:
        if _DEMUCS_MODEL is None:
            from demucs.pretrained import get_model

            model = get_model("htdemucs")
            model.eval()
            _DEMUCS_MODEL = model
        return _DEMUCS_MODEL


def _get_silero_model() -> Any:
    global _SILERO_MODEL
    with _MODEL_LOCK:
        if _SILERO_MODEL is None:
            from silero_vad import load_silero_vad

            _SILERO_MODEL = load_silero_vad(onnx=True)
        return _SILERO_MODEL


def _get_wespeaker_session() -> Any:
    global _WESPEAKER_SESSION
    with _MODEL_LOCK:
        if _WESPEAKER_SESSION is None:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            model_path = hf_hub_download(
                repo_id=WESPEAKER_REPO_ID,
                filename=WESPEAKER_FILENAME,
            )
            _WESPEAKER_SESSION = ort.InferenceSession(
                model_path,
                providers=["CPUExecutionProvider"],
            )
        return _WESPEAKER_SESSION


def separate_vocals(initial_audio: Path, vocals_out: Path, force: bool = False) -> Path:
    """Isolate the vocals stem from initial_audio using Demucs htdemucs and save as 16-bit PCM WAV."""
    if vocals_out.exists() and not force:
        return vocals_out

    import soundfile as sf
    import torch
    from demucs.apply import apply_model

    model = _get_demucs_model()
    device = get_device()
    sr = int(model.samplerate)

    # Load stereo float32 (2, T) via ffmpeg pipe to avoid torchaudio/torchcodec issues.
    wav_np = _load_audio_ffmpeg(initial_audio, sample_rate=sr, channels=2)
    wav_tensor = torch.from_numpy(wav_np)  # Keep full tensor on CPU to avoid VRAM OOM on long audio.

    with torch.no_grad():
        sources = apply_model(
            model,
            wav_tensor[None],
            device=device,
            split=True,
            overlap=0.25,
            shifts=1,
            progress=False,
        )

    vocals_idx = model.sources.index("vocals")
    vocals = sources[0, vocals_idx].detach().cpu().numpy()
    vocals = np.clip(vocals, -1.0, 1.0)

    vocals_out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(vocals_out), vocals.T, sr, subtype="PCM_16")

    if device == "cuda":
        torch.cuda.empty_cache()

    return vocals_out


def detect_speech_silero(
    audio_path: Path,
    min_speech_ms: int = 1000,
    min_silence_ms: int = 700,
    speech_pad_ms: int = 120,
    threshold: float = 0.5,
) -> list[tuple[float, float]]:
    """Run Silero VAD on 16kHz mono audio decoded via ffmpeg pipe."""
    import torch
    from silero_vad import get_speech_timestamps

    model = _get_silero_model()
    samples = _load_audio_ffmpeg(audio_path, sample_rate=16000, channels=1)
    if len(samples) == 0:
        return []

    timestamps = get_speech_timestamps(
        torch.from_numpy(samples.copy()),
        model,
        sampling_rate=16000,
        threshold=threshold,
        min_speech_duration_ms=min_speech_ms,
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=speech_pad_ms,
        return_seconds=True,
    )
    return [(round(float(ts["start"]), 2), round(float(ts["end"]), 2)) for ts in timestamps]


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return (mat / norms).astype(np.float32)


def _compute_kaldi_fbank(seg_16k: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Compute CMN-normalized 80-bin Kaldi filterbanks matching WeSpeaker's training frontend."""
    import torch
    import torchaudio.compliance.kaldi as kaldi

    waveform = torch.from_numpy(seg_16k.astype(np.float32)).unsqueeze(0) * float(1 << 15)
    feats = kaldi.fbank(
        waveform,
        num_mel_bins=80,
        frame_length=25,
        frame_shift=10,
        dither=0.0,
        sample_frequency=sr,
        window_type="hamming",
    )
    feats = feats - feats.mean(dim=0, keepdim=True)
    return feats.numpy().astype(np.float32)


def _embed_wespeaker_segment(seg_16k: np.ndarray, sr: int, session: Any) -> np.ndarray:
    """Run single-utterance WeSpeaker ONNX inference and return an L2-normalized 256-d vector."""
    if len(seg_16k) < int(0.4 * sr):
        pad = np.zeros(max(0, int(0.5 * sr) - len(seg_16k)), dtype=np.float32)
        seg_16k = np.concatenate([seg_16k, pad])

    feats = _compute_kaldi_fbank(seg_16k, sr)
    input_name = session.get_inputs()[0].name
    emb = session.run(None, {input_name: feats[None, :, :]})[0][0]
    return _l2_normalize(np.asarray(emb, dtype=np.float32))


def extract_wespeaker_embeddings(
    samples_16k: np.ndarray,
    sr: int,
    intervals: list[tuple[float, float]],
) -> tuple[np.ndarray, list[float]]:
    """Extract L2-normalized WeSpeaker ResNet34-LM embeddings and intra-segment consistency scores."""
    if not intervals:
        return np.zeros((0, 256), dtype=np.float32), []

    session = _get_wespeaker_session()
    embeddings: list[np.ndarray] = []
    consistencies: list[float] = []

    max_single_sec = 8.0
    half_check_min_sec = 3.2
    long_win_sec = 6.0

    for start, end in intervals:
        s_idx = max(0, int(start * sr))
        e_idx = min(len(samples_16k), int(end * sr))
        seg = samples_16k[s_idx:e_idx]
        dur = len(seg) / float(sr)

        if dur <= max_single_sec:
            emb = _embed_wespeaker_segment(seg, sr, session)
            embeddings.append(emb)
            if dur >= half_check_min_sec:
                mid = len(seg) // 2
                e1 = _embed_wespeaker_segment(seg[:mid], sr, session)
                e2 = _embed_wespeaker_segment(seg[mid:], sr, session)
                consistencies.append(float(np.dot(e1, e2)))
            else:
                consistencies.append(1.0)
        else:
            win_len = int(long_win_sec * sr)
            max_start = max(0, len(seg) - win_len)
            n_wins = 4
            starts = np.linspace(0, max_start, num=n_wins, dtype=int)
            win_embs = np.vstack(
                [_embed_wespeaker_segment(seg[st : st + win_len], sr, session) for st in starts]
            )

            sims: list[float] = []
            for i in range(len(win_embs)):
                for j in range(i + 1, len(win_embs)):
                    sims.append(float(np.dot(win_embs[i], win_embs[j])))
            consistency = float(np.percentile(sims, 20)) if sims else 1.0
            mean_emb = _l2_normalize(np.mean(win_embs, axis=0, keepdims=True))[0]
            embeddings.append(mean_emb)
            consistencies.append(consistency)

    return np.vstack(embeddings).astype(np.float32), consistencies
