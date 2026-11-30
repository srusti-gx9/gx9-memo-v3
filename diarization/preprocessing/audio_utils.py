"""preprocessing/audio_utils.py — WAV loading and resampling helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def load_wav(path: str | Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Load a WAV file as mono float32, resampling if necessary."""
    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio, sr = resample_if_needed(audio, sr, target_sr)
    return audio, sr


def resample_if_needed(audio: np.ndarray, sr: int, target_sr: int) -> tuple[np.ndarray, int]:
    if sr == target_sr:
        return audio, sr
    import librosa  # lazy import: only needed for the non-16kHz path
    resampled = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    return resampled.astype(np.float32), target_sr


def overlap_seconds(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Shared helper for time-overlap calculations (used by speaker_manager)."""
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))



def normalize_audio(
    audio: np.ndarray,
    target_rms: float = 0.1,
    max_gain_db: float = 12.0,
    peak_limit: float = 0.99,
) -> np.ndarray:
    """Apply bounded RMS normalization to mono float audio.

    Silent audio is returned unchanged. Gain is capped and the output
    is scaled down when necessary to keep its peak within peak_limit.
    """
    if target_rms <= 0:
        raise ValueError("target_rms must be positive")
    if max_gain_db < 0:
        raise ValueError("max_gain_db must be non-negative")
    if not 0 < peak_limit <= 1:
        raise ValueError("peak_limit must be in (0, 1]")

    samples = np.asarray(audio, dtype=np.float32)

    if samples.ndim != 1:
        raise ValueError("audio must be a one-dimensional mono array")
    if not np.all(np.isfinite(samples)):
        raise ValueError("audio must contain only finite values")
    if samples.size == 0:
        return samples.copy()

    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if rms < 1e-8:
        return samples.copy()

    max_gain = 10.0 ** (max_gain_db / 20.0)
    gain = min(target_rms / rms, max_gain)
    normalized = samples * gain

    peak = float(np.max(np.abs(normalized)))
    if peak > peak_limit:
        normalized *= peak_limit / peak

    return normalized.astype(np.float32)
