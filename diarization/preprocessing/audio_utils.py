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
