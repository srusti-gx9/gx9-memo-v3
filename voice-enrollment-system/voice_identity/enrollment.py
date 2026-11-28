"""Turn a 16 kHz mono WAV into validated voice embeddings."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import config


class EnrollmentError(Exception):
    pass


@dataclass
class EnrollmentResult:
    embeddings: np.ndarray
    speech_seconds: float
    total_seconds: float
    cohesion: float
    warnings: list[str] = field(default_factory=list)


def load_wav(path: Path) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != config.SAMPLE_RATE:
        raise EnrollmentError(f"Expected {config.SAMPLE_RATE} Hz audio, got {sr} Hz.")
    return x.mean(axis=1).astype(np.float32)


def cohesion(embs: np.ndarray) -> float:
    """Mean pairwise cosine similarity (1.0 = identical). Low = mixed speakers/noise."""
    n = len(embs)
    if n < 2:
        return 1.0
    s = embs @ embs.T
    return float((s.sum() - n) / (n * (n - 1)))


def speech_windows(x: np.ndarray, mask: np.ndarray, vad_frame: int):
    """3 s windows (1.5 s hop) that are mostly speech according to the VAD mask."""
    w, h = int(config.WINDOW_SECONDS * config.SAMPLE_RATE), int(config.HOP_SECONDS * config.SAMPLE_RATE)
    out = []
    for start in range(0, len(x) - w + 1, h):
        m = mask[start // vad_frame:(start + w) // vad_frame]
        if len(m) and m.mean() >= config.MIN_SPEECH_RATIO:
            out.append(x[start:start + w])
    return out


def extract(wav: Path, vad, extractor, progress=print) -> EnrollmentResult:
    from .vad import FRAME
    x = load_wav(wav)
    total = len(x) / config.SAMPLE_RATE
    mask = vad.speech_mask(x)
    speech = float(mask.sum() * FRAME / config.SAMPLE_RATE)
    progress(f"  Audio {total:.1f}s, speech {speech:.1f}s")
    wins = speech_windows(x, mask, FRAME)
    embs = [e for e in (extractor.embed(w) for w in wins) if e is not None]
    if len(embs) < config.MIN_WINDOWS:
        raise EnrollmentError(
            f"Only {len(embs)} usable speech windows (need {config.MIN_WINDOWS}+, "
            f"about 15 s or more of clear speech from ONE person).")
    arr = np.stack(embs).astype(np.float32)
    warnings = []
    coh = cohesion(arr)
    if coh < config.COHESION_WARN:
        warnings.append(f"Low consistency ({coh:.2f}): the recording may contain several "
                        "speakers, music or heavy noise.")
    if speech < 20:
        warnings.append(f"Only {speech:.0f}s of speech; 30-60 s gives a more reliable profile.")
    if len(arr) > config.MAX_WINDOWS:
        idx = (np.arange(config.MAX_WINDOWS) * len(arr) / config.MAX_WINDOWS).astype(int)
        arr = arr[idx]
    return EnrollmentResult(arr, speech, total, coh, warnings)
