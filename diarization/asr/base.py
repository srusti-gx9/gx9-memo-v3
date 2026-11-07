"""
asr/base.py — the ASR interface.

ASR is intentionally isolated behind a small ABC so it can be swapped or
disabled without touching the diarization pipeline. Diarization accuracy
never depends on ASR being available -- if models are missing or ASR is
disabled, NullASR is used and everything else works exactly the same,
just without transcript text attached to segments.
"""

from __future__ import annotations

import abc

import numpy as np


class ASRBackend(abc.ABC):
    """Transcribe a mono 16 kHz float32 waveform to text."""

    @abc.abstractmethod
    def transcribe(self, samples: np.ndarray, sample_rate: int) -> str:
        ...


class NullASR(ASRBackend):
    """No-op backend used when ASR is disabled or models are absent."""

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> str:
        return ""
