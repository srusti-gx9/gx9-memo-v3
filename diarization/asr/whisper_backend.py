"""
asr/whisper_backend.py — Whisper-based ASR, implementing the same
ASRBackend interface as SherpaOnnxASR (see asr/base.py).

WHY THIS EXISTS:
Sherpa-ONNX's streaming ASR (asr/transcriber.py) produces noticeably
rough transcriptions on real captured Meet audio (e.g. "MEMOIR" instead
of "Memo"). Whisper (via faster-whisper) was independently tested and
found to give meaningfully better transcription quality on the same
kind of audio.

This file does NOT modify transcriber.py, diarization, VAD, or the
pipeline structure at all. It's a second, alternative implementation of
the same ASRBackend interface -- swap it in via config, nothing else
changes.

TRADEOFF: Whisper is NOT a true streaming/incremental model the way
Sherpa's OnlineRecognizer is. This backend transcribes each audio
segment as a complete clip (same as the offline pipeline already does
per-turn), which is fine for both offline processing and the current
streaming pipeline's turn-based ASR calls (recall: ChunkProcessor calls
transcribe() once per finalized speech turn, not per audio frame -- so
"streaming" here already means "per-turn," not "per-frame." Whisper
fits this exact call pattern without any changes needed.)
"""

from __future__ import annotations

import numpy as np

from .base import ASRBackend
from .text_formatting import format_transcript

import os

# Vocabulary hint for Whisper: helps it spell project terms and names.
# Edit the text below, or override with the GX9_ASR_HINT environment
# variable (set it to an empty string to turn the hint off).
_DEFAULT_HINT = (
    "Technical meeting about GX9 Memo. Terms: Qwen, Nemotron, diarization, "
    "ECAPA, Whisper, Silero, noVNC, Xvfb, PulseAudio, llama.cpp, Audic, "
    "Zoom, Microsoft Teams, Google Meet. Names: Srusti, Dr. Sai."
)


def _initial_prompt():
    hint = os.environ.get("GX9_ASR_HINT")
    if hint is None:
        return _DEFAULT_HINT
    return hint.strip() or None


class WhisperASR(ASRBackend):
    def __init__(self, model_size: str = "base", device: str = "cpu"):
        """
        model_size: tiny | base | small | medium | large-v3
                    On CPU with no GPU, "base" or "small" balance speed
                    and accuracy well. "large-v3" will be slow.
        """
        from faster_whisper import WhisperModel
        self._model = WhisperModel(model_size, device=device, compute_type="int8")
        hint = _initial_prompt()
        if hint:
            print("[WhisperASR] Vocabulary hint enabled.")
        else:
            print("[WhisperASR] Vocabulary hint disabled.")

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> str:
        if samples.size == 0:
            return ""

        segments, _info = self._model.transcribe(
            samples,
            language="en",
            vad_filter=False,
            initial_prompt=_initial_prompt(),
        )

        text = " ".join(seg.text.strip() for seg in segments)
        return format_transcript(text)
