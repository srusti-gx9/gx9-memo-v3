"""
asr/transcriber.py — Sherpa-ONNX streaming ASR backend + factory.

Ported from a tested implementation (validated live on 2026-07-08: "Sherpa-
ONNX streaming ASR ready", confirmed transcribing real mic audio). Chosen for
stack consistency: runs on ONNX Runtime (same runtime as VAD and embedding),
fully offline, true streaming API.
"""

from __future__ import annotations

import numpy as np

from config import ASRConfig, ThreadConfig
from utils import get_logger
from .base import ASRBackend, NullASR
from .text_formatting import format_transcript

_log = get_logger("asr.transcriber")


class SherpaOnnxASR(ASRBackend):
    def __init__(self, cfg: ASRConfig, threads: ThreadConfig) -> None:
        import sherpa_onnx  # local import: only needed if ASR is enabled

        for p in (cfg.tokens, cfg.encoder, cfg.decoder, cfg.joiner):
            if not p.is_file():
                raise FileNotFoundError(f"ASR model file missing: {p}")

        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(cfg.tokens),
            encoder=str(cfg.encoder),
            decoder=str(cfg.decoder),
            joiner=str(cfg.joiner),
            num_threads=threads.intra_op_threads or 1,
            provider="cpu",
            decoding_method="greedy_search",
        )
        _log.info("Sherpa-ONNX streaming ASR ready")

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> str:
        stream = self._recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples.astype(np.float32))
        # Flush with trailing silence so the last tokens are emitted.
        stream.accept_waveform(sample_rate, np.zeros(int(0.5 * sample_rate), np.float32))
        stream.input_finished()
        while self._recognizer.is_ready(stream):
            self._recognizer.decode_stream(stream)
        return format_transcript(self._recognizer.get_result(stream))


def build_asr_backend(cfg: ASRConfig, threads: ThreadConfig) -> ASRBackend:
    """Factory: returns a working ASR backend, or NullASR if disabled or
    models are missing. Diarization never breaks because of this choice."""
    if not cfg.enabled:
        _log.info("ASR disabled by config -- using NullASR")
        return NullASR()

    # Whisper gives noticeably better transcription quality than
    # Sherpa-ONNX on real captured Meet audio (independently verified).
    # Set USE_WHISPER_ASR=0 in the environment to fall back to Sherpa.
    import os
    if os.environ.get("USE_WHISPER_ASR", "1") == "1":
        try:
            from .whisper_backend import WhisperASR
            _log.info("Using WhisperASR backend")
            return WhisperASR(model_size="base", device="cpu")
        except Exception as e:
            _log.warning("WhisperASR failed to load (%s) -- falling back "
                           "to SherpaOnnxASR.", e)

    try:
        return SherpaOnnxASR(cfg, threads)
    except FileNotFoundError as e:
        _log.warning("ASR models not found (%s) -- falling back to NullASR. "
                       "Diarization is unaffected; you just won't get transcripts.", e)
        return NullASR()
