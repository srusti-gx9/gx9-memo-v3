"""WAV voice enrollment using GX9 Memo's existing Silero VAD and ECAPA model."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from config import PipelineConfig
from embedding.embedding import EmbeddingExtractor
from preprocessing.audio_utils import load_wav
from preprocessing.vad import SileroVAD, SpeechSegmenter


class VoiceEnrollment:
    """Extract multiple ECAPA embeddings from a person's WAV recording."""

    def __init__(self, cfg: PipelineConfig | None = None) -> None:
        self.cfg = cfg or PipelineConfig()
        self.sample_rate = self.cfg.audio.sample_rate

        self.vad = SileroVAD(
            self.cfg.vad,
            self.cfg.threads,
            self.sample_rate,
        )

        self.segmenter = SpeechSegmenter(
            self.vad,
            self.cfg.vad,
            self.sample_rate,
        )

        self.extractor = EmbeddingExtractor(
            self.cfg.embedding,
            self.cfg.threads,
            self.sample_rate,
        )

        if self.extractor.dim is not None and self.extractor.dim != 192:
            raise RuntimeError(
                f"Expected 192-dimensional ECAPA embeddings, "
                f"got {self.extractor.dim}"
            )

    def extract_from_wav(
        self,
        wav_path: str | Path,
        window_seconds: float = 3.0,
        overlap_seconds: float = 1.0,
    ) -> np.ndarray:
        """Extract normalized embeddings from detected speech windows."""

        path = Path(wav_path)

        if not path.is_file():
            raise FileNotFoundError(f"WAV file not found: {path}")

        if window_seconds < self.cfg.embedding.min_embed_seconds:
            raise ValueError("Window is shorter than the ECAPA minimum duration")

        if overlap_seconds < 0 or overlap_seconds >= window_seconds:
            raise ValueError("Overlap must be >= 0 and smaller than window size")

        audio, sr = load_wav(path, self.sample_rate)

        if audio.size == 0:
            raise ValueError("WAV file contains no audio")

        self.segmenter.reset()

        speech_regions = []

        # Feed the recording in the same 100 ms chunks as offline processing.
        chunk_samples = int(0.1 * sr)

        for start in range(0, len(audio), chunk_samples):
            chunk = audio[start:start + chunk_samples]
            speech_regions.extend(self.segmenter.process(chunk))

        speech_regions.extend(self.segmenter.flush())

        min_samples = self.extractor.min_embed_samples
        window_samples = int(window_seconds * sr)
        hop_samples = int((window_seconds - overlap_seconds) * sr)

        embeddings = []

        for region in speech_regions:
            start = max(0, region.start_sample)
            end = min(len(audio), region.end_sample)

            if end <= start:
                continue

            speech = audio[start:end]

            if len(speech) < min_samples:
                continue

            # Use full windows first, then one final window if needed.
            if len(speech) <= window_samples:
                windows = [speech]
            else:
                windows = []
                for offset in range(0, len(speech) - window_samples + 1,
                                    hop_samples):
                    windows.append(speech[offset:offset + window_samples])

                final_start = len(speech) - window_samples
                if not np.array_equal(windows[-1], speech[final_start:]):
                    windows.append(speech[final_start:])

            for window in windows:
                if len(window) < min_samples:
                    continue

                # Reject nearly silent windows.
                rms = float(np.sqrt(np.mean(np.square(window))))
                if not math.isfinite(rms) or rms < 0.005:
                    continue

                embedding = self.extractor.embed_samples(
                    np.asarray(window, dtype=np.float32)
                )

                if embedding is not None:
                    embeddings.append(embedding)

        if not embeddings:
            raise ValueError(
                "No usable speech embeddings found. "
                "Use a clearer recording with sufficient speech."
            )

        result = np.stack(embeddings).astype(np.float32)

        if self.extractor.dim is not None and result.shape[1] != self.extractor.dim:
            raise RuntimeError("Unexpected ECAPA embedding dimension")

        return result
