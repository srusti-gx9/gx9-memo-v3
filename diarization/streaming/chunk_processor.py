"""
streaming/chunk_processor.py — processes one finalized speech turn: slices it
from rolling history, embeds it, and diarizes it. Shared by both the mic and
websocket streaming entry points.

Carries the SAME `last_label` persistence fix as offline/offline_pipeline.py:
turns too short to embed reliably (<1.5s) are attributed to whoever was
speaking last, using state that persists across calls -- not a per-call local
that silently drops short turns.

Also carries the SAME window-splitting logic as offline/offline_pipeline.py's
_process_turn() (validated: this is what fixed offline's speaker-count
accuracy from ~50% to 100%). A single long VAD turn is split into
window_seconds-sized sub-windows before embedding, rather than embedding the
whole turn as one clip -- longer, stable context per embedding call produces
much cleaner same/different-speaker separation (measured: same-speaker
similarity ~0.99 vs different-speaker ~0.55-0.7 with 3s windows, versus
noisy 0.04-0.53 swings with 1.5s windows). Streaming never had this logic
before this change; every live turn was embedded as one single clip
regardless of length, which is a likely contributor to unreliable live
multi-speaker separation even after fixing the resampling path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from diarization.diarization import SpeakerDiarizer
from embedding.embedding import EmbeddingExtractor
from asr.base import ASRBackend
from utils import get_logger

_log = get_logger("chunk_processor")

_DEFAULT_WINDOW_SECONDS = 3.0  # matches the validated offline setting


@dataclass
class ProcessedTurn:
    speaker: int
    start: float
    end: float
    is_new_speaker: bool
    text: str = ""
    label: str = ""   # display name; empty -> "Speaker N"


class ChunkProcessor:
    def __init__(self, embedder: EmbeddingExtractor, diarizer: SpeakerDiarizer,
                  asr: ASRBackend | None = None, window_seconds: float = _DEFAULT_WINDOW_SECONDS) -> None:
        self._embedder = embedder
        self._diarizer = diarizer
        self._asr = asr
        self._window_seconds = window_seconds
        self._last_label: int | None = None  # persists across calls -- the fix
        self._last_text = ""  # display name of the last label

    def process(self, audio: np.ndarray, sample_rate: int,
                 start_abs_sample: int, end_abs_sample: int) -> list[ProcessedTurn]:
        """Returns a list (0, 1, or more entries) -- a single long physical
        VAD turn can produce multiple ProcessedTurn results, one per
        embedding sub-window, exactly like offline's merge-before-split
        design. Most turns are shorter than window_seconds and simply
        produce a single-item list."""
        if audio.size == 0:
            return []

        win_samples = int(self._window_seconds * sample_rate)
        n_win = max(1, math.floor(audio.shape[0] / win_samples)) if win_samples > 0 else 1
        bounds = np.linspace(0, audio.shape[0], n_win + 1).astype(int)

        # Transcribe the FULL physical turn once, not per sub-window --
        # splitting ASR context at arbitrary embedding-window boundaries
        # would cut words mid-utterance and hurt transcript quality. The
        # text is attached to the LAST sub-window's result only, so it
        # appears once near where the turn actually ends.
        full_text = self._asr.transcribe(audio, sample_rate) if self._asr else ""

        results: list[ProcessedTurn] = []
        for i in range(n_win):
            a, b = int(bounds[i]), int(bounds[i + 1])
            sub = audio[a:b]
            start_t = (start_abs_sample + a) / sample_rate
            end_t = (start_abs_sample + b) / sample_rate

            emb = self._embedder.embed_samples(sub)
            is_new = False
            if emb is None:
                label = self._last_label
                if label is None:
                    continue  # nothing to fall back to yet -- genuinely too early
            else:
                result = self._diarizer.assign(emb, end_t - start_t)
                label = result.speaker_id
                self._last_text = self._diarizer.label_for(result)
                is_new = result.is_new

            self._last_label = label
            text = full_text if i == n_win - 1 else ""
            results.append(ProcessedTurn(speaker=label, start=start_t, end=end_t,
                                            is_new_speaker=is_new, text=text,
                                            label=self._last_text))
        return results

    def reset(self) -> None:
        self._diarizer.reset()
        self._last_label = None
        self._last_text = ""
