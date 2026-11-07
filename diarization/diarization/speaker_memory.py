"""
diarization/speaker_memory.py — per-speaker embedding memory.

A permanent speaker is represented by an EMA centroid plus a bounded FIFO
gallery of recent embeddings. Similarity to a new embedding is the MAX cosine
over centroid + gallery, which widens the within-speaker margin so a
returning voice with normal variation still matches instead of spawning a
false new speaker.
"""

from __future__ import annotations

import numpy as np

from embedding.normalize import l2_normalize
from embedding.similarity import cosine_similarity
from utils import get_logger

_log = get_logger("speaker_memory")


class SpeakerProfile:
    """A permanent, enrolled speaker: EMA centroid + gallery of embeddings."""

    __slots__ = ("id", "centroid", "gallery", "count", "duration", "_cap")

    def __init__(self, sid: int, emb: np.ndarray, duration: float, gallery_size: int):
        self.id = sid
        self.centroid = emb.copy()
        self.gallery: list[np.ndarray] = [emb.copy()]
        self.count = 1
        self.duration = duration
        self._cap = gallery_size

    def score(self, emb: np.ndarray) -> float:
        """Max cosine over centroid + gallery (both sides unit-norm)."""
        best = cosine_similarity(self.centroid, emb)
        for g in self.gallery:
            c = cosine_similarity(g, emb)
            if c > best:
                best = c
        return best

    def variance(self) -> float:
        """Spread of the gallery: 1 - mean pairwise cosine (0 = identical)."""
        n = len(self.gallery)
        if n < 2:
            return 0.0
        s, cnt = 0.0, 0
        for i in range(n):
            for j in range(i + 1, n):
                s += cosine_similarity(self.gallery[i], self.gallery[j])
                cnt += 1
        return max(0.0, 1.0 - s / cnt)

    def update(self, emb: np.ndarray, duration: float, momentum: float) -> None:
        old_centroid = self.centroid.copy()
        first_sample = self.gallery[0]  # this speaker's very first enrolled sample

        self.centroid = l2_normalize(momentum * self.centroid + (1.0 - momentum) * emb)

        # [DRIFT] step_shift = how much THIS update moved the centroid
        #         (small each time is normal -- EMA smoothing working as intended)
        #         drift_from_origin = how far the centroid has wandered from
        #         this speaker's original enrollment. If this climbs steadily
        #         over a session, the profile drifted far enough that the
        #         person's own later speech can fail to match their own
        #         earlier self -- a false new-speaker split with no bug
        #         elsewhere in the pipeline.
        step_shift = 1.0 - cosine_similarity(old_centroid, self.centroid)
        drift_from_origin = 1.0 - cosine_similarity(first_sample, self.centroid)
        _log.info("[DRIFT] speaker=%d step_shift=%.4f drift_from_origin=%.4f gallery=%d count=%d",
                    self.id, step_shift, drift_from_origin, len(self.gallery), self.count)

        self.gallery.append(emb.copy())
        if len(self.gallery) > self._cap:
            # Evict the 2nd-oldest, NEVER index 0 (the anchor). Confirmed via
            # [DRIFT] logging: evicting the original enrollment sample is
            # what caused drift_from_origin to jump once the gallery filled.
            self.gallery.pop(1)
        self.count += 1
        self.duration += duration


class PendingCandidate:
    """A tentative new speaker awaiting hysteresis confirmation before enrollment."""

    __slots__ = ("centroid", "hits", "duration", "events_since_hit")

    def __init__(self, emb: np.ndarray, duration: float):
        self.centroid = emb.copy()
        self.hits = 1
        self.duration = duration
        self.events_since_hit = 0

    def score(self, emb: np.ndarray) -> float:
        return cosine_similarity(self.centroid, emb)

    def add(self, emb: np.ndarray, duration: float) -> None:
        self.centroid = l2_normalize(self.centroid * self.hits + emb)
        self.hits += 1
        self.duration += duration
        self.events_since_hit = 0
