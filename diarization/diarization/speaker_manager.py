"""
diarization/speaker_manager.py — owns the collection of enrolled speakers and
pending (unconfirmed) new-speaker candidates. Bookkeeping only; the actual
assign/decision flow lives in diarization.py, which uses this class plus
threshold.py.
"""

from __future__ import annotations

import numpy as np

from config import ThresholdConfig
from .speaker_memory import PendingCandidate, SpeakerProfile


class SpeakerManager:
    def __init__(self, cfg: ThresholdConfig) -> None:
        self._cfg = cfg
        self.speakers: list[SpeakerProfile] = []
        self.candidates: list[PendingCandidate] = []
        self._next_id = 0

    @property
    def num_speakers(self) -> int:
        return len(self.speakers)

    def score_all(self, emb: np.ndarray) -> list[tuple[SpeakerProfile, float]]:
        """Score every enrolled speaker against emb, best first."""
        return sorted(((s, s.score(emb)) for s in self.speakers), key=lambda x: -x[1])

    def enroll(self, emb: np.ndarray, duration: float) -> SpeakerProfile:
        spk = SpeakerProfile(self._next_id, emb, duration, self._cfg.gallery_size)
        self._next_id += 1
        self.speakers.append(spk)
        return spk

    def best_candidate(self, emb: np.ndarray) -> tuple[PendingCandidate | None, float]:
        best_c, best_s = None, -1.0
        for c in self.candidates:
            s = c.score(emb)
            if s > best_s:
                best_c, best_s = c, s
        return best_c, best_s

    def add_or_open_candidate(self, emb: np.ndarray, duration: float) -> PendingCandidate:
        best_c, best_s = self.best_candidate(emb)
        if best_c is not None and best_s >= self._cfg.candidate_match:
            best_c.add(emb, duration)
            return best_c
        cand = PendingCandidate(emb, duration)
        self.candidates.append(cand)
        if len(self.candidates) > 8:  # bound memory; drop the stalest
            self.candidates.pop(0)
        return cand

    def is_candidate_ready(self, cand: PendingCandidate) -> bool:
        cfg = self._cfg
        return (
            cand.hits >= cfg.new_speaker_hysteresis
            and cand.duration >= cfg.min_enroll_seconds
            and self.num_speakers < cfg.max_speakers
        )

    def remove_candidate(self, cand: PendingCandidate) -> None:
        self.candidates.remove(cand)

    def age_candidates(self, matched_candidate: PendingCandidate | None = None) -> None:
        """Age candidates that were not matched by the current embedding."""
        max_gap = self._cfg.candidate_max_gap

        for candidate in list(self.candidates):
            if candidate is matched_candidate:
                continue

            candidate.events_since_hit += 1

            if candidate.events_since_hit > max_gap:
                self.candidates.remove(candidate)

    def reset(self) -> None:
        self.speakers = []
        self.candidates = []
        self._next_id = 0
