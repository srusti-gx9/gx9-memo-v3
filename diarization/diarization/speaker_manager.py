"""
diarization/speaker_manager.py — owns the collection of enrolled speakers and
pending (unconfirmed) new-speaker candidates. Bookkeeping only; the actual
assign/decision flow lives in diarization.py, which uses this class plus
threshold.py.
"""

from __future__ import annotations

import numpy as np

from config import ThresholdConfig
from embedding.normalize import l2_normalize
from .speaker_memory import PendingCandidate, SpeakerProfile


class SpeakerManager:
    def __init__(self, cfg: ThresholdConfig) -> None:
        self._cfg = cfg
        self.speakers: list[SpeakerProfile] = []
        self.candidates: list[PendingCandidate] = []
        self._next_id = 0
        # Voice enrollment: ids 0..num_enrolled-1 are people loaded before the
        # meeting; names maps their speaker id to the person's name.
        self.names: dict[int, str] = {}
        self.num_enrolled = 0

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

    def preload(self, name: str, emb: np.ndarray, samples=()) -> SpeakerProfile:
        """Add a known (enrolled) person before the meeting starts.

        Must be called before any new speaker has been created, so that
        enrolled people always hold ids 0..num_enrolled-1.
        """
        if self.num_speakers != self.num_enrolled:
            raise RuntimeError("preload() must be called before the meeting starts")
        if self.num_speakers >= self._cfg.max_speakers:
            raise ValueError("more enrolled people than max_speakers")
        spk = self.enroll(emb, 0.0)
        # keep the person's natural voice variation: index 0 stays the average
        for v in list(samples)[: self._cfg.gallery_size - 1]:
            spk.gallery.append(l2_normalize(np.asarray(v, dtype=np.float32)))
        self.names[spk.id] = name
        self.num_enrolled += 1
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
        self.names = {}
        self.num_enrolled = 0
