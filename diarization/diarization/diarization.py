"""
diarization/diarization.py — top-level online speaker diarization decision
engine. Anti-over-segmentation design:
  1. Multi-embedding gallery per speaker (max cosine over stored embeddings).
  2. EMA centroid, re-normalized to unit length each update.
  3. New-speaker hysteresis: a far embedding doesn't immediately create a
     speaker -- it seeds/updates a pending candidate; only after enough
     mutually-consistent far observations is a permanent speaker enrolled.
  4. Assignment margin: best match must beat second-best to be "confident".
  5. Minimum voiced duration before enrollment (blips never enroll).
  6. Adaptive re-id threshold absorbs a speaker's natural variance.

FIXES APPLIED (both previously validated on real GX9 meeting audio):

  1. Band 1 & Band 2 centroid-update confidence gate: a match/re-id only
     updates the speaker's centroid when confidence is high enough
     (cfg.centroid_update_min_conf). Prevents borderline matches from
     poisoning a speaker's reference embedding via unbounded drift.

  2. Band 2 candidate-priority check, tightened: before accepting a weak
     re-id match, check whether the embedding fits an already-open
     pending candidate at least as well -- if so, let it keep
     accumulating toward new-speaker hysteresis instead of being pulled
     back into an existing speaker. Only fires when sim1 < reid_threshold
     (not just < assign_threshold), so a confident-ish re-id (e.g.
     0.50-0.55) is never wrongly diverted into a phantom new speaker.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import ThresholdConfig
from embedding.normalize import l2_normalize
from utils import get_logger
from . import threshold as thr
from .speaker_manager import SpeakerManager

_log = get_logger("diarization")


@dataclass(frozen=True)
class DiarizationResult:
    speaker_id: int
    similarity: float
    is_new: bool
    confidence: float = 0.0
    reason: str = ""


class SpeakerDiarizer:
    """Public API: assign(embedding, duration) -> DiarizationResult."""

    def __init__(self, cfg: ThresholdConfig) -> None:
        self._cfg = cfg
        self._mgr = SpeakerManager(cfg)
        self._debug = True

    @property
    def num_speakers(self) -> int:
        return self._mgr.num_speakers

    def assign(self, embedding: np.ndarray, duration: float) -> DiarizationResult:
        emb = l2_normalize(np.asarray(embedding).reshape(-1))
        cfg = self._cfg

        self._mgr.age_candidates()

        if not self._mgr.speakers:
            spk = self._mgr.enroll(emb, duration)
            self._log(emb, [], spk.id, 1.0, "first speaker")
            return DiarizationResult(spk.id, 1.0, True, 1.0, "first speaker")

        scored = self._mgr.score_all(emb)
        s1, sim1 = scored[0]
        sim2 = scored[1][1] if len(scored) > 1 else -1.0
        margin = sim1 - sim2

        print("\n==============================")
        for spk, sim in scored:
            print(f"Speaker {spk.id + 1}: {sim:.3f}")
        print(f"BEST={s1.id}  sim1={sim1:.3f}  sim2={sim2:.3f}  margin={margin:.3f}")
        print("==============================")

        # ---------------------------------------------------------
        # Band 1: confident match.
        #
        # FIX 1: centroid is updated ONLY when confidence is high
        # enough. This prevents borderline matches from poisoning
        # the speaker centroid/gallery.
        # ---------------------------------------------------------
        if sim1 >= cfg.assign_threshold:

            conf = thr.confidence(cfg, sim1, margin)

            if conf >= cfg.centroid_update_min_conf:
                s1.update(emb, duration, cfg.ema_momentum)
                update_status = "centroid-updated"
            else:
                update_status = "centroid-protected"

            self._log(emb, scored, s1.id, conf, f"match ({update_status})")
            return DiarizationResult(s1.id, sim1, False, conf, "match")

        # ---------------------------------------------------------
        # Band 2: adaptive re-identification.
        #
        # FIX 2: before accepting a WEAK re-id (sim1 < reid_threshold),
        # check whether the embedding fits an already-open pending
        # candidate at least as well. If so, let it keep accumulating
        # toward new-speaker hysteresis instead of being pulled back
        # into an existing speaker by the adaptive bar.
        #
        # This check is deliberately restricted to sim1 < reid_threshold
        # (not the whole re-id band) so a confident-ish re-id (e.g.
        # 0.50-0.55) is never diverted into a phantom new speaker --
        # only genuinely weak matches get this extra scrutiny.
        #
        # FIX 1 (confidence gate) also applies here: centroid only
        # updates on high-confidence re-id.
        # ---------------------------------------------------------
        reid_bar = thr.adaptive_reid_bar(cfg, s1.variance())

        if sim1 >= reid_bar:

            if sim1 < cfg.reid_threshold:
                best_cand, best_cand_sim = self._mgr.best_candidate(emb)
                if best_cand is not None and best_cand_sim >= sim1 - cfg.assign_margin:
                    return self._handle_candidate(emb, duration, s1, sim1, scored)

            conf = thr.confidence(cfg, sim1, margin) * 0.8

            if conf >= cfg.centroid_update_min_conf:
                s1.update(emb, duration, cfg.ema_momentum)
                update_status = "centroid-updated"
            else:
                update_status = "centroid-protected"

            self._log(emb, scored, s1.id, conf,
                       f"re-id (bar={reid_bar:.2f}, {update_status})")
            return DiarizationResult(s1.id, sim1, False, conf, "re-id")

        # ---------------------------------------------------------
        # Band 3: far from everyone -> candidate / hysteresis.
        # ---------------------------------------------------------
        return self._handle_candidate(emb, duration, s1, sim1, scored)

    def _handle_candidate(self, emb, duration, nearest, sim_nearest, scored) -> DiarizationResult:
        cfg = self._cfg
        cand = self._mgr.add_or_open_candidate(emb, duration)

        if self._mgr.is_candidate_ready(cand):
            spk = self._mgr.enroll(cand.centroid, cand.duration)
            spk.update(emb, duration, cfg.ema_momentum)
            self._mgr.remove_candidate(cand)
            conf = thr.confidence(cfg, cand.score(emb), 1.0)
            self._log(emb, scored, spk.id, conf,
                       f"NEW speaker (hysteresis {cfg.new_speaker_hysteresis} met, "
                       f"nearest sim={sim_nearest:.2f})")
            return DiarizationResult(spk.id, sim_nearest, True, conf, "new speaker")

        # Not confirmed: attribute to nearest existing speaker (favors
        # under- over over-segmentation) without poisoning its gallery.
        self._log(emb, scored, nearest.id, 0.2,
                   f"candidate pending ({cand.hits}/{cfg.new_speaker_hysteresis}) "
                   f"-> nearest Speaker (sim={sim_nearest:.2f})")
        return DiarizationResult(nearest.id, sim_nearest, False, 0.2, "candidate pending")

    def _log(self, emb, scored, chosen_id, conf, reason) -> None:
        if not scored and not self._debug:
            return
        sims = ", ".join(f"S{s.id + 1}={v:.3f}" for s, v in scored)
        msg = f"[diarize] sims=[{sims}] -> Speaker {chosen_id + 1} conf={conf:.2f} ({reason})"
        (_log.info if self._debug else _log.debug)(msg)

    def reset(self) -> None:
        self._mgr.reset()
