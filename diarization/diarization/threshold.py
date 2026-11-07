"""
diarization/threshold.py — similarity-band decisions and confidence scoring.

CALIBRATION WARNING (from live testing on this ECAPA-TDNN512 pipeline,
2026-07-08): these bands are sensitive and interact non-linearly. Raising
new_speaker_hysteresis and/or lowering candidate_match to fix a live
phantom-speaker problem BOTH regressed correctly-working test files (merged
distinct real speakers together) without fixing the live issue. Always
re-run benchmark/offline/accuracy against known ground truth before AND
after changing any threshold here -- never tune from a single live
observation alone.
"""

from __future__ import annotations

from config import ThresholdConfig


def adaptive_reid_bar(cfg: ThresholdConfig, speaker_variance: float) -> float:
    """Adaptive re-id threshold: speakers with more observed variance get a
    lower bar, so their natural variation is absorbed, not split."""
    return max(cfg.reid_floor, cfg.reid_threshold - cfg.adaptive_k * speaker_variance)


def confidence(cfg: ThresholdConfig, similarity: float, margin: float) -> float:
    """[0,1] decision confidence, blending absolute similarity and the
    margin over the second-best candidate."""
    base = (similarity - cfg.reid_floor) / max(1e-6, 1.0 - cfg.reid_floor)
    marg = min(1.0, margin / max(1e-6, cfg.assign_margin))
    return round(float(max(0.0, min(1.0, 0.7 * base + 0.3 * marg))), 3)
