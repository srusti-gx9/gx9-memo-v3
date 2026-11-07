"""embedding/normalize.py — L2 normalization for embeddings."""

from __future__ import annotations

import numpy as np


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return a unit-norm copy of `vec`. Zero vectors are returned unchanged
    (norm=0 would divide by zero) -- callers should treat that as a degenerate
    embedding, not a valid one."""
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec
