"""embedding/similarity.py — cosine similarity for L2-normalized embeddings."""

from __future__ import annotations

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity. If both vectors are already unit-norm (as produced
    by embedding.normalize.l2_normalize), this is just a dot product -- no
    need to divide by norms again."""
    return float(np.dot(a, b))
