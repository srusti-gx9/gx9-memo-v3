"""tests/test_similarity.py — pure-math unit tests, no models needed."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from embedding.normalize import l2_normalize
from embedding.similarity import cosine_similarity


def test_l2_normalize_unit_norm():
    v = np.array([3.0, 4.0], dtype=np.float32)
    out = l2_normalize(v)
    assert np.isclose(np.linalg.norm(out), 1.0)
    assert np.allclose(out, [0.6, 0.8])


def test_l2_normalize_zero_vector_unchanged():
    v = np.zeros(4, dtype=np.float32)
    out = l2_normalize(v)
    assert np.allclose(out, v)


def test_cosine_similarity_identical_vectors():
    v = l2_normalize(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    assert cosine_similarity(v, v) == pytest.approx(1.0, abs=1e-6)


def test_cosine_similarity_orthogonal_vectors():
    a = l2_normalize(np.array([1.0, 0.0], dtype=np.float32))
    b = l2_normalize(np.array([0.0, 1.0], dtype=np.float32))
    assert cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-6)


def test_cosine_similarity_opposite_vectors():
    a = l2_normalize(np.array([1.0, 0.0], dtype=np.float32))
    b = l2_normalize(np.array([-1.0, 0.0], dtype=np.float32))
    assert cosine_similarity(a, b) == pytest.approx(-1.0, abs=1e-6)
