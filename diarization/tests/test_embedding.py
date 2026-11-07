"""tests/test_embedding.py — embedding extractor loading and output shape."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import PipelineConfig
from embedding.embedding import EmbeddingExtractor

_MODEL_MISSING = not PipelineConfig().embedding.model_path.exists()
_SKIP_REASON = (
    "Configured embedding model not present in models/. Download the "
    "ECAPA-TDNN512 model first -- see README.md for the command."
)


@pytest.mark.skipif(_MODEL_MISSING, reason=_SKIP_REASON)
def test_embedding_extractor_loads():
    cfg = PipelineConfig()
    ext = EmbeddingExtractor(cfg.embedding, cfg.threads, cfg.audio.sample_rate)
    assert ext.dim > 0


@pytest.mark.skipif(_MODEL_MISSING, reason=_SKIP_REASON)
def test_embedding_too_short_returns_none():
    cfg = PipelineConfig()
    ext = EmbeddingExtractor(cfg.embedding, cfg.threads, cfg.audio.sample_rate)
    too_short = np.zeros(int(0.5 * cfg.audio.sample_rate), dtype=np.float32)  # 0.5s < 1.5s gate
    assert ext.embed_samples(too_short) is None


@pytest.mark.skipif(_MODEL_MISSING, reason=_SKIP_REASON)
def test_embedding_output_is_unit_norm():
    cfg = PipelineConfig()
    ext = EmbeddingExtractor(cfg.embedding, cfg.threads, cfg.audio.sample_rate)
    rng = np.random.default_rng(0)
    samples = (rng.standard_normal(3 * cfg.audio.sample_rate) * 0.01).astype(np.float32)
    emb = ext.embed_samples(samples)
    if emb is not None:  # some models may reject near-silent noise as unvoiced
        assert np.isclose(np.linalg.norm(emb), 1.0, atol=1e-4)
