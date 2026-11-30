import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from preprocessing.audio_utils import normalize_audio


def test_normalize_audio_targets_rms():
    audio = np.full(1000, 0.04, dtype=np.float32)
    result = normalize_audio(audio, target_rms=0.1)
    assert np.isclose(np.sqrt(np.mean(result ** 2)), 0.1, atol=1e-5)


def test_normalize_audio_limits_gain():
    audio = np.full(1000, 0.001, dtype=np.float32)
    result = normalize_audio(audio, target_rms=0.1, max_gain_db=6)
    assert np.isclose(result[0] / audio[0], 10 ** (6 / 20), atol=1e-5)


def test_normalize_audio_prevents_clipping():
    audio = np.array([0.8, -0.8, 0.4], dtype=np.float32)
    result = normalize_audio(audio, target_rms=0.9)
    assert np.max(np.abs(result)) <= 0.99


def test_normalize_audio_preserves_silence():
    audio = np.zeros(100, dtype=np.float32)
    result = normalize_audio(audio)
    np.testing.assert_array_equal(result, audio)


def test_normalize_audio_handles_empty_input():
    result = normalize_audio(np.array([], dtype=np.float32))
    assert result.size == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_rms": 0},
        {"max_gain_db": -1},
        {"peak_limit": 0},
        {"peak_limit": 1.1},
    ],
)
def test_normalize_audio_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        normalize_audio(np.ones(10, dtype=np.float32), **kwargs)


def test_normalize_audio_rejects_non_mono_input():
    with pytest.raises(ValueError):
        normalize_audio(np.ones((10, 2), dtype=np.float32))


def test_normalize_audio_rejects_non_finite_input():
    with pytest.raises(ValueError):
        normalize_audio(np.array([0.1, np.nan], dtype=np.float32))
