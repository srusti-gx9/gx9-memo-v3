"""tests/test_pipeline.py — end-to-end offline pipeline regression tests
against known ground truth. This is the test that would have caught both
bugs found during development (the prev_label short-turn drop, and the
over-segmentation on shortturns.wav) had it existed before them -- keep it
passing on every change to config.py's ThresholdConfig or VADConfig.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import PipelineConfig
from offline.offline_pipeline import OfflinePipeline

_ROOT = Path(__file__).resolve().parent.parent
_MODEL_MISSING = not PipelineConfig().embedding.model_path.exists()
_SKIP_REASON = "Configured embedding model not present in models/ -- see README.md"

GROUND_TRUTH = {
    # Existing tests
    "conv3.wav": 3,
    "conversation.wav": 2,
    "single_speaker.wav": 1,
    "shortturns.wav": 1,

    # New regression tests
    "ahnss.wav": 4,
    "afjiv.wav": 5,
    "edixl.wav": 6,
}

@pytest.mark.skipif(_MODEL_MISSING, reason=_SKIP_REASON)
@pytest.mark.parametrize("fname,expected_speakers", GROUND_TRUTH.items())
def test_known_file_speaker_count(fname, expected_speakers):
    path = _ROOT / "audio" / "offline" / fname
    if not path.exists():
        pytest.skip(f"{fname} not present in audio/offline/")
    pipeline = OfflinePipeline(PipelineConfig())
    meta = pipeline.run_file(str(path))
    assert meta["num_speakers"] == expected_speakers, (
        f"{fname}: expected {expected_speakers} speakers, got {meta['num_speakers']}. "
        f"If you changed ThresholdConfig or the embedding model, re-run "
        f"benchmark/offline/benchmark_accuracy.py to see the full picture "
        f"before assuming this is a regression."
    )


@pytest.mark.skipif(_MODEL_MISSING, reason=_SKIP_REASON)
def test_short_turns_are_not_dropped():
    """Regression test for the prev_label bug: turns under 1.5s must still
    produce a segment (attributed to the last known speaker), not vanish."""
    path = _ROOT / "audio" / "offline" / "shortturns.wav"
    if not path.exists():
        pytest.skip("shortturns.wav not present in audio/offline/")
    pipeline = OfflinePipeline(PipelineConfig())
    meta = pipeline.run_file(str(path))
    total_speech = sum(s["end"] - s["start"] for s in meta["segments"])
    # Before the fix this file produced ~4s of detected speech out of ~24s.
    assert total_speech > 15.0, (
        f"only {total_speech:.1f}s of speech detected -- looks like the "
        f"short-turn-drop bug (prev_label reset per-call) may have regressed"
    )
