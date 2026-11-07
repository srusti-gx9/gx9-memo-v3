"""tests/test_vad.py — VAD model loading and turn segmentation."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import PipelineConfig
from preprocessing.vad import SileroVAD, SpeechSegmenter

_MODEL_MISSING = not PipelineConfig().vad.model_path.exists()


@pytest.mark.skipif(_MODEL_MISSING, reason="silero_vad.onnx not present in models/")
def test_vad_loads_and_runs_one_window():
    cfg = PipelineConfig()
    vad = SileroVAD(cfg.vad, cfg.threads, cfg.audio.sample_rate)
    window = np.zeros(cfg.vad.window_samples, dtype=np.float32)  # silence
    prob = vad(window)
    assert 0.0 <= prob <= 1.0
    assert prob < 0.5  # pure silence should score low


@pytest.mark.skipif(_MODEL_MISSING, reason="silero_vad.onnx not present in models/")
def test_segmenter_produces_no_turns_on_silence():
    cfg = PipelineConfig()
    vad = SileroVAD(cfg.vad, cfg.threads, cfg.audio.sample_rate)
    seg = SpeechSegmenter(vad, cfg.vad, cfg.audio.sample_rate)
    silence = np.zeros(cfg.audio.sample_rate * 2, dtype=np.float32)  # 2s silence
    turns = seg.process(silence)
    turns += seg.flush()
    assert turns == []


@pytest.mark.skipif(_MODEL_MISSING, reason="silero_vad.onnx not present in models/")
def test_vad_window_size_enforced():
    cfg = PipelineConfig()
    vad = SileroVAD(cfg.vad, cfg.threads, cfg.audio.sample_rate)
    with pytest.raises(ValueError):
        vad(np.zeros(100, dtype=np.float32))  # wrong window size


@pytest.mark.skipif(
    not (Path(__file__).resolve().parent.parent / "audio" / "offline" / "single_speaker.wav").exists(),
    reason="audio/offline/single_speaker.wav not present",
)
@pytest.mark.skipif(_MODEL_MISSING, reason="silero_vad.onnx not present in models/")
def test_segmenter_finds_turns_on_real_speech():
    from preprocessing.audio_utils import load_wav

    cfg = PipelineConfig()
    vad = SileroVAD(cfg.vad, cfg.threads, cfg.audio.sample_rate)
    seg = SpeechSegmenter(vad, cfg.vad, cfg.audio.sample_rate)
    audio, sr = load_wav(str(Path(__file__).resolve().parent.parent / "audio" / "offline" / "single_speaker.wav"),
                          cfg.audio.sample_rate)
    turns = []
    chunk = 1600
    for i in range(0, len(audio), chunk):
        turns += seg.process(audio[i : i + chunk])
    turns += seg.flush()
    assert len(turns) > 0
