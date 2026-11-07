"""
embedding/embedding.py — ECAPA-TDNN512 speaker embedding extraction via
direct ONNX Runtime.

Feature recipe (matches WeSpeaker's own documented pipeline: "Compute FBank"
-> "CMVN: cepstral mean and variance normalization per utterance"):
    1. 80-dim FBank, 25ms frame / 10ms shift, 16kHz, computed on RAW
       INT16-RANGE samples (Kaldi convention -- not pre-scaled to [-1,1]).
    2. Per-utterance CMN (subtract the time-mean, per mel bin). Variance
       normalization is available but off by default -- WeSpeaker's own
       inference script uses mean-only CMN.
    3. Fed as [1, T, 80] into the model's "feats" input, reading "embs"
       output [1, 192].
    4. L2-normalized on output for cosine similarity via dot product
       downstream.
"""

from __future__ import annotations

import numpy as np
import onnxruntime as ort

from config import EmbeddingConfig, ThreadConfig
from embedding.normalize import l2_normalize
from onnx_session import build_session_options
from utils import get_logger

_log = get_logger("embedding")

_NUM_MEL_BINS = 80
_FRAME_LENGTH_MS = 25
_FRAME_SHIFT_MS = 10
_DITHER = 0.0  # deterministic inference; WeSpeaker's own infer_onnx.py does not dither


class EmbeddingExtractor:
    """ECAPA-TDNN512 embedding extractor: waveform -> FBank -> CMN -> ONNX -> L2-normalized vector."""

    def __init__(self, cfg: EmbeddingConfig, threads: ThreadConfig,
                  sample_rate: int = 16000, apply_variance_norm: bool = False) -> None:
        import kaldi_native_fbank as knf

        self._sr = sample_rate
        self._apply_variance_norm = apply_variance_norm
        self.min_embed_samples = int(cfg.min_embed_seconds * sample_rate)

        so = build_session_options(threads)
        self._sess = ort.InferenceSession(
            str(cfg.model_path), sess_options=so, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._sess.get_inputs()[0].name
        self._output_name = self._sess.get_outputs()[0].name
        self.dim = self._sess.get_outputs()[0].shape[-1]
        if isinstance(self.dim, str):  # dynamic-axis-typed dim -- resolved lazily on first call
            self.dim = None

        self._fbank_opts = knf.FbankOptions()
        self._fbank_opts.frame_opts.samp_freq = sample_rate
        self._fbank_opts.frame_opts.dither = _DITHER
        self._fbank_opts.frame_opts.frame_length_ms = _FRAME_LENGTH_MS
        self._fbank_opts.frame_opts.frame_shift_ms = _FRAME_SHIFT_MS
        self._fbank_opts.mel_opts.num_bins = _NUM_MEL_BINS

        _log.info("loaded %s via ONNX Runtime (input=%s output=%s dim=%s)",
                    cfg.model_path.name, self._input_name, self._output_name, self.dim)

    def _compute_fbank(self, samples_int16_range: np.ndarray) -> np.ndarray:
        import kaldi_native_fbank as knf

        fbank = knf.OnlineFbank(self._fbank_opts)
        fbank.accept_waveform(self._sr, samples_int16_range.tolist())
        fbank.input_finished()

        n = fbank.num_frames_ready
        if n == 0:
            return np.zeros((0, _NUM_MEL_BINS), dtype=np.float32)
        feats = np.stack([np.array(fbank.get_frame(i), dtype=np.float32) for i in range(n)])
        return feats

    def _cmn(self, feats: np.ndarray) -> np.ndarray:
        """Per-utterance cepstral mean (+ optional variance) normalization."""
        mean = feats.mean(axis=0, keepdims=True)
        out = feats - mean
        if self._apply_variance_norm:
            std = feats.std(axis=0, keepdims=True)
            out = out / np.maximum(std, 1e-5)
        return out

    def embed_samples(self, samples: np.ndarray) -> np.ndarray | None:
        """Embed a float32 [-1,1] waveform -- internally rescaled to int16
        range for FBank computation, per Kaldi convention."""
        if samples.shape[0] < self.min_embed_samples:
            return None

        samples_i16_range = samples.astype(np.float32) * 32768.0
        feats = self._compute_fbank(samples_i16_range)
        if feats.shape[0] == 0:
            return None
        feats = self._cmn(feats)

        feats_batched = feats[np.newaxis, :, :].astype(np.float32)  # [1, T, 80]
        outputs = self._sess.run([self._output_name], {self._input_name: feats_batched})
        emb = np.asarray(outputs[0], dtype=np.float32).reshape(-1)  # [D]
        if self.dim is None:
            self.dim = emb.shape[0]
        return l2_normalize(emb)
