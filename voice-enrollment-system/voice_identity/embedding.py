"""ECAPA-TDNN512 speaker embeddings via ONNX Runtime.

Recipe (WeSpeaker convention): 80-dim Kaldi FBank, 25 ms / 10 ms, computed on
int16-range samples, per-utterance mean normalisation, input [1, T, 80]
("feats"), output [1, D] ("embs"), L2-normalised.
"""
from __future__ import annotations

import numpy as np
import onnxruntime as ort

import config


class EmbeddingExtractor:
    def __init__(self, model_path=None, threads: int = config.THREADS):
        import kaldi_native_fbank as knf
        self._knf = knf
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(model_path or config.EMBEDDING_MODEL),
                                         sess_options=so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.out = self.sess.get_outputs()[0].name
        o = knf.FbankOptions()
        o.frame_opts.samp_freq = config.SAMPLE_RATE
        o.frame_opts.dither = 0.0
        o.frame_opts.frame_length_ms = 25
        o.frame_opts.frame_shift_ms = 10
        o.mel_opts.num_bins = 80
        self.opts = o

    def embed(self, samples: np.ndarray) -> np.ndarray | None:
        fb = self._knf.OnlineFbank(self.opts)
        fb.accept_waveform(config.SAMPLE_RATE, (samples.astype(np.float32) * 32768.0).tolist())
        fb.input_finished()
        n = fb.num_frames_ready
        if n == 0:
            return None
        feats = np.stack([np.array(fb.get_frame(i), dtype=np.float32) for i in range(n)])
        feats = feats - feats.mean(axis=0, keepdims=True)
        emb = np.asarray(self.sess.run([self.out], {self.inp: feats[None]})[0],
                         dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(emb)
        return emb / norm if norm > 0 else None
