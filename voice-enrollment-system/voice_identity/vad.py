"""Silero VAD (ONNX) - returns a boolean speech mask per 32 ms frame."""
from __future__ import annotations

import numpy as np
import onnxruntime as ort

import config

FRAME = 512          # samples per VAD step at 16 kHz (32 ms)
CONTEXT = 64


class SileroVAD:
    def __init__(self, model_path=None, threshold: float = config.VAD_THRESHOLD):
        path = model_path or config.VAD_MODEL
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), sess_options=so,
                                         providers=["CPUExecutionProvider"])
        self.names = {i.name for i in self.sess.get_inputs()}
        self.threshold = threshold

    def speech_mask(self, x: np.ndarray) -> np.ndarray:
        n = len(x) // FRAME
        probs = np.zeros(n, dtype=np.float32)
        sr = np.array(config.SAMPLE_RATE, dtype=np.int64)
        if "state" in self.names:                       # Silero v5
            state = np.zeros((2, 1, 128), dtype=np.float32)
            ctx = np.zeros((1, CONTEXT), dtype=np.float32)
            for i in range(n):
                chunk = x[i * FRAME:(i + 1) * FRAME][None, :].astype(np.float32)
                inp = np.concatenate([ctx, chunk], axis=1)
                out, state = self.sess.run(None, {"input": inp, "state": state, "sr": sr})
                ctx = inp[:, -CONTEXT:]
                probs[i] = float(out.reshape(-1)[0])
        else:                                           # Silero v4 (h / c)
            h = np.zeros((2, 1, 64), dtype=np.float32)
            c = np.zeros((2, 1, 64), dtype=np.float32)
            for i in range(n):
                chunk = x[i * FRAME:(i + 1) * FRAME][None, :].astype(np.float32)
                out, h, c = self.sess.run(None, {"input": chunk, "sr": sr, "h": h, "c": c})
                probs[i] = float(out.reshape(-1)[0])
        return probs >= self.threshold
