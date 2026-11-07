"""
preprocessing/vad.py — stateful streaming Silero VAD + turn-boundary
segmenter, combined into one file per this project's structure.

Silero v5 ONNX signature (verified against the shipped model):
    inputs : input [batch, samples], state [2, batch, 128], sr int64 scalar
    outputs: output [batch, 1] (speech prob), stateN [2, batch, 128]

Streaming contract: the model consumes a `window_samples` hop (512 @ 16 kHz)
PLUS a 64-sample context carried from the previous window's tail -- the
tensor fed is [context(64) + window(512)] = 576 samples. Feeding a bare
512-sample window makes the model report ~0 speech everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import ThreadConfig, VADConfig
from onnx_session import make_session


class SileroVAD:
    """Low-level stateful Silero VAD: one 512-sample window -> speech prob."""

    def __init__(self, cfg: VADConfig, threads: ThreadConfig, sample_rate: int = 16000) -> None:
        self._cfg = cfg
        self._sess = make_session(cfg.model_path, threads)
        self._sr = np.array(sample_rate, dtype=np.int64)
        self.window_samples = cfg.window_samples

        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context_size = 64
        self._context = np.zeros(self._context_size, dtype=np.float32)
        self._inp = np.zeros((1, self._context_size + cfg.window_samples), dtype=np.float32)

        self._out_names = [o.name for o in self._sess.get_outputs()]

    def reset_states(self) -> None:
        self._state.fill(0.0)
        self._context.fill(0.0)

    def __call__(self, window: np.ndarray) -> float:
        if window.shape[0] != self._cfg.window_samples:
            raise ValueError(
                f"Silero requires exactly {self._cfg.window_samples} samples, "
                f"got {window.shape[0]}"
            )
        self._inp[0, : self._context_size] = self._context
        self._inp[0, self._context_size :] = window
        out, self._state = self._sess.run(
            self._out_names, {"input": self._inp, "state": self._state, "sr": self._sr}
        )
        self._context[:] = window[-self._context_size :]
        prob = float(out[0, 0])
        
        # VAD probability debug output disabled for clean live transcript display.
        # print(
        #     f"[VAD] prob={prob:.3f}",
        #     flush=True,
        # )
        
        return prob

@dataclass(frozen=True)
class SpeechTurn:
    """A finalized speech region, in absolute sample indices."""

    start_sample: int
    end_sample: int

    def duration(self, sample_rate: int) -> float:
        return (self.end_sample - self.start_sample) / sample_rate


class SpeechSegmenter:
    """Turns per-window VAD probabilities into padded, hysteretic speech turns."""

    def __init__(self, vad: SileroVAD, cfg: VADConfig, sample_rate: int) -> None:
        self._vad = vad
        self._win = cfg.window_samples
        self._threshold = cfg.threshold
        self._neg_threshold = max(cfg.threshold - 0.15, 0.01)
        self._sr = sample_rate

        self._min_speech = int(sample_rate * cfg.min_speech_ms / 1000)
        self._min_silence = int(sample_rate * cfg.min_silence_ms / 1000)
        self._pad = int(sample_rate * cfg.speech_pad_ms / 1000)

        self._carry = np.zeros(0, dtype=np.float32)
        self._abs_pos = 0

        self._triggered = False
        self._cur_start = 0
        self._temp_end = 0

    def reset(self) -> None:
        self._vad.reset_states()
        self._carry = np.zeros(0, dtype=np.float32)
        self._abs_pos = 0
        self._triggered = False
        self._cur_start = 0
        self._temp_end = 0

    def process(self, samples: np.ndarray) -> list[SpeechTurn]:
        turns: list[SpeechTurn] = []
        buf = samples if self._carry.size == 0 else np.concatenate((self._carry, samples))
        n_windows = buf.shape[0] // self._win
        for w in range(n_windows):
            window = buf[w * self._win : (w + 1) * self._win]
            prob = self._vad(window)
            self._step(prob, turns)
            self._abs_pos += self._win

        consumed = n_windows * self._win
        self._carry = buf[consumed:].copy()
        return turns

    def _step(self, prob: float, turns: list[SpeechTurn]) -> None:
        win_start = self._abs_pos
        win_end = self._abs_pos + self._win

        if prob >= self._threshold:
            if self._temp_end:
                self._temp_end = 0
            if not self._triggered:
                self._triggered = True
                self._cur_start = win_start
            return

        if self._triggered and prob < self._neg_threshold:
            if not self._temp_end:
                self._temp_end = win_end
            if win_end - self._temp_end >= self._min_silence:
                self._finalize(self._temp_end, turns)
                self._triggered = False
                self._temp_end = 0

    def _finalize(self, unpadded_end: int, turns: list[SpeechTurn]) -> None:
        if unpadded_end - self._cur_start < self._min_speech:
            return
        start = max(0, self._cur_start - self._pad)
        end = unpadded_end + self._pad
        turns.append(SpeechTurn(start, end))

    def flush(self) -> list[SpeechTurn]:
        turns: list[SpeechTurn] = []
        if self._triggered:
            end = self._temp_end or self._abs_pos
            self._finalize(end, turns)
            self._triggered = False
        return turns
