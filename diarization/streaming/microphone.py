"""
streaming/microphone.py — live microphone and simulated (real-time-paced WAV)
audio sources for the streaming pipeline.
"""

from __future__ import annotations

import queue
import threading
import time

import numpy as np

from utils import get_logger

_log = get_logger("streaming.microphone")


class MicrophoneSource:
    """Live mic capture via sounddevice/PortAudio. The callback only copies
    into a bounded queue -- no processing on the audio thread."""

    def __init__(self, device: int | None, samplerate: int, block_ms: int = 100) -> None:
        import sounddevice as sd

        self._sr = samplerate
        self._block = int(samplerate * block_ms / 1000)
        self._q: queue.Queue = queue.Queue(maxsize=64)
        self._closed = False

        def callback(indata, frames, time_info, status):
            if status:
                _log.debug("mic status: %s", status)
            try:
                self._q.put_nowait(indata[:, 0].copy())
            except queue.Full:
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    pass
                self._q.put_nowait(indata[:, 0].copy())

        self._stream = sd.InputStream(
            samplerate=samplerate, channels=1, dtype="float32",
            blocksize=self._block, device=device, callback=callback,
        )

    def start(self) -> None:
        self._closed = False
        self._stream.start()

    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        """Blocks until audio is available. Only returns None once close()
        has been called -- a momentary empty queue is NOT end-of-stream for
        a live mic, unlike a finite SimulatedMicSource."""
        while not self._closed:
            try:
                return self._q.get(timeout=timeout)
            except queue.Empty:
                continue
        return None

    def close(self) -> None:
        self._closed = True
        self._stream.stop()
        self._stream.close()


class SimulatedMicSource:
    """Plays a WAV file back at real-time pace (as if it were a live mic) --
    for testing the streaming path without an actual microphone."""

    def __init__(self, path: str, sample_rate: int, block_ms: int = 100, loop: bool = False) -> None:
        from preprocessing.audio_utils import load_wav

        self._audio, self._sr = load_wav(path, sample_rate)
        self._block = int(sample_rate * block_ms / 1000)
        self._pos = 0
        self._loop = loop
        self._block_ms = block_ms

    def start(self) -> None:
        pass  # nothing to start; read() paces itself

    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        if self._pos >= len(self._audio):
            if self._loop:
                self._pos = 0
            else:
                return None
        end = min(self._pos + self._block, len(self._audio))
        block = self._audio[self._pos : end]
        self._pos = end
        if len(block) < self._block:
            block = np.pad(block, (0, self._block - len(block)))
        time.sleep(self._block_ms / 1000.0)  # real-time pacing
        return block

    def close(self) -> None:
        pass
