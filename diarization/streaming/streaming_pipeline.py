"""
streaming/streaming_pipeline.py — continuous live diarization.

Threads:
  T1 capture   : source.read() -> bounded queue (never blocked by inference)
  T2 inference : VAD/endpointing -> ChunkProcessor.process() -> on_turn callback

Uses a plain bounded queue.Queue rather than a lock-free SPSC ring buffer --
same correctness guarantees for this project's purposes (mic is never
blocked by inference), less code to get subtly wrong.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Callable

import numpy as np

from config import PipelineConfig
from diarization.diarization import SpeakerDiarizer
from embedding.embedding import EmbeddingExtractor
from asr.transcriber import build_asr_backend
from preprocessing.vad import SileroVAD, SpeechSegmenter
from utils import get_logger
from .chunk_processor import ChunkProcessor, ProcessedTurn

_log = get_logger("streaming_pipeline")

_HISTORY_SECONDS = 60.0


class _AudioHistory:
    """Bounded rolling buffer so a finalized turn's audio can be sliced out
    by absolute sample index, without keeping the whole stream in memory."""

    def __init__(self, capacity_samples: int) -> None:
        self._cap = capacity_samples
        self._buf = np.zeros(0, dtype=np.float32)
        self._buf_start = 0  # absolute sample index of _buf[0]

    def write(self, chunk: np.ndarray) -> None:
        self._buf = np.concatenate((self._buf, chunk)) if self._buf.size else chunk.copy()
        if self._buf.shape[0] > self._cap:
            drop = self._buf.shape[0] - self._cap
            self._buf = self._buf[drop:]
            self._buf_start += drop

    def get(self, start_abs: int, end_abs: int) -> np.ndarray:
        a = max(0, start_abs - self._buf_start)
        b = max(0, end_abs - self._buf_start)
        return self._buf[a:b]


class StreamingPipeline:
    """Continuous live diarization until stop(). Feed audio via feed_chunk()
    (websocket use) or drive a MicrophoneSource/SimulatedMicSource via run()."""

    def __init__(self, cfg: PipelineConfig | None = None, *,
                  on_turn: Callable[[ProcessedTurn], None] | None = None) -> None:
        self.cfg = cfg or PipelineConfig()
        sr = self.cfg.audio.sample_rate
        self._sr = sr
        self._on_turn = on_turn

        self._vad = SileroVAD(self.cfg.vad, self.cfg.threads, sr)
        self._segmenter = SpeechSegmenter(self._vad, self.cfg.vad, sr)
        embedder = EmbeddingExtractor(self.cfg.embedding, self.cfg.threads, sr)
        diarizer = SpeakerDiarizer(self.cfg.threshold)
        asr = build_asr_backend(self.cfg.asr, self.cfg.threads)
        # Match offline's exact window formula for parity -- see offline_pipeline.py's _process_turn
        window_seconds = max(self.cfg.embedding.min_embed_seconds, 3.0)
        self._processor = ChunkProcessor(embedder, diarizer, asr, window_seconds=window_seconds)
        self._history = _AudioHistory(int(_HISTORY_SECONDS * sr))

        self._turn_q: "queue.Queue" = queue.Queue(maxsize=64)
        self._running = threading.Event()
        self._threads: list[threading.Thread] = []

    # ------------------------------------------------------- feed (pull-free)
    def feed_chunk(self, chunk: np.ndarray) -> None:
        """Feed one chunk of float32 audio (any size). Runs VAD inline --
        call this from your own I/O thread (e.g. a websocket receive loop)."""
        self._history.write(chunk)
        try:
            turns = self._segmenter.process(chunk)
        except Exception as e:  # noqa: BLE001 -- never let one bad chunk kill the stream
            _log.debug("VAD error: %s", e)
            return
        for t in turns:
            self._enqueue_turn(t.start_sample, t.end_sample)

    def _enqueue_turn(self, start_abs: int, end_abs: int) -> None:
        try:
            self._turn_q.put_nowait((start_abs, end_abs))
        except queue.Full:
            try:
                self._turn_q.get_nowait()
            except queue.Empty:
                pass
            self._turn_q.put_nowait((start_abs, end_abs))

    # -------------------------------------------------------- pull-mode run
    def run(self, source) -> None:
        """Drive from a MicrophoneSource/SimulatedMicSource. Blocks until stop()."""
        source.start()
        self._running.set()
        self._threads = [threading.Thread(target=self._inference_loop, daemon=True)]
        for t in self._threads:
            t.start()
        print("Listening... (Ctrl+C to stop)", flush=True)
        try:
            while self._running.is_set():
                chunk = source.read(timeout=1.0)
                if chunk is None:
                    break  # end of stream (non-looping source) -- stop, don't spin forever
                self.feed_chunk(chunk)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()
            source.close()

    def _inference_loop(self) -> None:
        while self._running.is_set() or not self._turn_q.empty():
            try:
                start_abs, end_abs = self._turn_q.get(timeout=0.5)
            except queue.Empty:
                continue
            audio = self._history.get(start_abs, end_abs)
            results = self._processor.process(audio, self._sr, start_abs, end_abs)
            for result in results:
                if self._on_turn:
                    try:
                        self._on_turn(result)
                    except Exception:  # noqa: BLE001 -- observer errors never break the stream
                        pass

    def stop(self) -> None:
        if not self._running.is_set():
            return
        self._running.clear()
        for t in self._threads:
            t.join(timeout=5)
        # Flush any open turn.
        for turn in self._segmenter.flush():
            self._enqueue_turn(turn.start_sample, turn.end_sample)
        while not self._turn_q.empty():
            start_abs, end_abs = self._turn_q.get()
            audio = self._history.get(start_abs, end_abs)
            results = self._processor.process(audio, self._sr, start_abs, end_abs)
            for result in results:
                if self._on_turn:
                    self._on_turn(result)
        print("Shutdown complete.", flush=True)

    def reset(self) -> None:
        self._segmenter.reset()
        self._processor.reset()
