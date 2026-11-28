"""
streaming_pipeline_meeting.py

GX9 Memo - V3 Streaming Diarization + ASR Pipeline

Pipeline:

    16 kHz mono float32 audio
              |
              v
          Silero VAD
              |
              v
       Speech segmentation
              |
              v
      Speaker embedding
              |
              v
       Speaker diarization
              |
              v
           Whisper
              |
              v
      ProcessedTurn callback

V3 changes:
    1. Clean start()/stop() lifecycle.
    2. No direct manipulation of _running from integration code.
    3. Thread-safe streaming inference.
    4. Flushes the final speech segment during shutdown.
    5. Keeps the existing VAD -> diarization -> ASR architecture.
"""

from __future__ import annotations

import queue
import threading
from typing import Callable

import numpy as np

from config import PipelineConfig
from diarization.diarization import SpeakerDiarizer
from embedding.embedding import EmbeddingExtractor
from asr.transcriber import build_asr_backend
from preprocessing.vad import SileroVAD, SpeechSegmenter
from utils import get_logger
from .chunk_processor import ChunkProcessor, ProcessedTurn
try:
    from voice_identity.runtime import load_enrolled_profiles
except Exception:  # voice enrollment is optional
    def load_enrolled_profiles():
        return None


_log = get_logger("streaming_pipeline_meeting")

_HISTORY_SECONDS = 60.0


class _AudioHistory:
    """
    Rolling audio buffer.

    Keeps enough recent audio so that when VAD finalizes a speech
    segment, the corresponding audio can be retrieved using the
    absolute sample indices.
    """

    def __init__(self, capacity_samples: int) -> None:
        self._cap = capacity_samples
        self._buf = np.zeros(0, dtype=np.float32)
        self._buf_start = 0

    def write(self, chunk: np.ndarray) -> None:
        if self._buf.size:
            self._buf = np.concatenate((self._buf, chunk))
        else:
            self._buf = chunk.copy()

        if self._buf.shape[0] > self._cap:
            drop = self._buf.shape[0] - self._cap
            self._buf = self._buf[drop:]
            self._buf_start += drop

    def get(self, start_abs: int, end_abs: int) -> np.ndarray:
        a = max(0, start_abs - self._buf_start)
        b = max(0, end_abs - self._buf_start)

        return self._buf[a:b]


class StreamingPipeline:
    """
    Continuous streaming diarization + ASR pipeline.

    Public interface:

        start()
        feed_chunk(audio)
        stop()

    Audio format expected by feed_chunk():

        float32
        mono
        16 kHz
        normalized approximately to [-1, 1]
    """

    def __init__(
        self,
        cfg: PipelineConfig | None = None,
        *,
        on_turn: Callable[[ProcessedTurn], None] | None = None,
    ) -> None:

        self.cfg = cfg or PipelineConfig()

        self._sr = self.cfg.audio.sample_rate
        self._on_turn = on_turn

        # ----------------------------------------------------
        # VAD
        # ----------------------------------------------------

        self._vad = SileroVAD(
            self.cfg.vad,
            self.cfg.threads,
            self._sr,
        )

        self._segmenter = SpeechSegmenter(
            self._vad,
            self.cfg.vad,
            self._sr,
        )

        # ----------------------------------------------------
        # Speaker embedding
        # ----------------------------------------------------

        embedder = EmbeddingExtractor(
            self.cfg.embedding,
            self.cfg.threads,
            self._sr,
        )

        # ----------------------------------------------------
        # Speaker diarization
        # ----------------------------------------------------

        diarizer = SpeakerDiarizer(
            self.cfg.threshold,
            profiles=load_enrolled_profiles(),
        )

        # ----------------------------------------------------
        # ASR
        # ----------------------------------------------------

        asr = build_asr_backend(
            self.cfg.asr,
            self.cfg.threads,
        )

        # Match offline pipeline's embedding window.
        window_seconds = max(
            self.cfg.embedding.min_embed_seconds,
            3.0,
        )

        self._processor = ChunkProcessor(
            embedder,
            diarizer,
            asr,
            window_seconds=window_seconds,
        )

        # ----------------------------------------------------
        # Audio history
        # ----------------------------------------------------

        self._history = _AudioHistory(
            int(_HISTORY_SECONDS * self._sr)
        )

        # ----------------------------------------------------
        # Inference queue
        # ----------------------------------------------------

        self._turn_q: "queue.Queue[tuple[int, int]]" = queue.Queue(
            maxsize=64
        )

        self._running = threading.Event()

        self._inference_thread: threading.Thread | None = None

        self._started = False

        self._stop_lock = threading.Lock()

    # ========================================================
    # START
    # ========================================================

    def start(self) -> None:
        """
        Start the inference thread.
        """

        if self._running.is_set():
            return

        self._running.set()
        self._started = True

        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            name="gx9-diarization-inference",
            daemon=True,
        )

        self._inference_thread.start()

        print(
            "[Pipeline] Streaming diarization + ASR started.",
            flush=True,
        )

    # ========================================================
    # FEED AUDIO
    # ========================================================

    def feed_chunk(self, chunk: np.ndarray) -> None:
        """
        Feed a chunk of 16 kHz mono float32 audio.
        """

        if chunk is None or chunk.size == 0:
            return

        if chunk.dtype != np.float32:
            chunk = chunk.astype(np.float32)

        if chunk.ndim != 1:
            chunk = np.asarray(chunk).reshape(-1)

        # ----------------------------------------------------
        # Store audio in rolling history.
        # ----------------------------------------------------

        self._history.write(chunk)

        # ----------------------------------------------------
        # VAD / speech segmentation.
        # ----------------------------------------------------

        try:
            turns = self._segmenter.process(chunk)

        except Exception as exc:
            _log.warning(
                "VAD processing error: %s",
                exc,
            )
            return

        # ----------------------------------------------------
        # Queue finalized speech turns.
        # ----------------------------------------------------

        for turn in turns:
            self._enqueue_turn(
                turn.start_sample,
                turn.end_sample,
            )

    # ========================================================
    # QUEUE TURN
    # ========================================================

    def _enqueue_turn(
        self,
        start_abs: int,
        end_abs: int,
    ) -> None:

        try:
            self._turn_q.put_nowait(
                (start_abs, end_abs)
            )

        except queue.Full:

            # Drop the oldest pending turn rather than blocking
            # the live audio capture thread.

            try:
                self._turn_q.get_nowait()
            except queue.Empty:
                pass

            try:
                self._turn_q.put_nowait(
                    (start_abs, end_abs)
                )
            except queue.Full:
                pass

    # ========================================================
    # INFERENCE THREAD
    # ========================================================

    def _inference_loop(self) -> None:

        while (
            self._running.is_set()
            or not self._turn_q.empty()
        ):

            try:
                start_abs, end_abs = self._turn_q.get(
                    timeout=0.5
                )

            except queue.Empty:
                continue

            try:
                audio = self._history.get(
                    start_abs,
                    end_abs,
                )

                if audio.size == 0:
                    continue

                results = self._processor.process(
                    audio,
                    self._sr,
                    start_abs,
                    end_abs,
                )

                for result in results:

                    if self._on_turn is not None:

                        try:
                            self._on_turn(result)

                        except Exception as exc:
                            _log.warning(
                                "Turn callback error: %s",
                                exc,
                            )

            except Exception as exc:

                _log.exception(
                    "Inference error: %s",
                    exc,
                )

    # ========================================================
    # STOP
    # ========================================================

    def stop(self) -> None:
        """
        Stop streaming and flush the final speech turn.
        """

        with self._stop_lock:

            if not self._started:
                return

            print(
                "[Pipeline] Stopping and finalizing remaining speech...",
                flush=True,
            )

            # ------------------------------------------------
            # Stop accepting new live inference work.
            # ------------------------------------------------

            self._running.clear()

            # ------------------------------------------------
            # Flush any speech currently open in VAD.
            # ------------------------------------------------

            try:
                final_turns = self._segmenter.flush()

                for turn in final_turns:

                    self._enqueue_turn(
                        turn.start_sample,
                        turn.end_sample,
                    )

            except Exception as exc:

                _log.warning(
                    "Unable to flush final speech segment: %s",
                    exc,
                )

            # ------------------------------------------------
            # Wait for inference thread to finish queued work.
            # ------------------------------------------------

            if self._inference_thread is not None:

                self._inference_thread.join(
                    timeout=10
                )

            # ------------------------------------------------
            # Safety drain.
            # ------------------------------------------------

            while True:

                try:
                    start_abs, end_abs = self._turn_q.get_nowait()

                except queue.Empty:
                    break

                try:
                    audio = self._history.get(
                        start_abs,
                        end_abs,
                    )

                    if audio.size == 0:
                        continue

                    results = self._processor.process(
                        audio,
                        self._sr,
                        start_abs,
                        end_abs,
                    )

                    for result in results:

                        if self._on_turn is not None:

                            try:
                                self._on_turn(result)

                            except Exception as exc:
                                _log.warning(
                                    "Final callback error: %s",
                                    exc,
                                )

                except Exception as exc:

                    _log.exception(
                        "Final inference error: %s",
                        exc,
                    )

            self._started = False
            self._inference_thread = None

            print(
                "[Pipeline] Shutdown complete.",
                flush=True,
            )

    # ========================================================
    # RESET
    # ========================================================

    def reset(self) -> None:

        self._segmenter.reset()
        self._processor.reset()
