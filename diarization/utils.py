"""utils.py — shared helpers (logging, timing)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(f"diarization_ecapa.{name}")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)-7s %(name)s | %(message)s", "%H:%M:%S"
        ))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


class Stopwatch:
    """Context manager: `with Stopwatch() as sw: ...; sw.elapsed` in seconds."""

    def __enter__(self) -> "Stopwatch":
        self._t0 = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed = time.perf_counter() - self._t0


@dataclass
class RTFMeter:
    """Accumulates processing time against audio time to report Real-Time
    Factor. RTF = processing_time / audio_time. RTF < 1 means faster than
    real time; project target is < 0.5, ideally < 0.25."""

    processing_time: float = 0.0
    audio_time: float = 0.0
    _stage_time: dict[str, float] = field(default_factory=dict)

    def add(self, processing_s: float, audio_s: float) -> None:
        self.processing_time += processing_s
        self.audio_time += audio_s

    def add_stage(self, name: str, seconds: float) -> None:
        self._stage_time[name] = self._stage_time.get(name, 0.0) + seconds

    @property
    def rtf(self) -> float:
        return self.processing_time / self.audio_time if self.audio_time else 0.0

    def report(self) -> str:
        lines = [
            "Latency Report", "-" * 40,
            f"Audio time      : {self.audio_time:.2f} s",
            f"Processing time : {self.processing_time:.2f} s",
            f"RTF             : {self.rtf:.3f}  "
            f"({'faster' if self.rtf < 1 else 'slower'} than real-time)",
        ]
        if self._stage_time:
            lines.append("Per-stage:")
            for name, secs in sorted(self._stage_time.items(), key=lambda kv: -kv[1]):
                share = secs / self.processing_time if self.processing_time else 0
                lines.append(f"  {name:<12}: {secs:7.3f} s ({share:5.1%})")
        return "\n".join(lines)
