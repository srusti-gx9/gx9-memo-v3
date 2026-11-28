"""
offline/offline_pipeline.py — batch (whole-file) speaker diarization.

Simpler than the live streaming pipeline (streaming/streaming_pipeline.py):
reads the whole WAV up front and feeds it through VAD -> embedding ->
diarization in fixed-size chunks, with no ring-buffer/threading machinery
(that's only needed to simulate realistic mic timing for the live path).
The turn-handling logic includes a `_last_label` persistence fix for
short (<1.5s) turns that would otherwise be silently dropped.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from config import PipelineConfig
from diarization.diarization import SpeakerDiarizer
from embedding.embedding import EmbeddingExtractor
from asr.transcriber import build_asr_backend
from preprocessing.audio_utils import load_wav
from preprocessing.vad import SileroVAD, SpeechSegmenter
from utils import RTFMeter, Stopwatch, get_logger
from .segments import Segment, merge_consecutive
try:
    from voice_identity.runtime import load_enrolled_profiles
except Exception:  # voice enrollment is optional
    def load_enrolled_profiles():
        return None

_log = get_logger("offline_pipeline")

_CHUNK_SAMPLES = 1600  # 100ms @ 16kHz -- arbitrary feed granularity for the batch loop


class OfflinePipeline:
    """Batch speaker diarization + transcription over a WAV file."""

    def __init__(self, cfg: PipelineConfig | None = None) -> None:
        self.cfg = cfg or PipelineConfig()
        sr = self.cfg.audio.sample_rate

        self._vad = SileroVAD(self.cfg.vad, self.cfg.threads, sr)
        self._segmenter = SpeechSegmenter(self._vad, self.cfg.vad, sr)
        self._embedder = EmbeddingExtractor(self.cfg.embedding, self.cfg.threads, sr)
        self._diarizer = SpeakerDiarizer(self.cfg.threshold, profiles=load_enrolled_profiles())
        self._asr = build_asr_backend(self.cfg.asr, self.cfg.threads)

        self._sr = sr
        self._signal: np.ndarray = np.zeros(0, dtype=np.float32)
        self._segments: list[Segment] = []
        self._meter = RTFMeter()
        self._last_label: int | None = None  # persists across turns -- the fix
        self._last_text = ""  # display name of the last label
        self._pending = []  # (segment index, pending candidate) awaiting confirmation
        self._last_cand = None

    def run_file(self, path: str) -> dict:
        """Diarize a WAV file. Returns metadata (segments, num_speakers, rtf)."""
        self._reset_run()

        audio, sr = load_wav(path, self._sr)
        self._signal = audio
        audio_seconds = len(audio) / sr

        with Stopwatch() as sw:
            for i in range(0, len(audio), _CHUNK_SAMPLES):
                chunk = audio[i : i + _CHUNK_SAMPLES]
                with Stopwatch() as vad_sw:
                    turns = self._segmenter.process(chunk)
                self._meter.add_stage("vad", vad_sw.elapsed)
                for t in turns:
                    self._process_turn(t.start_sample, t.end_sample)
            for t in self._segmenter.flush():
                self._process_turn(t.start_sample, t.end_sample)
        self._meter.add(sw.elapsed, audio_seconds)

        merged = merge_consecutive(self._segments)

        with Stopwatch() as asr_sw:
            for seg in merged:
                a, b = int(seg.start * sr), int(seg.end * sr)
                seg.text = self._asr.transcribe(self._signal[a:b], sr)
        self._meter.add_stage("asr", asr_sw.elapsed)

        meta = {
            "uri": Path(path).stem,
            "num_speakers": len({s.speaker for s in merged}),
            "segments": [
                {"speaker": s.speaker+1, "label": s.label or f"Speaker {s.speaker + 1}", "start": round(s.start, 3), "end": round(s.end, 3),
                 "text": s.text}
                for s in merged
            ],
            "rtf": round(self._meter.rtf, 4),
        }
        self._log_report(merged)
        return meta

    def _process_turn(self, start_sample: int, end_sample: int) -> None:
        start_sample = max(0, start_sample)
        end_sample = min(end_sample, self._signal.shape[0])
        if end_sample <= start_sample:
            return

        clip = self._signal[start_sample:end_sample]
        # Split a long turn into embedding windows so an intra-turn speaker
        # change (no silence between) can still be resolved.
        win = max(self.cfg.embedding.min_embed_seconds, 3.0)
        n_win = max(1, int(math.floor(clip.shape[0] / (win * self._sr))))
        bounds = np.linspace(start_sample, end_sample, n_win + 1).astype(int)

        for i in range(n_win):
            a, b = int(bounds[i]), int(bounds[i + 1])
            sub = self._signal[a:b]
            with Stopwatch() as sw:
                emb = self._embedder.embed_samples(sub)
            self._meter.add_stage("embed", sw.elapsed)
            a_t, b_t = a / self._sr, b / self._sr
            if emb is None:
                # Too short to embed reliably: attribute to whoever was
                # speaking last (persists across turns) instead of
                # inventing a speaker or silently dropping it.
                label = self._last_label
                if label is None:
                    continue
            else:
                with Stopwatch() as sw:
                    result = self._diarizer.assign(emb, b_t - a_t)
                self._meter.add_stage("cluster", sw.elapsed)
                label = result.speaker_id
                self._last_text = self._diarizer.label_for(result)
                self._last_cand = None
                if (result.reason == "candidate pending"
                        and self._last_text == self._diarizer.UNIDENTIFIED):
                    self._last_cand = self._diarizer.last_candidate
                elif result.reason == "new speaker":
                    self._relabel_pending(self._diarizer.last_candidate, label, self._last_text)
            self._last_label = label
            self._segments.append(Segment(label, a_t, b_t, label=self._last_text))
            if self._last_cand is not None:
                self._pending.append((len(self._segments) - 1, self._last_cand))

    def _relabel_pending(self, cand, speaker_id, text) -> None:
        """A pending candidate just became a real speaker: give the turns that
        were waiting on it (shown as Unidentified) the new speaker's identity."""
        if cand is None:
            return
        keep = []
        for idx, c in self._pending:
            if c is cand:
                s = self._segments[idx]
                self._segments[idx] = Segment(speaker_id, s.start, s.end, label=text)
            else:
                keep.append((idx, c))
        self._pending = keep

    def _reset_run(self) -> None:
        self._segmenter.reset()
        self._diarizer.reset()
        self._signal = np.zeros(0, dtype=np.float32)
        self._segments = []
        self._meter = RTFMeter()
        self._last_label = None
        self._last_text = ""
        self._pending = []
        self._last_cand = None

    def _log_report(self, merged: list[Segment]) -> None:
        print("\n" + self._meter.report())
        print(f"\nSpeakers: {len({s.speaker for s in merged})}")
        print("\nMerged segments:")
        for seg in merged:
            print(f"  {seg}")
