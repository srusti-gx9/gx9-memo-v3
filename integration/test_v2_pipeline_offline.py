"""
test_v2_pipeline_offline.py

Diagnostic script: feeds a KNOWN-GOOD recording (one we've already proven
contains real speech via the standalone Whisper test) through the EXACT
same StreamingPipeline.feed_chunk() path that
meeting_bot_diarization_integration_v2.py uses for live audio.

Purpose: isolate whether the bug is in:
  (a) VAD/StreamingPipeline/feed_chunk() itself, or
  (b) something specific to the live parec/resampling path

If this script DOES produce Speaker N output -> the bug is in live capture
(parec, resampling, or the read loop), not in the pipeline itself.

If this script does NOT produce any output either -> the bug is in
StreamingPipeline/VAD/feed_chunk() itself, regardless of audio source.

Usage:
    cd <project-root>/integration
    python3 test_v2_pipeline_offline.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIARIZATION_ROOT = PROJECT_ROOT / "diarization"
sys.path.insert(0, str(DIARIZATION_ROOT))

from config import PipelineConfig
from streaming.streaming_pipeline import StreamingPipeline
from streaming.chunk_processor import ProcessedTurn

# The known-good 16kHz mono recording -- already proven to contain real
# speech via the standalone faster-whisper test.
AUDIO_PATH = (
    PROJECT_ROOT / "meeting_bot" / "audio_files" / "wav"
    / "meeting_20260817_131708_16k.wav"
)

turns_received = []

def on_turn(result: ProcessedTurn) -> None:
    turns_received.append(result)
    print(f"\n[{result.start:.2f}s - {result.end:.2f}s] Speaker {result.speaker + 1}"
          f"{'  (new speaker)' if result.is_new_speaker else ''}")
    if result.text:
        print(f"  {result.text}")


def main():
    if not AUDIO_PATH.exists():
        print(f"ERROR: audio file not found: {AUDIO_PATH}")
        print("Edit AUDIO_PATH in this script to point at a real 16kHz mono WAV.")
        sys.exit(1)

    print(f"Loading audio: {AUDIO_PATH}")
    audio, sr = sf.read(str(AUDIO_PATH), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    print(f"Sample rate: {sr}, Duration: {len(audio)/sr:.2f}s")

    if sr != 16000:
        print(f"WARNING: expected 16000Hz, got {sr}Hz. This script assumes 16kHz input.")

    print("\nLoading Whisper model (base, CPU)... this can take 15-30s, please wait.")
    cfg = PipelineConfig()
    pipeline = StreamingPipeline(cfg, on_turn=on_turn)
    print("Model loaded.\n")

    print("Starting inference thread...")
    pipeline._running.set()
    import threading
    inference_thread = threading.Thread(target=pipeline._inference_loop, daemon=True)
    inference_thread.start()

    # Feed in 100ms chunks, same chunk size the live integration uses,
    # to reproduce its exact behavior.
    chunk_samples = int(0.1 * sr)  # 100ms
    print(f"Feeding audio in {chunk_samples}-sample (100ms) chunks...\n")

    for i in range(0, len(audio), chunk_samples):
        chunk = audio[i:i + chunk_samples]
        if len(chunk) == 0:
            continue
        pipeline.feed_chunk(chunk)
        # Small sleep to avoid slamming the queue instantly -- roughly
        # mimics live pacing without actually waiting real-time.
        time.sleep(0.01)

    print("\nAll audio fed. Waiting 5s for final inference to complete...")
    time.sleep(5)

    print("\nStopping pipeline...")
    pipeline.stop()

    print("\n" + "=" * 60)
    print(f"RESULT: {len(turns_received)} speaker turns received")
    print("=" * 60)

    if len(turns_received) == 0:
        print("\n*** NO TURNS PRODUCED ***")
        print("This means the bug is in StreamingPipeline/VAD/feed_chunk()")
        print("itself -- NOT in live parec capture or resampling.")
    else:
        print("\nTurns WERE produced from this known-good audio.")
        print("This means StreamingPipeline itself works correctly.")
        print("The bug is therefore likely in the LIVE capture path")
        print("(parec output format, resampling, or the read loop) in")
        print("meeting_bot_diarization_integration_v2.py.")


if __name__ == "__main__":
    main()
