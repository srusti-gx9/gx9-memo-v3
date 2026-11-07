"""
meeting_bot_diarization_integration.py

GX9 Memo integration:
    Google Meet / Meeting Bot
            ↓
    PulseAudio meet_sink.monitor
            ↓
          parec
            ↓
    44.1 kHz stereo PCM
            ↓
    16 kHz mono float32
            ↓
    Diarization StreamingPipeline
            ↓
    Speaker + timestamp + ASR transcript
            ↓
    Terminal (live) + transcript file (saved)

This file does not modify the existing meeting_bot or diarization
implementation. It only connects the live PulseAudio audio source
to the existing StreamingPipeline.

Usage:
    python3 meeting_bot_diarization_integration.py [transcript_output_path]

If no path is given, a timestamped file is created under
../meeting_bot/audio_files/wav/<timestamp>_transcript.txt
"""

from __future__ import annotations

import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

import numpy as np


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIARIZATION_ROOT = PROJECT_ROOT / "diarization"

# Allow imports from the existing diarization project.
sys.path.insert(0, str(DIARIZATION_ROOT))


# ============================================================
# Existing diarization pipeline
# ============================================================

from config import PipelineConfig
from streaming.streaming_pipeline import StreamingPipeline
from streaming.chunk_processor import ProcessedTurn


# ============================================================
# Audio configuration
# ============================================================

SOURCE_RATE = 44100
TARGET_RATE = 16000

CHANNELS_IN = 2
BYTES_PER_SAMPLE = 2  # signed int16

# 100 ms of 44.1 kHz audio
CHUNK_SAMPLES_PER_CHANNEL = 4410


# ============================================================
# Transcript file setup
# ============================================================

if len(sys.argv) > 1:
    TRANSCRIPT_PATH = Path(sys.argv[1])
else:
    _ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    TRANSCRIPT_PATH = (
        PROJECT_ROOT / "meeting_bot" / "audio_files" / "wav" / f"{_ts}_transcript.txt"
    )

TRANSCRIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
_transcript_file = open(TRANSCRIPT_PATH, "w", encoding="utf-8")
_transcript_file.write("GX9 MEMO - MEETING TRANSCRIPT\n")
_transcript_file.write("=" * 29 + "\n\n")
_transcript_file.write(f"Session started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
_transcript_file.flush()


# ============================================================
# Audio conversion
# ============================================================

try:
    from scipy.signal import resample_poly
except ImportError:
    print("ERROR: scipy is required.")
    print("Install with:")
    print("    pip install scipy")
    sys.exit(1)


def resample_to_16k_mono(
    stereo_int16: np.ndarray,
) -> np.ndarray:
    """
    Convert:
        44.1 kHz stereo int16

    Into:
        16 kHz mono float32
    """

    # int16 -> float32
    stereo_f32 = stereo_int16.astype(np.float32) / 32768.0

    # Stereo -> mono
    mono_f32 = stereo_f32.mean(axis=1)

    # 44.1 kHz -> 16 kHz
    resampled = resample_poly(
        mono_f32,
        up=160,
        down=441,
    )

    return resampled.astype(np.float32)


# ============================================================
# Diarization + ASR callback
# ============================================================

def on_turn(result: ProcessedTurn) -> None:
    """
    Called automatically by StreamingPipeline whenever a speech
    turn has been processed. Prints to terminal AND appends to
    the transcript file, immediately (flushed), so the file is
    always up to date even if the process is killed abruptly.
    """

    start_min, start_sec = divmod(
        int(result.start),
        60,
    )

    end_min, end_sec = divmod(
        int(result.end),
        60,
    )

    new_speaker = (
        "  (new speaker)"
        if result.is_new_speaker
        else ""
    )

    header = (
        f"[{start_min:02d}:{start_sec:02d}"
        f" - "
        f"{end_min:02d}:{end_sec:02d}] "
        f"Speaker {result.speaker + 1}"
        f"{new_speaker}"
    )

    print(f"\n{header}", flush=True)
    if result.text:
        print(f"  {result.text}", flush=True)

    # Save to transcript file too -- skip empty-text turns (silence/blip
    # segments) so the saved file reads cleanly, matching the requested
    # format.
    if result.text:
        _transcript_file.write(f"{header}\n")
        _transcript_file.write(f"{result.text}\n\n")
        _transcript_file.flush()


# ============================================================
# Main
# ============================================================

def main() -> None:

    print("=" * 65)
    print(" GX9 Memo - Meeting Bot → Diarization Integration")
    print("=" * 65)

    print()
    print("Project root:")
    print(f"  {PROJECT_ROOT}")

    print()
    print("Audio source:")
    print("  meet_sink.monitor")

    print()
    print("Transcript will be saved to:")
    print(f"  {TRANSCRIPT_PATH}")

    print()
    print("Audio conversion:")
    print("  44.1 kHz stereo int16")
    print("        ↓")
    print("  16 kHz mono float32")

    print()
    print("Press Ctrl+C to stop.")
    print("=" * 65)
    print()

    # --------------------------------------------------------
    # Create existing StreamingPipeline
    # --------------------------------------------------------

    print("Loading Whisper model (base, CPU)...")
    print("This can take 15-30 seconds on first run -- this is NORMAL,")
    print("not stuck. Please wait, do not press Ctrl+C yet.")
    print()

    cfg = PipelineConfig()

    pipeline = StreamingPipeline(
        cfg,
        on_turn=on_turn,
    )

    print("Model loaded. Ready.")
    print()

    # --------------------------------------------------------
    # Read live Meet audio from PulseAudio
    # --------------------------------------------------------

    bytes_per_chunk = (
        CHUNK_SAMPLES_PER_CHANNEL
        * CHANNELS_IN
        * BYTES_PER_SAMPLE
    )

    try:

        parec_proc = subprocess.Popen(
            [
                "parec",
                "--device=meet_sink.monitor",
                "--format=s16le",
                f"--rate={SOURCE_RATE}",
                f"--channels={CHANNELS_IN}",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    except FileNotFoundError:

        print()
        print("ERROR: parec was not found.")
        print()
        print("Check that PulseAudio/PipeWire tools are installed.")
        sys.exit(1)


    if parec_proc.stdout is None:
        print("ERROR: Could not access parec audio stream.")
        parec_proc.terminate()
        sys.exit(1)


    print("parec started.")
    print("Listening to live Google Meet audio...")
    print()


    inference_thread = None


    try:

        while True:

            # ------------------------------------------------
            # Read approximately 100 ms of live audio
            # ------------------------------------------------

            raw = parec_proc.stdout.read(
                bytes_per_chunk
            )

            if not raw:
                print("Audio stream ended.")
                break


            # ------------------------------------------------
            # Convert raw bytes -> int16 stereo
            # ------------------------------------------------

            sample_count = len(raw) // (
                CHANNELS_IN * BYTES_PER_SAMPLE
            )

            if sample_count <= 0:
                continue


            # Make sure we only process complete frames.
            raw = raw[
                :sample_count
                * CHANNELS_IN
                * BYTES_PER_SAMPLE
            ]


            stereo_int16 = np.frombuffer(
                raw,
                dtype=np.int16,
            ).reshape(
                -1,
                CHANNELS_IN,
            )


            # ------------------------------------------------
            # Convert to diarization format
            # ------------------------------------------------

            mono_16k = resample_to_16k_mono(
                stereo_int16
            )


            # ------------------------------------------------
            # Start StreamingPipeline inference thread
            # ------------------------------------------------

            if not pipeline._running.is_set():

                pipeline._running.set()

                inference_thread = threading.Thread(
                    target=pipeline._inference_loop,
                    daemon=True,
                )

                inference_thread.start()


            # ------------------------------------------------
            # Feed live audio to existing diarization pipeline
            # ------------------------------------------------

            pipeline.feed_chunk(
                mono_16k
            )


    except KeyboardInterrupt:

        print()
        print("Stopping live integration...")


    finally:

        # ----------------------------------------------------
        # Stop parec
        # ----------------------------------------------------

        try:
            parec_proc.terminate()
            parec_proc.wait(timeout=2)
        except Exception:
            try:
                parec_proc.kill()
            except Exception:
                pass


        # ----------------------------------------------------
        # Stop diarization pipeline
        # ----------------------------------------------------

        try:
            pipeline.stop()
        except Exception as exc:
            print(
                f"Warning while stopping pipeline: {exc}"
            )

        # ----------------------------------------------------
        # Close transcript file
        # ----------------------------------------------------

        try:
            _transcript_file.write(
                f"\nSession ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            )
            _transcript_file.flush()
            _transcript_file.close()
        except Exception:
            pass

        print()
        print("=" * 65)
        print(" Live integration stopped.")
        print(f" Transcript saved to: {TRANSCRIPT_PATH}")
        print("=" * 65)


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()
