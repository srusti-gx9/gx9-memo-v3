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

This file does not modify the existing meeting_bot or diarization
implementation. It only connects the live PulseAudio audio source
to the existing StreamingPipeline.
"""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

import numpy as np


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIARIZATION_ROOT = PROJECT_ROOT.parent / "diarization"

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
    turn has been processed.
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

    print(
        f"\n[{start_min:02d}:{start_sec:02d}"
        f" - "
        f"{end_min:02d}:{end_sec:02d}] "
        f"Speaker {result.speaker + 1}"
        f"{new_speaker}",
        flush=True,
    )

    if result.text:
        print(
            f"  {result.text}",
            flush=True,
        )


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
    print("Audio conversion:")
    print("  44.1 kHz stereo int16")
    print("        ↓")
    print("  16 kHz mono float32")

    print()
    print("Destination:")
    print("  Diarization StreamingPipeline")

    print()
    print("Output:")
    print("  Speaker + timestamp + ASR transcript")

    print()
    print("Press Ctrl+C to stop.")
    print("=" * 65)
    print()


    # --------------------------------------------------------
    # Create existing StreamingPipeline
    # --------------------------------------------------------

    cfg = PipelineConfig()

    pipeline = StreamingPipeline(
        cfg,
        on_turn=on_turn,
    )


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


        print()
        print("=" * 65)
        print(" Live integration stopped.")
        print("=" * 65)


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()
