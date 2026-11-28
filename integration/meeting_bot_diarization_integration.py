"""
======================================================================
GX9 MEMO V3
Meeting Capture -> VAD -> Speaker Diarization -> Whisper ASR
======================================================================

FILE:
    integration/meeting_bot_diarization_integration.py

PURPOSE:
    This module runs the GX9 Memo V3 live meeting audio pipeline.

PIPELINE:

    Google Meet
         |
         v
    PulseAudio
    meet_sink.monitor
         |
         v
    parec
         |
         v
    44.1 kHz stereo PCM
         |
         +-----------------------> RAW recording
         |
         v
    1-second audio batches
         |
         v
    44.1 kHz stereo
         |
         v
    16 kHz mono
         |
         v
    StreamingPipeline V3
         |
         +--> Silero VAD
         |
         +--> Speaker Diarization
         |
         +--> Whisper ASR
         |
         v
    Speaker + timestamp + transcript
         |
         +-----------------------> Terminal
         |
         +-----------------------> Transcript TXT


OUTPUT FILES:

    meeting_bot/audio_files/wav/

        <timestamp>.raw
        <timestamp>.wav
        <timestamp>_transcript.txt


IMPORTANT SHUTDOWN DESIGN:

    Ctrl+C / SIGTERM
             |
             v
    Signal handler
             |
             v
    Set shutdown event
             |
             v
    Main audio loop exits
             |
             v
    Stop parec
             |
             v
    pipeline.stop()
             |
             v
    Flush final speech
             |
             v
    Save + close transcript
             |
             v
    Verify transcript exists
             |
             v
    RAW -> WAV
             |
             v
    Remove PID file
             |
             v
    Exit cleanly


V3 IMPROVEMENTS:

    1. Accumulates approximately 1 second before resampling.
    2. Avoids repeated resampling of tiny chunks.
    3. Saves the complete captured PCM as RAW.
    4. Automatically converts RAW -> WAV after shutdown.
    5. Saves transcript after every finalized speech turn.
    6. Flushes transcript immediately.
    7. Handles SIGINT gracefully.
    8. Handles SIGTERM gracefully.
    9. Gives StreamingPipeline.stop() time to flush final speech.
   10. Verifies that the transcript file was actually written.
   11. Flushes RAW audio continuously.
   12. Uses a dedicated PID file.
   13. Prevents stale V3 processes from remaining active.
   14. Cleans up parec and child process groups.
   15. Provides clear shutdown status messages.

IMPORTANT:

    This file intentionally uses the V3 integration filename during
    development. Rename it to the final production filename only
    after the V3 pipeline is fully validated.
======================================================================
"""

from __future__ import annotations


# ======================================================================
# STANDARD LIBRARY IMPORTS
# ======================================================================

import os
import signal
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path


# ======================================================================
# THIRD-PARTY IMPORTS
# ======================================================================

import numpy as np


# ======================================================================
# PROJECT PATHS
# ======================================================================

# Project root:
#
#     <project-root>
#
# This file is located at:
#
#     <project-root>/integration/
#
# Therefore .parent.parent gives the project root.

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)


# Diarization package root.

DIARIZATION_ROOT = (
    PROJECT_ROOT
    / "diarization"
)


# Make diarization modules importable.

sys.path.insert(
    0,
    str(DIARIZATION_ROOT),
)


# ======================================================================
# GX9 MEMO PIPELINE IMPORTS
# ======================================================================

from config import PipelineConfig

from streaming.streaming_pipeline_meeting import (
    StreamingPipeline,
)

from streaming.chunk_processor import (
    ProcessedTurn,
)


# ======================================================================
# AUDIO CONFIGURATION
# ======================================================================

# PulseAudio / parec source format.

SOURCE_RATE = 44100

CHANNELS_IN = 2

BYTES_PER_SAMPLE = 2


# Target format expected by the streaming ASR pipeline.

TARGET_RATE = 16000


# parec reads approximately 100 ms of audio at a time.

READ_CHUNK_SAMPLES_PER_CHANNEL = 4410


# Accumulate approximately one second before resampling.

RESAMPLE_BATCH_SECONDS = 1.0

RESAMPLE_BATCH_SAMPLES_PER_CHANNEL = int(
    SOURCE_RATE
    * RESAMPLE_BATCH_SECONDS
)


# ======================================================================
# OUTPUT DIRECTORY
# ======================================================================

OUTPUT_DIR = (
    PROJECT_ROOT
    / "meeting_bot"
    / "audio_files"
    / "wav"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ======================================================================
# SESSION FILE NAMES
# ======================================================================

# Create one timestamp for the entire session.

SESSION_TIMESTAMP = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)


# RAW captured PulseAudio PCM.

RAW_PATH = (
    OUTPUT_DIR
    / f"meeting_{SESSION_TIMESTAMP}.raw"
)


# Final WAV file.

WAV_PATH = (
    OUTPUT_DIR
    / f"meeting_{SESSION_TIMESTAMP}.wav"
)


# Human-readable transcript.

TRANSCRIPT_PATH = (
    OUTPUT_DIR
    / f"meeting_{SESSION_TIMESTAMP}_transcript.txt"
)


# ======================================================================
# PID FILE
# ======================================================================

PID_FILE = Path(
    "/tmp/gx9_v4_live_integration.pid"
)


# ======================================================================
# GLOBAL SHUTDOWN EVENT
# ======================================================================

# This event is set by the signal handler.
#
# IMPORTANT:
#
# The signal handler does NOT directly stop the pipeline.
#
# It only tells the main loop:
#
#     "Please stop gracefully."
#
# The main thread then reaches the finally block where all cleanup
# operations are performed in the correct order.

_shutdown_requested = threading.Event()


# ======================================================================
# TRANSCRIPT FILE
# ======================================================================

# Open transcript immediately so that the file exists from the
# beginning of the session.

_transcript_file = open(
    TRANSCRIPT_PATH,
    "w",
    encoding="utf-8",
)


_transcript_file.write(
    "GX9 MEMO - MEETING TRANSCRIPT\n"
)

_transcript_file.write(
    "=" * 29
    + "\n\n"
)

_transcript_file.write(
    "Session started: "
    + datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    + "\n\n"
)

_transcript_file.flush()


# ======================================================================
# PROCESS HELPERS
# ======================================================================

def process_exists(
    pid: int,
) -> bool:
    """
    Check whether a process currently exists.
    """

    try:

        os.kill(
            pid,
            0,
        )

        return True

    except ProcessLookupError:

        return False

    except PermissionError:

        # Process exists but we do not have permission
        # to signal it.

        return True

    except OSError:

        return False


# ======================================================================

def kill_process_tree(
    pid: int,
) -> None:
    """
    Gracefully terminate a process group.

    This is mainly used for stale V3 processes detected through
    the PID file.
    """

    try:

        process_group = os.getpgid(
            pid
        )

        os.killpg(
            process_group,
            signal.SIGTERM,
        )

    except Exception:

        try:

            os.kill(
                pid,
                signal.SIGTERM,
            )

        except Exception:

            pass


# ======================================================================

def check_and_clear_stale_process() -> None:
    """
    Check for an old V3 integration process.

    If a previous process is still running, request graceful
    termination before starting the new session.
    """

    if PID_FILE.exists():

        try:

            old_pid = int(
                PID_FILE.read_text().strip()
            )

            if (
                old_pid != os.getpid()
                and process_exists(old_pid)
            ):

                print(
                    f"[Startup] Found previous V3 process "
                    f"(PID {old_pid}).",
                    flush=True,
                )

                print(
                    "[Startup] Requesting previous process shutdown...",
                    flush=True,
                )

                kill_process_tree(
                    old_pid
                )

        except (
            ValueError,
            ProcessLookupError,
            PermissionError,
            OSError,
        ):

            pass

    # Store current process PID.

    PID_FILE.write_text(
        str(os.getpid())
    )


# ======================================================================

def cleanup_pid_file() -> None:
    """
    Remove the PID file only if it belongs to this process.
    """

    try:

        if (
            PID_FILE.exists()
            and PID_FILE.read_text().strip()
            == str(os.getpid())
        ):

            PID_FILE.unlink()

    except Exception:

        pass


# ======================================================================
# SIGNAL HANDLING
# ======================================================================

def handle_shutdown_signal(
    signum,
    frame,
) -> None:
    """
    Handle SIGINT and SIGTERM gracefully.

    IMPORTANT:

    Do NOT terminate the process directly here.

    Instead, set the shutdown event and allow the main loop to exit
    normally.

    This gives the finally block an opportunity to:

        1. Stop parec.
        2. Flush remaining audio.
        3. Stop StreamingPipeline.
        4. Flush final speech.
        5. Save transcript.
        6. Close transcript.
        7. Verify transcript.
        8. Convert RAW -> WAV.
        9. Remove PID file.
    """

    print(
        "\n[Shutdown] Received signal "
        f"{signum}.",
        flush=True,
    )

    print(
        "[Shutdown] Requesting graceful shutdown...",
        flush=True,
    )

    _shutdown_requested.set()


# ======================================================================
# RESAMPLING
# ======================================================================

try:

    from scipy.signal import resample_poly

except ImportError:

    print(
        "ERROR: scipy is required.",
        flush=True,
    )

    print(
        "Install with: pip install scipy",
        flush=True,
    )

    sys.exit(1)


# ======================================================================

def resample_to_16k_mono(
    stereo_int16: np.ndarray,
) -> np.ndarray:
    """
    Convert:

        44.1 kHz stereo int16

    into:

        16 kHz mono float32
    """

    # Convert int16 -> float32.

    stereo_f32 = (
        stereo_int16.astype(
            np.float32
        )
        / 32768.0
    )


    # Stereo -> mono.

    mono_f32 = stereo_f32.mean(
        axis=1
    )


    # 44.1 kHz -> 16 kHz.

    resampled = resample_poly(
        mono_f32,
        up=160,
        down=441,
    )


    return resampled.astype(
        np.float32
    )


# ======================================================================
# LIVE TRANSCRIPTION CALLBACK
# ======================================================================

def on_turn(
    result: ProcessedTurn,
) -> None:
    """
    Receive finalized speaker-attributed speech turns.

    Each finalized turn is:

        1. Printed to the terminal.
        2. Written to the transcript.
        3. Flushed immediately.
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


    speaker_label = result.label or "Speaker " + str(result.speaker + 1)

    header = (
        f"[{start_min:02d}:{start_sec:02d} - "
        f"{end_min:02d}:{end_sec:02d}] "
        f"{speaker_label}"
        f"{new_speaker}"
    )


    # --------------------------------------------------------------
    # LIVE TERMINAL OUTPUT
    # --------------------------------------------------------------

    print(
        f"\n{header}",
        flush=True,
    )


    if result.text:

        print(
            f"  {result.text}",
            flush=True,
        )


        # ----------------------------------------------------------
        # SAVE TRANSCRIPT IMMEDIATELY
        # ----------------------------------------------------------

        try:

            _transcript_file.write(
                f"{header}\n"
            )

            _transcript_file.write(
                f"{result.text}\n\n"
            )

            # IMPORTANT:
            #
            # Flush after every finalized turn so that the transcript
            # is not sitting only inside Python's file buffer.

            _transcript_file.flush()

        except Exception as exc:

            print(
                "[Transcript] ERROR while writing turn: "
                f"{exc}",
                flush=True,
            )


# ======================================================================
# RAW -> WAV
# ======================================================================

def convert_raw_to_wav() -> bool:
    """
    Convert captured 44.1 kHz stereo RAW PCM into WAV.
    """

    if not RAW_PATH.exists():

        print(
            "[Audio] Raw file does not exist.",
            flush=True,
        )

        return False


    if RAW_PATH.stat().st_size == 0:

        print(
            "[Audio] Raw file is empty.",
            flush=True,
        )

        return False


    print(
        "\n[Audio] Converting RAW -> WAV...",
        flush=True,
    )


    command = [
        "ffmpeg",
        "-y",
        "-f",
        "s16le",
        "-ar",
        str(SOURCE_RATE),
        "-ac",
        str(CHANNELS_IN),
        "-i",
        str(RAW_PATH),
        "-c:a",
        "pcm_s16le",
        str(WAV_PATH),
    ]


    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


    if result.returncode != 0:

        print(
            "[Audio] RAW -> WAV conversion failed.",
            flush=True,
        )

        print(
            result.stderr[-2000:],
            flush=True,
        )

        return False


    print(
        "[Audio] WAV saved successfully:",
        flush=True,
    )

    print(
        f"  {WAV_PATH}",
        flush=True,
    )


    return True


# ======================================================================
# TRANSCRIPT FINALIZATION
# ======================================================================

def finalize_transcript() -> bool:
    """
    Close the transcript safely and verify that it was actually saved.
    """

    try:

        # Add session end time.

        _transcript_file.write(
            "\nSession ended: "
            + datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            + "\n"
        )


        # Flush Python's file buffer.

        _transcript_file.flush()


        # Close the file.

        _transcript_file.close()


    except Exception as exc:

        print(
            "[Transcript] Failed while closing transcript: "
            f"{exc}",
            flush=True,
        )

        return False


    # --------------------------------------------------------------
    # VERIFY FILE
    # --------------------------------------------------------------

    if not TRANSCRIPT_PATH.exists():

        print(
            "[Transcript] ERROR: Transcript file was not created.",
            flush=True,
        )

        return False


    transcript_size = (
        TRANSCRIPT_PATH.stat().st_size
    )


    if transcript_size == 0:

        print(
            "[Transcript] ERROR: Transcript file is empty.",
            flush=True,
        )

        return False


    print(
        "[Transcript] Saved successfully.",
        flush=True,
    )

    print(
        f"  Path: {TRANSCRIPT_PATH}",
        flush=True,
    )

    print(
        f"  Size: {transcript_size} bytes",
        flush=True,
    )


    return True


# ======================================================================
# MAIN PIPELINE
# ======================================================================

def main() -> None:
    """
    Main GX9 Memo V3 audio capture and transcription loop.
    """

    # --------------------------------------------------------------
    # RESET SHUTDOWN EVENT
    # --------------------------------------------------------------

    _shutdown_requested.clear()


    # --------------------------------------------------------------
    # PID MANAGEMENT
    # --------------------------------------------------------------

    check_and_clear_stale_process()


    # --------------------------------------------------------------
    # HEADER
    # --------------------------------------------------------------

    print()
    print("=" * 65)
    print(
        " GX9 Memo - V3 Meeting Bot -> Diarization -> ASR"
    )
    print("=" * 65)


    print()
    print("Audio source:")
    print("  meet_sink.monitor")


    print()
    print("Output files:")
    print(
        f"  RAW        : {RAW_PATH}"
    )

    print(
        f"  WAV        : {WAV_PATH}"
    )

    print(
        f"  Transcript : {TRANSCRIPT_PATH}"
    )


    print()
    print("Resampling:")

    print(
        f"  {SOURCE_RATE} Hz stereo"
        f" -> {TARGET_RATE} Hz mono"
    )

    print(
        f"  Batch size: "
        f"{RESAMPLE_BATCH_SECONDS:.1f} second"
    )


    print()
    print("Live transcription:")

    print(
        "  Finalized speech turns will appear"
        " in the terminal."
    )


    print()
    print("Shutdown behavior:")

    print(
        "  Ctrl+C requests graceful shutdown."
    )

    print(
        "  Final speech is flushed before exit."
    )

    print(
        "  Transcript is saved and verified."
    )


    print()
    print(
        "Press Ctrl+C ONCE to stop."
    )


    print()
    print("=" * 65)
    print()


    # --------------------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------------------

    print(
        "Loading Whisper + diarization models...",
        flush=True,
    )

    print(
        "This may take some time on first startup.",
        flush=True,
    )

    print()


    cfg = PipelineConfig()


    pipeline = StreamingPipeline(
        cfg,
        on_turn=on_turn,
    )


    print()
    print(
        "Model loaded. Ready.",
        flush=True,
    )

    print()


    # --------------------------------------------------------------
    # AUDIO CHUNK SIZES
    # --------------------------------------------------------------

    read_bytes_per_chunk = (
        READ_CHUNK_SAMPLES_PER_CHANNEL
        * CHANNELS_IN
        * BYTES_PER_SAMPLE
    )


    batch_bytes_target = (
        RESAMPLE_BATCH_SAMPLES_PER_CHANNEL
        * CHANNELS_IN
        * BYTES_PER_SAMPLE
    )


    # --------------------------------------------------------------
    # PROCESS VARIABLES
    # --------------------------------------------------------------

    parec_proc = None

    raw_buffer = bytearray()

    pipeline_started = False


    # ==================================================================
    # MAIN TRY / FINALLY
    # ==================================================================

    try:

        # ----------------------------------------------------------
        # START PAREC
        # ----------------------------------------------------------

        print(
            "[Audio] Starting parec...",
            flush=True,
        )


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
            preexec_fn=os.setsid,
        )


        if parec_proc.stdout is None:

            raise RuntimeError(
                "Could not access parec stdout."
            )


        print(
            "[Audio] parec started.",
            flush=True,
        )

        print(
            "[Audio] Listening to live Google Meet audio...",
            flush=True,
        )

        print()


        # ----------------------------------------------------------
        # START STREAMING PIPELINE
        # ----------------------------------------------------------

        pipeline.start()

        pipeline_started = True


        print(
            "[Pipeline] Streaming pipeline started.",
            flush=True,
        )

        print()


        # ----------------------------------------------------------
        # OPEN RAW RECORDING
        # ----------------------------------------------------------

        with open(
            RAW_PATH,
            "wb",
        ) as raw_file:


            # ======================================================
            # LIVE AUDIO LOOP
            # ======================================================

            while not _shutdown_requested.is_set():

                # --------------------------------------------------
                # READ AUDIO FROM PAREC
                # --------------------------------------------------

                raw = parec_proc.stdout.read(
                    read_bytes_per_chunk
                )


                if not raw:

                    print(
                        "[Audio] Audio stream ended.",
                        flush=True,
                    )

                    break


                # --------------------------------------------------
                # SAVE EXACT CAPTURED PCM
                # --------------------------------------------------

                raw_file.write(
                    raw
                )

                # IMPORTANT:
                #
                # Flush continuously so captured audio is actually
                # written to disk during the meeting.

                raw_file.flush()


                # --------------------------------------------------
                # ACCUMULATE FOR RESAMPLING
                # --------------------------------------------------

                raw_buffer.extend(
                    raw
                )


                # --------------------------------------------------
                # WAIT UNTIL ~1 SECOND IS AVAILABLE
                # --------------------------------------------------

                if (
                    len(raw_buffer)
                    < batch_bytes_target
                ):

                    continue


                # --------------------------------------------------
                # EXTRACT ONE BATCH
                # --------------------------------------------------

                batch = bytes(
                    raw_buffer[
                        :batch_bytes_target
                    ]
                )


                del raw_buffer[
                    :batch_bytes_target
                ]


                # --------------------------------------------------
                # CONVERT BYTES -> STEREO INT16
                # --------------------------------------------------

                sample_count = (
                    len(batch)
                    //
                    (
                        CHANNELS_IN
                        * BYTES_PER_SAMPLE
                    )
                )


                if sample_count <= 0:

                    continue


                batch = batch[
                    :
                    sample_count
                    * CHANNELS_IN
                    * BYTES_PER_SAMPLE
                ]


                stereo_int16 = (
                    np.frombuffer(
                        batch,
                        dtype=np.int16,
                    )
                    .reshape(
                        -1,
                        CHANNELS_IN,
                    )
                )


                # --------------------------------------------------
                # 44.1 kHz STEREO -> 16 kHz MONO
                # --------------------------------------------------

                mono_16k = (
                    resample_to_16k_mono(
                        stereo_int16
                    )
                )


                # --------------------------------------------------
                # FEED STREAMING PIPELINE
                # --------------------------------------------------

                pipeline.feed_chunk(
                    mono_16k
                )


            # ======================================================
            # FLUSH LEFTOVER RAW BUFFER
            # ======================================================

            if raw_buffer:

                print(
                    "[Audio] Processing remaining buffered audio...",
                    flush=True,
                )


                remaining = bytes(
                    raw_buffer
                )


                sample_count = (
                    len(remaining)
                    //
                    (
                        CHANNELS_IN
                        * BYTES_PER_SAMPLE
                    )
                )


                if sample_count > 0:

                    remaining = remaining[
                        :
                        sample_count
                        * CHANNELS_IN
                        * BYTES_PER_SAMPLE
                    ]


                    stereo_int16 = (
                        np.frombuffer(
                            remaining,
                            dtype=np.int16,
                        )
                        .reshape(
                            -1,
                            CHANNELS_IN,
                        )
                    )


                    mono_16k = (
                        resample_to_16k_mono(
                            stereo_int16
                        )
                    )


                    pipeline.feed_chunk(
                        mono_16k
                    )


                # Clear buffer after processing.

                raw_buffer.clear()


    except KeyboardInterrupt:

        # This should normally be handled by the signal handler,
        # but keep this as a secondary safety mechanism.

        print(
            "\n[Shutdown] KeyboardInterrupt received.",
            flush=True,
        )

        _shutdown_requested.set()


    except Exception as exc:

        print(
            "\n[ERROR] V3 pipeline error:",
            flush=True,
        )

        print(
            f"  {exc}",
            flush=True,
        )


    finally:

        # ==========================================================
        # SHUTDOWN SEQUENCE
        # ==========================================================

        print()
        print("=" * 65)
        print(
            " GX9 MEMO V3 - GRACEFUL SHUTDOWN"
        )
        print("=" * 65)
        print()


        # ----------------------------------------------------------
        # STOP PAREC
        # ----------------------------------------------------------

        print(
            "[Shutdown 1/5] Stopping audio capture...",
            flush=True,
        )


        if parec_proc is not None:

            try:

                process_group = os.getpgid(
                    parec_proc.pid
                )


                os.killpg(
                    process_group,
                    signal.SIGTERM,
                )


            except Exception:

                try:

                    parec_proc.terminate()

                except Exception:

                    pass


            try:

                parec_proc.wait(
                    timeout=3
                )


            except subprocess.TimeoutExpired:

                print(
                    "[Shutdown] parec did not stop gracefully.",
                    flush=True,
                )

                print(
                    "[Shutdown] Sending SIGKILL to parec...",
                    flush=True,
                )


                try:

                    process_group = os.getpgid(
                        parec_proc.pid
                    )

                    os.killpg(
                        process_group,
                        signal.SIGKILL,
                    )

                except Exception:

                    try:

                        parec_proc.kill()

                    except Exception:

                        pass


        print(
            "[Shutdown] Audio capture stopped.",
            flush=True,
        )


        # ----------------------------------------------------------
        # STOP / FLUSH STREAMING PIPELINE
        # ----------------------------------------------------------

        print(
            "\n[Shutdown 2/5] Flushing final speech...",
            flush=True,
        )


        if pipeline_started:

            try:

                # IMPORTANT:
                #
                # pipeline.stop() is responsible for finalizing
                # pending speech and generating the final turn.
                #
                # This must happen BEFORE closing the transcript.

                pipeline.stop()


                print(
                    "[Shutdown] Streaming pipeline stopped.",
                    flush=True,
                )


            except Exception as exc:

                print(
                    "[Shutdown] Pipeline warning:",
                    flush=True,
                )

                print(
                    f"  {exc}",
                    flush=True,
                )


        # ----------------------------------------------------------
        # CLOSE + VERIFY TRANSCRIPT
        # ----------------------------------------------------------

        print(
            "\n[Shutdown 3/5] Saving transcript...",
            flush=True,
        )


        transcript_saved = (
            finalize_transcript()
        )


        # ----------------------------------------------------------
        # RAW -> WAV
        # ----------------------------------------------------------

        print(
            "\n[Shutdown 4/5] Converting recording...",
            flush=True,
        )


        wav_saved = (
            convert_raw_to_wav()
        )


        # ----------------------------------------------------------
        # PID CLEANUP
        # ----------------------------------------------------------

        print(
            "\n[Shutdown 5/5] Cleaning process state...",
            flush=True,
        )


        cleanup_pid_file()


        print(
            "[Shutdown] PID file cleaned.",
            flush=True,
        )


        # ==========================================================
        # FINAL SUMMARY
        # ==========================================================

        print()
        print("=" * 65)
        print(
            " GX9 MEMO V3 SESSION COMPLETED"
        )
        print("=" * 65)


        print()
        print(
            "RAW file:"
        )

        print(
            f"  {RAW_PATH}"
        )


        print()
        print(
            "WAV file:"
        )

        print(
            f"  {WAV_PATH}"
        )

        if wav_saved:

            print(
                "  Status: SAVED SUCCESSFULLY"
            )

        else:

            print(
                "  Status: SAVE FAILED"
            )


        print()
        print(
            "Transcript:"
        )

        print(
            f"  {TRANSCRIPT_PATH}"
        )

        if transcript_saved:

            print(
                "  Status: SAVED SUCCESSFULLY"
            )

        else:

            print(
                "  Status: SAVE FAILED - CHECK LOGS"
            )


        print()
        print("=" * 65)
        print()


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    # --------------------------------------------------------------
    # REGISTER SIGNAL HANDLERS BEFORE STARTING THE PIPELINE
    # --------------------------------------------------------------
    #
    # IMPORTANT:
    #
    # These registrations MUST happen outside the signal handler.
    #
    # SIGINT  -> Ctrl+C
    # SIGTERM -> parent launcher requesting graceful shutdown
    #
    # Both signals set _shutdown_requested.
    #
    # The main loop then exits naturally and finally: performs
    # the complete cleanup sequence.

    signal.signal(
        signal.SIGINT,
        handle_shutdown_signal,
    )


    signal.signal(
        signal.SIGTERM,
        handle_shutdown_signal,
    )


    # --------------------------------------------------------------
    # START MAIN PIPELINE
    # --------------------------------------------------------------

    try:

        main()


    except KeyboardInterrupt:

        # Final safety fallback.

        print(
            "\n[Shutdown] Forced KeyboardInterrupt.",
            flush=True,
        )

        _shutdown_requested.set()

        cleanup_pid_file()
