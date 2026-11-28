#!/usr/bin/env bash

# ================================================================
# GX9 MEMO - AUTOMATED MEETING INTELLIGENCE
# Existing Python pipeline files remain unchanged.
# ================================================================

set -uo pipefail

# ------------------------------------------------
# 1. PROJECT CONFIGURATION
# ------------------------------------------------

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$PROJECT_ROOT/diarization:${PYTHONPATH:-}"

RECORDER="$PROJECT_ROOT/meeting_bot/scripts/memo_recorder.sh"
RECORDER_CONTROL="$PROJECT_ROOT/meeting_bot/scripts/memo_control.sh"
PIPELINE="$PROJECT_ROOT/integration/meeting_bot_diarization_integration.py"
LLM_SCRIPT="$PROJECT_ROOT/llm/meeting_intelligence_runner.py"

TRANSCRIPT_DIR="$PROJECT_ROOT/meeting_bot/audio_files/wav"

LLAMA_SERVER="$PROJECT_ROOT/llama.cpp/build/bin/llama-server"
MODEL="$PROJECT_ROOT/models/Qwen3.5-4B-Q8_0.gguf"

BASE_URL="http://127.0.0.1:8090"
QWEN_LOG="$PROJECT_ROOT/logs/qwen.log"

QWEN_THREADS="${QWEN_THREADS:-8}"
QWEN_CTX="${QWEN_CTX:-20480}"
QWEN_WAIT="${QWEN_WAIT:-180}"
KEEP_QWEN="${KEEP_QWEN:-1}"

# ------------------------------------------------
# 2. SESSION STATE
# ------------------------------------------------

RECORDER_PID=""
PIPELINE_PID=""
QWEN_PID=""
SESSION_MARKER=""

QWEN_STARTED=0
CLEANING=0
LLM_EXIT_CODE=1
RECORDING_STARTED=0

# ------------------------------------------------
# 3. VALIDATE MEET URL
# ------------------------------------------------

if [[ $# -lt 1 ]]; then
    echo
    echo 'Usage: ./run_memo.sh "https://meet.google.com/xxx-xxxx-xxx"'
    echo
    exit 1
fi

MEET_URL="$1"

if [[ "$MEET_URL" != https://meet.google.com/* ]]; then
    echo "ERROR: Please provide a valid Google Meet URL."
    exit 1
fi

# ------------------------------------------------
# 4. VALIDATE REQUIRED FILES AND COMMANDS
# ------------------------------------------------

for file in \
    "$RECORDER" \
    "$RECORDER_CONTROL" \
    "$PIPELINE" \
    "$LLM_SCRIPT" \
    "$LLAMA_SERVER" \
    "$MODEL"; do

    if [[ ! -f "$file" ]]; then
        echo "ERROR: Required file not found: $file"
        exit 1
    fi
done

for cmd in curl python3 ss ffmpeg; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "ERROR: Required command not found: $cmd"
        exit 1
    fi
done

if ! python3 -c "import requests" >/dev/null 2>&1; then
    echo "ERROR: Python package requests is missing."
    exit 1
fi

mkdir -p "$PROJECT_ROOT/logs" "$TRANSCRIPT_DIR"

# ------------------------------------------------
# 5. QWEN HEALTH CHECK
# ------------------------------------------------

qwen_is_healthy() {
    curl -fsS --max-time 3 "$BASE_URL/health" 2>/dev/null |
        grep -qi '"status"[[:space:]]*:[[:space:]]*"ok"'
}

# ------------------------------------------------
# 6. START QWEN IF REQUIRED
# ------------------------------------------------

start_qwen() {

    echo
    echo "==============================================="
    echo " QWEN3.5-4B SERVER"
    echo "==============================================="

    if qwen_is_healthy; then
        echo "Qwen is already running."
        echo "Reusing existing server."
        return 0
    fi

    if ss -ltn | grep -qE ':8090[[:space:]]'; then
        echo "ERROR: Port 8090 is occupied, but Qwen is not healthy."
        echo "The launcher will not terminate an unknown process."
        ss -ltnp | grep ':8090' || true
        return 1
    fi

    echo "Starting Qwen3.5-4B..."
    echo "Model: $MODEL"
    echo "Context: $QWEN_CTX"
    echo "Log: $QWEN_LOG"

    setsid "$LLAMA_SERVER" \
        -m "$MODEL" \
        --host 127.0.0.1 \
        --port 8090 \
        -t "$QWEN_THREADS" \
        -tb "$QWEN_THREADS" \
        -c "$QWEN_CTX" \
        -b 512 \
        -ub 256 \
        >"$QWEN_LOG" 2>&1 &

    QWEN_PID=$!
    QWEN_STARTED=1

    echo "Qwen PID: $QWEN_PID"
    echo "Waiting for model initialization..."

    for ((i=1; i<=QWEN_WAIT; i++)); do

        if qwen_is_healthy; then
            echo "Qwen is ONLINE."
            return 0
        fi

        if ! kill -0 "$QWEN_PID" 2>/dev/null; then
            echo "ERROR: Qwen exited during startup."
            tail -40 "$QWEN_LOG"
            return 1
        fi

        sleep 1
    done

    echo "ERROR: Qwen startup timed out."
    tail -40 "$QWEN_LOG"
    return 1
}

# ------------------------------------------------
# 7. STOP ONLY THE QWEN INSTANCE STARTED BY THE LAUNCHER
# ------------------------------------------------

stop_qwen() {

    if [[ "$QWEN_STARTED" -eq 1 && -n "$QWEN_PID" ]]; then

        if [[ "$KEEP_QWEN" == "1" ]]; then
            echo "Keeping the Qwen server running (KEEP_QWEN=1)."
        else
            echo "Stopping Qwen server started by the launcher..."

            if kill -0 "$QWEN_PID" 2>/dev/null; then
                kill -TERM "$QWEN_PID" 2>/dev/null || true

                for ((i=1; i<=15; i++)); do
                    if ! kill -0 "$QWEN_PID" 2>/dev/null; then
                        break
                    fi
                    sleep 1
                done

                if kill -0 "$QWEN_PID" 2>/dev/null; then
                    echo "Qwen did not stop gracefully. Sending SIGKILL."
                    kill -KILL "$QWEN_PID" 2>/dev/null || true
                fi
            fi

            wait "$QWEN_PID" 2>/dev/null || true
        fi

        QWEN_STARTED=0
    fi

    if [[ -n "$SESSION_MARKER" ]]; then
        rm -f "$SESSION_MARKER"
        SESSION_MARKER=""
    fi
}

# ------------------------------------------------
# 8. SESSION TRANSCRIPT SELECTION
# ------------------------------------------------

find_session_transcript() {

    find "$TRANSCRIPT_DIR" \
        -maxdepth 1 \
        -type f \
        -name '*_transcript.txt' \
        -newer "$SESSION_MARKER" \
        -printf '%T@ %p\n' 2>/dev/null |
        sort -nr |
        head -1 |
        cut -d' ' -f2-
}

# ------------------------------------------------
# 9. RUN MEETING INTELLIGENCE
# ------------------------------------------------

run_meeting_intelligence() {

    local transcript

    echo
    echo "==============================================="
    echo " GX9 MEMO - MEETING INTELLIGENCE"
    echo "==============================================="

    transcript="$(find_session_transcript)"

    if [[ -z "$transcript" || ! -s "$transcript" ]]; then
        echo "ERROR: No non-empty transcript found for this session."
        return 1
    fi

    echo "Selected transcript:"
    echo "$transcript"
    echo
    wc -c "$transcript"

    if ! qwen_is_healthy; then
        echo "ERROR: Qwen server is not healthy."
        echo "Transcript is preserved at: $transcript"
        return 1
    fi

    echo
    echo "Sending exact session transcript to Qwen..."

    cd "$PROJECT_ROOT" || return 1

    python3 "$LLM_SCRIPT" "$transcript"
    local result=$?

    if [[ "$result" -eq 0 ]]; then
        echo
        echo "MEETING INTELLIGENCE GENERATED SUCCESSFULLY."
    else
        echo
        echo "MEETING INTELLIGENCE FAILED. Exit code: $result"
    fi

    return "$result"
}

# ------------------------------------------------
# 10. PULSEAUDIO CHECK
# ------------------------------------------------

ensure_pulseaudio() {

    if ! command -v pactl >/dev/null 2>&1; then
        echo "ERROR: pactl command not found."
        return 1
    fi

    if ! pactl info >/dev/null 2>&1; then
        echo "PulseAudio is not responding. Trying systemd socket activation..."

        systemctl --user reset-failed pulseaudio.socket pulseaudio.service \
            >/dev/null 2>&1 || true
        systemctl --user start pulseaudio.socket >/dev/null 2>&1 || true

        for attempt in {1..15}; do
            if pactl info >/dev/null 2>&1; then
                break
            fi
            sleep 1
        done
    fi

    if ! pactl info >/dev/null 2>&1; then
        echo "ERROR: PulseAudio is unavailable. No manual daemon will be started."
        return 1
    fi

    if ! pactl list short sinks |
        awk '$2 == "meet_sink" { found=1 } END { exit !found }'; then
        echo "ERROR: PulseAudio is running, but meet_sink is missing."
        return 1
    fi

    echo "PulseAudio connection verified."
    echo "Meeting audio sink meet_sink is available."
    return 0
}

# ------------------------------------------------
# 11. CLEANUP
# ------------------------------------------------

cleanup() {

    local requested_status="${1:-0}"
    local recorder_status=0

    if [[ "$CLEANING" -eq 1 ]]; then
        return
    fi

    CLEANING=1

    echo
    echo "==============================================="
    echo " GX9 MEMO - SESSION SHUTDOWN"
    echo "==============================================="

    # Stop transcription first.

    echo "[1/4] Stopping live transcription pipeline..."

    if [[ -n "$PIPELINE_PID" ]]; then

        if kill -0 "$PIPELINE_PID" 2>/dev/null; then
            kill -TERM "$PIPELINE_PID" 2>/dev/null || true

            for ((i=1; i<=300; i++)); do
                if ! kill -0 "$PIPELINE_PID" 2>/dev/null; then
                    break
                fi
                sleep 1
            done

            if kill -0 "$PIPELINE_PID" 2>/dev/null; then
                echo "Pipeline did not stop within 5 minutes."
                kill -KILL "$PIPELINE_PID" 2>/dev/null || true
            fi
        fi

        wait "$PIPELINE_PID" 2>/dev/null || true
        PIPELINE_PID=""
    fi

    echo "Pipeline stopped."

    # Stop audio capture using the recorder's control script.
    # This allows the recorder to finish RAW-to-WAV conversion.

    echo "[2/4] Stopping audio recorder..."

    if [[ -n "$RECORDER_PID" ]] && kill -0 "$RECORDER_PID" 2>/dev/null; then

        "$RECORDER_CONTROL" stop || true

        echo "Waiting for recorder and WAV conversion..."

        wait "$RECORDER_PID"
        recorder_status=$?

        RECORDER_PID=""

        echo "Recorder finished (exit code: $recorder_status)."

    else
        echo "Recorder already stopped."
    fi

    # Give files time to settle.

    echo "[3/4] Waiting for transcript files..."
    sleep 2

    # Run LLM only if a recording session was started.

    echo "[4/4] Generating meeting intelligence..."

    if [[ "$RECORDING_STARTED" -eq 1 ]]; then
        if run_meeting_intelligence; then
            LLM_EXIT_CODE=0
        else
            LLM_EXIT_CODE=$?
        fi
    else
        echo "No recording session was started. Skipping LLM."
    fi

    echo
    echo "==============================================="
    echo " GX9 MEMO - SESSION COMPLETE"
    echo "==============================================="

    if [[ "$LLM_EXIT_CODE" -eq 0 ]]; then
        echo "SUCCESS: Transcript and meeting intelligence generated."
    else
        echo "WARNING: Meeting intelligence was not generated."
    fi

    stop_qwen

    echo
    echo "Check output files in:"
    echo "$TRANSCRIPT_DIR"

    if [[ "$requested_status" -ne 0 ]]; then
        exit "$requested_status"
    fi

    exit "$LLM_EXIT_CODE"
}

# ------------------------------------------------
# 12. SIGNAL HANDLING
# ------------------------------------------------

trap 'stop_qwen' EXIT
trap 'exit 130' INT TERM

# ------------------------------------------------
# 13. START WORKFLOW
# ------------------------------------------------

echo
echo "================================================"
echo " GX9 MEMO - AUTOMATED MEETING INTELLIGENCE"
echo "================================================"
echo
echo "Project: $PROJECT_ROOT"
echo "Meet:    $MEET_URL"
echo "Qwen:    $BASE_URL"
echo

# Start or reuse Qwen.

if ! start_qwen; then
    echo "Unable to start or reuse Qwen."
    exit 1
fi

# Create marker before recording so old transcripts are excluded.

SESSION_MARKER="$(mktemp)"
touch "$SESSION_MARKER"

# Start audio environment.

if ! ensure_pulseaudio; then
    echo "ERROR: Audio setup failed. No recording was started."
    rm -f -- "$SESSION_MARKER"
    exit 1
fi

# Start recorder.

echo
echo "Starting meeting recorder..."

"$RECORDER" "$MEET_URL" &
RECORDER_PID=$!

echo "Recorder PID: $RECORDER_PID"
echo "Waiting for the actual audio-capture process (maximum 60 seconds)..."

RECORDER_PID_FILE="/tmp/gx9_v4_memo_parec.pid"
PAREC_PID=""
RECORDER_START_WAIT=60

for ((attempt=1; attempt<=RECORDER_START_WAIT; attempt++)); do

    if [[ -f "$RECORDER_PID_FILE" &&
          "$RECORDER_PID_FILE" -nt "$SESSION_MARKER" ]]; then

        candidate_pid="$(cat "$RECORDER_PID_FILE" 2>/dev/null || true)"

        if [[ "$candidate_pid" =~ ^[0-9]+$ ]] &&
           kill -0 "$candidate_pid" 2>/dev/null &&
           [[ "$(cat "/proc/$candidate_pid/comm" 2>/dev/null)" == "parec" ]]; then
            PAREC_PID="$candidate_pid"
            break
        fi
    fi

    if ! kill -0 "$RECORDER_PID" 2>/dev/null; then
        break
    fi

    sleep 1
done

if [[ -z "$PAREC_PID" ]]; then
    echo "ERROR: A verified parec audio-capture process did not start."

    if [[ -f "$RECORDER_PID_FILE" &&
          "$RECORDER_PID_FILE" -nt "$SESSION_MARKER" ]]; then

        candidate_pid="$(cat "$RECORDER_PID_FILE" 2>/dev/null || true)"

        if [[ "$candidate_pid" =~ ^[0-9]+$ ]] &&
           kill -0 "$candidate_pid" 2>/dev/null &&
           [[ "$(cat "/proc/$candidate_pid/comm" 2>/dev/null)" == "parec" ]]; then
            echo "Stopping this session's verified parec process..."
            "$RECORDER_CONTROL" stop || true
            wait "$RECORDER_PID" 2>/dev/null || true
        else
            if kill -0 "$RECORDER_PID" 2>/dev/null; then
                kill -TERM "$RECORDER_PID" 2>/dev/null || true
            fi
            wait "$RECORDER_PID" 2>/dev/null || true
        fi
    else
        if kill -0 "$RECORDER_PID" 2>/dev/null; then
            kill -TERM "$RECORDER_PID" 2>/dev/null || true
        fi
        wait "$RECORDER_PID" 2>/dev/null || true
    fi

    RECORDER_PID=""
    rm -f -- "$SESSION_MARKER"
    exit 1
fi

echo "Audio capture verified. parec PID: $PAREC_PID"

RECORDING_STARTED=1

# From this point Ctrl+C performs the full shutdown.

trap 'cleanup 130' INT
trap 'cleanup 143' TERM

echo
echo "==============================================="
echo " MEETING RECORDER RUNNING"
echo "==============================================="
echo
echo "Open noVNC on your laptop:"
echo "http://localhost:6080/vnc.html"
echo
echo "Join the Google Meet manually in Chrome."
echo "The bot may require host admission."
echo

# Start live transcription pipeline.

echo "Starting live transcription pipeline..."

python3 "$PIPELINE" &
PIPELINE_PID=$!

echo "Pipeline PID: $PIPELINE_PID"

echo
echo "==============================================="
echo " MEETING SESSION IS RUNNING"
echo "==============================================="
echo
echo "Press Ctrl+C ONCE when the meeting is finished."
echo

# Wait for pipeline to finish.

if wait "$PIPELINE_PID"; then
    PIPELINE_EXIT_CODE=0
else
    PIPELINE_EXIT_CODE=$?
fi

PIPELINE_PID=""

echo
echo "Live pipeline exited with status: $PIPELINE_EXIT_CODE"
echo "Starting session shutdown..."

cleanup "$PIPELINE_EXIT_CODE"
