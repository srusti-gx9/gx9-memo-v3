#!/bin/bash
# ============================================================
# GX9 Memo V3 - Meeting Bot Diarization + STT + Whisper
# ============================================================
# This script resolves the project root automatically.
#
# What this does:
#   1. Starts memo_recorder.sh (Xvfb/x11vnc/noVNC/Chrome + backup
#      parec recording to disk)
#   2. Waits for you to manually join the meeting via noVNC
#      (deliberately NOT automated -- see note below)
#   3. Once you press ENTER, launches the live streaming
#      integration (meet_sink -> StreamingPipeline -> Whisper ASR)
#      so speaker + timestamp + transcript print live as people talk
#   4. On Ctrl+C, stops both the live integration AND the backup
#      recording cleanly
#
# What's INTENTIONALLY still manual:
#   - Clicking "Join now" / "Ask to join" inside noVNC
#   - Admitting the bot if you're the host
#   This is deliberate -- automating the join click triggers
#   Google's bot detection. Keep it manual.
#
# Why two audio consumers run at once:
#   memo_recorder.sh's own parec writes a backup .raw/.wav file
#   independently of the live integration's parec stream. Both can
#   read meet_sink.monitor simultaneously (PulseAudio supports
#   multiple monitor readers). This means even if the live
#   transcript has issues, you still have the raw recording to
#   reprocess afterward with offline/process_audio.py.
#
# Usage:
#   cd <project-root>/integration
#   ./meeting_bot_diarization_stt_whisper_integration.sh "https://meet.google.com/xxx-xxxx-xxx"
# ============================================================

set -e

MEET_URL="$1"

if [ -z "$MEET_URL" ]; then
    echo "Usage: ./meeting_bot_diarization_stt_whisper_integration.sh <google-meet-url>"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RECORDER_DIR="$BASE_DIR/meeting_bot/scripts"
INTEGRATION_SCRIPT="$BASE_DIR/integration/meeting_bot_diarization_integration_v3.py"

echo "============================================================"
echo " GX9 Memo V3 - Meeting Bot Diarization + STT + Whisper"
echo "============================================================"
echo "Meet URL   : $MEET_URL"
echo "Base dir   : $BASE_DIR"
echo ""

# ------------------------------------------------------------
# Pre-flight checks -- fail fast with a clear message instead
# of a confusing error three steps later
# ------------------------------------------------------------
if [ ! -f "$RECORDER_DIR/memo_recorder.sh" ]; then
    echo "ERROR: memo_recorder.sh not found at $RECORDER_DIR"
    exit 1
fi
if [ ! -f "$INTEGRATION_SCRIPT" ]; then
    echo "ERROR: integration script not found at $INTEGRATION_SCRIPT"
    exit 1
fi

RECORDER_PID=""
INTEGRATION_PID=""
TRANSCRIPT_PATH="$BASE_DIR/meeting_bot/audio_files/wav/$(TZ='Asia/Kolkata' date +%Y%m%d_%H%M%S)_transcript.txt"

CLEANUP_DONE=0

cleanup() {
    if [ "$CLEANUP_DONE" -eq 1 ]; then
        return
    fi
    CLEANUP_DONE=1

    echo ""
    echo "============================================================"
    echo " [Cleanup] Ending GX9 Memo demo..."
    echo "============================================================"

    # 1. Stop live diarization + Whisper
    if [ -n "$INTEGRATION_PID" ] && kill -0 "$INTEGRATION_PID" 2>/dev/null; then
        echo "[Cleanup] Stopping live diarization + Whisper..."
        kill -INT "$INTEGRATION_PID" 2>/dev/null || true
        wait "$INTEGRATION_PID" 2>/dev/null || true
    fi

    # 2. Stop backup recording
    echo "[Cleanup] Stopping backup recording..."
    if [ -f "$RECORDER_DIR/memo_control.sh" ]; then
        (
            cd "$RECORDER_DIR"
            ./memo_control.sh stop
        ) 2>/dev/null || true
    fi

    # 3. Wait for recorder / RAW -> WAV conversion
    if [ -n "$RECORDER_PID" ] && kill -0 "$RECORDER_PID" 2>/dev/null; then
        echo "[Cleanup] Waiting for recorder to finish RAW -> WAV..."
        wait "$RECORDER_PID" 2>/dev/null || true
    fi

    # 4. Close the meeting-bot Chrome so the bot actually leaves the call
    echo "[Cleanup] Closing meeting-bot Chrome..."
    pkill -f "chrome.*chrome-meetingbot-profile" 2>/dev/null || true

    echo "[Cleanup] Demo completely stopped."
    echo ""

    # 5. Auto-convert the just-created recording to 16kHz mono
    #    (previously a manual step -- now automatic)
    LATEST_WAV=$(ls -t "$BASE_DIR/meeting_bot/audio_files/wav"/*.wav 2>/dev/null | grep -v "_16k.wav" | head -1)

    if [ -n "$LATEST_WAV" ]; then
        WAV_16K="${LATEST_WAV%.wav}_16k.wav"
        echo "[Cleanup] Auto-converting to 16kHz mono..."
        ffmpeg -y -i "$LATEST_WAV" -ar 16000 -ac 1 "$WAV_16K" -loglevel error
        echo ""
        echo "============================================================"
        echo " SESSION FILES"
        echo "============================================================"
        echo " Recording (44.1kHz) : $LATEST_WAV"
        echo " Recording (16kHz)   : $WAV_16K"
        echo " Transcript          : $TRANSCRIPT_PATH"
        echo "============================================================"
    fi
}
trap cleanup EXIT INT TERM

# ------------------------------------------------------------
# Step 1: Start the recorder (Xvfb/noVNC/Chrome/backup capture)
# ------------------------------------------------------------
echo "[1/3] Starting recorder (Xvfb, noVNC, Chrome, backup capture)..."
cd "$RECORDER_DIR"
./memo_recorder.sh "$MEET_URL" &
RECORDER_PID=$!

sleep 6  # give Xvfb/noVNC/Chrome time to actually start before prompting

echo ""
echo "============================================================"
echo " ACTION NEEDED (manual, on purpose):"
echo "   1. Open noVNC via your SSH tunnel: http://localhost:6080/vnc.html"
echo "   2. Inside the remote Chrome, click 'Join now' / 'Ask to join'"
echo "   3. Admit the bot if prompted (you are host)"
echo "   4. Have a second participant join and be ready to talk"
echo "============================================================"
echo ""
read -p "Press ENTER once you're actually in the meeting, to start LIVE transcription... "

# ------------------------------------------------------------
# Step 2: Start live streaming diarization + ASR
# ------------------------------------------------------------
echo ""
echo "[2/3] Starting live diarization + Whisper ASR..."
echo "      (Speaker + transcript will print below as people talk)"
echo "      Press Ctrl+C when you want to stop the demo."
echo ""

cd "$BASE_DIR"
python3 "$INTEGRATION_SCRIPT" "$TRANSCRIPT_PATH" &
INTEGRATION_PID=$!

wait "$INTEGRATION_PID" || true

# ------------------------------------------------------------
# Step 3: cleanup runs automatically via the trap on exit
# ------------------------------------------------------------
echo ""
echo "[3/3] Demo session ended."
