#!/bin/bash

# ============================================================
# GX9 Memo - Meeting Audio Recorder
# ============================================================
# Purpose:
#   Automates the setup required for live Google Meet audio
#   capture and continuously records meeting audio.
#
# Workflow:
#   Xvfb -> x11vnc -> noVNC -> Chrome/Google Meet
#   -> PulseAudio meet_sink -> meet_sink.monitor -> parec
#
# Features:
#   - Starts the virtual display and remote-access services
#   - Starts the dedicated Chrome profile and opens the meeting
#     URL you supply
#   - Verifies the PulseAudio meeting sink
#   - Continuously captures live meeting audio using parec
#   - Saves RAW audio and converts it to WAV when recording stops
#   - Supports pause/resume/stop through memo_control.sh
#   - Recording filenames use IST (Asia/Kolkata), not server UTC
#
# Note:
#   Google Meet joining/authentication is currently semi-manual.
#   The bot joins as a guest (no Google sign-in); the host must admit it.
#   You may need to click "Join now" / "Ask to join" yourself via
#   noVNC after the page opens -- this script does not click it
#   for you yet.
#
# Audio format:
#   Capture : 44.1 kHz, stereo, signed 16-bit PCM
#   Output  : WAV
#
# USAGE:
#   ./memo_recorder.sh "https://meet.google.com/xxx-xxxx-xxx"
#
# View the browser via noVNC at:
#   http://localhost:6080/vnc.html  (through the SSH tunnel)
#
# Control (from another terminal, while this is running):
#   ./memo_control.sh pause
#   ./memo_control.sh resume
#   ./memo_control.sh stop
#   ./memo_control.sh status
# ============================================================

set -e

MEET_URL="$1"

if [ -z "$MEET_URL" ]; then
    echo "Usage: ./memo_recorder.sh <google-meet-url>"
    echo "Example: ./memo_recorder.sh \"https://meet.google.com/abc-defg-hij\""
    exit 1
fi

DISPLAY_NUM=:99
MEET_SINK="meet_sink.monitor"

# Project root = parent directory of scripts/
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RAW_DIR="$PROJECT_ROOT/audio_files/raw"
WAV_DIR="$PROJECT_ROOT/audio_files/wav"

mkdir -p "$RAW_DIR" "$WAV_DIR"

TIMESTAMP=$(TZ="Asia/Kolkata" date +"%Y%m%d_%H%M%S")

RAW_FILE="$RAW_DIR/meeting_${TIMESTAMP}.raw"
WAV_FILE="$WAV_DIR/meeting_${TIMESTAMP}.wav"

PID_FILE="/tmp/gx9_v4_memo_parec.pid"
PAUSE_FILE="/tmp/gx9_v4_memo_recording_paused"

# --------------------------------------------------
# Desktop services: this session stops ONLY what it started itself.
#   NOVNC_BIND=127.0.0.1  -> noVNC reachable only through an SSH tunnel
#   KEEP_CHROME=1         -> do not close the bot's Chrome when the recorder ends
# --------------------------------------------------
NOVNC_BIND="${NOVNC_BIND:-127.0.0.1}"
XVFB_PID=""
X11VNC_PID=""
NOVNC_PID=""
CHROME_STARTED=0

cleanup_desktop() {
    local name pid
    echo
    echo "Cleaning up desktop services started by this session..."

    if [ "$CHROME_STARTED" = "1" ] && [ "${KEEP_CHROME:-0}" != "1" ]; then
        echo "Closing the bot's Chrome (started by this session)..."
        pkill -TERM -f "chrome.*$PROFILE" 2>/dev/null || true
        sleep 2
    fi

    for name in NOVNC X11VNC XVFB; do
        case "$name" in
            NOVNC)  pid="$NOVNC_PID" ;;
            X11VNC) pid="$X11VNC_PID" ;;
            XVFB)   pid="$XVFB_PID" ;;
        esac
        [ -n "$pid" ] || continue
        if kill -0 "$pid" 2>/dev/null; then
            echo "Stopping $name (PID $pid)..."
            kill -TERM "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        else
            echo "$name (PID $pid) had already stopped."
        fi
    done

    echo "Desktop cleanup finished."
}

trap cleanup_desktop EXIT

# Safety net: if you Ctrl+C this script instead of using
# ./memo_control.sh stop, parec would otherwise keep running as an
# orphaned background process with no WAV ever produced. This trap
# tells you exactly how to recover instead of silently leaving a
# dangling recording.
trap 'echo ""; echo "Interrupted. parec may still be running."; echo "Run: kill $(cat "$PID_FILE" 2>/dev/null)"; echo "Then convert manually: ffmpeg -f s16le -ar 44100 -ac 2 -i \"$RAW_FILE\" \"$WAV_FILE\""; exit 1' INT

echo "========================================="
echo " GX9 Memo Meeting Recorder"
echo "========================================="
echo "Meet URL: $MEET_URL"
echo

# --------------------------------------------------
# Start Xvfb if not already running
# --------------------------------------------------

if ! pgrep -f "Xvfb $DISPLAY_NUM" >/dev/null; then
    echo "[1/5] Starting Xvfb..."
    Xvfb $DISPLAY_NUM -screen 0 1280x720x24 >/tmp/xvfb.log 2>&1 &
    XVFB_PID=$!
    sleep 2
else
    echo "[1/5] Xvfb already running."
fi

export DISPLAY=$DISPLAY_NUM

# --------------------------------------------------
# Start x11vnc if not already running
# --------------------------------------------------

if ! pgrep -f "x11vnc -display $DISPLAY_NUM" >/dev/null; then
    echo "[2/5] Starting x11vnc..."
    x11vnc -display $DISPLAY_NUM -localhost -nopw >/tmp/x11vnc.log 2>&1 &
    X11VNC_PID=$!
    sleep 2
else
    echo "[2/5] x11vnc already running."
fi

# --------------------------------------------------
# Start noVNC/websockify if needed
# --------------------------------------------------

if ! ss -ltn | grep -q ':6080'; then
    echo "[3/5] Starting noVNC..."
    websockify --web=/usr/share/novnc/ "${NOVNC_BIND}:6080" localhost:5900 \
        >/tmp/novnc.log 2>&1 &
    NOVNC_PID=$!
    sleep 2
else
    echo "[3/5] noVNC already running."
fi

# --------------------------------------------------
# Start Chrome, pointed at the supplied Meet URL
# --------------------------------------------------

PROFILE="${CHROME_PROFILE:-$PROJECT_ROOT/chrome-meetingbot-profile}"

if ! pgrep -f "chrome.*$PROFILE" >/dev/null; then

    echo "[4/5] Starting Chrome and opening the meeting..."

    /snap/bin/chromium \
        --user-data-dir="$PROFILE" \
        --display=$DISPLAY_NUM \
        --no-sandbox \
        --disable-dev-shm-usage \
        --disable-gpu-compositing \
        --ozone-platform=x11 \
        --autoplay-policy=no-user-gesture-required \
        "$MEET_URL" \
        >/tmp/chrome-meet.log 2>&1 &
    CHROME_STARTED=1

    sleep 5

else
    echo "[4/5] Chrome already running -- it will NOT automatically navigate"
    echo "      to the new URL. If it's on the wrong page, either close"
    echo "      Chrome first (pkill -f chrome-meetingbot-profile) and"
    echo "      re-run this script, or navigate manually via noVNC."
fi

# --------------------------------------------------
# Check PulseAudio sink
# --------------------------------------------------

echo "[5/5] Checking PulseAudio..."

if ! pactl list short sinks | grep -q "meet_sink"; then
    echo "ERROR: meet_sink was not found."
    echo "Run your PulseAudio setup first."
    exit 1
fi

echo
echo "PulseAudio capture device:"
echo "$MEET_SINK"

echo
echo "========================================="
echo " Join the meeting now via noVNC:"
echo " http://localhost:6080/vnc.html  (through the SSH tunnel)"
echo "========================================="
echo
echo "Once you (and the bot, if needed) are actually in the call,"
echo "recording is ALREADY capturing everything below."
echo

rm -f "$PAUSE_FILE"

# --------------------------------------------------
# Start parec (continuous, no fixed duration)
# --------------------------------------------------

parec \
    --device="$MEET_SINK" \
    --format=s16le \
    --rate=44100 \
    --channels=2 \
    > "$RAW_FILE" &

PAREC_PID=$!

echo "$PAREC_PID" > "$PID_FILE"

echo "========================================="
echo " Starting continuous audio capture"
echo "========================================="
echo
echo "RAW file:"
echo "$RAW_FILE"
echo
echo "If running standalone (not via run_memo_v7.sh), controls are:"
echo "  ./memo_control.sh pause"
echo "  ./memo_control.sh resume"
echo "  ./memo_control.sh stop"
echo
echo "IMPORTANT: use './memo_control.sh stop' to end the recording"
echo "cleanly. Pressing Ctrl+C here instead will leave parec running"
echo "in the background -- the trap above will tell you how to"
echo "recover if that happens."
echo

# --------------------------------------------------
# Control loop -- waits here until parec is stopped
# --------------------------------------------------

while kill -0 "$PAREC_PID" 2>/dev/null; do
    sleep 1
done

rm -f "$PID_FILE" "$PAUSE_FILE"
echo "Recording process ended."

# --------------------------------------------------
# Convert RAW -> WAV
# --------------------------------------------------

echo
echo "Converting RAW audio to WAV..."

ffmpeg -y \
    -f s16le \
    -ar 44100 \
    -ac 2 \
    -i "$RAW_FILE" \
    "$WAV_FILE"

echo
echo "========================================="
echo " Recording completed"
echo "========================================="
echo
echo "WAV:"
echo "$WAV_FILE"
echo
echo "RAW:"
echo "$RAW_FILE"
echo
echo "NOTE: this WAV is 44100Hz/stereo. Your GX9 Memo pipeline expects"
echo "16000Hz/mono. Convert before running run_memo.py:"
echo "  ffmpeg -i \"$WAV_FILE\" -ar 16000 -ac 1 \"${WAV_FILE%.wav}_16k.wav\""
