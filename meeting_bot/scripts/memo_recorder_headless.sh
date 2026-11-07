#!/bin/bash

# ============================================================
# GX9 Memo - Meeting Audio Recorder (HEADLESS)
# ============================================================
# Same as memo_recorder.sh but runs Chrome headless (no GUI).
# No Xvfb, x11vnc, or noVNC needed.
# ============================================================

set -e

MEET_URL="$1"

if [ -z "$MEET_URL" ]; then
    echo "Usage: ./memo_recorder_headless.sh <google-meet-url>"
    exit 1
fi

MEET_SINK="meet_sink.monitor"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RAW_DIR="$PROJECT_ROOT/audio_files/raw"
WAV_DIR="$PROJECT_ROOT/audio_files/wav"

mkdir -p "$RAW_DIR" "$WAV_DIR"

TIMESTAMP=$(TZ="Asia/Kolkata" date +"%Y%m%d_%H%M%S")

RAW_FILE="$RAW_DIR/meeting_${TIMESTAMP}.raw"
WAV_FILE="$WAV_DIR/meeting_${TIMESTAMP}.wav"

PID_FILE="/tmp/gx9_v4_memo_parec.pid"

trap 'echo "Interrupted. parec may still be running."; echo "Run: kill $(cat "$PID_FILE" 2>/dev/null)"; exit 1' INT

echo "========================================="
echo " GX9 Memo Meeting Recorder (HEADLESS)"
echo "========================================="
echo "Meet URL: $MEET_URL"
echo

# Check PulseAudio sink
echo "[1/2] Checking PulseAudio..."

if ! pactl list short sinks | grep -q "meet_sink"; then
    echo "ERROR: meet_sink was not found."
    echo "Run your PulseAudio setup first."
    exit 1
fi

echo "PulseAudio capture device: $MEET_SINK"

# Start Chrome HEADLESS
echo "[2/2] Starting Chrome (headless)..."

PROFILE="$PROJECT_ROOT/chrome-meetingbot-profile"

google-chrome \
    --user-data-dir="$PROFILE" \
    --headless \
    --no-sandbox \
    --disable-dev-shm-usage \
    --disable-gpu \
    --mute-audio \
    --autoplay-policy=no-user-gesture-required \
    "$MEET_URL" \
    >/tmp/chrome-meet.log 2>&1 &

sleep 3

echo "========================================="
echo " Chrome joining meeting (headless mode)"
echo "========================================="
echo "Chrome is running in headless mode."
echo "Audio will be captured via PulseAudio."
echo

# Start parec
parec \
    --device="$MEET_SINK" \
    --format=s16le \
    --rate=44100 \
    --channels=2 \
    > "$RAW_FILE" &

PAREC_PID=$!
echo "$PAREC_PID" > "$PID_FILE"

echo "========================================="
echo " Audio capture started"
echo "========================================="
echo "RAW file: $RAW_FILE"
echo "WAV file: $WAV_FILE"
echo
echo "Stop recording with:"
echo "  ./memo_control.sh stop"
echo

# Wait for parec
while kill -0 "$PAREC_PID" 2>/dev/null; do
    sleep 1
done

echo "Recording process ended."

# Convert RAW -> WAV
echo "Converting RAW audio to WAV..."

ffmpeg -y \
    -f s16le \
    -ar 44100 \
    -ac 2 \
    -i "$RAW_FILE" \
    "$WAV_FILE"

echo "========================================="
echo " Recording completed"
echo "========================================="
echo "WAV: $WAV_FILE"
echo "RAW: $RAW_FILE"
echo
