#!/bin/bash

# ============================================================
# GX9 Memo - Meeting Audio Recording Controller
# ============================================================
# Purpose:
#   Controls an active live meeting audio recording started by
#   memo_recorder.sh.
#
# Supported operations:
#   pause  - Temporarily pauses the parec recording process
#   resume - Resumes a paused recording
#   stop   - Stops the recording
#   status - Shows the current recording state
#
# Usage:
#   ./memo_control.sh pause
#   ./memo_control.sh resume
#   ./memo_control.sh stop
#   ./memo_control.sh status
#
# The recorder PID is stored in:
#   /tmp/gx9_v4_memo_parec.pid
#
# Pause state is tracked using:
#   /tmp/gx9_v4_memo_recording_paused
#
# Note:
#   This script controls only the audio recording process.
#   Google Meet/Chrome session handling is managed separately
#   by memo_recorder.sh and the existing noVNC setup.
# ============================================================

PID_FILE="/tmp/gx9_v4_memo_parec.pid"
PAUSE_FILE="/tmp/gx9_v4_memo_recording_paused"

case "$1" in
    pause)
        if [ ! -f "$PID_FILE" ]; then
            echo "No recording is running."
            exit 1
        fi
        touch "$PAUSE_FILE"
        PID=$(cat "$PID_FILE")
        echo "Pausing recording..."
        kill -STOP "$PID"
        echo "Recording PAUSED."
        ;;
    resume)
        if [ ! -f "$PID_FILE" ]; then
            echo "No recording is running."
            exit 1
        fi
        PID=$(cat "$PID_FILE")
        echo "Resuming recording..."
        rm -f "$PAUSE_FILE"
        kill -CONT "$PID"
        echo "Recording RESUMED."
        ;;
    stop)
        if [ ! -f "$PID_FILE" ]; then
            echo "No recording is running."
            exit 1
        fi
        PID=$(cat "$PID_FILE")
        echo "Stopping recording..."
        kill "$PID"
        rm -f "$PID_FILE"
        rm -f "$PAUSE_FILE"
        echo "Recording STOPPED."
        ;;
    status)
        if [ -f "$PID_FILE" ]; then
            PID=$(cat "$PID_FILE")
            if kill -0 "$PID" 2>/dev/null; then
                if [ -f "$PAUSE_FILE" ]; then
                    echo "Recording: PAUSED"
                else
                    echo "Recording: ACTIVE"
                fi
            else
                echo "Recording: STOPPED"
            fi
        else
            echo "Recording: NOT RUNNING"
        fi
        ;;
    *)
        echo "Usage:"
        echo "  ./memo_control.sh pause"
        echo "  ./memo_control.sh resume"
        echo "  ./memo_control.sh stop"
        echo "  ./memo_control.sh status"
        ;;
esac
