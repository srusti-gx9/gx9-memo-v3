#!/usr/bin/env python3

import json
import time
import urllib.request
import websocket

DEVTOOLS_URL = "http://localhost:9222/json"
POLL_INTERVAL = 3


def get_meet_tab():
    try:
        with urllib.request.urlopen(DEVTOOLS_URL, timeout=5) as response:
            tabs = json.load(response)

        for tab in tabs:
            if (
                tab.get("type") == "page"
                and "meet.google.com" in tab.get("url", "")
                and "/home" not in tab.get("url", "")
            ):
                return tab

    except Exception as e:
        print(f"[watcher] Chrome error: {e}")

    return None


def get_page_text(tab):
    ws = websocket.create_connection(
        tab["webSocketDebuggerUrl"],
        timeout=10,
        origin="http://localhost:9222",
    )

    ws.send(json.dumps({
        "id": 1,
        "method": "Runtime.evaluate",
        "params": {
            "expression": "document.body.innerText",
            "returnByValue": True,
        },
    }))

    while True:
        message = json.loads(ws.recv())

        if message.get("id") == 1:
            ws.close()

            return (
                message
                .get("result", {})
                .get("result", {})
                .get("value", "")
            )


def classify_state(text):
    text_lower = text.lower()

    # ---------------------------------------------------------
    # DEFINITELY LEFT / MEETING ENDED
    # ---------------------------------------------------------

    left_markers = [
        "you left the meeting",
        "meeting ended",
        "return to home screen",
        "rejoin",
    ]

    for marker in left_markers:
        if marker in text_lower:
            return "LEFT"

    # ---------------------------------------------------------
    # WAITING / NOT YET ADMITTED
    # ---------------------------------------------------------

    waiting_markers = [
        "ask to join",
        "waiting for the host",
        "waiting to be admitted",
        "ready to join?",
        "you can't join this video call",
        "are you still there?",
    ]

    for marker in waiting_markers:
        if marker in text_lower:
            return "WAITING"

    # ---------------------------------------------------------
    # ACTUAL IN-MEETING DETECTION
    #
    # We intentionally DO NOT use generic buttons such as:
    # "Turn off microphone"
    # "Turn off camera"
    # because those can exist before admission.
    #
    # We require stronger evidence of an active call.
    # ---------------------------------------------------------

    joined_markers = [
        "leave call",
        "meeting details",
        "participants",
    ]

    joined_count = sum(
        1 for marker in joined_markers
        if marker in text_lower
    )

    if joined_count >= 2:
        return "IN_MEETING"

    return "UNKNOWN"


def main():

    print("=" * 60)
    print(" GX9 Memo - Google Meet State Watcher")
    print("=" * 60)
    print(f"Polling every {POLL_INTERVAL} seconds...")
    print()

    was_in_meeting = False
    last_state = None

    while True:

        try:

            tab = get_meet_tab()

            if not tab:

                state = "NO_MEET_TAB"

            else:

                text = get_page_text(tab)

                state = classify_state(text)

                # Print useful debugging information when state changes.
                if state != last_state:

                    print()
                    print("[watcher] State:", state)

                    if state == "UNKNOWN":
                        print("[watcher] Page text sample:")
                        print("----------------------------------------")
                        print(text[:1500])
                        print("----------------------------------------")

                    last_state = state

            # -------------------------------------------------
            # State handling
            # -------------------------------------------------

            if state == "IN_MEETING":

                if not was_in_meeting:
                    print("[watcher] CONFIRMED: bot is in the meeting.")

                was_in_meeting = True

            elif state == "LEFT":

                if was_in_meeting:

                    print()
                    print("=" * 60)
                    print("[watcher] CONFIRMED: bot left the meeting.")
                    print("=" * 60)
                    print()
                    print("[watcher] Stopping recording...")
                    print()

                    import subprocess

                    try:
                        result = subprocess.run(
                            ["./memo_control.sh", "stop"],
                            capture_output=True,
                            text=True,
                            cwd=str(Path(__file__).resolve().parent),
                        )

                        print(result.stdout)

                        if result.stderr:
                            print("[watcher] recorder stderr:")
                            print(result.stderr)

                    except Exception as e:
                        print("[watcher] Failed to stop recorder:", e)

                    print("[watcher] Recording stop command completed.")
                    print("[watcher] Host can continue the meeting normally.")
                    print()

                    break

                else:

                    print(
                        "[watcher] LEFT detected, "
                        "but bot was never confirmed in meeting."
                    )

        except KeyboardInterrupt:

            print()
            print("[watcher] Stopped manually.")
            break

        except Exception as e:

            print("[watcher] Error:", e)

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
