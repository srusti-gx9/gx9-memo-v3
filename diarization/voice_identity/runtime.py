"""voice_identity/runtime.py - loads the enrolled voices for the pipelines.

Returns None when nobody is enrolled (or loading is switched off), so the
pipelines then behave exactly as before. Switch off with GX9_VOICE_PROFILES=0.
Use another folder with GX9_PROFILE_DIR=/path.
"""
from __future__ import annotations

import logging
import os

_log = logging.getLogger("voice_identity")


def load_enrolled_profiles():
    if os.environ.get("GX9_VOICE_PROFILES", "1") == "0":
        _log.info("voice profiles switched off (GX9_VOICE_PROFILES=0)")
        return None
    try:
        from .loader import load_entries
        from .profile_store import DEFAULT_PROFILE_DIR, ProfileStore
        store = ProfileStore(os.environ.get("GX9_PROFILE_DIR") or DEFAULT_PROFILE_DIR)
        entries = load_entries(store)
    except Exception as exc:  # never let enrollment break a meeting
        _log.warning("voice profiles not loaded: %s", exc)
        print(f"[voice] profiles not loaded: {exc}", flush=True)
        return None
    if not entries:
        return None
    print("[voice] enrolled voices loaded: " + ", ".join(e[0] for e in entries), flush=True)
    return entries
