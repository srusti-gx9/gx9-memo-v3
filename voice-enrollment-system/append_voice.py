#!/usr/bin/env python3
"""Add more voice samples to an EXISTING profile.

Use it to cover a new recording condition (for example audio captured through
Google Meet) without losing the original samples:

  python3 append_voice.py --name "Jane" --consent --file clip.wav
  python3 append_voice.py --name "Jane" --file clip.wav --dry-run     # check only

The clip must contain only that person. The whole profile folder is backed up
before anything is changed.
"""
from __future__ import annotations

import argparse
import os
import shutil
import time

import numpy as np

import config
from voice_identity import audio_input as ai
from voice_identity.enrollment import EnrollmentError, extract
from voice_identity.profile_store import MAX_EMBEDDINGS, ProfileError, ProfileStore, normalize_name


def _unit(rows):
    rows = np.asarray(rows, dtype=np.float32)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Add voice samples to an existing profile.")
    ap.add_argument("--name", required=True, help="name of the already-enrolled speaker")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", help="audio/video file on this server")
    src.add_argument("--drive", help="Google Drive share link")
    ap.add_argument("--consent", action="store_true",
                    help="the speaker consents to storing more voice data")
    ap.add_argument("--dry-run", action="store_true", help="analyse only, change nothing")
    ap.add_argument("--force", action="store_true",
                    help="skip the same-person and consistency checks")
    ap.add_argument("--min-match", type=float, default=0.30,
                    help="median similarity to the existing profile required (default 0.30)")
    a = ap.parse_args(argv)

    if not a.consent and not a.dry_run:
        print("ERROR: speaker consent is required (use --consent).")
        return 2
    try:
        name = normalize_name(a.name)
        store = ProfileStore()
    except ProfileError as e:
        print(f"ERROR: {e}")
        return 2
    print(f"Profile folder: {store.root}")
    existing = store.find(name)
    if existing is None:
        print(f"ERROR: '{name}' is not enrolled in this folder. Enroll first with "
              "enroll.py add, or check VES_PROFILE_DIR.")
        return 4

    work = ai.make_workdir()
    try:
        old = _unit(store.load(existing["id"]))
        old_mean = old.mean(axis=0)
        old_mean /= np.linalg.norm(old_mean)

        print("\n[1/3] Getting recording...")
        srcf = ai.from_drive(a.drive, work) if a.drive else ai.from_path(a.file)
        print("[2/3] Converting to 16 kHz mono WAV...")
        wav = ai.convert_to_wav(srcf, work)
        print("[3/3] Detecting speech and extracting embeddings...")
        from voice_identity.embedding import EmbeddingExtractor
        from voice_identity.vad import SileroVAD
        res = extract(wav, SileroVAD(), EmbeddingExtractor())
        for w in res.warnings:
            print(f"  WARNING: {w}")

        new = _unit(res.embeddings)
        median = float(np.median(new @ old_mean))
        print(f"  {len(new)} new windows, consistency {res.cohesion:.2f}")
        print(f"  median similarity to {name}'s existing profile: {median:.2f}")

        problems = []
        if res.cohesion < config.COHESION_WARN:
            problems.append(f"consistency {res.cohesion:.2f} is below {config.COHESION_WARN} "
                            "(the clip may contain several speakers)")
        if median < a.min_match:
            problems.append(f"median similarity {median:.2f} is below {a.min_match:.2f} "
                            f"(this may not be {name}'s voice)")
        if problems and not a.force:
            for p in problems:
                print(f"REFUSED: {p}")
            print("Nothing was changed. Use a cleaner clip of this person, or --force.")
            return 3
        if a.dry_run:
            print("Dry run: nothing was changed.")
            return 0

        keep_old = old
        if len(old) + len(new) > MAX_EMBEDDINGS:
            room = MAX_EMBEDDINGS - len(new)
            if room < 1:
                print("ERROR: too many new windows for one profile.")
                return 1
            keep_old = old[np.linspace(0, len(old) - 1, room).astype(int)]
        combined = np.vstack([keep_old, new])

        backup = store.root.parent / f"{store.root.name}.bak_{time.strftime('%Y%m%d_%H%M%S')}"
        shutil.copytree(store.root, backup)
        os.chmod(backup, 0o700)
        print(f"  Backup of the profile folder: {backup}")

        rec = store.save(name, combined, consent=True, replace=True)
    except (ai.AudioInputError, EnrollmentError, ProfileError) as e:
        print(f"ERROR: {e}")
        return 1
    finally:
        ai.cleanup(work)

    print("\nProfile updated.\n"
          f"  Speaker:           {rec['name']}\n  Profile ID:        {rec['id']}\n"
          f"  Embedding windows: {rec['embedding_count']} (was {len(old)}, added {len(new)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
