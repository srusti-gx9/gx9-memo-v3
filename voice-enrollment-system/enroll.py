#!/usr/bin/env python3
"""Voice Enrollment System - create and manage voice profiles.

Interactive:   python3 enroll.py
Scripted:      python3 enroll.py add --name "Jane Doe" --consent --drive "<link>"
               python3 enroll.py add --name "Jane Doe" --consent --file /path/rec.wav
               python3 enroll.py list | remove --name "Jane Doe" | upload-help
"""
from __future__ import annotations

import argparse
import sys

import config
from voice_identity import audio_input as ai
from voice_identity.enrollment import EnrollmentError, extract
from voice_identity.profile_store import ProfileError, ProfileStore, normalize_name


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        raise SystemExit("\nInput closed - cancelled.")


def yes(prompt: str) -> bool:
    return ask(prompt + " [y/N]: ").lower() in ("y", "yes")


def check_models() -> None:
    missing = [p for p in (config.VAD_MODEL, config.EMBEDDING_MODEL) if not p.is_file()]
    if missing:
        raise SystemExit("Missing model file(s):\n  " + "\n  ".join(map(str, missing)) +
                         "\nPlace them there or set VES_MODELS_DIR.")


def choose_source_interactive() -> tuple[str, str | None]:
    print("\nSelect audio input method:\n  1. Google Drive link\n"
          "  2. Upload from your computer (SSH / SFTP / SCP)\n  3. Existing audio file path on this server")
    while True:
        c = ask("Choice [1-3]: ")
        if c == "1":
            return "drive", ask("Google Drive link: ")
        if c == "2":
            return "upload", None
        if c == "3":
            return "file", ask("Path to audio file: ")
        print("Please enter 1, 2 or 3.")


def pick_from_inbox() -> str:
    print("\n" + ai.upload_instructions() + "\n")
    while True:
        ask("Press Enter when the upload has finished...")
        files = ai.list_inbox()
        if not files:
            print(f"No audio files found in {config.INBOX_DIR} yet.")
            continue
        for i, f in enumerate(files, 1):
            print(f"  {i}. {f.name}  ({f.stat().st_size / 1e6:.1f} MB)")
        n = ask(f"Select file [1-{len(files)}] (Enter = 1): ") or "1"
        if n.isdigit() and 1 <= int(n) <= len(files):
            return str(files[int(n) - 1])
        print("Invalid choice.")


def cmd_add(a) -> int:
    store = ProfileStore()
    interactive = not (a.drive or a.file)
    name = a.name or ask("Enter speaker name: ")
    try:
        name = normalize_name(name)
    except ProfileError as e:
        print(f"ERROR: {e}"); return 2
    consent = a.consent or (interactive and yes(f"Does {name} consent to storing their voice profile?"))
    if not consent:
        print("ERROR: speaker consent is required (use --consent)."); return 2

    existing = store.find(name)
    replace = a.update
    if existing and not replace:
        if interactive and yes(f"'{existing['name']}' is already enrolled. Replace it?"):
            replace = True
        else:
            print(f"ERROR: '{existing['name']}' is already enrolled (use --update)."); return 4

    if a.drive: kind, ref = "drive", a.drive
    elif a.file: kind, ref = "file", a.file
    else: kind, ref = choose_source_interactive()
    if kind == "upload":
        ref = pick_from_inbox(); kind = "file"

    check_models()
    work = ai.make_workdir()
    try:
        print("\n[1/4] Getting recording...")
        src = ai.from_drive(ref, work) if kind == "drive" else ai.from_path(ref)
        print("[2/4] Converting to 16 kHz mono WAV...")
        wav = ai.convert_to_wav(src, work)
        print("[3/4] Detecting speech and extracting embeddings...")
        from voice_identity.embedding import EmbeddingExtractor
        from voice_identity.vad import SileroVAD
        res = extract(wav, SileroVAD(), EmbeddingExtractor())
        for w in res.warnings:
            print(f"  WARNING: {w}")
        print(f"  {len(res.embeddings)} windows, consistency {res.cohesion:.2f}")
        if res.cohesion < config.COHESION_WARN and not a.force:
            print("Not saved. Use a cleaner single-speaker recording, or pass --force.")
            return 3
        print("[4/4] Saving profile...")
        rec = store.save(name, res.embeddings, consent=True, replace=replace)
    except (ai.AudioInputError, EnrollmentError, ProfileError) as e:
        print(f"ERROR: {e}"); return 1
    finally:
        ai.cleanup(work)

    print("\nVoice profile enrolled successfully.\n"
          f"  Speaker:           {rec['name']}\n  Profile ID:        {rec['id']}\n"
          f"  Embedding windows: {rec['embedding_count']}")
    return 0


def cmd_list(_a) -> int:
    rows = ProfileStore().list_profiles()
    if not rows:
        print("No voice profiles enrolled.")
    for p in rows:
        print(f"- {p['name']} | {p['embedding_count']} windows | ID: {p['id']} | {p['created_at'][:10]}")
    return 0


def cmd_remove(a) -> int:
    store = ProfileStore()
    p = store.find(a.name)
    if not p:
        print(f"No profile named '{a.name}'."); return 1
    if not a.yes and not yes(f"Delete the voice profile for '{p['name']}'?"):
        print("Cancelled."); return 1
    store.delete(p["id"])
    print(f"Removed '{p['name']}' (voice data deleted).")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Voice Enrollment System")
    sub = ap.add_subparsers(dest="cmd")
    add = sub.add_parser("add", help="enroll a speaker (interactive if no source is given)")
    add.add_argument("--name"); add.add_argument("--consent", action="store_true")
    g = add.add_mutually_exclusive_group()
    g.add_argument("--drive", metavar="LINK"); g.add_argument("--file", metavar="PATH")
    add.add_argument("--update", action="store_true", help="replace an existing profile")
    add.add_argument("--force", action="store_true", help="save even if consistency is low")
    sub.add_parser("list")
    rm = sub.add_parser("remove"); rm.add_argument("--name", required=True)
    rm.add_argument("--yes", action="store_true")
    sub.add_parser("upload-help", help="show how to copy a recording to this server")
    a = ap.parse_args(argv)
    if a.cmd is None:
        a = ap.parse_args(["add"])
    if a.cmd == "upload-help":
        print(ai.upload_instructions()); return 0
    return {"add": cmd_add, "list": cmd_list, "remove": cmd_remove}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
