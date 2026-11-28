#!/usr/bin/env python3
"""GX9 Memo voice enrollment: add, list and remove voice profiles."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from voice_identity.profile_store import ProfileStore

PROFILE_DIR = HERE / "profiles"


def add_voice(args):
    if not args.consent:
        print("ERROR: Explicit consent is required before storing a voice profile.")
        return 2

    wav_path = Path(args.wav).expanduser().resolve()

    if not wav_path.is_file():
        print(f"ERROR: WAV file not found: {wav_path}")
        return 2

    if wav_path.suffix.lower() != ".wav":
        print("ERROR: Please provide a .wav file.")
        return 2

    try:
        from voice_identity.enrollment import VoiceEnrollment

        print(f"Processing voice recording: {wav_path.name}")
        print("Running Silero VAD and ECAPA-TDNN512 embedding extraction...")

        enrollment = VoiceEnrollment()
        embeddings = enrollment.extract_from_wav(wav_path)

        if embeddings.ndim != 2 or embeddings.shape[1] != 192:
            print(f"ERROR: Unexpected embedding shape: {embeddings.shape}")
            return 2

        if len(embeddings) < 3:
            print(
                f"ERROR: Only {len(embeddings)} usable voice windows found. "
                "At least 3 are required. Use a longer, clearer recording."
            )
            return 2

        if len(embeddings) > 40:  # evenly spaced subset
            embeddings = embeddings[[int(i * len(embeddings) / 40) for i in range(40)]]
        store = ProfileStore(PROFILE_DIR)
        profile_id = store.save(args.name, embeddings, consent=True)

        print("\nVoice profile enrolled successfully.")
        print(f"Name: {args.name}")
        print(f"Embedding windows: {len(embeddings)}")
        print(f"Profile ID: {profile_id}")
        return 0

    except (ValueError, FileExistsError) as exc:
        print(f"ERROR: {exc}")
        return 2
    except Exception as exc:
        print(f"ENROLLMENT FAILED: {type(exc).__name__}: {exc}")
        return 1


def list_voices(_args):
    profiles = ProfileStore(PROFILE_DIR).list_profiles()

    if not profiles:
        print("No voice profiles enrolled yet.")
        return 0

    print("Enrolled voice profiles:")
    for profile in profiles:
        print(
            f"- {profile['name']} | "
            f"{profile['embedding_count']} embeddings | "
            f"ID: {profile['id']}"
        )
    return 0


def remove_voice(args):
    store = ProfileStore(PROFILE_DIR)
    name = args.name.strip().casefold()

    profile = next(
        (
            item for item in store.list_profiles()
            if item["name"].casefold() == name
        ),
        None,
    )

    if profile is None:
        print(f"No profile found for: {args.name}")
        return 1

    removed_name = store.delete(profile["id"])
    print(f"Removed voice profile: {removed_name}")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="GX9 Memo persistent voice profile manager."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    add_parser = commands.add_parser(
        "add", help="Enroll one person's WAV recording"
    )
    add_parser.add_argument("--name", required=True, help="Person's display name")
    add_parser.add_argument("--wav", required=True, help="Path to one person's WAV file")
    add_parser.add_argument(
        "--consent",
        action="store_true",
        help="Confirm that the person consented to voice-profile storage",
    )

    commands.add_parser("list", help="List enrolled voice profiles")

    remove_parser = commands.add_parser("remove", help="Remove a voice profile")
    remove_parser.add_argument("--name", required=True)

    args = parser.parse_args()

    if args.command == "add":
        return add_voice(args)
    if args.command == "list":
        return list_voices(args)
    if args.command == "remove":
        return remove_voice(args)

    return 1


if __name__ == "__main__":
    sys.exit(main())
