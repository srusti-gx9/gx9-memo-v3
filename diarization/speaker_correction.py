"""Utilities for manually correcting speaker labels in meeting transcripts."""

import json
from pathlib import Path


def rename_speaker(transcript: dict, speaker_id: int, new_name: str) -> dict:
    """Return a copy of a transcript with one speaker's labels renamed."""
    if not isinstance(speaker_id, int) or isinstance(speaker_id, bool) or speaker_id < 1:
        raise ValueError("speaker_id must be a positive integer")

    if not isinstance(new_name, str) or not new_name.strip():
        raise ValueError("new_name must be a non-empty string")

    if not isinstance(transcript, dict):
        raise ValueError("transcript must be a dictionary")

    segments = transcript.get("segments")
    if not isinstance(segments, list):
        raise ValueError("transcript must contain a segments list")

    matching = [
        segment for segment in segments
        if isinstance(segment, dict) and segment.get("speaker") == speaker_id
    ]
    if not matching:
        raise ValueError(f"speaker_id {speaker_id} was not found")

    corrected = {
        **transcript,
        "segments": [
            {
                **segment,
                "label": new_name.strip(),
            } if isinstance(segment, dict) and segment.get("speaker") == speaker_id
            else segment.copy() if isinstance(segment, dict)
            else segment
            for segment in segments
        ],
    }
    return corrected


def save_corrected_transcript(transcript: dict, output_path: str | Path) -> Path:
    """Save a corrected transcript as JSON at the specified output path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(transcript, indent=2) + "\n", encoding="utf-8")
    return path
