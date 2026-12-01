"""Safe formatting helpers for ASR transcripts."""

from __future__ import annotations

import re


def format_transcript(text: str) -> str:
    """Normalize whitespace and capitalize sentence beginnings.

    Existing punctuation and spoken words are preserved. No punctuation
    is added because ASR output may contain incomplete speech.
    """
    if not text:
        return ""

    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(
        r"(^|[.!?]\s+)([a-z])",
        lambda match: match.group(1) + match.group(2).upper(),
        text,
    )
