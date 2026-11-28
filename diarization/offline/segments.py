"""
offline/segments.py — speaker-attributed segments and gap-aware merging.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Segment:
    speaker: int
    start: float
    end: float
    text: str = ""
    label: str = ""   # display name; empty -> "Speaker N"

    @property
    def duration(self) -> float:
        return self.end - self.start

    def __str__(self) -> str:
        name = self.label or f"Speaker {self.speaker + 1}"
        base = f"{name}: {self.start:6.2f}s --> {self.end:6.2f}s"
        return f"{base}  \"{self.text}\"" if self.text else base


def merge_consecutive(segments: list[Segment], max_gap: float = 0.75) -> list[Segment]:
    """Merge adjacent same-speaker segments separated by <= max_gap seconds.
    Gap-aware: two same-speaker segments are only joined if the silence
    between them is small, so separate turns aren't fused into one that
    swallows the pause. Text (if any) is concatenated on merge."""
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: s.start)
    merged: list[Segment] = [Segment(ordered[0].speaker, ordered[0].start, ordered[0].end, ordered[0].text, ordered[0].label)]
    for seg in ordered[1:]:
        cur = merged[-1]
        if seg.speaker == cur.speaker and seg.label == cur.label and (seg.start - cur.end) <= max_gap:
            cur.end = max(cur.end, seg.end)
            if seg.text:
                cur.text = (cur.text + " " + seg.text).strip() if cur.text else seg.text
        else:
            merged.append(Segment(seg.speaker, seg.start, seg.end, seg.text, seg.label))
    return merged
