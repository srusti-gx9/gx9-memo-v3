#!/usr/bin/env python3
"""relabel_speakers.py - post-meeting speaker naming, decided per diarized speaker.

The live pipeline names a person turn by turn, which is noisy: a person's turns
often score just under the match bar. This script looks at each diarized
speaker's WHOLE audio, compares it with the enrolled voice profiles, and names
that speaker only when the evidence is strong:
  * median similarity to the best profile >= MIN_MEDIAN, and
  * it leads the second-best profile by >= MIN_LEAD, and
  * at least MIN_WINDOWS windows (3 s each) of speech are available.
Anything weaker keeps its existing labels. The input JSON is never modified;
<name>.relabeled.json is written next to it.

Usage (run from the diarization/ folder):
  python3 relabel_speakers.py --wav AUDIO.wav --json SEGMENTS.json [--dry-run]
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np

MIN_MEDIAN = 0.40
MIN_LEAD = 0.15
MIN_WINDOWS = 5
WINDOW_SECONDS = 3.0


def decide(sims, names, min_median=MIN_MEDIAN, min_lead=MIN_LEAD, min_windows=MIN_WINDOWS):
    """sims: (n_windows, n_profiles) similarities for ONE diarized speaker."""
    sims = np.asarray(sims, dtype=float)
    n = sims.shape[0] if sims.ndim == 2 else 0
    if n < min_windows:
        return {"name": None, "windows": n, "medians": [],
                "reason": f"only {n} windows of speech (need {min_windows})"}
    med = np.median(sims, axis=0)
    order = np.argsort(med)[::-1]
    best = int(order[0])
    second = float(med[order[1]]) if len(order) > 1 else -1.0
    lead = float(med[best]) - second
    info = {"windows": n, "medians": [round(float(m), 3) for m in med], "lead": round(lead, 3)}
    if med[best] < min_median:
        return {"name": None, "reason": f"best median {med[best]:.2f} is below {min_median}", **info}
    if lead < min_lead:
        return {"name": None, "reason": f"lead {lead:.2f} over the next person is below {min_lead}", **info}
    return {"name": names[best], "reason": "ok", **info}


def relabel(segments, decisions):
    out, changed = [], 0
    for s in segments:
        d = decisions.get(s["speaker"])
        s2 = dict(s)
        if d and d["name"] and s2.get("label") != d["name"]:
            s2["label_before"] = s2.get("label")
            s2["label"] = d["name"]
            changed += 1
        out.append(s2)
    return out, changed


def compute_sims(segments, signal, sr, means, embedder):
    win = int(WINDOW_SECONDS * sr)
    clips = {}
    for s in segments:
        a, b = int(s["start"] * sr), int(s["end"] * sr)
        clips.setdefault(s["speaker"], []).append(signal[a:b])
    result = {}
    for spk, parts in clips.items():
        audio = np.concatenate(parts)
        rows = []
        for a in range(0, len(audio) - win + 1, win):
            e = embedder.embed_samples(audio[a:a + win])
            if e is None:
                continue
            e = np.asarray(e, dtype=np.float32).ravel()
            e = e / np.linalg.norm(e)
            rows.append(means @ e)
        result[spk] = np.array(rows)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav", required=True, help="meeting audio (any rate; resampled to 16 kHz mono)")
    ap.add_argument("--json", required=True, help="diarization JSON with a 'segments' list")
    ap.add_argument("--out", help="output path (default: <json>.relabeled.json)")
    ap.add_argument("--dry-run", action="store_true", help="print the report, write nothing")
    ap.add_argument("--min-median", type=float, default=MIN_MEDIAN)
    ap.add_argument("--min-lead", type=float, default=MIN_LEAD)
    ap.add_argument("--min-windows", type=int, default=MIN_WINDOWS)
    a = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from config import PipelineConfig
    from embedding.embedding import EmbeddingExtractor
    from preprocessing.audio_utils import load_wav
    from voice_identity.profile_store import ProfileStore, DEFAULT_PROFILE_DIR
    from voice_identity.loader import load_entries

    cfg = PipelineConfig()
    sr = cfg.audio.sample_rate
    entries = load_entries(ProfileStore(os.environ.get("GX9_PROFILE_DIR") or DEFAULT_PROFILE_DIR))
    if not entries:
        sys.exit("No enrolled voice profiles found - nothing to do.")
    names = [e[0] for e in entries]
    means = np.stack([e[1] for e in entries])

    data = json.load(open(a.json))
    segments = data["segments"]
    signal, _ = load_wav(a.wav, sr)
    embedder = EmbeddingExtractor(cfg.embedding, cfg.threads, sr)

    sims = compute_sims(segments, signal, sr, means, embedder)
    decisions = {spk: decide(sims[spk], names, a.min_median, a.min_lead, a.min_windows)
                 for spk in sorted(sims)}

    print(f"\nProfiles: {', '.join(names)}")
    print(f"Rules: median >= {a.min_median}, lead >= {a.min_lead}, windows >= {a.min_windows}\n")
    for spk, d in decisions.items():
        before = collections.Counter(s.get("label") for s in segments if s["speaker"] == spk)
        meds = "  ".join(f"{n}={m:.2f}" for n, m in zip(names, d["medians"])) or "-"
        verdict = f"-> {d['name']}" if d["name"] else "-> unchanged"
        print(f"speaker {spk}: windows={d['windows']:3d}  {meds}")
        print(f"   {verdict}  ({d['reason']})")
        print(f"   labels before: {dict(before)}")

    new_segments, changed = relabel(segments, decisions)
    print(f"\nSegments relabelled: {changed} of {len(segments)}")
    if a.dry_run:
        print("Dry run - nothing written.")
        return

    out = Path(a.out) if a.out else Path(a.json).with_suffix(".relabeled.json")
    data2 = dict(data)
    data2["segments"] = new_segments
    data2["relabel"] = {
        "rules": {"min_median": a.min_median, "min_lead": a.min_lead, "min_windows": a.min_windows},
        "speakers": {str(k): v for k, v in decisions.items()},
    }
    out.write_text(json.dumps(data2, indent=2, ensure_ascii=False))
    print(f"Wrote: {out}")


if __name__ == "__main__":
    main()
