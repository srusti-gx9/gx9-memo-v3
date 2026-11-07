"""
benchmark/offline/benchmark_accuracy.py — accuracy benchmark for the offline
pipeline.

HONEST SCOPE NOTE: proper diarization accuracy is normally measured with DER
(Diarization Error Rate), which requires frame-level, human-annotated ground
truth (who is speaking at every millisecond, including overlaps). We don't
have that for these test files. What we DO have, and what this script
measures, is a weaker but still useful proxy:

  1. Speaker-count accuracy: does num_speakers match the known real headcount?
  2. Segment-count sanity: wildly more/fewer segments than expected usually
     indicates over/under-segmentation even without frame-level truth.

If proper ground-truth RTTM annotations become available later, replace
`compute_der()` below with a real DER computation (e.g. via pyannote.metrics)
rather than continuing to rely on the speaker-count proxy.

Usage (from project root):
    python3 -m benchmark.offline.benchmark_accuracy

Outputs into benchmark/offline/accuracy/:
    accuracy.csv       — per-file result vs. ground truth
    accuracy_report.txt
    summary.txt
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))

from config import PipelineConfig
from offline.offline_pipeline import OfflinePipeline

OUT_DIR = _ROOT / "benchmark" / "offline" / "accuracy"

# Known ground truth for the bundled test files (headcount only -- see
# module docstring for why this isn't full DER).
GROUND_TRUTH = {
    "single_speaker.wav": 1,
    "conversation.wav": 2,
    "conv3.wav": 3,
    "ahnss.wav": 4,
    "afjiv.wav": 5,
    "edixl.wav": 6,
    "shortturns.wav": 1,
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = PipelineConfig()
    rows = []

    for fname, truth in GROUND_TRUTH.items():
        path = _ROOT / "audio" / "offline" / fname
        if not path.exists():
            print(f"SKIP {fname}: not found in audio/offline/")
            continue
        pipeline = OfflinePipeline(cfg)
        meta = pipeline.run_file(str(path))
        got = meta["num_speakers"]
        rows.append({
            "file": fname, "ground_truth_speakers": truth, "predicted_speakers": got,
            "correct": got == truth, "num_segments": len(meta["segments"]),
        })

    with open(OUT_DIR / "accuracy.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "ground_truth_speakers",
                                              "predicted_speakers", "correct", "num_segments"])
        w.writeheader()
        w.writerows(rows)

    n_correct = sum(1 for r in rows if r["correct"])
    accuracy_pct = 100.0 * n_correct / len(rows) if rows else 0.0

    report = ["Speaker-count accuracy vs known ground truth", "=" * 60]
    for r in rows:
        mark = "OK" if r["correct"] else "MISMATCH"
        report.append(
            f"  {r['file']:22s} truth={r['ground_truth_speakers']} "
            f"got={r['predicted_speakers']} [{mark}] ({r['num_segments']} segments)"
        )
    (OUT_DIR / "accuracy_report.txt").write_text("\n".join(report))

    summary = [
        "SUMMARY", "=" * 60,
        f"Files tested        : {len(rows)}",
        f"Speaker-count correct: {n_correct}/{len(rows)} ({accuracy_pct:.1f}%)",
        "",
        "NOTE: this is speaker-COUNT accuracy, not frame-level DER -- see",
        "module docstring. A file can show 'correct' here while still having",
        "individual segments mislabeled if the count happens to match.",
    ]
    (OUT_DIR / "summary.txt").write_text("\n".join(summary))

    print("\n".join(report))
    print("\n" + "\n".join(summary))
    print(f"\nWrote {OUT_DIR}/accuracy.csv, accuracy_report.txt, summary.txt")


if __name__ == "__main__":
    main()
