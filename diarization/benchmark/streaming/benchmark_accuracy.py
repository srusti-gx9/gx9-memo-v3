"""
benchmark/streaming/benchmark_accuracy.py — accuracy benchmark for the
streaming path, same speaker-count proxy methodology as
benchmark/offline/benchmark_accuracy.py (see that module's docstring for why
this isn't full DER). Run through SimulatedMicSource so it exercises the
actual streaming code path, not just the offline batch one.

Usage (from project root):
    python3 -m benchmark.streaming.benchmark_accuracy

Outputs into benchmark/streaming/accuracy/:
    accuracy.csv, accuracy_report.txt, summary.txt
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))

from config import PipelineConfig
from streaming.streaming_pipeline import StreamingPipeline
from streaming.microphone import SimulatedMicSource

OUT_DIR = _ROOT / "benchmark" / "streaming" / "accuracy"

GROUND_TRUTH= {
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
        path = _ROOT / "audio" / "offline" / fname  # reuse the same known files
        if not path.exists():
            print(f"SKIP {fname}: not found")
            continue

        seen_speakers = set()
        def on_turn(result):
            seen_speakers.add(result.speaker)

        pipeline = StreamingPipeline(cfg, on_turn=on_turn)
        source = SimulatedMicSource(str(path), cfg.audio.sample_rate, block_ms=100, loop=False)
        pipeline.run(source)

        got = len(seen_speakers)
        rows.append({
            "file": fname, "ground_truth_speakers": truth,
            "predicted_speakers": got, "correct": got == truth,
        })

    with open(OUT_DIR / "accuracy.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "ground_truth_speakers", "predicted_speakers", "correct"])
        w.writeheader()
        w.writerows(rows)

    n_correct = sum(1 for r in rows if r["correct"])
    accuracy_pct = 100.0 * n_correct / len(rows) if rows else 0.0

    report = ["Streaming speaker-count accuracy vs known ground truth", "=" * 60]
    for r in rows:
        mark = "OK" if r["correct"] else "MISMATCH"
        report.append(f"  {r['file']:22s} truth={r['ground_truth_speakers']} got={r['predicted_speakers']} [{mark}]")
    (OUT_DIR / "accuracy_report.txt").write_text("\n".join(report))

    summary = [
        "SUMMARY", "=" * 60,
        f"Files tested         : {len(rows)}",
        f"Speaker-count correct: {n_correct}/{len(rows)} ({accuracy_pct:.1f}%)",
    ]
    (OUT_DIR / "summary.txt").write_text("\n".join(summary))
    print("\n".join(report))
    print("\n" + "\n".join(summary))


if __name__ == "__main__":
    main()
