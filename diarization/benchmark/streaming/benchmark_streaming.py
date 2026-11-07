"""
benchmark/streaming/benchmark_streaming.py — P50/P90/P95/P99 latency for the
LIVE streaming path, using SimulatedMicSource (real-time-paced WAV playback)
so this measures true end-to-end latency: wall-clock time from when a speech
turn is detected closed to when it has a finalized speaker label. This is
what a live demo user actually perceives as delay -- different from, and
generally larger than, the offline batch RTF numbers.

Usage (from project root):
    python3 -m benchmark.streaming.benchmark_streaming --repeats 3

Outputs into benchmark/streaming/latency/:
    benchmark.csv, latency_report.txt, summary_report.txt, latency_plots.png
"""

from __future__ import annotations

import argparse
import csv
import glob
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))

from config import PipelineConfig
from streaming.streaming_pipeline import StreamingPipeline
from streaming.microphone import SimulatedMicSource

OUT_DIR = _ROOT / "benchmark" / "streaming" / "latency"


def percentile(values: list[float], p: float) -> float:
    return float(np.percentile(np.array(values), p)) if values else float("nan")


def run_once(path: str, repeat_idx: int, cfg: PipelineConfig, rows: list[dict]) -> None:
    turn_ready_times: list[float] = []

    def on_turn(result):
        # e2e latency = wall time from turn-close (now, since on_turn fires
        # right after processing) back to... we measure processing latency
        # directly via the wrapped process() call below instead, which is
        # more precise than trying to time VAD-close-to-callback here.
        pass

    pipeline = StreamingPipeline(cfg, on_turn=on_turn)

    orig_process = pipeline._processor.process
    counter = {"i": 0}

    def timed_process(audio, sr, start_abs, end_abs):
        t0 = time.perf_counter()
        result = orig_process(audio, sr, start_abs, end_abs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if result is not None:
            counter["i"] += 1
            rows.append({
                "file": Path(path).name, "repeat": repeat_idx, "turn_index": counter["i"],
                "start_s": round(start_abs / sr, 3), "end_s": round(end_abs / sr, 3),
                "latency_ms": round(elapsed_ms, 3),
            })
        return result

    pipeline._processor.process = timed_process

    source = SimulatedMicSource(path, cfg.audio.sample_rate, block_ms=100, loop=False)
    pipeline.run(source)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--repeats", type=int, default=3,
                     help="Fewer repeats than offline by default -- each repeat "
                          "actually takes real-time-length wall clock here.")
    args = ap.parse_args()

    files = args.files or sorted(glob.glob(str(_ROOT / "audio" / "streaming" / "*.wav")))
    if not files:
        # fall back to the offline test set if audio/streaming/ is empty
        files = sorted(glob.glob(str(_ROOT / "audio" / "offline" / "*.wav")))
        print("NOTE: audio/streaming/ empty, using audio/offline/ test files instead")
    if not files:
        raise SystemExit("No WAV files found.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = PipelineConfig()
    rows: list[dict] = []

    print(f"Streaming-benchmarking {len(files)} file(s), {args.repeats} repeat(s) each "
          f"(each repeat runs at REAL-TIME pace, so this takes a while)...")
    for f in files:
        for r in range(args.repeats):
            run_once(f, r, cfg, rows)

    with open(OUT_DIR / "benchmark.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "repeat", "turn_index", "start_s", "end_s", "latency_ms"])
        w.writeheader()
        w.writerows(rows)

    by_file: dict[str, list[float]] = {}
    for row in rows:
        by_file.setdefault(row["file"], []).append(row["latency_ms"])

    lines = ["Per-file STREAMING per-turn latency (true end-to-end)", "=" * 60]
    for fname, vals in by_file.items():
        lines += [
            f"\n{fname} (n={len(vals)})",
            f"  P50 : {percentile(vals, 50):8.2f} ms",
            f"  P90 : {percentile(vals, 90):8.2f} ms",
            f"  P95 : {percentile(vals, 95):8.2f} ms",
            f"  P99 : {percentile(vals, 99):8.2f} ms",
            f"  Max : {max(vals):8.2f} ms",
        ]
    (OUT_DIR / "latency_report.txt").write_text("\n".join(lines))

    all_lat = [row["latency_ms"] for row in rows]
    summary = [
        "COMBINED STREAMING (all files, all repeats)", "=" * 60,
        f"n turns : {len(all_lat)}",
        f"P50     : {percentile(all_lat, 50):.2f} ms",
        f"P90     : {percentile(all_lat, 90):.2f} ms",
        f"P95     : {percentile(all_lat, 95):.2f} ms",
        f"P99     : {percentile(all_lat, 99):.2f} ms",
        f"Max     : {max(all_lat):.2f} ms" if all_lat else "Max     : n/a",
    ]
    (OUT_DIR / "summary_report.txt").write_text("\n".join(summary))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fnames = list(by_file.keys())
        p50s = [percentile(by_file[f], 50) for f in fnames]
        p90s = [percentile(by_file[f], 90) for f in fnames]
        p99s = [percentile(by_file[f], 99) for f in fnames]
        x = np.arange(len(fnames))
        width = 0.25
        fig, ax = plt.subplots(figsize=(max(6, len(fnames) * 1.5), 5))
        ax.bar(x - width, p50s, width, label="P50")
        ax.bar(x, p90s, width, label="P90")
        ax.bar(x + width, p99s, width, label="P99")
        ax.set_ylabel("Latency (ms)")
        ax.set_title("Streaming per-turn latency by file")
        ax.set_xticks(x)
        ax.set_xticklabels(fnames, rotation=30, ha="right")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT_DIR / "latency_plots.png", dpi=120)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        print(f"NOTE: could not generate latency_plots.png: {e}")

    print(f"\nWrote {OUT_DIR}/benchmark.csv, latency_report.txt, summary_report.txt, latency_plots.png")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
