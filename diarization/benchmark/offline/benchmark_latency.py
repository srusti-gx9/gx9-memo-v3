"""
benchmark/offline/benchmark_latency.py — P50/P90/P95/P99/RTF latency
benchmark for the offline pipeline.

Usage (from project root):
    python3 -m benchmark.offline.benchmark_latency --repeats 10

Outputs into benchmark/offline/latency/:
    benchmark.csv        — raw per-turn samples, every repeat, every file
    latency_report.txt   — per-file P50/P90/P95/P99/max
    summary_report.txt   — combined (all files) percentile summary + RTF
    latency_plots.png    — P50/P90/P99 bar chart per file
"""

from __future__ import annotations

import argparse
import csv
import glob
import statistics
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))

from config import PipelineConfig
from offline.offline_pipeline import OfflinePipeline

OUT_DIR = _ROOT / "benchmark" / "offline" / "latency"


def percentile(values: list[float], p: float) -> float:
    return float(np.percentile(np.array(values), p)) if values else float("nan")


def run_once(path: str, repeat_idx: int, cfg: PipelineConfig,
              turn_rows: list[dict], run_rows: list[dict]) -> None:
    pipeline = OfflinePipeline(cfg)

    orig_process_turn = OfflinePipeline._process_turn
    counter = {"i": 0}

    def timed(self, start_sample, end_sample):
        t0 = time.perf_counter()
        n_before = len(self._segments)
        orig_process_turn(self, start_sample, end_sample)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if len(self._segments) > n_before:
            counter["i"] += 1
            turn_rows.append({
                "file": Path(path).name, "repeat": repeat_idx, "turn_index": counter["i"],
                "start_s": round(start_sample / self._sr, 3),
                "end_s": round(end_sample / self._sr, 3),
                "latency_ms": round(elapsed_ms, 3),
            })

    OfflinePipeline._process_turn = timed
    try:
        t0 = time.perf_counter()
        meta = pipeline.run_file(path)
        wall = time.perf_counter() - t0
    finally:
        OfflinePipeline._process_turn = orig_process_turn

    run_rows.append({
        "file": Path(path).name, "repeat": repeat_idx,
        "processing_s": round(wall, 3), "rtf": meta["rtf"],
        "num_speakers": meta["num_speakers"],
    })


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--repeats", type=int, default=10)
    args = ap.parse_args()

    files = args.files or sorted(glob.glob(str(_ROOT / "audio" / "offline" / "*.wav")))
    if not files:
        raise SystemExit("No WAV files found in audio/offline/.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = PipelineConfig()
    turn_rows: list[dict] = []
    run_rows: list[dict] = []

    print(f"Benchmarking {len(files)} file(s), {args.repeats} repeat(s) each...")
    for f in files:
        for r in range(args.repeats):
            run_once(f, r, cfg, turn_rows, run_rows)

    # benchmark.csv — raw samples
    with open(OUT_DIR / "benchmark.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "repeat", "turn_index", "start_s", "end_s", "latency_ms"])
        w.writeheader()
        w.writerows(turn_rows)

    # per-file breakdown
    by_file: dict[str, list[float]] = {}
    for row in turn_rows:
        by_file.setdefault(row["file"], []).append(row["latency_ms"])

    lines = ["Per-file per-turn processing latency", "=" * 60]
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

    # combined summary + RTF
    all_lat = [row["latency_ms"] for row in turn_rows]
    rtf_by_file: dict[str, list[float]] = {}
    for row in run_rows:
        rtf_by_file.setdefault(row["file"], []).append(row["rtf"])

    summary = [
        "COMBINED (all files, all repeats)", "=" * 60,
        f"n turns      : {len(all_lat)}",
        f"P50          : {percentile(all_lat, 50):.2f} ms",
        f"P90          : {percentile(all_lat, 90):.2f} ms",
        f"P95          : {percentile(all_lat, 95):.2f} ms",
        f"P99          : {percentile(all_lat, 99):.2f} ms",
        f"Max          : {max(all_lat):.2f} ms" if all_lat else "Max          : n/a",
        "", "RTF per file (lower is better; <1.0 = faster than real-time)", "-" * 60,
    ]
    for fname, vals in rtf_by_file.items():
        summary.append(f"  {fname:25s} mean RTF={statistics.mean(vals):.4f}  max RTF={max(vals):.4f}")
    (OUT_DIR / "summary_report.txt").write_text("\n".join(summary))

    # latency_plots.png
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
        ax.set_title("Per-turn processing latency by file")
        ax.set_xticks(x)
        ax.set_xticklabels(fnames, rotation=30, ha="right")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT_DIR / "latency_plots.png", dpi=120)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001 -- plotting is a nice-to-have, never fail the benchmark over it
        print(f"NOTE: could not generate latency_plots.png: {e}")

    print(f"\nWrote {OUT_DIR}/benchmark.csv, latency_report.txt, summary_report.txt, latency_plots.png")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
