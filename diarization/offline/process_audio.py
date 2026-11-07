"""
offline/process_audio.py — CLI entry point for offline diarization, plus
output writing (per-speaker audio, RTTM, JSON) matching the output/ layout.

Usage:
    python3 offline/process_audio.py audio/offline/meeting3min.wav
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root on path

from config import PipelineConfig
from offline.offline_pipeline import OfflinePipeline


def write_outputs(pipeline: OfflinePipeline, meta: dict, cfg: PipelineConfig) -> None:
    cfg.output.json_dir.mkdir(parents=True, exist_ok=True)
    cfg.output.logs_dir.mkdir(parents=True, exist_ok=True)

    # JSON metadata.
    json_path = cfg.output.json_dir / f"{meta['uri']}.json"
    json_path.write_text(json.dumps(meta, indent=2))

    # RTTM (standard diarization format: one line per segment).
    if cfg.output.write_rttm:
        rttm_path = cfg.output.logs_dir / f"{meta['uri']}.rttm"
        lines = []
        for seg in meta["segments"]:
            dur = seg["end"] - seg["start"]
            lines.append(
                f"SPEAKER {meta['uri']} 1 {seg['start']:.3f} {dur:.3f} "
                f"<NA> <NA> speaker_{seg['speaker']} <NA> <NA>"
            )
        rttm_path.write_text("\n".join(lines) + "\n")

    # Per-speaker concatenated audio.
    if cfg.output.write_speaker_audio:
        cfg.output.speaker_audio_dir.mkdir(parents=True, exist_ok=True)
        signal = pipeline._signal  # already-loaded full signal from the run
        sr = pipeline._sr
        per_speaker: dict[int, list] = {}
        for seg in meta["segments"]:
            a, b = int(seg["start"] * sr), int(seg["end"] * sr)
            per_speaker.setdefault(seg["speaker"], []).append(signal[a:b])
        import numpy as np
        for spk, clips in per_speaker.items():
            out_path = cfg.output.speaker_audio_dir / f"{meta['uri']}_speaker_{spk}.wav"
            sf.write(str(out_path), np.concatenate(clips), sr)

    print(f"\nWrote: {json_path}")
    if cfg.output.write_rttm:
        print(f"Wrote: {rttm_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("wav_path", help="Path to the WAV file to diarize")
    args = ap.parse_args()

    cfg = PipelineConfig()
    pipeline = OfflinePipeline(cfg)
    meta = pipeline.run_file(args.wav_path)
    write_outputs(pipeline, meta, cfg)


if __name__ == "__main__":
    main()
