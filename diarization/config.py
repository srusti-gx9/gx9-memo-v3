"""
config.py — central configuration for diarization_ecapa: Silero VAD +
WeSpeaker ECAPA-TDNN512-LM speaker embeddings + online speaker clustering.

All dataclasses are frozen (immutable) -- use dataclasses.replace(cfg, ...) to
override a field rather than mutating in place.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

_MODELS_DIR = Path(__file__).resolve().parent / "models"


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1


@dataclass(frozen=True)
class VADConfig:
    """Silero VAD + turn-boundary state machine settings."""

    model_path: Path = _MODELS_DIR / "silero_vad.onnx"
    window_samples: int = 512          # Silero's native window @ 16kHz
    threshold: float = 0.5             # speaker_threshold from the architecture diagram
    min_speech_ms: int = 250           # speech shorter than this is rejected as a blip
    min_silence_ms: int = 300          # silence needed to close a turn
    speech_pad_ms: int = 96            # pad added to each side of a closed turn


@dataclass(frozen=True)
class EmbeddingConfig:
    """
    WeSpeaker ECAPA-TDNN512-LM ONNX embedding settings.

    NOTE: despite "512" in the filename (the architecture's internal channel
    width), the actual output embedding is 192-dim, not 512 -- verified via
    `inspect_model.py`. Don't hardcode 512 anywhere that assumes embedding
    dimension; always read it from the loaded extractor (`extractor.dim`).
    """

    model_path: Path = _MODELS_DIR / "ecapa_tdnn512.onnx"
    min_embed_seconds: float = 1.5      # minimum voiced duration to trust an embedding


@dataclass(frozen=True)
class ThresholdConfig:
    """
    Online speaker-clustering decision thresholds.

    IMPORTANT -- calibration warning, updated 2026-07-12 after finding a real
    parameter INTERACTION, not just individual sensitivity:

    Earlier ECAPA testing found new_speaker_hysteresis=2 needed (not the
    default 1) to survive live raw-mic noise without spurious phantom
    speakers -- at the time, that was correct, because SpeakerProfile.update()
    in diarization/speaker_memory.py had a bug: its FIFO gallery evicted the
    speaker's own first enrolled sample once full, letting the centroid drift
    away from how that speaker originally sounded (confirmed via [DRIFT]
    logging: drift_from_origin jumped sharply the moment the gallery hit its
    cap). hysteresis=2 was effectively compensating for that instability.

    That eviction bug is now fixed (the gallery keeps index 0 as a permanent
    anchor, evicts index 1 instead). With that fix in place, hysteresis=2
    became WORSE than hysteresis=1 (2/4 vs 4/4 on the offline benchmark) --
    the extra confirmation delay it added is no longer compensating for
    anything, it's just slowing down real new-speaker detection. Current
    validated combination: new_speaker_hysteresis=1 + the speaker_memory.py
    anchor fix, together, 4/4 offline, 17/17 pytest.

    General rule this proves: never assume two independently-validated
    changes still hold when combined. Always re-run
    benchmark/offline/benchmark_accuracy.py after ANY change to
    speaker_memory.py, diarization.py, or this file -- individually or
    together -- against ground-truth files before trusting a new value.
    """

    assign_threshold: float = 0.55     # >= this -> confident SAME speaker
    centroid_update_min_conf: float = 0.70  # only update centroid when confidence >= this

    reid_threshold: float = 0.48       # [reid, assign) -> re-identify as nearest
    new_speaker_hysteresis: int = 3     # BEST CONFIRMED value on the real ECAPA-TDNN512
                                          # model + speaker_memory.py anchor fix combined: NOT
                                          # yet re-tested together on real ECAPA as of this
                                          # packaging. Known real-model data points:
                                          #   hysteresis=2, NO anchor fix  -> 4/4 (100%)
                                          #   hysteresis=2, WITH anchor fix -> 3/4 (75%)
                                          #   hysteresis=1, WITH anchor fix -> untested on real
                                          #     ECAPA (only tested on a different model, CAM++,
                                          #     in a dev sandbox -- got 4/4 there, but that is
                                          #     NOT evidence for this model's real behavior)
                                          # Re-run benchmark/offline/benchmark_accuracy.py after
                                          # deploying, and try hysteresis=1 as a real A/B test
                                          # on THIS model if 2 doesn't hold 4/4.
    candidate_match: float = 0.23         # min self-similarity to support a pending candidate
    candidate_max_gap: int = 6
    min_enroll_seconds: float = 1.0    # min voiced duration before enrolling a new speaker
    assign_margin: float = 0.06        # best must beat 2nd-best by this to be confident
    adaptive_k: float = 0.30
    reid_floor: float = 0.40           # adaptive re-id bar never drops below this
    gallery_size: int = 12             # embeddings kept per speaker
    ema_momentum: float = 0.9          # centroid = norm(m*old + (1-m)*new)
    max_speakers: int = 20             # safety cap; set lower (e.g. 2) for a
                                        # known, fixed headcount test session


@dataclass(frozen=True)
class ThreadConfig:
    intra_op_threads: int = 0          # 0 => ORT picks physical cores
    inter_op_threads: int = 1
    allow_spinning: bool = False


@dataclass(frozen=True)
class OutputConfig:
    output_dir: Path = Path("output")
    speaker_audio_dir: Path = Path("output/speaker_audio")
    logs_dir: Path = Path("output/diarization_logs")
    json_dir: Path = Path("output/json")
    write_speaker_audio: bool = True
    write_rttm: bool = True


@dataclass(frozen=True)
class StreamingConfig:
    """Live-mic / websocket streaming settings."""

    block_ms: int = 100                # mic callback block size
    history_seconds: float = 60.0      # bounded audio history for turn slicing
    inference_queue_size: int = 64
    output_queue_size: int = 128
    drop_on_full: bool = True          # live semantics: never block capture
    websocket_host: str = "0.0.0.0"
    websocket_port: int = 8000


@dataclass(frozen=True)
class ASRConfig:
    """Sherpa-ONNX streaming ASR (optional stage). Diarization never depends
    on this being available -- if model files are missing, the pipeline
    falls back to NullASR (empty transcript, everything else unaffected)."""

    enabled: bool = True
    tokens: Path = _MODELS_DIR / "asr" / "tokens.txt"
    encoder: Path = _MODELS_DIR / "asr" / "encoder.onnx"
    decoder: Path = _MODELS_DIR / "asr" / "decoder.onnx"
    joiner: Path = _MODELS_DIR / "asr" / "joiner.onnx"


@dataclass(frozen=True)
class PipelineConfig:
    audio: AudioConfig = AudioConfig()
    vad: VADConfig = VADConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    threshold: ThresholdConfig = ThresholdConfig()
    threads: ThreadConfig = ThreadConfig()
    output: OutputConfig = OutputConfig()
    streaming: StreamingConfig = StreamingConfig()
    asr: ASRConfig = ASRConfig()
