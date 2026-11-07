"""
preprocessing/overlap_detector.py — (optional, NOT implemented)

Honest status: the VAD + embedding + online-clustering architecture used in
this project assigns exactly ONE speaker label per turn. It CANNOT detect
two people talking at the same time -- that requires a frame-level
segmentation model (e.g. pyannote segmentation, multi-label per frame), a
fundamentally different architecture from turn-based VAD + clustering.

If true overlapping-speech detection becomes a hard requirement, a
pyannote-segmentation-based approach (via sherpa-onnx's
OfflineSpeakerDiarization) would need to be added as a separate path -- it
is overlap-aware, at the cost of being an offline (whole-buffer) algorithm
rather than a true streaming one. Not built here; noted as future work.

This module intentionally does not implement a fake/partial overlap detector,
since a detector that silently fails on real overlap is worse than clearly
not having one -- do not import this expecting working overlap detection.
"""

def is_overlap_supported() -> bool:
    return False
