"""
onnx_session.py — shared ONNX Runtime session factory, tuned for low-latency
CPU inference.
"""

from __future__ import annotations

from pathlib import Path

import onnxruntime as ort

from config import ThreadConfig
from utils import get_logger

_log = get_logger("onnx")


def build_session_options(threads: ThreadConfig) -> ort.SessionOptions:
    so = ort.SessionOptions()
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = threads.intra_op_threads
    so.inter_op_num_threads = threads.inter_op_threads
    so.add_session_config_entry(
        "session.intra_op.allow_spinning", "1" if threads.allow_spinning else "0"
    )
    return so


def make_session(model_path: Path, threads: ThreadConfig) -> ort.InferenceSession:
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {path}")
    so = build_session_options(threads)
    sess = ort.InferenceSession(
        str(path), sess_options=so, providers=["CPUExecutionProvider"]
    )
    _log.info(
        "loaded %s (intra=%d inter=%d spin=%s)",
        path.name, threads.intra_op_threads, threads.inter_op_threads,
        threads.allow_spinning,
    )
    return sess
