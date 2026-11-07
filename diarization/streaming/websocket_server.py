"""
streaming/websocket_server.py — browser-mic streaming diarization over
FastAPI + WebSocket.

  1. Model warm-up at server STARTUP, not per-connection. Without this, each
     new browser session pays a multi-second cold ONNX load before it can
     process any audio -- easy to mistake for a broken demo.
  2. Optional MAX_SPEAKERS env var to hard-cap speaker count for a
     known headcount test (e.g. =2 for a two-person test session) -- prevents
     phantom extra speakers by construction rather than by threshold tuning.

Run:
    python3 -m streaming.websocket_server
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import time

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from config import PipelineConfig, ThresholdConfig
from streaming.streaming_pipeline import StreamingPipeline
from utils import get_logger

_log = get_logger("websocket_server")

app = FastAPI(title="Diarization ECAPA — Streaming")

# NOTE: the "/" route is intentionally NOT defined here. It's owned by
# frontend/app.py (Jinja2 template + static assets). This module only owns
# /ws, /health, and the startup warm-up, so it can also be run standalone
# (python3 -m streaming.websocket_server) with a minimal fallback page below,
# without conflicting with frontend/app.py's route when frontend/app.py
# imports and extends this `app` object.
_FALLBACK_INDEX_HTML = """
<!doctype html><html><head><title>Diarization ECAPA (standalone)</title></head>
<body style="font-family:sans-serif;max-width:640px;margin:2rem auto">
<h2>Diarization ECAPA — /ws is live</h2>
<p>This is the minimal standalone page (no static UI). Run via
<code>frontend/app.py</code> instead for the full mic-test UI.</p>
</body></html>
"""


@app.on_event("startup")
async def _warm_models() -> None:
    """One-time model load at server boot, not per browser connection."""
    t0 = time.perf_counter()
    max_speakers_override = os.environ.get("MAX_SPEAKERS", "")
    cfg = PipelineConfig()
    if max_speakers_override.isdigit():
        cfg = dataclasses.replace(
            cfg,
            threshold=dataclasses.replace(cfg.threshold, max_speakers=int(max_speakers_override)),
        )
        _log.info("max_speakers capped at %s for this run", max_speakers_override)
    app.state.cfg = cfg
    try:
        warm = StreamingPipeline(cfg)
        del warm
    except Exception as e:  # noqa: BLE001 -- never block server startup on this
        _log.warning("model warm-up failed (sessions will cold-build): %s", e)
        return
    _log.info("model warm-up complete in %.2fs", time.perf_counter() - t0)


@app.get("/", response_class=HTMLResponse)
async def _fallback_index() -> str:
    """Only reached if this module is run standalone. When imported by
    frontend/app.py, that module registers its own '/' AFTER this one is
    imported, and FastAPI's routing checks routes in registration order --
    so frontend/app.py explicitly removes this route on import (see there)
    to guarantee its templated version wins, rather than relying on order."""
    return _FALLBACK_INDEX_HTML


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    sid = f"{int(time.time())}"
    _log.info("client connected (sid=%s)", sid)

    cfg = getattr(app.state, "cfg", PipelineConfig())
    loop = asyncio.get_event_loop()
    turns_out: list[dict] = []

    def on_turn(result) -> None:
        payload = {
            "speaker": result.speaker,
            "start": round(result.start, 2),
            "end": round(result.end, 2),
            "is_new": result.is_new_speaker,
            "text": result.text,
        }
        turns_out.append(payload)
        asyncio.run_coroutine_threadsafe(
            websocket.send_text(json.dumps({"type": "turn", **payload})), loop
        )

    pipeline = StreamingPipeline(cfg, on_turn=on_turn)
    pipeline._running.set()  # feed_chunk-driven mode: no capture thread needed
    import threading
    infer_thread = threading.Thread(target=pipeline._inference_loop, daemon=True)
    infer_thread.start()

    try:
        await websocket.send_text(json.dumps({"type": "status", "status": "ready"}))
        while True:
            data = await websocket.receive_bytes()
            # Expect 16kHz mono float32 PCM per message (browser side must
            # match -- see frontend/static/js/app.js for the AudioWorklet
            # config, including autoGainControl: true per today's finding).
            chunk = np.frombuffer(data, dtype=np.float32)
            pipeline.feed_chunk(chunk)
    except WebSocketDisconnect:
        _log.info("client disconnected (sid=%s)", sid)
    finally:
        pipeline._running.clear()
        infer_thread.join(timeout=5)


if __name__ == "__main__":
    import uvicorn
    cfg = PipelineConfig()
    uvicorn.run(app, host=cfg.streaming.websocket_host, port=cfg.streaming.websocket_port)
