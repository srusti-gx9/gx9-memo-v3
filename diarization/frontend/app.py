"""
frontend/app.py — FastAPI application: serves the UI and delegates the
/ws streaming endpoint to streaming/websocket_server.py (single source of
truth for the streaming logic, including the model warm-up and
MAX_SPEAKERS fixes documented there).
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
from fastapi.responses import HTMLResponse

from streaming.websocket_server import app  # reuse the /ws + /health + startup warm-up

# Remove the fallback "/" route from websocket_server.py -- Starlette matches
# routes in registration order (first match wins), so without this the
# fallback registered at import time would always shadow the real page below.
app.router.routes = [r for r in app.router.routes if getattr(r, "path", None) != "/"]

_FRONTEND = Path(__file__).resolve().parent
app.mount("/static", StaticFiles(directory=str(_FRONTEND / "static")), name="static")
templates = Jinja2Templates(directory=str(_FRONTEND / "templates"))


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )
