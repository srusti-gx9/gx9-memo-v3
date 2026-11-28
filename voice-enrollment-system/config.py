"""Central configuration. Every path can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MODELS_DIR = Path(os.environ.get("VES_MODELS_DIR", ROOT / "models"))
PROFILE_DIR = Path(os.environ.get("VES_PROFILE_DIR", ROOT / "profiles"))
TEMP_DIR = Path(os.environ.get("VES_TEMP_DIR", ROOT / "audio" / "temporary"))
INBOX_DIR = Path(os.environ.get("VES_INBOX_DIR", ROOT / "audio" / "inbox"))

VAD_MODEL = MODELS_DIR / "silero_vad.onnx"
EMBEDDING_MODEL = MODELS_DIR / "ecapa_tdnn512.onnx"

SAMPLE_RATE = 16000
WINDOW_SECONDS = 3.0
HOP_SECONDS = 1.5
MIN_WINDOWS = 3            # fewer than this -> reject
MAX_WINDOWS = 40           # embeddings kept per person
COHESION_WARN = 0.40       # mean pairwise cosine below this -> probably mixed speakers
VAD_THRESHOLD = 0.5
MIN_SPEECH_RATIO = 0.6     # a window is kept if >= 60% of it is speech
MAX_NAME_LENGTH = 64
THREADS = int(os.environ.get("VES_THREADS", "2"))
