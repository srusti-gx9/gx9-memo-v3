"""Getting a recording onto the server and converting it to 16 kHz mono WAV.

Three sources:
  1. Google Drive link      (downloaded with gdown; the file must be shared "anyone with the link")
  2. Upload by SSH/SFTP     (user copies the file into the inbox folder, then picks it)
  3. Existing file path     (anything already on the server)
"""
from __future__ import annotations

import re
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path

import config

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".wma",
             ".mp4", ".mkv", ".webm", ".mov", ".amr", ".3gp"}


class AudioInputError(Exception):
    pass


def drive_file_id(link: str) -> str:
    for pat in (r"/d/([A-Za-z0-9_-]{10,})", r"[?&]id=([A-Za-z0-9_-]{10,})"):
        m = re.search(pat, link)
        if m:
            return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{20,}", link.strip()):
        return link.strip()
    raise AudioInputError("Could not find a Google Drive file ID in that link.")


def from_drive(link: str, workdir: Path) -> Path:
    try:
        import gdown
    except ImportError as exc:
        raise AudioInputError("Google Drive support needs: pip install gdown") from exc
    dest = workdir / "drive_download"
    got = gdown.download(id=drive_file_id(link), output=str(dest), quiet=False)
    if not got or not Path(got).is_file() or Path(got).stat().st_size == 0:
        raise AudioInputError("Download failed. Share the file as 'Anyone with the link' and retry.")
    return Path(got)


def from_path(path: str) -> Path:
    p = Path(path).expanduser()
    if not p.is_file():
        raise AudioInputError(f"File not found: {p}")
    return p


def upload_instructions(user: str | None = None) -> str:
    import getpass
    user = user or getpass.getuser()
    host = socket.getfqdn()
    inbox = config.INBOX_DIR
    return (
        f"Copy the recording from your computer into this folder on the server:\n"
        f"  {inbox}\n\n"
        f"From Windows (PowerShell) or macOS/Linux terminal:\n"
        f"  scp \"C:\\path\\to\\recording.wav\" {user}@{host}:{inbox}/\n"
        f"If you use a key file add:  -i \"C:\\path\\to\\key.pem\"\n"
        f"(WinSCP / FileZilla over SFTP to the same folder works too.)"
    )


def list_inbox() -> list[Path]:
    return sorted((p for p in config.INBOX_DIR.glob("*")
                   if p.is_file() and p.suffix.lower() in AUDIO_EXT),
                  key=lambda p: p.stat().st_mtime, reverse=True)


def convert_to_wav(src: Path, workdir: Path) -> Path:
    """Convert any audio/video file to 16 kHz mono 16-bit WAV."""
    if not shutil.which("ffmpeg"):
        raise AudioInputError("ffmpeg is required (e.g. sudo apt install ffmpeg).")
    out = workdir / "enrollment_16k_mono.wav"
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn",
                        "-ac", "1", "-ar", str(config.SAMPLE_RATE),
                        "-c:a", "pcm_s16le", str(out)],
                       capture_output=True, text=True)
    if r.returncode != 0 or not out.is_file() or out.stat().st_size < 1000:
        raise AudioInputError(f"Could not read that file as audio: {r.stderr.strip()[:300]}")
    return out


def make_workdir() -> Path:
    config.TEMP_DIR.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="enroll_", dir=config.TEMP_DIR))


def cleanup(workdir: Path) -> None:
    shutil.rmtree(workdir, ignore_errors=True)
