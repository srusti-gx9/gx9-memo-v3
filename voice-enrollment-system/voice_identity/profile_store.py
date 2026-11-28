"""Persistent, consent-gated storage of voice profiles.

Layout (a flat folder):
    <profile dir>/voices.json     registry {"version": 1, "profiles": [...]}
    <profile dir>/<id>.npz        one array "embeddings", float32 (N, D), L2-normalised
Files are written atomically with owner-only permissions.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import config

_FILE_RE = re.compile(r"[0-9a-f-]{36}\.npz")
MAX_EMBEDDINGS = 100


class ProfileError(Exception):
    pass


def normalize_name(name: str) -> str:
    name = " ".join(name.split())
    if not name or len(name) > config.MAX_NAME_LENGTH:
        raise ProfileError(f"Name must be 1-{config.MAX_NAME_LENGTH} characters.")
    if any(ord(c) < 32 for c in name):
        raise ProfileError("Name contains invalid control characters.")
    return name


def _unit_rows(emb) -> np.ndarray:
    a = np.asarray(emb, dtype=np.float32)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if a.ndim != 2 or not 1 <= a.shape[0] <= MAX_EMBEDDINGS or not np.isfinite(a).all():
        raise ProfileError(f"Embeddings must be a finite (N, D) array with 1-{MAX_EMBEDDINGS} rows.")
    n = np.linalg.norm(a, axis=1, keepdims=True)
    if np.any(n < 1e-8):
        raise ProfileError("Zero-length embeddings are not valid.")
    return np.ascontiguousarray(a / n, dtype=np.float32)


class ProfileStore:
    def __init__(self, root: Path | str | None = None):
        self.root = Path(root or config.PROFILE_DIR)
        self.vector_dir = self.root
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.root, 0o700)
        except OSError:
            pass
        self.registry = self.root / "voices.json"
        if not self.registry.exists():
            self._write_registry({"version": 1, "profiles": []})

    # ---- registry ---------------------------------------------------
    def _read_registry(self) -> dict:
        try:
            data = json.loads(self.registry.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProfileError(f"{self.registry} cannot be read: {exc}") from exc
        if data.get("version") != 1 or not isinstance(data.get("profiles"), list):
            raise ProfileError(f"{self.registry} has an unsupported format.")
        return data

    def _write_registry(self, data: dict) -> None:
        fd, tmp = tempfile.mkstemp(prefix=".voices_", suffix=".tmp", dir=self.root)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, ensure_ascii=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.registry)
        except Exception:
            Path(tmp).unlink(missing_ok=True)
            raise

    # ---- queries ----------------------------------------------------
    def list_profiles(self) -> list[dict]:
        return list(self._read_registry()["profiles"])

    def find(self, name: str) -> dict | None:
        key = " ".join(name.split()).casefold()
        return next((p for p in self.list_profiles() if p["name"].casefold() == key), None)

    def load(self, profile_id: str) -> np.ndarray:
        rec = next((p for p in self.list_profiles() if p["id"] == profile_id), None)
        if rec is None:
            raise ProfileError(f"Unknown voice profile: {profile_id}")
        if not _FILE_RE.fullmatch(rec["file"]):
            raise ProfileError("Invalid profile filename.")
        path = self.root / rec["file"]
        if not path.is_file():
            raise ProfileError(f"Embedding file missing for profile {profile_id}.")
        with np.load(path, allow_pickle=False) as z:
            return _unit_rows(z["embeddings"])

    # ---- changes ----------------------------------------------------
    def save(self, name: str, embeddings, consent: bool, replace: bool = False) -> dict:
        if consent is not True:
            raise ProfileError("Speaker consent is required to store a voice profile.")
        name = normalize_name(name)
        vecs = _unit_rows(embeddings)
        data = self._read_registry()
        if data["profiles"] and self.load(data["profiles"][0]["id"]).shape[1] != vecs.shape[1]:
            raise ProfileError("Embedding size differs from the stored profiles.")
        old = self.find(name)
        if old is not None:
            if not replace:
                raise ProfileError(f"'{old['name']}' is already enrolled.")
            self.delete(old["id"])
            data = self._read_registry()

        pid = str(uuid.uuid4())
        fname = f"{pid}.npz"
        fd, tmp = tempfile.mkstemp(prefix=".profile_", suffix=".npz", dir=self.root)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as fh:
                np.savez_compressed(fh, embeddings=vecs)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.root / fname)
        except Exception:
            Path(tmp).unlink(missing_ok=True)
            raise
        rec = {"id": pid, "name": name, "file": fname,
               "embedding_count": int(vecs.shape[0]),
               "created_at": datetime.now(timezone.utc).isoformat(),
               "consent": True}
        data["profiles"].append(rec)
        try:
            self._write_registry(data)
        except Exception:
            (self.root / fname).unlink(missing_ok=True)
            raise
        return rec

    def delete(self, profile_id: str) -> bool:
        data = self._read_registry()
        rec = next((p for p in data["profiles"] if p["id"] == profile_id), None)
        if rec is None:
            return False
        data["profiles"] = [p for p in data["profiles"] if p["id"] != profile_id]
        self._write_registry(data)
        if _FILE_RE.fullmatch(rec["file"]):
            (self.root / rec["file"]).unlink(missing_ok=True)
        return True
