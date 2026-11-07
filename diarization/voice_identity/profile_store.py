"""Persistent storage for consented speaker voice profiles."""

from __future__ import annotations

import json
import os
import re
import tempfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np


DEFAULT_PROFILE_DIR = Path(__file__).resolve().parents[1] / "profiles"
EMBEDDING_DIM = 192


class ProfileStore:
    """Stores multiple normalized ECAPA embeddings per enrolled person."""

    def __init__(
        self,
        directory: str | Path = DEFAULT_PROFILE_DIR,
        embedding_dim: int = EMBEDDING_DIM,
    ) -> None:
        self.directory = Path(directory)
        self.embedding_dim = embedding_dim

        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")

        self.directory.mkdir(parents=True, exist_ok=True)
        os.chmod(self.directory, 0o700)

        self.index_path = self.directory / "voices.json"
        if not self.index_path.exists():
            self._write_index({"version": 1, "profiles": []})

    @staticmethod
    def _clean_name(name: str) -> str:
        if not isinstance(name, str):
            raise ValueError("Name must be a string")

        name = unicodedata.normalize("NFC", name).strip()
        if not name or len(name) > 80:
            raise ValueError("Name must contain 1 to 80 characters")

        if any(unicodedata.category(c).startswith("C") for c in name):
            raise ValueError("Name contains invalid control characters")

        return name

    def _read_index(self) -> dict:
        try:
            with self.index_path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot read voice profile index: {exc}") from exc

        if data.get("version") != 1 or not isinstance(data.get("profiles"), list):
            raise RuntimeError("Invalid voice profile index format")

        return data

    def _write_index(self, data: dict) -> None:
        fd, temp_name = tempfile.mkstemp(
            prefix=".voices_", suffix=".tmp", dir=self.directory
        )

        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(data, file, indent=2, ensure_ascii=False)
                file.flush()
                os.fsync(file.fileno())

            os.replace(temp_name, self.index_path)
            os.chmod(self.index_path, 0o600)
        except Exception:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
            raise

    def _validate_embeddings(self, embeddings) -> np.ndarray:
        array = np.asarray(embeddings, dtype=np.float32)

        if array.ndim == 1:
            array = array.reshape(1, -1)

        if array.ndim != 2 or array.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Expected embeddings with shape (N, {self.embedding_dim})"
            )

        if not 1 <= array.shape[0] <= 100:
            raise ValueError("A profile must contain between 1 and 100 embeddings")

        if not np.isfinite(array).all():
            raise ValueError("Embeddings contain invalid numeric values")

        norms = np.linalg.norm(array, axis=1, keepdims=True)
        if np.any(norms < 1e-8):
            raise ValueError("Zero-length embeddings are not valid")

        return np.ascontiguousarray(array / norms, dtype=np.float32)

    def save(
        self,
        name: str,
        embeddings,
        consent: bool = False,
    ) -> str:
        if consent is not True:
            raise PermissionError("Explicit voice enrollment consent is required")

        name = self._clean_name(name)
        vectors = self._validate_embeddings(embeddings)
        data = self._read_index()

        if any(p["name"].casefold() == name.casefold()
               for p in data["profiles"]):
            raise ValueError(f"A voice profile for '{name}' already exists")

        profile_id = str(uuid4())
        vector_file = f"{profile_id}.npz"
        vector_path = self.directory / vector_file

        fd, temp_name = tempfile.mkstemp(
            prefix=".profile_", suffix=".npz", dir=self.directory
        )

        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as file:
                np.savez_compressed(file, embeddings=vectors)
                file.flush()
                os.fsync(file.fileno())

            os.replace(temp_name, vector_path)
            os.chmod(vector_path, 0o600)
        except Exception:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
            raise

        data["profiles"].append({
            "id": profile_id,
            "name": name,
            "file": vector_file,
            "embedding_count": int(vectors.shape[0]),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "consent": True,
        })

        try:
            self._write_index(data)
        except Exception:
            vector_path.unlink(missing_ok=True)
            raise

        return profile_id

    def list_profiles(self) -> list[dict]:
        data = self._read_index()
        return [
            {
                "id": p["id"],
                "name": p["name"],
                "embedding_count": p["embedding_count"],
                "created_at": p["created_at"],
            }
            for p in data["profiles"]
        ]

    def load(self, profile_id: str) -> tuple[dict, np.ndarray]:
        data = self._read_index()

        profile = next(
            (p for p in data["profiles"] if p["id"] == profile_id),
            None,
        )
        if profile is None:
            raise KeyError(f"Unknown voice profile: {profile_id}")

        filename = profile["file"]
        if not re.fullmatch(r"[0-9a-f-]{36}\.npz", filename):
            raise RuntimeError("Invalid profile filename")

        path = self.directory / filename
        with np.load(path, allow_pickle=False) as stored:
            vectors = self._validate_embeddings(stored["embeddings"])

        return dict(profile), vectors

    def load_all(self) -> list[tuple[dict, np.ndarray]]:
        return [self.load(p["id"]) for p in self.list_profiles()]

    def delete(self, profile_id: str) -> str:
        data = self._read_index()

        profile = next(
            (p for p in data["profiles"] if p["id"] == profile_id),
            None,
        )
        if profile is None:
            raise KeyError(f"Unknown voice profile: {profile_id}")

        filename = profile["file"]
        if not re.fullmatch(r"[0-9a-f-]{36}\.npz", filename):
            raise RuntimeError("Invalid profile filename")

        data["profiles"] = [
            p for p in data["profiles"] if p["id"] != profile_id
        ]

        self._write_index(data)
        (self.directory / filename).unlink(missing_ok=True)

        return profile["name"]
