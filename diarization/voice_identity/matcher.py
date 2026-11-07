"""Persistent voice identity matching, separate from meeting diarization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from embedding.normalize import l2_normalize
from embedding.similarity import cosine_similarity
from .profile_store import ProfileStore


@dataclass(frozen=True)
class IdentityMatch:
    name: str | None
    similarity: float
    second_best_similarity: float
    matched: bool


class VoiceIdentityMatcher:
    """Compare meeting-speaker embeddings against persistent voice profiles."""

    def __init__(
        self,
        store: ProfileStore | None = None,
        min_similarity: float = 0.70,
        min_margin: float = 0.08,
    ) -> None:
        if not -1.0 <= min_similarity <= 1.0:
            raise ValueError("min_similarity must be between -1 and 1")

        if not 0.0 <= min_margin <= 2.0:
            raise ValueError("min_margin must be between 0 and 2")

        self.store = store or ProfileStore()
        self.min_similarity = min_similarity
        self.min_margin = min_margin
        self._profiles: dict[str, np.ndarray] = {}
        self.reload()

    def reload(self) -> None:
        """Reload persistent profiles from disk."""
        profiles: dict[str, np.ndarray] = {}

        for metadata, embeddings in self.store.load_all():
            name = metadata["name"]
            vectors = np.asarray(embeddings, dtype=np.float32)

            if vectors.ndim != 2 or vectors.shape[1] != 192:
                continue

            if vectors.shape[0] == 0:
                continue

            profiles[name] = vectors

        self._profiles = profiles

    def match(self, embedding: np.ndarray) -> IdentityMatch:
        """Return a known identity only when the match is sufficiently clear."""
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)

        if vector.shape != (192,) or not np.isfinite(vector).all():
            raise ValueError("Expected a finite 192-dimensional embedding")

        vector = l2_normalize(vector)

        if np.linalg.norm(vector) < 1e-8:
            raise ValueError("Cannot match a zero embedding")

        scores: list[tuple[str, float]] = []

        for name, profile_vectors in self._profiles.items():
            similarities = [
                cosine_similarity(vector, profile_vector)
                for profile_vector in profile_vectors
            ]
            scores.append((name, max(similarities)))

        if not scores:
            return IdentityMatch(None, -1.0, -1.0, False)

        scores.sort(key=lambda item: item[1], reverse=True)

        best_name, best_score = scores[0]
        second_score = scores[1][1] if len(scores) > 1 else -1.0

        is_match = (
            best_score >= self.min_similarity
            and best_score - second_score >= self.min_margin
        )

        return IdentityMatch(
            name=best_name if is_match else None,
            similarity=best_score,
            second_best_similarity=second_score,
            matched=is_match,
        )

    @property
    def profile_names(self) -> list[str]:
        return sorted(self._profiles)
