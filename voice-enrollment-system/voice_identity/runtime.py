"""Interface for other applications that want to use the enrolled voices.

    from voice_identity.runtime import load_entries, identify
    entries = load_entries()                 # [(name, mean_vector, [sample_vectors])]
    name, score = identify(embedding)        # None if no confident match
Set VES_PROFILE_DIR to point at a different profile folder.
"""
from __future__ import annotations

import numpy as np

from .profile_store import ProfileStore


def _unit(v):
    return v / np.linalg.norm(v)


def load_entries(store: ProfileStore | None = None, max_samples: int = 11):
    store = store or ProfileStore()
    entries = []
    for meta in store.list_profiles():
        try:
            vecs = store.load(meta["id"])
        except Exception:          # one damaged profile must not block the others
            continue
        mean = _unit(vecs.mean(axis=0))
        step = max(1, len(vecs) // max_samples)
        entries.append((meta["name"], mean.astype(np.float32), list(vecs[::step][:max_samples])))
    return entries


def identify(embedding, entries=None, threshold: float = 0.55, margin: float = 0.05):
    entries = entries if entries is not None else load_entries()
    if not entries:
        return None, -1.0
    q = _unit(np.asarray(embedding, dtype=np.float32))
    scored = sorted(((float(q @ e[1]), e[0]) for e in entries), reverse=True)
    best, name = scored[0]
    runner = scored[1][0] if len(scored) > 1 else -1.0
    return (name if best >= threshold and best - runner >= margin else None), best
