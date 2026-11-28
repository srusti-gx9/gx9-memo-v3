"""voice_identity/loader.py - turns stored profiles into what the diarizer preloads."""
from __future__ import annotations

import logging

import numpy as np

_log = logging.getLogger("voice_identity")


def load_entries(store, max_samples: int = 11):
    """Return [(name, average_vector, [sample_vectors])] for every stored person.

    A profile that cannot be read is skipped with a warning, so one damaged
    file never stops a meeting from starting.
    """
    entries = []
    for meta in store.list_profiles():
        try:
            _, vecs = store.load(meta["id"])
        except Exception as exc:  # damaged / missing file
            _log.warning("skipping voice profile %r: %s", meta.get("name"), exc)
            continue
        mean = vecs.mean(axis=0)
        mean = mean / np.linalg.norm(mean)
        step = max(1, len(vecs) // max_samples)
        entries.append((meta["name"], mean.astype(np.float32), list(vecs[::step][:max_samples])))
    return entries
