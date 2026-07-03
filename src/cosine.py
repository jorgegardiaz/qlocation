"""Cosine distance in signal space via SWAP test.

The SWAP test on the amplitude-encoded (normalized) vectors gives directly
the squared cosine:

    overlap = |<a_hat | b_hat>|^2 = cos^2(theta)

Since the RSSI values are shifted to positive values, all amplitudes are
>= 0 and the cosine is positive, hence:

    cos_sim       = sqrt(overlap)
    cosine_dist   = 1 - cos_sim

Note: unlike Euclidean, cosine DOES depend on the offset applied to the
RSSI (it is not translation-invariant). The offset used is documented.
"""
from __future__ import annotations

import numpy as np

from swap_test import overlap

# Same offset as in euclidean.py so both metrics are comparable.
RSSI_OFFSET = 100.0


def cosine_similarity_swap(a: np.ndarray, b: np.ndarray, shots: int = 0,
                           seed: int | None = None,
                           offset: float = RSSI_OFFSET) -> float:
    """Cosine similarity between two RSSI vectors via SWAP test."""
    a = np.asarray(a, dtype=float) + offset
    b = np.asarray(b, dtype=float) + offset
    return float(np.sqrt(overlap(a, b, shots=shots, seed=seed)))


def cosine_distance_swap(a: np.ndarray, b: np.ndarray, shots: int = 0,
                         seed: int | None = None,
                         offset: float = RSSI_OFFSET) -> float:
    """Cosine distance = 1 - cosine similarity."""
    return 1.0 - cosine_similarity_swap(a, b, shots=shots, seed=seed,
                                        offset=offset)


def cosine_matrix(train_rssi: np.ndarray, test_rssi: np.ndarray,
                  shots: int = 0, seed: int | None = None) -> np.ndarray:
    """Cosine distance matrix [n_train x n_test]."""
    n_tr, n_te = len(train_rssi), len(test_rssi)
    M = np.zeros((n_tr, n_te))
    for i in range(n_tr):
        for j in range(n_te):
            s = None if seed is None else seed + i * n_te + j
            M[i, j] = cosine_distance_swap(train_rssi[i], test_rssi[j],
                                           shots=shots, seed=s)
    return M


if __name__ == "__main__":
    a = np.array([-80, -70.5, -64.75, -57.75, -75.25, -71, -67.5, -67.0])
    b = np.array([-70, -66, -64, -55, -73, -72, -72, -63.0])
    off = RSSI_OFFSET
    cos_q = cosine_similarity_swap(a, b)
    av, bv = a + off, b + off
    cos_c = float(av @ bv / (np.linalg.norm(av) * np.linalg.norm(bv)))
    print(f"quantum cosine = {cos_q:.6f}   classical cosine = {cos_c:.6f}")
