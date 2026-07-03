"""Euclidean (L2) distance in signal space via SWAP test.

Amplitude encoding normalizes the vectors, so the SWAP test only sees the
overlap of the unit vectors (= cosine). To recover the REAL Euclidean
distance, the norms are reinjected, which are classical and known:

    |a - b|^2 = |a|^2 + |b|^2 - 2 |a| |b| <a_hat | b_hat>

where <a_hat|b_hat> is the cosine between the vectors. Since the RSSI
values are shifted to positive values, all amplitudes are >= 0, so
<a_hat|b_hat> = sqrt(|<a_hat|b_hat>|^2) = sqrt(overlap) (positive root).

Euclidean distance is translation-invariant, so the constant offset applied
to the RSSI does not alter the result: it matches the dist_eucl matrix from
the Excel file (computed on raw RSSI).
"""
from __future__ import annotations

import numpy as np

from swap_test import overlap

# Offset that makes all RSSI values positive (min observed = -84 dBm).
RSSI_OFFSET = 100.0


def euclidean_distance_swap(a: np.ndarray, b: np.ndarray, shots: int = 0,
                            seed: int | None = None,
                            offset: float = RSSI_OFFSET) -> float:
    """Euclidean distance between two RSSI vectors via SWAP test."""
    a = np.asarray(a, dtype=float) + offset
    b = np.asarray(b, dtype=float) + offset

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    cos_sim = np.sqrt(overlap(a, b, shots=shots, seed=seed))

    d2 = norm_a**2 + norm_b**2 - 2.0 * norm_a * norm_b * cos_sim
    return float(np.sqrt(max(0.0, d2)))


def euclidean_matrix(train_rssi: np.ndarray, test_rssi: np.ndarray,
                     shots: int = 0, seed: int | None = None) -> np.ndarray:
    """Distance matrix [n_train x n_test]."""
    n_tr, n_te = len(train_rssi), len(test_rssi)
    M = np.zeros((n_tr, n_te))
    for i in range(n_tr):
        for j in range(n_te):
            s = None if seed is None else seed + i * n_te + j
            M[i, j] = euclidean_distance_swap(train_rssi[i], test_rssi[j],
                                              shots=shots, seed=s)
    return M


if __name__ == "__main__":
    a = np.array([-80, -70.5, -64.75, -57.75, -75.25, -71, -67.5, -67.0])
    b = np.array([-70, -66, -64, -55, -73, -72, -72, -63.0])
    d_q = euclidean_distance_swap(a, b)
    d_c = np.linalg.norm(a - b)
    print(f"quantum L2 = {d_q:.6f}   classical L2 = {d_c:.6f}")
