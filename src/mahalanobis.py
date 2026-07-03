"""Mahalanobis distance in signal space via SWAP test.

Mahalanobis is a Euclidean distance after a linear transformation
(whitening):

    d_M(a,b)^2 = (a-b)^T * Sigma^-1 * (a-b) = || W a - W b ||_2^2

where Sigma is the covariance of the training fingerprints and
W = Sigma^-1/2 (symmetric square root of the inverse). Therefore the
quantum part is EXACTLY the same L2 SWAP test: the vectors are whitened
classically and the machinery from euclidean.py is reused.

Two caveats (see README):
  1. With only 30 samples in 8D the covariance is ill-conditioned, so it is
     REGULARIZED with shrinkage toward a scaled identity (Ledoit-Wolf
     style): Sigma_reg = (1-a)*Sigma + a*(tr(Sigma)/d)*I.
  2. After whitening, the vectors have components of arbitrary sign, which
     breaks the "positive root of the overlap" trick. Since Euclidean is
     translation-invariant, BOTH vectors are shifted by a scalar that makes
     them positive without altering the distance.

The Sigma used is the GLOBAL covariance of the 30 training fingerprints
(decorrelates the beacons). It is not the per-point noise covariance, which
would require the raw 15 s samples (not available, already aggregated).
"""
from __future__ import annotations

import numpy as np

from swap_test import overlap

# Default shrinkage toward the scaled identity (0 = unregularized,
# 1 = identity = Euclidean). With only 30 samples, strong regularization
# helps: the global covariance adds nothing and without shrinkage it
# degrades (see README).
DEFAULT_SHRINKAGE = 0.5


def whitening_matrix(train_rssi: np.ndarray,
                     shrinkage: float = DEFAULT_SHRINKAGE) -> np.ndarray:
    """Computes W = Sigma_reg^-1/2 from the training covariance."""
    X = np.asarray(train_rssi, dtype=float)
    sigma = np.cov(X, rowvar=False)                 # (8, 8)
    d = sigma.shape[0]
    mu = np.trace(sigma) / d
    sigma_reg = (1.0 - shrinkage) * sigma + shrinkage * mu * np.eye(d)

    # Symmetric square root of the inverse via eigendecomposition (Sigma is SPD).
    vals, vecs = np.linalg.eigh(sigma_reg)
    vals = np.clip(vals, 1e-12, None)               # numerical robustness
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T


def mahalanobis_distance_swap(a: np.ndarray, b: np.ndarray, W: np.ndarray,
                              shots: int = 0, seed: int | None = None) -> float:
    """Mahalanobis distance between two RSSI vectors via SWAP test.

    W is the whitening matrix (Sigma^-1/2) already fitted on the training set.
    """
    a_w = W @ np.asarray(a, dtype=float)
    b_w = W @ np.asarray(b, dtype=float)

    # Common scalar shift -> positive components (does not alter L2).
    off = max(0.0, -min(a_w.min(), b_w.min())) + 1.0
    a_w = a_w + off
    b_w = b_w + off

    norm_a = np.linalg.norm(a_w)
    norm_b = np.linalg.norm(b_w)
    cos_sim = np.sqrt(overlap(a_w, b_w, shots=shots, seed=seed))

    d2 = norm_a**2 + norm_b**2 - 2.0 * norm_a * norm_b * cos_sim
    return float(np.sqrt(max(0.0, d2)))


def mahalanobis_matrix(train_rssi: np.ndarray, test_rssi: np.ndarray,
                       shots: int = 0, seed: int | None = None,
                       shrinkage: float = DEFAULT_SHRINKAGE) -> np.ndarray:
    """Distance matrix [n_train x n_test]. Fits W on the training set."""
    W = whitening_matrix(train_rssi, shrinkage=shrinkage)
    n_tr, n_te = len(train_rssi), len(test_rssi)
    M = np.zeros((n_tr, n_te))
    for i in range(n_tr):
        for j in range(n_te):
            s = None if seed is None else seed + i * n_te + j
            M[i, j] = mahalanobis_distance_swap(train_rssi[i], test_rssi[j],
                                                W, shots=shots, seed=s)
    return M


def classical_mahalanobis_matrix(train_rssi: np.ndarray, test_rssi: np.ndarray,
                                 shrinkage: float = DEFAULT_SHRINKAGE):
    """Classical reference (for validation)."""
    W = whitening_matrix(train_rssi, shrinkage=shrinkage)
    Tr = (W @ np.asarray(train_rssi, dtype=float).T).T
    Te = (W @ np.asarray(test_rssi, dtype=float).T).T
    return np.linalg.norm(Tr[:, None, :] - Te[None, :, :], axis=2)


if __name__ == "__main__":
    from data_loader import load_dataset

    ds = load_dataset()
    Mq = mahalanobis_matrix(ds.train_rssi, ds.test_rssi)
    Mc = classical_mahalanobis_matrix(ds.train_rssi, ds.test_rssi)
    diff = np.abs(Mq - Mc)
    sigma = np.cov(ds.train_rssi, rowvar=False)
    print(f"cond(Sigma) unregularized = {np.linalg.cond(sigma):.1f}")
    print(f"Quantum vs classical Mahalanobis: "
          f"max err={diff.max():.2e}  mean err={diff.mean():.2e}")
