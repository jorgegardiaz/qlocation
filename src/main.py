"""Orchestrator for WkNN with quantum distances (SWAP test).

ALWAYS runs the three metrics (Euclidean L2, cosine, and Mahalanobis) and
sweeps k = 1..8.

For each metric:
  1. Computes the distance matrix in signal space ONCE via SWAP test
     (does not depend on k).
  2. For each k, estimates (x,y) of each test point with WkNN (weights
     w = 1/d) and computes the error against the real coordinate.
  3. Dumps the results to CSV and prints a mini summary.

Outputs in output/:
  - euclidean_distances.csv / cosine_distances.csv / mahalanobis_distances.csv : matrices [train x test]
  - euclidean_results.csv   / cosine_results.csv   / mahalanobis_results.csv   : estimates per k and point
  - summary.csv                                                                : mean/median/max error per k

Run:
    uv run src/main.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from data_loader import load_dataset, PROJECT_ROOT
from euclidean import euclidean_matrix
from cosine import cosine_matrix
from mahalanobis import mahalanobis_matrix, classical_mahalanobis_matrix

OUTPUT_DIR = PROJECT_ROOT / "output"
K_VALUES = range(1, 9)          # k = 1..8
SHOTS = 0                       # 0 = exact (statevector)
SEED = 42

METRICS = {
    "euclidean": euclidean_matrix,
    "cosine": cosine_matrix,
    "mahalanobis": mahalanobis_matrix,
}


def wknn_estimate(dist_col: np.ndarray, train_xy: np.ndarray,
                  k: int) -> np.ndarray:
    """Estimates (x,y) of a test point via WkNN with weights w = 1/d."""
    order = np.argsort(dist_col)[:k]
    d = dist_col[order]
    if np.any(d <= 1e-12):                 # exact neighbor
        return train_xy[order[np.argmin(d)]]
    w = 1.0 / d
    return np.average(train_xy[order], axis=0, weights=w)


def save_distance_matrix(path: Path, M: np.ndarray, train_ids, test_ids):
    with path.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["train\\test"] + [f"PA{j}" for j in test_ids])
        for i, tid in enumerate(train_ids):
            wr.writerow([f"PR{tid}"] + [f"{v:.6f}" for v in M[i]])


def evaluate_metric(name: str, M: np.ndarray, ds) -> dict[int, np.ndarray]:
    """Runs WkNN for each k and dumps the results CSV. Returns errors per k."""
    results_path = OUTPUT_DIR / f"{name}_results.csv"
    errors_by_k: dict[int, np.ndarray] = {}

    with results_path.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["k", "test_id", "x_est", "y_est",
                     "x_real", "y_real", "error_m"])
        for k in K_VALUES:
            errs = []
            for j, pid in enumerate(ds.test_ids):
                est = wknn_estimate(M[:, j], ds.train_xy, k)
                real = ds.test_xy[j]
                err = float(np.linalg.norm(est - real))
                errs.append(err)
                wr.writerow([k, f"PA{pid}", f"{est[0]:.4f}", f"{est[1]:.4f}",
                             f"{real[0]:.4f}", f"{real[1]:.4f}", f"{err:.4f}"])
            errors_by_k[k] = np.array(errs)
    return errors_by_k


def print_summary(name: str, errors_by_k: dict[int, np.ndarray]):
    print(f"\n=== Summary {name.upper()} (positioning error, m) ===")
    print(f"  {'k':>2} | {'mean':>7} | {'median':>8} | {'p75':>6} | "
          f"{'p90':>6} | {'max':>7}")
    print("  " + "-" * 52)
    best_k, best_mean = None, np.inf
    for k, e in errors_by_k.items():
        m = e.mean()
        print(f"  {k:>2} | {m:7.3f} | {np.median(e):8.3f} | "
              f"{np.percentile(e, 75):6.3f} | {np.percentile(e, 90):6.3f} | "
              f"{e.max():7.3f}")
        if m < best_mean:
            best_mean, best_k = m, k
    print("  " + "-" * 52)
    print(f"  Best k = {best_k} (mean error {best_mean:.3f} m)")


def plot_error_vs_k(errors_all: dict[str, dict[int, np.ndarray]], path: Path):
    """Plots mean and p90 error vs k for all metrics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, ebk in errors_all.items():
        ks = list(ebk)
        means = [ebk[k].mean() for k in ks]
        p90 = [np.percentile(ebk[k], 90) for k in ks]
        ax1.plot(ks, means, "o-", label=name)
        ax2.plot(ks, p90, "o-", label=name)
    ax1.set(title="Mean error vs k", xlabel="k", ylabel="error (m)")
    ax2.set(title="p90 error vs k", xlabel="k", ylabel="error (m)")
    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle("Quantum WkNN (SWAP test) - BLE positioning")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    fig.savefig(path.with_suffix(".pdf"))   # vector version for the paper
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    ds = load_dataset()
    print(f"Data: {len(ds.train_ids)} train x {len(ds.test_ids)} test, "
          f"8 beacons | k=1..8 | shots={'exact' if not SHOTS else SHOTS}")

    summary_rows = []
    errors_all: dict[str, dict[int, np.ndarray]] = {}
    for name, matrix_fn in METRICS.items():
        M = matrix_fn(ds.train_rssi, ds.test_rssi, shots=SHOTS, seed=SEED)
        save_distance_matrix(OUTPUT_DIR / f"{name}_distances.csv",
                             M, ds.train_ids, ds.test_ids)

        if name == "euclidean":
            diff = np.abs(M - ds.dist_eucl_ref)
            print(f"\nL2 validation vs dist_eucl (Excel): "
                  f"max err={diff.max():.2e}  mean err={diff.mean():.2e}")
        elif name == "mahalanobis" and not SHOTS:
            ref = classical_mahalanobis_matrix(ds.train_rssi, ds.test_rssi)
            diff = np.abs(M - ref)
            print(f"\nMahalanobis validation vs classical: "
                  f"max err={diff.max():.2e}  mean err={diff.mean():.2e}")

        errors_by_k = evaluate_metric(name, M, ds)
        errors_all[name] = errors_by_k
        print_summary(name, errors_by_k)
        for k, e in errors_by_k.items():
            summary_rows.append([name, k, f"{e.mean():.4f}",
                                 f"{np.median(e):.4f}",
                                 f"{np.percentile(e, 75):.4f}",
                                 f"{np.percentile(e, 90):.4f}",
                                 f"{e.max():.4f}"])

    with (OUTPUT_DIR / "summary.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["metric", "k", "mean_error_m", "median_error_m",
                     "p75_error_m", "p90_error_m", "max_error_m"])
        wr.writerows(summary_rows)

    plot_error_vs_k(errors_all, OUTPUT_DIR / "error_vs_k.png")
    plot_error_vs_k(errors_all, OUTPUT_DIR / "error_vs_k.pdf")
    print(f"\nCSVs and plot written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
