# qlocation — Quantum WkNN for indoor positioning (BLE)

**Qiskit** implementation of the distance metrics used by the **WkNN**
(Weighted k-Nearest Neighbors) algorithm, computed **quantumly** via the
**SWAP test**, applied to indoor positioning through RSSI *fingerprinting*
of BLE beacons.

## Problem context

A ~6.52 × 10.9 m room with **8 BLE beacons** on the walls. RSSI (signal
strength) is measured on a grid of points:

- **30 training points** (odd) with known (x, y) coordinates.
- **30 test points** (even) whose coordinates are *estimated* with WkNN and
  compared against the real ones to measure accuracy.

Each point is described by an **8-RSSI vector** (one per beacon) in the
so-called *signal space*. The WkNN hypothesis is: points that are close in
signal space are physically close. For each test point, its distance to all
training points is computed, the *k* nearest are taken, and the position is
estimated as a weighted average with weights `w = 1/d`.

## Why quantum (and what to expect)

Distances are computed with a quantum circuit instead of classical
arithmetic. With 8 dimensions, **3 qubits per vector** (2³ = 8) suffice via
*amplitude encoding*.

> **Important:** this project **does not aim for higher accuracy** than the
> classical method — it computes exactly the same distance. Its goal is to
> **demonstrate** that WkNN metrics can be computed quantumly and that the
> result is correct. In fact, quantum L2 reproduces the Excel reference
> matrix up to ~1e-12 (just floating-point error).

### SWAP test

The SWAP test estimates the overlap between two quantum states:

```
P(ancilla = 0) = (1 + |⟨a|b⟩|²) / 2   ⟹   |⟨a|b⟩|² = 2·P(0) − 1
```

From that overlap the three metrics are derived:

- **Cosine** — *amplitude encoding* normalizes the vectors, so the overlap
  is directly `cos²θ`:
  `cos = √overlap`, `cosine_distance = 1 − cos`.

- **Euclidean (L2)** — normalization loses the magnitude, so the norms
  (classical and known) are reinjected:
  `|a − b|² = |a|² + |b|² − 2·|a|·|b|·√overlap`.

- **Mahalanobis** — a Euclidean distance after a linear *whitening*:
  `d_M(a,b) = ‖W·a − W·b‖₂` with `W = Σ^(−1/2)`. The vectors are whitened
  classically and the **same L2 SWAP test is reused**. No new circuit is
  needed.

RSSI values are shifted by a **+100 dBm offset** so that all amplitudes are
positive (needed to take the square root of the overlap with the correct
sign). Euclidean distance is invariant to that shift — that's why it
matches the Excel reference — while cosine **does** depend on the offset.
In Mahalanobis, the whitened vectors have arbitrary sign, so both are
shifted by a scalar that makes them positive (L2 is translation-invariant,
so this does not alter the distance).

### Covariance for Mahalanobis

Σ is estimated as the **global covariance of the 30 training
fingerprints** (decorrelates the beacons). It is not the per-point noise
covariance, which would require the raw 15 s samples (already aggregated
in the Excel file). With only 30 samples in 8D, Σ is **regularized with
shrinkage** toward a scaled identity (Ledoit-Wolf style):
`Σ_reg = (1−α)·Σ + α·(tr(Σ)/d)·I`.
The parameter `α ∈ [0,1]` ranges from pure Mahalanobis (`α=0`) to Euclidean
(`α=1`); the default is `α=0.5` (`DEFAULT_SHRINKAGE` in `mahalanobis.py`).

By default the overlap is computed **exactly** (statevector). With
`shots > 0` the sampling noise of the ancilla can be emulated.

## Structure

```
qlocation/
├── input/
│   └── data.xlsm            # RSSI and coordinates (input)
├── src/
│   ├── main.py               # orchestrator (entry point)
│   ├── swap_test.py          # SWAP test core (shared)
│   ├── euclidean.py          # L2 distance via SWAP test
│   ├── cosine.py              # cosine distance via SWAP test
│   ├── mahalanobis.py        # Mahalanobis distance (whitening + L2 SWAP test)
│   └── data_loader.py        # Excel loading
└── output/                  # results (generated when run)
    ├── {euclidean,cosine,mahalanobis}_distances.csv
    ├── {euclidean,cosine,mahalanobis}_results.csv
    ├── summary.csv
    └── error_vs_k.png
```

## Usage

```bash
uv run src/main.py
```

Runs **all three metrics** (Euclidean, cosine, and Mahalanobis), sweeps
**k = 1..8**, validates L2 against the Excel reference and Mahalanobis
against its classical version, prints a mini summary per metric, and
writes all results to `output/`.

Configurable parameters at the top of `src/main.py`: `K_VALUES`, `SHOTS`
(0 = exact), `SEED`.

## Outputs

| File | Content |
|---|---|
| `{metric}_distances.csv` | Distance matrix [train × test] |
| `{metric}_results.csv`   | Estimated (x, y) and error for each k and point |
| `summary.csv`            | Mean, median, p75, p90, and max error per metric (Euclidean, cosine, Mahalanobis) and k |
| `error_vs_k.png`         | Plot of mean and p90 error vs k |

## Results

Positioning accuracy (mean localization error, in meters):

| Metric | Best k | Mean error | p90 error |
|---|:--:|:--:|:--:|
| Cosine              | 3 | 1.19 m | 1.94 m |
| Euclidean (L2)      | 3 | 1.24 m | 2.09 m |
| Mahalanobis (α=0.5) | 4 | 1.23 m | 2.22 m |

Observations:

- **Consistent with BLE IPS literature** (typically 1–3 m).
- **k ≈ 3–4 is optimal**; the error curve is "U"-shaped: `k = 1` is
  sensitive to noise and `k ≥ 6` over-smooths (biases the estimate toward
  the center of the grid).
- **Cosine** performs somewhat better and, above all, is **more robust to
  outliers** (lower maximum errors), since it ignores the overall signal
  magnitude.
- **Mahalanobis does not improve** on Euclidean for this dataset. The
  shrinkage sweep is telling: `α=0` (pure Mahalanobis) **degrades** to
  ~1.57 m due to covariance overfitting with only 30 samples, and as `α`
  increases it converges to Euclidean (`α=1` is exactly Euclidean). The
  *global* covariance does not capture the noise structure that would
  help; that would require the **per-point noise covariance** (raw
  samples, not available). This is an informative negative result, not an
  implementation failure.
- Some points near the walls (e.g. PA24) accumulate more error: weighted
  WkNN tends to pull edge estimates toward the interior, a known
  limitation of the method.

## Implementation notes

- Requires Python ≥ 3.13. Dependencies in `pyproject.toml`
  (qiskit, qiskit-aer, numpy, openpyxl, matplotlib).
```bash
uv sync
```
- Train and test are aligned by the **number** in the point label (test
  sheets mix `PR`/`PA` prefixes).
- Manhattan (L1) distance was discarded: its quantum implementation
  (QRAM + QPE) is impractical on NISQ hardware and adds nothing to this
  8D problem.
