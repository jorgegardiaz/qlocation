"""SWAP test core in Qiskit (shared by euclidean.py and cosine.py).

The SWAP test estimates the overlap |<a|b>|^2 between two quantum states.
With an ancilla in superposition and a controlled Fredkin (CSWAP):

        P(ancilla = 0) = (1 + |<a|b>|^2) / 2
   =>   |<a|b>|^2 = 2 * P(0) - 1

Classical vectors are loaded via *amplitude encoding*: a vector of
dimension N = 2^n is normalized and mapped to the amplitudes of n qubits.
For 8 beacons => n = 3 qubits per vector.

By default the overlap is computed EXACTLY with the statevector (no
sampling noise), useful for validating the physics. Passing `shots > 0`
emulates the sampling noise of the ancilla.
"""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.quantum_info import Statevector


def _normalize(vec: np.ndarray) -> np.ndarray:
    """Normalizes to unit norm and pads with zeros up to the next power of 2."""
    vec = np.asarray(vec, dtype=float)
    n = int(np.ceil(np.log2(len(vec)))) if len(vec) > 1 else 1
    dim = 2**n
    padded = np.zeros(dim)
    padded[: len(vec)] = vec
    norm = np.linalg.norm(padded)
    if norm == 0:
        raise ValueError("Cannot encode a null vector.")
    return padded / norm


def build_swap_test(a: np.ndarray, b: np.ndarray) -> tuple[QuantumCircuit, int]:
    """Builds the SWAP test circuit for two vectors already given as amplitudes.

    Returns (circuit, n_qubits_per_register). The circuit does NOT include a
    measurement; reading the ancilla is done outside (exact or via shots).
    """
    a_n = _normalize(a)
    b_n = _normalize(b)
    n = int(np.log2(len(a_n)))

    anc = QuantumRegister(1, "anc")
    qa = QuantumRegister(n, "a")
    qb = QuantumRegister(n, "b")
    qc = QuantumCircuit(anc, qa, qb)

    qc.initialize(a_n.tolist(), qa)
    qc.initialize(b_n.tolist(), qb)

    qc.h(anc[0])
    for i in range(n):
        qc.cswap(anc[0], qa[i], qb[i])
    qc.h(anc[0])
    return qc, n


def overlap(a: np.ndarray, b: np.ndarray, shots: int = 0,
            seed: int | None = None) -> float:
    """Estimates |<a|b>|^2 between two real vectors via the SWAP test.

    shots = 0  -> exact result (statevector).
    shots > 0  -> P(0) estimated by sampling the ancilla (shot noise).
    """
    qc, _ = build_swap_test(a, b)
    state = Statevector.from_instruction(qc)
    # Marginal probability of the ancilla (qubit 0) being 0.
    probs = state.probabilities([0])
    p0 = float(probs[0])

    if shots and shots > 0:
        rng = np.random.default_rng(seed)
        p0 = rng.binomial(shots, p0) / shots

    ov = 2.0 * p0 - 1.0
    return max(0.0, min(1.0, ov))  # clip for numerical/shot noise
