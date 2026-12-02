"""Laplacian Anomaly Detection (LAD) baseline, after Huang et al. (KDD 2020; extended 2023).

Each snapshot is summarized by the vector of its top-k singular values of the
normalized Laplacian (unit-normalized). The "typical" behavior of a context window
is the principal left singular vector of the stacked past vectors; the anomaly score
is 1 - cosine(current, typical). LAD uses a short and a long context window and
takes the larger score.
"""

from __future__ import annotations

import numpy as np


def normalized_laplacian(adjacency: np.ndarray) -> np.ndarray:
    degree = adjacency.sum(axis=1)
    inv_sqrt = np.zeros_like(degree, dtype=float)
    nz = degree > 0
    inv_sqrt[nz] = 1.0 / np.sqrt(degree[nz])
    return np.diag(nz.astype(float)) - inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]


def signature(adjacency: np.ndarray, k: int) -> np.ndarray:
    sv = np.linalg.svd(normalized_laplacian(adjacency), compute_uv=False)[:k]
    norm = np.linalg.norm(sv)
    return sv / norm if norm > 0 else sv


def lad_scores(adjacencies: np.ndarray, k: int | None = None, short: int = 5, long: int = 20) -> np.ndarray:
    """Return one anomaly score per window (0 for the first `long` windows)."""
    n = adjacencies.shape[1]
    k = k or min(20, n - 1)
    sigs = np.stack([signature(a, k) for a in adjacencies])
    scores = np.zeros(len(sigs))
    for t in range(long, len(sigs)):
        best = 0.0
        for w in (short, long):
            ctx = sigs[t - w:t].T  # k x w
            u = np.linalg.svd(ctx, full_matrices=False)[0][:, 0]
            cos = abs(float(np.dot(u, sigs[t])))
            best = max(best, 1.0 - cos)
        scores[t] = best
    return scores
