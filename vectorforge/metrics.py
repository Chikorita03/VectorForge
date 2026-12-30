"""Similarity and distance metrics for one query against an (N, D) matrix."""

from __future__ import annotations

import numpy as np

VALID_METRICS: tuple[str, ...] = ("cosine", "euclidean", "dot")

# The norm identity for L2 loses precision when the result is tiny compared with
# ||a||^2 + ||b||^2. Rows below this ratio are recomputed from differences.
_CANCELLATION_RATIO = 1e-2
_RECOMPUTE_CHUNK = 4096


def validate_metric(metric: str) -> str:
    if metric not in VALID_METRICS:
        raise ValueError(f"Unknown metric {metric!r}; expected one of {VALID_METRICS}.")
    return metric


def _prepare(query: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(query, dtype=np.float32)
    m = np.asarray(matrix, dtype=np.float32)
    if q.ndim != 1:
        raise ValueError(f"query must have shape (D,), got {q.shape}.")
    if m.ndim != 2:
        raise ValueError(f"matrix must have shape (N, D), got {m.shape}.")
    if m.shape[1] != q.shape[0]:
        raise ValueError(f"Dimension mismatch: query has {q.shape[0]}, matrix has {m.shape[1]}.")
    return q, m


def compute_norms(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2 norms."""
    m = np.asarray(matrix, dtype=np.float32)
    if m.ndim != 2:
        raise ValueError(f"matrix must have shape (N, D), got {m.shape}.")
    return np.sqrt(np.einsum("ij,ij->i", m, m, dtype=np.float64)).astype(np.float32)


def _resolve_norms(
    q: np.ndarray,
    m: np.ndarray,
    matrix_norms: np.ndarray | None,
    query_norm: float | None,
) -> tuple[np.ndarray, float]:
    if matrix_norms is None:
        matrix_norms = compute_norms(m)
    norms = np.asarray(matrix_norms, dtype=np.float64)
    if norms.shape != (m.shape[0],):
        raise ValueError(f"matrix_norms must have shape ({m.shape[0]},), got {norms.shape}.")
    if query_norm is None:
        query_norm = np.sqrt(np.einsum("i,i->", q, q, dtype=np.float64))
    return norms, float(query_norm)


def cosine_similarity(
    query: np.ndarray,
    matrix: np.ndarray,
    matrix_norms: np.ndarray | None = None,
    query_norm: float | None = None,
) -> np.ndarray:
    """Cosine similarity per row. Zero vectors score 0."""
    q, m = _prepare(query, matrix)
    norms, q_norm = _resolve_norms(q, m, matrix_norms, query_norm)
    dots = (m @ q).astype(np.float64)
    denom = norms * q_norm
    scores = np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)
    return np.clip(scores, -1.0, 1.0).astype(np.float32)


def euclidean_distance(
    query: np.ndarray,
    matrix: np.ndarray,
    matrix_norms: np.ndarray | None = None,
    query_norm: float | None = None,
    squared: bool = True,
) -> np.ndarray:
    """L2 distance per row, squared by default."""
    q, m = _prepare(query, matrix)
    norms, q_norm = _resolve_norms(q, m, matrix_norms, query_norm)
    scale = np.square(norms) + q_norm * q_norm
    dist = scale - 2.0 * (m @ q).astype(np.float64)

    risky = np.flatnonzero(dist <= _CANCELLATION_RATIO * scale)
    for start in range(0, risky.size, _RECOMPUTE_CHUNK):
        rows = risky[start : start + _RECOMPUTE_CHUNK]
        diff = m[rows].astype(np.float64) - q
        dist[rows] = np.einsum("ij,ij->i", diff, diff)

    np.maximum(dist, 0.0, out=dist)
    if not squared:
        np.sqrt(dist, out=dist)
    return dist.astype(np.float32)


def dot_product(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    q, m = _prepare(query, matrix)
    return m @ q


def select_top_k(
    scores: np.ndarray, k: int, higher_is_better: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Best k as (indices, scores). Ties go to the lower index."""
    scores = np.asarray(scores)
    if scores.ndim != 1:
        raise ValueError(f"scores must be one-dimensional, got shape {scores.shape}.")
    n = scores.shape[0]
    k = min(k, n)
    if k <= 0:
        return np.empty(0, dtype=np.intp), scores[:0]

    keys = -scores if higher_is_better else scores
    if k < n:
        cutoff = keys[np.argpartition(keys, k - 1)[k - 1]]
        candidates = np.flatnonzero(keys <= cutoff)
    else:
        candidates = np.arange(n)

    order = np.argsort(keys[candidates], kind="stable")[:k]
    indices = candidates[order]
    return indices, scores[indices]


def top_k(
    query: np.ndarray,
    matrix: np.ndarray,
    k: int,
    metric: str = "cosine",
    matrix_norms: np.ndarray | None = None,
    query_norm: float | None = None,
    squared: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Score the matrix and return the best k as (indices, scores)."""
    validate_metric(metric)
    if metric == "cosine":
        scores = cosine_similarity(query, matrix, matrix_norms, query_norm)
    elif metric == "euclidean":
        scores = euclidean_distance(query, matrix, matrix_norms, query_norm, squared)
    else:
        scores = dot_product(query, matrix)
    return select_top_k(scores, k, higher_is_better=metric != "euclidean")