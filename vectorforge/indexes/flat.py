from __future__ import annotations

import operator
import os
from collections.abc import Sequence

import numpy as np

from vectorforge import metrics
from vectorforge.indexes.base import BaseIndex, FilterFn, SearchResult
from vectorforge.storage import Metadata, VectorId, VectorStore

_INDEX_TYPE = "flat"
# Scores held at once by search_batch (about 32 MB as float64).
_BATCH_CELLS = 4_000_000


class FlatIndex(BaseIndex):
    """Exact brute-force search, O(N * D) per query."""

    def __init__(self, dim: int, metric: str = "cosine", initial_capacity: int = 1024) -> None:
        self.metric = metrics.validate_metric(metric)
        self.store = VectorStore(dim, initial_capacity)

    @property
    def dim(self) -> int:
        return self.store.dim

    def __len__(self) -> int:
        return len(self.store)

    def add(self, vec_id: VectorId, vector: np.ndarray, metadata: Metadata = None) -> None:
        self.store.add(vec_id, vector, metadata)

    def add_batch(
        self,
        ids: Sequence[VectorId],
        vectors: np.ndarray,
        metadata_list: Sequence[Metadata] | None = None,
    ) -> None:
        self.store.add_batch(ids, vectors, metadata_list)

    def search(
        self, query: np.ndarray, k: int = 10, filter_fn: FilterFn | None = None
    ) -> SearchResult:
        with np.errstate(over="ignore"):
            q = np.asarray(query, dtype=np.float32)
        if q.shape != (self.dim,):
            raise ValueError(f"query must have shape ({self.dim},), got {q.shape}.")
        if not np.isfinite(q).all():
            raise ValueError("query must be finite float32 values (no NaN or inf).")
        k = operator.index(k)
        if k <= 0 or len(self) == 0:
            return []

        vectors = self.store.get_active_vectors()
        norms = self.store.get_active_norms()

        rows: np.ndarray | None = None
        if filter_fn is not None:
            rows = np.fromiter(
                (i for i in range(len(self)) if filter_fn(self.store.get_metadata(i) or {})),
                dtype=np.intp,
            )
            if rows.size == 0:
                return []
            vectors, norms = vectors[rows], norms[rows]

        indices, scores = metrics.top_k(q, vectors, k, self.metric, matrix_norms=norms)
        if rows is not None:
            indices = rows[indices]

        ids = self.store.idx_to_id
        return [(ids[i], score) for i, score in zip(indices.tolist(), scores.tolist())]

    def _batch_scores(self, q: np.ndarray) -> np.ndarray:
        """``(Q, N)`` scores from a single matrix product."""
        x = self.store.get_active_vectors()
        dots = q @ x.T
        if self.metric == "dot":
            return dots

        x_norms = self.store.get_active_norms().astype(np.float64)
        q_norms = np.sqrt(np.einsum("ij,ij->i", q, q, dtype=np.float64))[:, None]
        if self.metric == "cosine":
            denom = q_norms * x_norms
            scores = np.divide(dots, denom, out=np.zeros_like(denom), where=denom > 0)
            return np.clip(scores, -1.0, 1.0).astype(np.float32)

        scale = np.square(q_norms) + np.square(x_norms)
        dist = scale - 2.0 * dots
        # Same cancellation guard as metrics.euclidean_distance.
        risky = dist <= 1e-2 * scale
        for i in np.flatnonzero(risky.any(axis=1)):
            rows = np.flatnonzero(risky[i])
            dist[i, rows] = metrics.euclidean_distance(q[i], x[rows])
        return np.maximum(dist, 0.0).astype(np.float32)

    def search_batch(self, queries: np.ndarray, k: int = 10) -> list[SearchResult]:
        """Exact top-k for every row of ``queries`` using matrix-matrix products.

        Queries are processed in blocks to bound memory. Scores can differ from
        :meth:`search` in the last float32 digits.
        """
        with np.errstate(over="ignore"):
            q = np.asarray(queries, dtype=np.float32)
        if q.ndim != 2 or q.shape[1] != self.dim:
            raise ValueError(f"queries must have shape (Q, {self.dim}), got {q.shape}.")
        if not np.isfinite(q).all():
            raise ValueError("queries must be finite float32 values (no NaN or inf).")
        k = operator.index(k)
        if k <= 0 or len(self) == 0:
            return [[] for _ in range(len(q))]

        ids = self.store.idx_to_id
        higher = self.metric != "euclidean"
        block = max(1, _BATCH_CELLS // len(self))
        results: list[SearchResult] = []
        for start in range(0, len(q), block):
            for row in self._batch_scores(q[start : start + block]):
                indices, scores = metrics.select_top_k(row, k, higher)
                results.append([(ids[i], s) for i, s in zip(indices.tolist(), scores.tolist())])
        return results

    def save(self, path: str | os.PathLike[str]) -> None:
        self.store.save(path, extra={"index_type": _INDEX_TYPE, "metric": self.metric})

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> FlatIndex:
        store, extra = VectorStore.load_with_extra(path)
        if extra.get("index_type") != _INDEX_TYPE:
            raise ValueError(f"Not a FlatIndex file: index_type={extra.get('index_type')!r}.")
        index = cls(store.dim, extra["metric"], initial_capacity=1)
        index.store = store
        return index