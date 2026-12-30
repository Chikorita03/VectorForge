from __future__ import annotations

import operator
import os
from collections.abc import Sequence

import numpy as np

from vectorforge import metrics
from vectorforge.indexes.base import BaseIndex, FilterFn, SearchResult
from vectorforge.storage import Metadata, VectorId, VectorStore

_INDEX_TYPE = "flat"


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