"""Shared base for indexes that support soft delete."""

from __future__ import annotations

import json
import operator
import os
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vectorforge import metrics
from vectorforge.indexes.base import BaseIndex, FilterFn, SearchResult
from vectorforge.storage import Metadata, VectorId, VectorStore


def _index_path(path: str | os.PathLike[str]) -> Path:
    return Path(os.fspath(path).removesuffix(".npz") + ".index.npz")


class TombstoneIndex(BaseIndex):
    """Deleted rows stay in the store but never appear in results.

    A deleted ID stays reserved and cannot be added again.
    ``len()`` counts only live vectors.
    """

    def __init__(self, dim: int, metric: str = "cosine", initial_capacity: int = 1024) -> None:
        self.metric = metrics.validate_metric(metric)
        self.store = VectorStore(dim, initial_capacity)
        self._deleted = np.zeros(initial_capacity, dtype=bool)
        self._num_deleted = 0

    @property
    def dim(self) -> int:
        return self.store.dim

    def __len__(self) -> int:
        return len(self.store) - self._num_deleted

    def add(self, vec_id: VectorId, vector: np.ndarray, metadata: Metadata = None) -> None:
        arr = np.asarray(vector)
        if arr.shape != (self.dim,):
            raise ValueError(f"vector must have shape ({self.dim},), got {arr.shape}.")
        self.add_batch([vec_id], arr[None, :], [metadata])

    def add_batch(
        self,
        ids: Sequence[VectorId],
        vectors: np.ndarray,
        metadata_list: Sequence[Metadata] | None = None,
    ) -> None:
        self._check_batch(vectors)
        start = len(self.store)
        self.store.add_batch(ids, vectors, metadata_list)
        end = len(self.store)
        if end > self._deleted.size:
            grown = np.zeros(max(end, 2 * self._deleted.size), dtype=bool)
            grown[: self._deleted.size] = self._deleted
            self._deleted = grown
        if end > start:
            self._index_rows(start, end)

    def _check_batch(self, vectors: np.ndarray) -> None:
        """Hook for subclasses to reject a batch before it is stored."""

    def _index_rows(self, start: int, end: int) -> None:
        raise NotImplementedError

    def delete(self, vec_id: VectorId) -> None:
        """Tombstone a vector. Raises ``KeyError`` if unknown or already deleted."""
        row = self.store.id_to_idx.get(vec_id)
        if row is None or self._deleted[row]:
            raise KeyError(vec_id)
        self._deleted[row] = True
        self._num_deleted += 1

    def _accepts(self, row: int, filter_fn: FilterFn | None) -> bool:
        if self._deleted[row]:
            return False
        return filter_fn is None or bool(filter_fn(self.store.get_metadata(row) or {}))

    def _check_query(self, query: np.ndarray, k: int) -> tuple[np.ndarray, int]:
        with np.errstate(over="ignore"):
            q = np.asarray(query, dtype=np.float32)
        if q.shape != (self.dim,):
            raise ValueError(f"query must have shape ({self.dim},), got {q.shape}.")
        if not np.isfinite(q).all():
            raise ValueError("query must be finite float32 values (no NaN or inf).")
        return q, operator.index(k)

    def _rank(self, q: np.ndarray, rows: np.ndarray, k: int) -> SearchResult:
        """Exact top-k among ``rows``, scored the same way as FlatIndex."""
        if rows.size == 0:
            return []
        rows = np.sort(rows)
        indices, scores = metrics.top_k(
            q,
            self.store.get_active_vectors()[rows],
            k,
            self.metric,
            matrix_norms=self.store.get_active_norms()[rows],
        )
        ids = self.store.idx_to_id
        return [(ids[i], s) for i, s in zip(rows[indices].tolist(), scores.tolist())]

    def _save(
        self,
        path: str | os.PathLike[str],
        index_type: str,
        params: dict[str, Any],
        arrays: dict[str, np.ndarray],
    ) -> None:
        token = uuid.uuid4().hex
        index_path = _index_path(path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = index_path.with_name(index_path.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(
                fh,
                token=np.array(token),
                params=np.array(json.dumps(params)),
                deleted=self._deleted[: len(self.store)],
                **arrays,
            )
        self.store.save(
            path, extra={"index_type": index_type, "metric": self.metric, "token": token}
        )
        os.replace(tmp, index_path)

    @staticmethod
    def _read(
        path: str | os.PathLike[str], index_type: str
    ) -> tuple[VectorStore, str, dict[str, Any], dict[str, np.ndarray]]:
        store, extra = VectorStore.load_with_extra(path)
        if extra.get("index_type") != index_type:
            raise ValueError(f"Expected a {index_type} index, got {extra.get('index_type')!r}.")
        with np.load(_index_path(path), allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}
        if str(arrays.pop("token")) != extra["token"]:
            raise ValueError("Index file does not match the stored vectors.")
        params = json.loads(str(arrays.pop("params")))
        return store, extra["metric"], params, arrays

    def _restore(self, store: VectorStore, deleted: np.ndarray) -> None:
        self.store = store
        self._deleted = np.zeros(max(len(store), 1), dtype=bool)
        self._deleted[: len(store)] = deleted
        self._num_deleted = int(deleted.sum())