"""High-level wrapper over the Flat, IVF and HNSW indexes."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from vectorforge.indexes.base import FilterFn, SearchResult
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import HNSWIndex
from vectorforge.indexes.ivf import IVFIndex
from vectorforge.indexes.sq8 import SQ8Index
from vectorforge.storage import Metadata, VectorId

INDEX_TYPES: dict[str, type] = {
    "flat": FlatIndex,
    "ivf": IVFIndex,
    "hnsw": HNSWIndex,
    "sq8": SQ8Index,
}
SEARCH_PARAMS: dict[str, set[str]] = {
    "flat": set(),
    "ivf": {"nprobe"},
    "hnsw": {"ef_search"},
    "sq8": set(),
}
# Index types without their own delete(); the engine tracks deletions for them.
_ENGINE_DELETES = {"flat", "sq8"}


def _base_path(path: str | os.PathLike[str]) -> str:
    return os.fspath(path).removesuffix(".npz")


class VectorForgeEngine:
    """One index behind a thread-safe interface.

    Public calls are serialized by a lock. ``search_batch`` holds it once and
    runs its queries in parallel.
    """

    def __init__(
        self, dim: int, index_type: str = "hnsw", metric: str = "cosine", **params: Any
    ) -> None:
        if index_type not in INDEX_TYPES:
            raise ValueError(f"index_type must be one of {sorted(INDEX_TYPES)}.")
        self.index_type = index_type
        self.index = INDEX_TYPES[index_type](dim, metric=metric, **params)
        # Tombstones for the index types in _ENGINE_DELETES.
        self._flat_deleted: set[VectorId] = set()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.index) - len(self._flat_deleted)

    def __contains__(self, vec_id: VectorId) -> bool:
        store = self.index.store
        row = store.id_to_idx.get(vec_id)
        if row is None:
            return False
        if self.index_type in _ENGINE_DELETES:
            return vec_id not in self._flat_deleted
        return not self.index._deleted[row]

    def add(self, vec_id: VectorId, vector: np.ndarray, metadata: Metadata = None) -> None:
        with self._lock:
            self.index.add(vec_id, vector, metadata)

    def add_batch(
        self,
        ids: Sequence[VectorId],
        vectors: np.ndarray,
        metadata_list: Sequence[Metadata] | None = None,
    ) -> None:
        with self._lock:
            self.index.add_batch(ids, vectors, metadata_list)

    def delete(self, vec_id: VectorId) -> None:
        """Soft delete. Raises ``KeyError`` if the ID is not live."""
        with self._lock:
            if vec_id not in self:
                raise KeyError(vec_id)
            if self.index_type in _ENGINE_DELETES:
                self._flat_deleted.add(vec_id)
            else:
                self.index.delete(vec_id)

    def _check_params(self, params: dict[str, Any]) -> dict[str, Any]:
        params = {name: value for name, value in params.items() if value is not None}
        unknown = set(params) - SEARCH_PARAMS[self.index_type]
        if unknown:
            raise ValueError(f"{self.index_type} search does not accept {sorted(unknown)}.")
        return params

    def _search(
        self, query: np.ndarray, k: int, filter_fn: FilterFn | None, params: dict[str, Any]
    ) -> SearchResult:
        if not self._flat_deleted or k <= 0:
            return self.index.search(query, k, filter_fn=filter_fn, **params)
        # Over-fetch by the number of deleted rows, which keeps the result exact.
        found = self.index.search(query, k + len(self._flat_deleted), filter_fn=filter_fn)
        return [hit for hit in found if hit[0] not in self._flat_deleted][:k]

    def search(
        self,
        query: np.ndarray,
        k: int = 10,
        filter_fn: FilterFn | None = None,
        **params: Any,
    ) -> SearchResult:
        with self._lock:
            return self._search(query, k, filter_fn, self._check_params(params))

    def search_batch(
        self,
        queries: np.ndarray,
        k: int = 10,
        filter_fn: FilterFn | None = None,
        num_workers: int = 4,
        **params: Any,
    ) -> list[SearchResult]:
        """Search many queries; results keep query order.

        Unfiltered flat search uses one matrix product and ignores
        ``num_workers``. Everything else uses a thread pool, where speedup depends on how much time NumPy spends outside the GIL, so HNSW
        (mostly Python code) gains little. ``filter_fn`` must be thread-safe.
        """
        q = np.asarray(queries, dtype=np.float32)
        if q.ndim != 2:
            raise ValueError(f"queries must have shape (Q, dim), got {q.shape}.")
        if num_workers < 1:
            raise ValueError("num_workers must be at least 1.")
        with self._lock:
            checked = self._check_params(params)
            if self.index_type == "flat" and filter_fn is None:
                if k <= 0:
                    return [[] for _ in range(len(q))]
                gone = self._flat_deleted
                found = self.index.search_batch(q, k + len(gone))
                if not gone:
                    return found
                return [[hit for hit in hits if hit[0] not in gone][:k] for hits in found]
            with ThreadPoolExecutor(max_workers=num_workers) as pool:
                return list(pool.map(lambda row: self._search(row, k, filter_fn, checked), q))

    def stats(self) -> dict[str, Any]:
        with self._lock:
            names = {
                "flat": (),
                "sq8": (),
                "ivf": ("nlist", "nprobe"),
                "hnsw": ("M", "M0", "ef_construction", "ef_search"),
            }[self.index_type]
            return {
                "index_type": self.index_type,
                "count": len(self),
                "deleted": len(self.index.store) - len(self),
                "dim": self.index.dim,
                "metric": self.index.metric,
                "params": {name: getattr(self.index, name) for name in names},
            }

    def save(self, path: str | os.PathLike[str]) -> None:
        base = _base_path(path)
        with self._lock:
            self.index.save(base)
            token = json.loads(Path(base + ".json").read_text(encoding="utf-8"))["token"]
            state = {"token": token, "flat_deleted": list(self._flat_deleted)}
            Path(base + ".engine.json").write_text(json.dumps(state), encoding="utf-8")

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> VectorForgeEngine:
        base = _base_path(path)
        sidecar = json.loads(Path(base + ".json").read_text(encoding="utf-8"))
        index_type = sidecar["extra"].get("index_type")
        if index_type not in INDEX_TYPES:
            raise ValueError(f"Unknown index type in {base}.json: {index_type!r}.")
        index = INDEX_TYPES[index_type].load(base)
        engine = cls(index.dim, index_type, index.metric)
        engine.index = index
        state_path = Path(base + ".engine.json")
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state["token"] == sidecar["token"]:
                engine._flat_deleted = set(state["flat_deleted"])
        return engine