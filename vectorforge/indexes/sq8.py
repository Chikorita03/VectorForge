"""Flat index with 8-bit scalar quantization (per-dimension min-max)."""

from __future__ import annotations

import json
import operator
import os
import uuid
from collections.abc import Sequence

import numpy as np

from vectorforge import metrics
from vectorforge.indexes.base import BaseIndex, FilterFn, SearchResult
from vectorforge.storage import Metadata, VectorId, _copy_metadata, _file_paths, _normalize_id

_INDEX_TYPE = "sq8"
_CHUNK = 8192


class SQ8Store:
    """uint8 codes, norms of the decoded vectors, IDs and metadata."""

    def __init__(self, dim: int) -> None:
        self.codes = np.empty((0, dim), dtype=np.uint8)
        self.norms = np.empty(0, dtype=np.float32)
        self.id_to_idx: dict[VectorId, int] = {}
        self.idx_to_id: list[VectorId] = []
        self.metadata: list[Metadata] = []

    def __len__(self) -> int:
        return len(self.idx_to_id)


class SQ8Index(BaseIndex):
    """Exhaustive search over 1-byte-per-dimension codes.

    The quantization range is learned once, from :meth:`train` or the first
    ``add_batch``, which needs at least ``min_train`` vectors. Later values
    outside that range are clipped, so train on representative data.
    Scores are approximate. Adds copy the code array, so prefer large batches.
    """

    def __init__(self, dim: int, metric: str = "cosine", min_train: int = 100) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        if min_train < 1:
            raise ValueError("min_train must be at least 1.")
        self.dim = int(dim)
        self.metric = metrics.validate_metric(metric)
        self.min_train = min_train
        self.mins: np.ndarray | None = None
        self.scales: np.ndarray | None = None
        self.store = SQ8Store(self.dim)

    def __len__(self) -> int:
        return len(self.store)

    def _as_matrix(self, vectors: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            x = np.asarray(vectors, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"vectors must have shape (N, {self.dim}), got {x.shape}.")
        if not np.isfinite(x).all():
            raise ValueError("vectors must be finite float32 values (no NaN or inf).")
        return x

    def train(self, vectors: np.ndarray) -> None:
        """Learn per-dimension ``mins`` and ``scales``. Only allowed while empty."""
        if len(self):
            raise ValueError("Cannot retrain: stored codes depend on the current range.")
        x = self._as_matrix(vectors)
        if len(x) < self.min_train:
            raise ValueError(
                f"Training needs at least min_train={self.min_train} vectors, got {len(x)}."
            )
        self.mins = x.min(axis=0)
        scales = (x.max(axis=0) - self.mins) / np.float32(255)
        self.scales = np.where(scales > 0, scales, 1.0).astype(np.float32)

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
        new_ids = [_normalize_id(i) for i in ids]
        if not new_ids and np.size(vectors) == 0:
            return
        x = self._as_matrix(vectors)
        if len(x) != len(new_ids):
            raise ValueError(f"Got {len(new_ids)} ids but {len(x)} vectors.")
        if metadata_list is None:
            metadata_list = [None] * len(new_ids)
        if len(metadata_list) != len(new_ids):
            raise ValueError("ids and metadata_list must have the same length.")
        metadata = [_copy_metadata(m) for m in metadata_list]
        if len(set(new_ids)) != len(new_ids) or any(i in self.store.id_to_idx for i in new_ids):
            raise ValueError("Duplicate vector ID.")
        if self.mins is None:
            self.train(x)

        codes = np.empty(x.shape, dtype=np.uint8)
        norms = np.empty(len(x), dtype=np.float32)
        for start in range(0, len(x), _CHUNK):
            block = x[start : start + _CHUNK]
            scaled = np.rint((block - self.mins) / self.scales)
            codes[start : start + len(block)] = np.clip(scaled, 0, 255)
            decoded = self._decode(codes[start : start + len(block)])
            norms[start : start + len(block)] = metrics.compute_norms(decoded)

        store = self.store
        first = len(store)
        store.codes = np.concatenate((store.codes, codes))
        store.norms = np.concatenate((store.norms, norms))
        store.metadata.extend(metadata)
        store.idx_to_id.extend(new_ids)
        store.id_to_idx.update(zip(new_ids, range(first, first + len(new_ids))))

    def _decode(self, codes: np.ndarray) -> np.ndarray:
        x = codes.astype(np.float32)
        x *= self.scales
        x += self.mins
        return x

    def _scores(self, q: np.ndarray, rows: np.ndarray | None) -> np.ndarray:
        """Score decoded vectors a chunk at a time, never all at once."""
        codes = self.store.codes if rows is None else self.store.codes[rows]
        norms = self.store.norms if rows is None else self.store.norms[rows]
        out = np.empty(len(codes), dtype=np.float32)
        for start in range(0, len(codes), _CHUNK):
            block = self._decode(codes[start : start + _CHUNK])
            end = start + len(block)
            if self.metric == "cosine":
                out[start:end] = metrics.cosine_similarity(q, block, norms[start:end])
            elif self.metric == "euclidean":
                block -= q
                out[start:end] = np.einsum("ij,ij->i", block, block)
            else:
                out[start:end] = block @ q
        return out

    def search(
        self, query: np.ndarray, k: int = 10, filter_fn: FilterFn | None = None
    ) -> SearchResult:
        with np.errstate(over="ignore"):
            q = np.asarray(query, dtype=np.float32)
        if q.shape != (self.dim,) or not np.isfinite(q).all():
            raise ValueError(f"query must be a finite vector of shape ({self.dim},).")
        k = operator.index(k)
        if k <= 0 or len(self) == 0:
            return []
        rows = None
        if filter_fn is not None:
            rows = np.fromiter(
                (i for i, m in enumerate(self.store.metadata) if filter_fn(m or {})),
                dtype=np.intp,
            )
            if rows.size == 0:
                return []
        indices, scores = metrics.select_top_k(
            self._scores(q, rows), k, higher_is_better=self.metric != "euclidean"
        )
        if rows is not None:
            indices = rows[indices]
        ids = self.store.idx_to_id
        return [(ids[i], s) for i, s in zip(indices.tolist(), scores.tolist())]

    def save(self, path: str | os.PathLike[str]) -> None:
        npz_path, json_path = _file_paths(path)
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex
        arrays = {"codes": self.store.codes, "norms": self.store.norms, "token": np.array(token)}
        if self.mins is not None:
            arrays.update(mins=self.mins, scales=self.scales)
        sidecar = {
            "token": token,
            "dim": self.dim,
            "ids": self.store.idx_to_id,
            "metadata": self.store.metadata,
            "extra": {
                "index_type": _INDEX_TYPE,
                "metric": self.metric,
                "min_train": self.min_train,
            },
        }
        tmp_npz = npz_path.with_name(npz_path.name + ".tmp")
        tmp_json = json_path.with_name(json_path.name + ".tmp")
        with open(tmp_npz, "wb") as fh:
            np.savez(fh, **arrays)
        tmp_json.write_text(json.dumps(sidecar), encoding="utf-8")
        os.replace(tmp_npz, npz_path)
        os.replace(tmp_json, json_path)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> SQ8Index:
        npz_path, json_path = _file_paths(path)
        sidecar = json.loads(json_path.read_text(encoding="utf-8"))
        extra = sidecar["extra"]
        if extra.get("index_type") != _INDEX_TYPE:
            raise ValueError(f"Not an SQ8Index file: {extra.get('index_type')!r}.")
        index = cls(sidecar["dim"], extra["metric"], extra["min_train"])
        store = index.store
        with np.load(npz_path, allow_pickle=False) as data:
            if str(data["token"]) != sidecar["token"]:
                raise ValueError("Index files do not belong to the same save.")
            store.codes, store.norms = data["codes"], data["norms"]
            if "mins" in data.files:
                index.mins, index.scales = data["mins"], data["scales"]
        store.idx_to_id, store.metadata = sidecar["ids"], sidecar["metadata"]
        store.id_to_idx = {vec_id: i for i, vec_id in enumerate(store.idx_to_id)}
        if not len(store.codes) == len(store.norms) == len(store.metadata) == len(store):
            raise ValueError("Corrupt SQ8 index files.")
        return index