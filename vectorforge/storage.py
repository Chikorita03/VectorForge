from __future__ import annotations

import json
import os
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vectorforge.metrics import compute_norms

VectorId = str | int
Metadata = dict[str, Any] | None

_FORMAT_VERSION = 1


def _normalize_id(vec_id: object) -> VectorId:
    if isinstance(vec_id, str):
        return str(vec_id)
    if isinstance(vec_id, (int, np.integer)) and not isinstance(vec_id, bool):
        return int(vec_id)
    raise TypeError(f"IDs must be str or int, got {type(vec_id).__name__}.")


def _copy_metadata(metadata: Metadata) -> Metadata:
    """Copy via JSON so metadata is the same before and after save/load."""
    if metadata is None:
        return None
    if not isinstance(metadata, dict):
        raise TypeError(f"metadata must be a dict or None, got {type(metadata).__name__}.")
    try:
        return json.loads(json.dumps(metadata, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"metadata is not JSON-serializable: {exc}") from exc


def _file_paths(path: str | os.PathLike[str]) -> tuple[Path, Path]:
    text = os.fspath(path)
    npz = Path(text if text.endswith(".npz") else text + ".npz")
    return npz, npz.with_suffix(".json")


class VectorStore:
    """Append-only float32 store with capacity doubling. Not thread-safe."""

    def __init__(self, dim: int, initial_capacity: int = 1024) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        if initial_capacity <= 0:
            raise ValueError(f"initial_capacity must be positive, got {initial_capacity}.")
        self.dim = int(dim)
        self.id_to_idx: dict[VectorId, int] = {}
        self.idx_to_id: list[VectorId] = []
        self._vectors = np.empty((initial_capacity, self.dim), dtype=np.float32)
        self._norms = np.empty(initial_capacity, dtype=np.float32)
        self._metadata: list[Metadata] = []

    def __len__(self) -> int:
        return len(self.idx_to_id)

    @property
    def capacity(self) -> int:
        return self._vectors.shape[0]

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
        """Insert many vectors. Nothing is stored if any input is invalid."""
        new_ids = [_normalize_id(i) for i in ids]
        count = len(new_ids)

        with np.errstate(over="ignore"):
            arr = np.asarray(vectors, dtype=np.float32)
        if count == 0 and arr.size == 0:
            arr = arr.reshape(0, self.dim)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f"vectors must have shape (N, {self.dim}), got {arr.shape}.")
        if arr.shape[0] != count:
            raise ValueError(f"Got {count} ids but {arr.shape[0]} vectors.")
        if not np.isfinite(arr).all():
            raise ValueError("vectors must be finite float32 values (no NaN or inf).")

        if metadata_list is None:
            metadata = [None] * count
        else:
            if len(metadata_list) != count:
                raise ValueError(f"Got {count} ids but {len(metadata_list)} metadata entries.")
            metadata = [_copy_metadata(m) for m in metadata_list]

        seen: set[VectorId] = set()
        for vec_id in new_ids:
            if vec_id in self.id_to_idx or vec_id in seen:
                raise ValueError(f"Duplicate vector ID: {vec_id!r}.")
            seen.add(vec_id)

        start, end = len(self), len(self) + count
        self._reserve(end)
        self._vectors[start:end] = arr
        self._norms[start:end] = compute_norms(arr)
        self._metadata.extend(metadata)
        self.idx_to_id.extend(new_ids)
        self.id_to_idx.update(zip(new_ids, range(start, end)))

    def _reserve(self, required: int) -> None:
        if required <= self.capacity:
            return
        new_capacity = self.capacity
        while new_capacity < required:
            new_capacity *= 2
        size = len(self)
        vectors = np.empty((new_capacity, self.dim), dtype=np.float32)
        norms = np.empty(new_capacity, dtype=np.float32)
        vectors[:size] = self._vectors[:size]
        norms[:size] = self._norms[:size]
        self._vectors, self._norms = vectors, norms

    def get_active_vectors(self) -> np.ndarray:
        """Read-only view. Fetch again after inserting."""
        view = self._vectors[: len(self)]
        view.flags.writeable = False
        return view

    def get_active_norms(self) -> np.ndarray:
        view = self._norms[: len(self)]
        view.flags.writeable = False
        return view

    def get_metadata(self, idx: int) -> Metadata:
        if not 0 <= idx < len(self):
            raise IndexError(f"Row {idx} is out of range for {len(self)} vectors.")
        return self._metadata[idx]

    def save(self, path: str | os.PathLike[str], extra: dict[str, Any] | None = None) -> None:
        """Write <path>.npz and <path>.json."""
        npz_path, json_path = _file_paths(path)
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex
        sidecar = {
            "version": _FORMAT_VERSION,
            "token": token,
            "dim": self.dim,
            "ids": self.idx_to_id,
            "metadata": self._metadata,
            "extra": extra or {},
        }

        tmp_npz = npz_path.with_name(npz_path.name + ".tmp")
        tmp_json = json_path.with_name(json_path.name + ".tmp")
        with open(tmp_npz, "wb") as fh:
            np.savez(
                fh,
                vectors=self.get_active_vectors(),
                norms=self.get_active_norms(),
                token=np.array(token),
            )
        with open(tmp_json, "w", encoding="utf-8") as fh:
            json.dump(sidecar, fh)
        os.replace(tmp_npz, npz_path)
        os.replace(tmp_json, json_path)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> VectorStore:
        store, _ = cls.load_with_extra(path)
        return store

    @classmethod
    def load_with_extra(cls, path: str | os.PathLike[str]) -> tuple[VectorStore, dict[str, Any]]:
        npz_path, json_path = _file_paths(path)
        with open(json_path, encoding="utf-8") as fh:
            sidecar = json.load(fh)
        if sidecar.get("version") != _FORMAT_VERSION:
            raise ValueError(f"Unsupported format version: {sidecar.get('version')!r}.")

        with np.load(npz_path, allow_pickle=False) as data:
            vectors = data["vectors"]
            norms = data["norms"]
            token = str(data["token"])

        ids, metadata, dim = sidecar["ids"], sidecar["metadata"], sidecar["dim"]
        count = len(ids)
        if (
            token != sidecar["token"]
            or vectors.shape != (count, dim)
            or norms.shape != (count,)
            or len(metadata) != count
            or len(set(ids)) != count
        ):
            raise ValueError(f"Corrupt or mismatched files: {npz_path} and {json_path}.")

        store = cls(dim, initial_capacity=max(count, 1))
        store._vectors[:count] = vectors
        store._norms[:count] = norms
        store._metadata = metadata
        store.idx_to_id = ids
        store.id_to_idx = {vec_id: i for i, vec_id in enumerate(ids)}
        return store, sidecar["extra"]