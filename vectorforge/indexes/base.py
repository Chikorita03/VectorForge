from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from vectorforge.storage import Metadata, VectorId

FilterFn = Callable[[dict[str, Any]], bool]
SearchResult = list[tuple[VectorId, float]]


class BaseIndex(ABC):
    """Shared index interface.

    Results are (id, score) pairs, best first. Euclidean scores are squared L2.
    """

    @abstractmethod
    def add(self, vec_id: VectorId, vector: np.ndarray, metadata: Metadata = None) -> None:
        """Insert one vector under a unique ID."""

    @abstractmethod
    def add_batch(
        self,
        ids: Sequence[VectorId],
        vectors: np.ndarray,
        metadata_list: Sequence[Metadata] | None = None,
    ) -> None:
        """Insert many vectors of shape ``(N, dim)``."""

    @abstractmethod
    def search(
        self, query: np.ndarray, k: int = 10, filter_fn: FilterFn | None = None
    ) -> SearchResult:
        """Return up to k neighbours. filter_fn gets each vector's metadata, or {}."""

    @abstractmethod
    def save(self, path: str | os.PathLike[str]) -> None:
        """Persist the index to disk."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | os.PathLike[str]) -> BaseIndex:
        """Restore an index written by :meth:`save`."""

    @abstractmethod
    def __len__(self) -> int:
        """Number of stored vectors."""