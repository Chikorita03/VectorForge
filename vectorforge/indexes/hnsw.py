"""Hierarchical Navigable Small World graph (Malkov & Yashunin, 2018)."""

from __future__ import annotations

import heapq
import math
import operator
import os
from collections.abc import Callable

import numpy as np

from vectorforge.indexes.base import FilterFn, SearchResult
from vectorforge.indexes.tombstone import TombstoneIndex

try:
    from numba import njit
except ImportError:
    njit = None

NUMBA_AVAILABLE = njit is not None
_METRIC_CODES = {"cosine": 0, "euclidean": 1, "dot": 2}

if NUMBA_AVAILABLE:

    @njit(nogil=True, fastmath=True)
    def _batch_dist_numba(vectors, norms, rows, q, q_norm, metric):
        out = np.empty(rows.shape[0], dtype=np.float32)
        dim = q.shape[0]
        for i in range(rows.shape[0]):
            row = rows[i]
            total = np.float32(0.0)
            if metric == 1:
                for j in range(dim):
                    diff = vectors[row, j] - q[j]
                    total += diff * diff
                out[i] = total
                continue
            for j in range(dim):
                total += vectors[row, j] * q[j]
            if metric == 0:
                denom = norms[row] * q_norm
                out[i] = -total / denom if denom > 0 else 0.0
            else:
                out[i] = -total
        return out


class HNSWIndex(TombstoneIndex):
    """Layered proximity graph. Internally, a smaller distance is always better."""

    def __init__(
        self,
        dim: int,
        metric: str = "cosine",
        M: int = 16,
        M0: int | None = None,
        ef_construction: int = 200,
        ef_search: int = 50,
        seed: int = 42,
        heuristic: bool = True,
        initial_capacity: int = 1024,
        use_numba: bool = True,
    ) -> None:
        super().__init__(dim, metric, initial_capacity)
        M0 = 2 * M if M0 is None else M0
        if M < 2 or M0 < M:
            raise ValueError("M must be at least 2 and M0 at least M.")
        if ef_construction < 1 or ef_search < 1:
            raise ValueError("ef_construction and ef_search must be at least 1.")
        self.M, self.M0 = M, M0
        self.ef_construction, self.ef_search = ef_construction, ef_search
        self.seed, self.heuristic = seed, heuristic
        self.mL = 1.0 / math.log(M)
        self.entry_point: int | None = None
        self.max_level = -1
        self._links: list[list[list[int]]] = []
        self._rng = np.random.default_rng(seed)
        self.use_numba = use_numba and NUMBA_AVAILABLE
        if self.use_numba:
            # Compile now so the first insert or query does not pay for it.
            self._numba_distances(np.zeros(dim, dtype=np.float32), [0])

    def _numba_distances(self, q: np.ndarray, rows: list[int]) -> np.ndarray:
        # A writable copy keeps one compiled signature for stored rows and queries.
        q = np.array(q, dtype=np.float32)
        return _batch_dist_numba(
            self.store._vectors,
            self.store._norms,
            np.array(rows, dtype=np.intp),
            q,
            np.float32(np.sqrt(q @ q)),
            _METRIC_CODES[self.metric],
        )

    def _distances(self, q: np.ndarray, rows: list[int]) -> np.ndarray:
        if self.use_numba:
            return self._numba_distances(q, rows)
        x = self.store.get_active_vectors()[rows]
        if self.metric == "euclidean":
            diff = x - q
            return np.einsum("ij,ij->i", diff, diff)
        dots = x @ q
        if self.metric == "dot":
            return -dots
        denom = self.store.get_active_norms()[rows] * np.sqrt(q @ q)
        return -np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)

    def _pairwise(self, rows: list[int]) -> np.ndarray:
        x = self.store.get_active_vectors()[rows].astype(np.float64)
        gram = x @ x.T
        if self.metric == "dot":
            return -gram
        sq = np.diagonal(gram)
        if self.metric == "euclidean":
            return np.maximum(sq[:, None] + sq - 2.0 * gram, 0.0)
        denom = np.sqrt(np.outer(sq, sq))
        return -np.divide(gram, denom, out=np.zeros_like(gram), where=denom > 0)

    def _search_layer(
        self,
        query: np.ndarray,
        entry_point: int | list[int],
        ef: int,
        level: int,
        accept: Callable[[int], bool] | None = None,
    ) -> list[tuple[float, int]]:
        """Best-first search on one layer; returns up to ``ef`` (distance, row), closest first.

        Rows rejected by ``accept`` are still traversed but never returned.
        """
        entries = [entry_point] if isinstance(entry_point, int) else entry_point
        visited = set(entries)
        candidates: list[tuple[float, int]] = []
        results: list[tuple[float, int]] = []  # max-heap via negated distance

        def offer(rows: list[int]) -> None:
            for dist, row in zip(self._distances(query, rows).tolist(), rows):
                if len(results) < ef or dist < -results[0][0]:
                    heapq.heappush(candidates, (dist, row))
                    if accept is None or accept(row):
                        heapq.heappush(results, (-dist, row))
                        if len(results) > ef:
                            heapq.heappop(results)

        offer(entries)
        while candidates:
            dist, row = heapq.heappop(candidates)
            if len(results) >= ef and dist > -results[0][0]:
                break
            fresh = [n for n in self._links[row][level] if n not in visited]
            if fresh:
                visited.update(fresh)
                offer(fresh)
        return sorted((-d, row) for d, row in results)

    def _select_neighbors_heuristic(
        self, candidates: list[tuple[float, int]], limit: int
    ) -> list[int]:
        """Prefer candidates closer to the base than to any neighbour already chosen.

        Remaining slots are filled with the closest rejected candidates.
        ``candidates`` must be sorted by distance to the base.
        """
        rows = [row for _, row in candidates]
        if len(rows) <= limit:
            return rows
        if not self.heuristic:
            return rows[:limit]
        between = self._pairwise(rows)
        nearest_chosen = np.full(len(rows), np.inf)
        chosen: list[int] = []
        rejected: list[int] = []
        for i, (dist, row) in enumerate(candidates):
            if len(chosen) == limit:
                break
            if dist < nearest_chosen[i]:
                chosen.append(row)
                np.minimum(nearest_chosen, between[i], out=nearest_chosen)
            else:
                rejected.append(row)
        return chosen + rejected[: limit - len(chosen)]

    def _descend(self, q: np.ndarray, target_level: int) -> int:
        current = self.entry_point
        for level in range(self.max_level, target_level, -1):
            current = self._search_layer(q, current, 1, level)[0][1]
        return current

    def _insert(self, row: int) -> None:
        q = self.store.get_active_vectors()[row]
        level = int(-math.log(1.0 - self._rng.random()) * self.mL)
        self._links.append([[] for _ in range(level + 1)])

        if self.entry_point is None:
            self.entry_point, self.max_level = row, level
            return

        entries: int | list[int] = self._descend(q, level)
        for lc in range(min(level, self.max_level), -1, -1):
            found = self._search_layer(q, entries, self.ef_construction, lc)
            neighbors = self._select_neighbors_heuristic(found, self.M)
            self._links[row][lc] = neighbors
            limit = self.M0 if lc == 0 else self.M
            for other in neighbors:
                links = self._links[other][lc]
                links.append(row)
                if len(links) > limit:
                    dists = self._distances(self.store.get_active_vectors()[other], links)
                    ranked = sorted(zip(dists.tolist(), links))
                    self._links[other][lc] = self._select_neighbors_heuristic(ranked, limit)
            entries = [r for _, r in found]

        if level > self.max_level:
            self.entry_point, self.max_level = row, level

    def _index_rows(self, start: int, end: int) -> None:
        for row in range(start, end):
            self._insert(row)

    def search(
        self,
        query: np.ndarray,
        k: int = 10,
        filter_fn: FilterFn | None = None,
        ef_search: int | None = None,
    ) -> SearchResult:
        """Approximate top-k.

        If the graph yields fewer than k matches (rare filters, many deletions),
        all vectors are scanned instead, so matches are never silently missed.
        """
        q, k = self._check_query(query, k)
        ef = self.ef_search if ef_search is None else operator.index(ef_search)
        if ef < 1:
            raise ValueError("ef_search must be at least 1.")
        if k <= 0 or len(self) == 0:
            return []

        def accept(row: int) -> bool:
            return self._accepts(row, filter_fn)

        found = self._search_layer(q, self._descend(q, 0), max(ef, k), 0, accept)
        rows = [row for _, row in found]
        if len(rows) < k:
            rows = [row for row in range(len(self.store)) if accept(row)]
        return self._rank(q, np.array(rows, dtype=np.intp), k)

    def save(self, path: str | os.PathLike[str]) -> None:
        levels = [len(node) for node in self._links]
        counts = [len(layer) for node in self._links for layer in node]
        flat = [n for node in self._links for layer in node for n in layer]
        params = {
            name: getattr(self, name)
            for name in ("M", "M0", "ef_construction", "ef_search", "seed", "heuristic")
        }
        params["entry_point"] = self.entry_point
        params["max_level"] = self.max_level
        params["rng_state"] = self._rng.bit_generator.state
        arrays = {
            "levels": np.array(levels, dtype=np.int64),
            "counts": np.array(counts, dtype=np.int64),
            "neighbors": np.array(flat, dtype=np.int64),
        }
        self._save(path, "hnsw", params, arrays)

    @classmethod
    def load(cls, path: str | os.PathLike[str], use_numba: bool = True) -> HNSWIndex:
        store, metric, params, arrays = cls._read(path, "hnsw")
        entry_point = params.pop("entry_point")
        max_level = params.pop("max_level")
        rng_state = params.pop("rng_state")
        index = cls(store.dim, metric, use_numba=use_numba, **params)
        index._restore(store, arrays["deleted"])
        index.entry_point, index.max_level = entry_point, max_level
        index._rng.bit_generator.state = rng_state

        counts = iter(arrays["counts"].tolist())
        neighbors = arrays["neighbors"].tolist()
        offset = 0
        for num_layers in arrays["levels"].tolist():
            node = []
            for _ in range(num_layers):
                size = next(counts)
                node.append(neighbors[offset : offset + size])
                offset += size
            index._links.append(node)
        return index