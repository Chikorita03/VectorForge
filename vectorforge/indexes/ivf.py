"""Inverted-file index with K-Means++ partitioning."""

from __future__ import annotations

import operator
import os

import numpy as np

from vectorforge import metrics
from vectorforge.indexes.base import FilterFn, SearchResult
from vectorforge.indexes.tombstone import TombstoneIndex

_CHUNK = 4096


def _unit_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def _assign(x: np.ndarray, centroids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest centroid and squared distance for every row of ``x``."""
    c = centroids.astype(np.float64)
    c_sq = np.einsum("ij,ij->i", c, c)
    labels = np.empty(len(x), dtype=np.intp)
    dists = np.empty(len(x), dtype=np.float64)
    for start in range(0, len(x), _CHUNK):
        block = x[start : start + _CHUNK].astype(np.float64)
        d = np.einsum("ij,ij->i", block, block)[:, None] + c_sq - 2.0 * block @ c.T
        best = d.argmin(axis=1)
        labels[start : start + len(block)] = best
        dists[start : start + len(block)] = np.maximum(d[np.arange(len(block)), best], 0.0)
    return labels, dists


class IVFIndex(TombstoneIndex):
    """Searches only the ``nprobe`` clusters closest to the query.

    Cosine uses spherical k-means. Euclidean and dot partition by L2 distance;
    dot then picks clusters by centroid inner product, so its recall can be
    poor when vector norms vary a lot.

    The index must be trained on at least ``nlist`` vectors, either with
    :meth:`train` or by a first ``add_batch`` of that size.
    """

    def __init__(
        self,
        dim: int,
        metric: str = "cosine",
        nlist: int = 100,
        nprobe: int = 8,
        max_iter: int = 25,
        seed: int = 42,
        initial_capacity: int = 1024,
    ) -> None:
        super().__init__(dim, metric, initial_capacity)
        if nlist < 1 or nprobe < 1 or max_iter < 1:
            raise ValueError("nlist, nprobe and max_iter must be at least 1.")
        self.nlist, self.nprobe, self.max_iter, self.seed = nlist, nprobe, max_iter, seed
        self.centroids: np.ndarray | None = None
        self.lists: list[np.ndarray] = self._empty_lists()
        self.inertia_history: list[float] = []

    def _empty_lists(self) -> list[np.ndarray]:
        return [np.empty(0, dtype=np.intp) for _ in range(self.nlist)]

    def _append_to_lists(self, labels: np.ndarray, start: int) -> None:
        """Append rows ``start, start+1, ...`` to the lists named by ``labels``."""
        order = np.argsort(labels, kind="stable")
        clusters, firsts = np.unique(labels[order], return_index=True)
        for cluster, rows in zip(clusters.tolist(), np.split(order + start, firsts[1:])):
            self.lists[cluster] = np.concatenate((self.lists[cluster], rows))

    @property
    def is_trained(self) -> bool:
        return self.centroids is not None

    def _init_centroids(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """K-Means++: sample each centroid with probability proportional to D^2."""
        centroids = np.empty((self.nlist, self.dim), dtype=np.float32)
        centroids[0] = x[rng.integers(len(x))]
        closest = _assign(x, centroids[:1])[1]
        for i in range(1, self.nlist):
            total = closest.sum()
            if total > 0:
                pick = rng.choice(len(x), p=closest / total)
            else:
                pick = rng.integers(len(x))
            centroids[i] = x[pick]
            np.minimum(closest, _assign(x, centroids[i : i + 1])[1], out=closest)
        return centroids

    def _fit_kmeans(self, x: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        spherical = self.metric == "cosine"
        if spherical:
            x = _unit_rows(x)
        centroids = self._init_centroids(x, rng)
        previous: np.ndarray | None = None
        self.inertia_history = []

        for _ in range(self.max_iter):
            labels, dists = _assign(x, centroids)
            self.inertia_history.append(float(dists.sum()))
            counts = np.bincount(labels, minlength=self.nlist)

            # Re-seed each empty cluster with the farthest point that can be spared.
            empty = np.flatnonzero(counts == 0)
            if empty.size:
                farthest = iter(np.argsort(-dists, kind="stable"))
                for cluster in empty:
                    point = next(p for p in farthest if counts[labels[p]] > 1)
                    counts[labels[point]] -= 1
                    labels[point] = cluster
                    counts[cluster] = 1

            if previous is not None and np.array_equal(labels, previous):
                break
            previous = labels

            sums = np.zeros((self.nlist, self.dim), dtype=np.float64)
            np.add.at(sums, labels, x)
            centroids = (sums / counts[:, None]).astype(np.float32)
            if spherical:
                centroids = _unit_rows(centroids)
        return centroids

    def train(self, vectors: np.ndarray) -> None:
        """Fit centroids on ``vectors`` (not added), then reassign stored rows."""
        x = np.asarray(vectors, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"vectors must have shape (N, {self.dim}), got {x.shape}.")
        if len(x) < self.nlist:
            raise ValueError(f"Training needs at least nlist={self.nlist} vectors, got {len(x)}.")
        if not np.isfinite(x).all():
            raise ValueError("vectors must be finite.")
        self.centroids = self._fit_kmeans(x)
        self.lists = self._empty_lists()
        if len(self.store):
            self._assign_rows(0, len(self.store))

    def _check_batch(self, vectors: np.ndarray) -> None:
        if self.is_trained:
            return
        shape = np.shape(vectors)
        if len(shape) == 2 and 0 < shape[0] < self.nlist:
            raise ValueError(
                f"Index is untrained: the first batch needs at least nlist={self.nlist} "
                f"vectors, got {shape[0]}. Call train() first or lower nlist."
            )

    def _index_rows(self, start: int, end: int) -> None:
        if self.is_trained:
            self._assign_rows(start, end)
        else:
            self.train(self.store.get_active_vectors()[start:end])

    def _assign_rows(self, start: int, end: int) -> None:
        x = self.store.get_active_vectors()[start:end]
        if self.metric == "cosine":
            x = _unit_rows(x)
        labels, _ = _assign(x, self.centroids)
        self._append_to_lists(labels, start)

    def search(
        self,
        query: np.ndarray,
        k: int = 10,
        filter_fn: FilterFn | None = None,
        nprobe: int | None = None,
    ) -> SearchResult:
        """Approximate top-k. May return fewer than k if the probed lists run short."""
        q, k = self._check_query(query, k)
        nprobe = self.nprobe if nprobe is None else operator.index(nprobe)
        if nprobe < 1:
            raise ValueError("nprobe must be at least 1.")
        if k <= 0 or len(self) == 0:
            return []

        probes, _ = metrics.top_k(q, self.centroids, nprobe, self.metric)
        rows = np.concatenate([self.lists[c] for c in probes.tolist()])
        if self._num_deleted:
            rows = rows[~self._deleted[rows]]
        if filter_fn is not None:
            rows = np.array(
                [r for r in rows.tolist() if self._accepts(r, filter_fn)], dtype=np.intp
            )
        return self._rank(q, rows, k)

    def save(self, path: str | os.PathLike[str]) -> None:
        assignments = np.empty(len(self.store), dtype=np.int64)
        for cluster, rows in enumerate(self.lists):
            assignments[rows] = cluster
        arrays = {"assignments": assignments}
        if self.is_trained:
            arrays["centroids"] = self.centroids
        params = {name: getattr(self, name) for name in ("nlist", "nprobe", "max_iter", "seed")}
        self._save(path, "ivf", params, arrays)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> IVFIndex:
        store, metric, params, arrays = cls._read(path, "ivf")
        index = cls(store.dim, metric, **params)
        index._restore(store, arrays["deleted"])
        index.centroids = arrays.get("centroids")
        index._append_to_lists(arrays["assignments"], 0)
        return index