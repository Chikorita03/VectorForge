"""Tests for FlatIndex, IVFIndex and HNSWIndex."""

from __future__ import annotations

import numpy as np
import pytest

from vectorforge import metrics
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import HNSWIndex
from vectorforge.indexes.ivf import IVFIndex

N, DIM, K = 2000, 128, 10
CLASSES = [FlatIndex, IVFIndex, HNSWIndex]


def _make(cls, metric: str = "cosine", dim: int = DIM):
    if cls is IVFIndex:
        return IVFIndex(dim, metric, nlist=40, nprobe=8)
    if cls is HNSWIndex:
        return HNSWIndex(dim, metric, M=16, ef_construction=100, ef_search=64)
    return FlatIndex(dim, metric)


def _build(cls, data: np.ndarray, metric: str = "cosine"):
    index = _make(cls, metric, data.shape[1])
    index.add_batch(list(range(len(data))), data, [{"group": i % 4} for i in range(len(data))])
    return index


def _ids(results) -> list:
    return [vec_id for vec_id, _ in results]


def _recall(index, truth, queries, **kwargs) -> float:
    hits = sum(
        len(set(_ids(index.search(q, K, **kwargs))) & set(_ids(truth.search(q, K))))
        for q in queries
    )
    return hits / (K * len(queries))


@pytest.fixture(scope="module")
def dataset() -> tuple[np.ndarray, np.ndarray]:
    """Overlapping Gaussian clusters, with held-out queries."""
    rng = np.random.default_rng(7)
    centers = rng.standard_normal((40, DIM))
    points = centers[rng.integers(40, size=N + 50)] + 0.7 * rng.standard_normal((N + 50, DIM))
    points = points.astype(np.float32)
    return points[:N], points[N:]


@pytest.fixture(scope="module", params=metrics.VALID_METRICS)
def built(request, dataset):
    """Indexes shared by read-only tests; do not modify them."""
    data, queries = dataset
    return {cls: _build(cls, data, request.param) for cls in CLASSES}, data, queries, request.param


def test_flat_is_exact_and_ordered(built) -> None:
    indexes, data, queries, metric = built
    q = queries[0].astype(np.float64)
    x = data.astype(np.float64)
    if metric == "euclidean":
        keys = ((x - q) ** 2).sum(axis=1)
    elif metric == "dot":
        keys = -(x @ q)
    else:
        keys = -(x @ q) / (np.linalg.norm(x, axis=1) * np.linalg.norm(q))
    results = indexes[FlatIndex].search(queries[0], K)
    assert _ids(results) == np.argsort(keys, kind="stable")[:K].tolist()
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=metric != "euclidean")


def test_ivf_recall(built) -> None:
    indexes, _, queries, _ = built
    assert _recall(indexes[IVFIndex], indexes[FlatIndex], queries) >= 0.85


def test_ivf_full_probe_is_exact(built) -> None:
    indexes, _, queries, _ = built
    assert _recall(indexes[IVFIndex], indexes[FlatIndex], queries, nprobe=40) == 1.0


def test_hnsw_recall(built) -> None:
    indexes, _, queries, _ = built
    assert _recall(indexes[HNSWIndex], indexes[FlatIndex], queries) >= 0.90


def test_hnsw_simple_selection(dataset) -> None:
    data, queries = dataset
    index = HNSWIndex(DIM, M=16, ef_construction=100, heuristic=False)
    index.add_batch(list(range(500)), data[:500])
    truth = FlatIndex(DIM)
    truth.add_batch(list(range(500)), data[:500])
    assert _recall(index, truth, queries) >= 0.90


def test_hnsw_degree_limits(built) -> None:
    index = built[0][HNSWIndex]
    for node in index._links:
        assert len(node[0]) <= index.M0
        assert all(len(layer) <= index.M for layer in node[1:])


@pytest.mark.parametrize("metric", metrics.VALID_METRICS)
def test_kmeans_converges(dataset, metric: str) -> None:
    index = IVFIndex(DIM, metric, nlist=40, max_iter=100)
    index.train(dataset[0])
    history = index.inertia_history
    assert len(history) < 100
    assert history[-1] <= history[0]
    assert index.centroids.shape == (40, DIM)
    assert index.centroids.dtype == np.float32
    assert len(index) == 0


def test_kmeans_is_reproducible(dataset) -> None:
    a, b = IVFIndex(DIM, nlist=20), IVFIndex(DIM, nlist=20)
    a.train(dataset[0])
    b.train(dataset[0])
    np.testing.assert_array_equal(a.centroids, b.centroids)


def test_kmeans_handles_duplicate_points() -> None:
    data = np.repeat(np.eye(4, dtype=np.float32)[:2], 10, axis=0)
    index = IVFIndex(4, "euclidean", nlist=5, nprobe=5)
    index.add_batch(list(range(20)), data)
    assert np.isfinite(index.centroids).all()
    assert len(index.search(data[0], 20)) == 20


def test_ivf_untrained_small_batch_is_rejected() -> None:
    index = IVFIndex(4, nlist=8)
    with pytest.raises(ValueError, match="nlist"):
        index.add_batch(["a", "b"], np.ones((2, 4)))
    with pytest.raises(ValueError, match="nlist"):
        index.add("a", np.ones(4))
    assert len(index) == 0
    assert index.search(np.ones(4)) == []


@pytest.mark.parametrize("cls", [IVFIndex, HNSWIndex])
def test_dynamic_add_and_delete(cls, dataset) -> None:
    data, queries = dataset
    index = _build(cls, data)
    new = queries[0]
    index.add("new", new)
    assert _ids(index.search(new, 1)) == ["new"]

    removed = _ids(index.search(new, K))
    for vec_id in removed:
        index.delete(vec_id)
    after = _ids(index.search(new, K))
    assert len(after) == K
    assert not set(after) & set(removed)
    assert len(index) == N + 1 - K

    with pytest.raises(KeyError):
        index.delete("new")
    with pytest.raises(KeyError):
        index.delete("missing")
    with pytest.raises(ValueError):
        index.add("new", new)


@pytest.mark.parametrize("cls", CLASSES)
def test_filter(cls, built) -> None:
    indexes, _, queries, _ = built
    results = indexes[cls].search(queries[1], K, filter_fn=lambda m: m.get("group") == 2)
    assert len(results) == K
    assert all(vec_id % 4 == 2 for vec_id in _ids(results))
    assert indexes[cls].search(queries[1], K, filter_fn=lambda m: False) == []


def test_hnsw_rare_filter_finds_every_match(dataset) -> None:
    data, queries = dataset
    index = HNSWIndex(DIM, ef_construction=100)
    rare = {5, 100, 399}
    index.add_batch(list(range(400)), data[:400], [{"rare": i in rare} for i in range(400)])
    results = index.search(queries[0], K, filter_fn=lambda m: m["rare"])
    assert set(_ids(results)) == rare


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("metric", metrics.VALID_METRICS)
def test_small_indexes(cls, metric: str) -> None:
    index = IVFIndex(4, metric, nlist=1) if cls is IVFIndex else cls(4, metric)
    q = np.ones(4)
    assert index.search(q) == []
    index.add("only", q)
    assert _ids(index.search(q, 5)) == ["only"]
    assert index.search(q, 0) == []
    with pytest.raises(ValueError):
        index.search(np.ones(3))


@pytest.mark.parametrize("cls", [IVFIndex, HNSWIndex])
def test_delete_everything(cls, dataset) -> None:
    index = _build(cls, dataset[0][:60])
    for i in range(60):
        index.delete(i)
    assert len(index) == 0
    assert index.search(dataset[1][0]) == []


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("metric", metrics.VALID_METRICS)
def test_save_load_round_trip(cls, metric: str, dataset, tmp_path) -> None:
    data, queries = dataset
    index = _build(cls, data[:300], metric)
    if cls is not FlatIndex:
        index.delete(3)
    index.save(tmp_path / "idx")
    loaded = cls.load(tmp_path / "idx")

    assert len(loaded) == len(index)
    for q in queries[:10]:
        assert loaded.search(q, K) == index.search(q, K)

    # Both copies must keep behaving the same after further inserts.
    for target in (index, loaded):
        target.add_batch(list(range(300, 350)), data[300:350])
    for q in queries[:10]:
        assert loaded.search(q, K) == index.search(q, K)


@pytest.mark.parametrize("cls", CLASSES)
def test_empty_save_load(cls, tmp_path) -> None:
    _make(cls).save(tmp_path / "empty")
    assert len(cls.load(tmp_path / "empty")) == 0


def test_loading_wrong_type_fails(tmp_path) -> None:
    _make(HNSWIndex).save(tmp_path / "h")
    with pytest.raises(ValueError):
        IVFIndex.load(tmp_path / "h")