from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from vectorforge import metrics

QUERY = np.array([1.0, 2.0, 2.0], dtype=np.float32)
MATRIX = np.array(
    [
        [1.0, 2.0, 2.0],
        [2.0, -2.0, 1.0],
        [-1.0, -2.0, -2.0],
        [0.0, 3.0, 4.0],
    ],
    dtype=np.float32,
)


def naive_cosine(a: np.ndarray, b: np.ndarray) -> float:
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    norm_a = math.sqrt(sum(float(x) ** 2 for x in a))
    norm_b = math.sqrt(sum(float(y) ** 2 for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def naive_sq_l2(a: np.ndarray, b: np.ndarray) -> float:
    return sum((float(x) - float(y)) ** 2 for x, y in zip(a, b))


@pytest.fixture
def random_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    query = rng.standard_normal(32).astype(np.float32)
    matrix = rng.standard_normal((100, 32)).astype(np.float32)
    return query, matrix


def test_cosine_values() -> None:
    result = metrics.cosine_similarity(QUERY, MATRIX)
    np.testing.assert_allclose(result, [1.0, 0.0, -1.0, 14.0 / 15.0], atol=1e-6)


def test_euclidean_squared_values() -> None:
    result = metrics.euclidean_distance(QUERY, MATRIX)
    np.testing.assert_allclose(result, [0.0, 18.0, 36.0, 6.0], atol=1e-6)


def test_euclidean_exact_values() -> None:
    result = metrics.euclidean_distance(QUERY, MATRIX, squared=False)
    np.testing.assert_allclose(result, np.sqrt([0.0, 18.0, 36.0, 6.0]), atol=1e-6)


def test_dot_values() -> None:
    result = metrics.dot_product(QUERY, MATRIX)
    np.testing.assert_allclose(result, [9.0, 0.0, -9.0, 14.0])


@pytest.mark.parametrize(
    "func", [metrics.cosine_similarity, metrics.euclidean_distance, metrics.dot_product]
)
def test_output_dtype_and_empty_matrix(func) -> None:
    assert func(QUERY, MATRIX).dtype == np.float32
    assert func(QUERY, np.empty((0, 3), dtype=np.float32)).shape == (0,)


def test_shape_errors() -> None:
    with pytest.raises(ValueError):
        metrics.dot_product(np.ones(4), MATRIX)
    with pytest.raises(ValueError):
        metrics.cosine_similarity(QUERY, MATRIX, matrix_norms=np.ones(2))
    with pytest.raises(ValueError):
        metrics.validate_metric("manhattan")


@pytest.mark.parametrize("query", [np.zeros(3), np.array([1.0, 0.0, 0.0])])
def test_zero_vectors_are_safe(query: np.ndarray) -> None:
    matrix = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        cosine = metrics.cosine_similarity(query, matrix)
        euclidean = metrics.euclidean_distance(query, matrix, squared=False)
    assert np.isfinite(cosine).all()
    assert np.isfinite(euclidean).all()
    assert cosine[0] == 0.0
    if not query.any():
        np.testing.assert_array_equal(cosine, [0.0, 0.0])


@pytest.mark.parametrize("precomputed", [False, True])
def test_cosine_matches_naive(random_data, precomputed: bool) -> None:
    query, matrix = random_data
    kwargs = {}
    if precomputed:
        kwargs = {
            "matrix_norms": metrics.compute_norms(matrix),
            "query_norm": float(np.linalg.norm(query)),
        }
    result = metrics.cosine_similarity(query, matrix, **kwargs)
    expected = [naive_cosine(query, row) for row in matrix]
    np.testing.assert_allclose(result, expected, atol=1e-6)


@pytest.mark.parametrize("precomputed", [False, True])
def test_euclidean_matches_naive(random_data, precomputed: bool) -> None:
    query, matrix = random_data
    kwargs = {}
    if precomputed:
        kwargs = {
            "matrix_norms": metrics.compute_norms(matrix),
            "query_norm": float(np.linalg.norm(query)),
        }
    result = metrics.euclidean_distance(query, matrix, **kwargs)
    expected = [naive_sq_l2(query, row) for row in matrix]
    np.testing.assert_allclose(result, expected, rtol=1e-4)


@pytest.mark.parametrize("offset", [100.0, 1000.0, 10000.0])
def test_euclidean_stays_accurate_far_from_origin(random_data, offset: float) -> None:
    query, matrix = random_data
    query, matrix = query + np.float32(offset), matrix + np.float32(offset)
    result = metrics.euclidean_distance(query, matrix, metrics.compute_norms(matrix))
    expected = [naive_sq_l2(query, row) for row in matrix]
    np.testing.assert_allclose(result, expected, rtol=1e-4)


def test_euclidean_never_negative() -> None:
    rng = np.random.default_rng(0)
    matrix = (rng.standard_normal((50, 64)) * 1000).astype(np.float32)
    for row in matrix:
        assert (metrics.euclidean_distance(row, matrix) >= 0.0).all()


@pytest.mark.parametrize(
    ("metric", "expected"),
    [("cosine", [0, 3, 1, 2]), ("euclidean", [0, 3, 1, 2]), ("dot", [3, 0, 1, 2])],
)
def test_top_k_direction(metric: str, expected: list[int]) -> None:
    indices, scores = metrics.top_k(QUERY, MATRIX, k=4, metric=metric)
    assert indices.tolist() == expected
    steps = np.diff(scores)
    assert (steps >= 0).all() if metric == "euclidean" else (steps <= 0).all()


@pytest.mark.parametrize("metric", metrics.VALID_METRICS)
@pytest.mark.parametrize("k", [1, 7, 99, 100, 500])
def test_top_k_matches_full_sort(random_data, metric: str, k: int) -> None:
    query, matrix = random_data
    all_indices, all_scores = metrics.top_k(query, matrix, k=len(matrix), metric=metric)
    sign = 1 if metric == "euclidean" else -1
    np.testing.assert_array_equal(all_indices, np.argsort(sign * _score(query, matrix, metric)))

    indices, scores = metrics.top_k(query, matrix, k=k, metric=metric)
    np.testing.assert_array_equal(indices, all_indices[:k])
    np.testing.assert_array_equal(scores, all_scores[:k])


def _score(query: np.ndarray, matrix: np.ndarray, metric: str) -> np.ndarray:
    funcs = {
        "cosine": metrics.cosine_similarity,
        "euclidean": metrics.euclidean_distance,
        "dot": metrics.dot_product,
    }
    return funcs[metric](query, matrix)


@pytest.mark.parametrize("k", [0, -3])
def test_top_k_non_positive_k(k: int) -> None:
    indices, scores = metrics.top_k(QUERY, MATRIX, k=k)
    assert indices.size == 0
    assert scores.size == 0


def test_top_k_empty_matrix() -> None:
    indices, scores = metrics.top_k(QUERY, np.empty((0, 3), dtype=np.float32), k=5)
    assert indices.size == 0
    assert scores.size == 0


@pytest.mark.parametrize("higher_is_better", [True, False])
def test_duplicate_scores_break_ties_by_index(higher_is_better: bool) -> None:
    scores = np.array([2.0, 5.0, 2.0, 5.0, 5.0, 2.0], dtype=np.float32)
    expected = [1, 3, 4, 0, 2, 5] if higher_is_better else [0, 2, 5, 1, 3, 4]
    for k in range(1, 7):
        indices, values = metrics.select_top_k(scores, k, higher_is_better)
        assert indices.tolist() == expected[:k]
        np.testing.assert_array_equal(values, scores[expected[:k]])