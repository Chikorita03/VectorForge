"""Before/after timings for the IVF, Flat, HNSW and SQ8 optimizations."""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from benchmarks.run_benchmarks import DIM, K, METRIC, build, deep_size, make_data
from vectorforge import metrics
from vectorforge.indexes.hnsw import NUMBA_AVAILABLE, HNSWIndex
from vectorforge.indexes.sq8 import SQ8Index


def best_ms(run: Callable[[], Any], num_queries: int, repeats: int = 3) -> float:
    """Best of ``repeats`` runs, in milliseconds per query."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return min(times) * 1000 / num_queries


def recall(found: list, truth: list) -> float:
    hits = sum(len({i for i, _ in a} & {i for i, _ in b}) for a, b in zip(found, truth))
    return hits / sum(map(len, truth))


def bench_ivf(data: np.ndarray, queries: np.ndarray, seed: int) -> None:
    index, _ = build("ivf", data, seed)
    old_lists = [rows.tolist() for rows in index.lists]

    def old_gather(probes: list[int]) -> np.ndarray:
        return np.array([r for c in probes for r in old_lists[c]], dtype=np.intp)

    def new_gather(probes: list[int]) -> np.ndarray:
        return np.concatenate([index.lists[c] for c in probes])

    print(f"\nIVF candidate lists (N={len(data):,}, nlist={index.nlist}), ms per query")
    for nprobe in (8, 64):
        probes = [metrics.top_k(q, index.centroids, nprobe, METRIC)[0].tolist() for q in queries]

        def old_search() -> list:
            out = []
            for q in queries:
                top = metrics.top_k(q, index.centroids, nprobe, METRIC)[0].tolist()
                rows = old_gather(top)
                rows = rows[~index._deleted[rows]]
                out.append(index._rank(q, rows, K))
            return out

        def new_search() -> list:
            return [index.search(q, K, nprobe=nprobe) for q in queries]

        assert old_search() == new_search()
        for name, old, new in (
            (
                "gather only",
                lambda: [old_gather(p) for p in probes],
                lambda: [new_gather(p) for p in probes],
            ),
            ("full search", old_search, new_search),
        ):
            before, after = best_ms(old, len(queries)), best_ms(new, len(queries))
            print(
                f"  nprobe={nprobe:<3} {name:<12} before {before:8.4f}  after {after:8.4f}"
                f"  ({before / after:.1f}x)"
            )


def bench_flat_and_sq8(data: np.ndarray, queries: np.ndarray, seed: int) -> None:
    flat, _ = build("flat", data, seed)
    count = len(queries)

    def threaded() -> list:
        with ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(lambda q: flat.search(q, K), queries))

    loop = best_ms(lambda: [flat.search(q, K) for q in queries], count)
    print(f"\nFlat batch search (N={len(data):,}, {count} queries), ms per query")
    print(f"  sequential loop   {loop:8.4f}")
    for name, run in (
        ("4 threads", threaded),
        ("search_batch", lambda: flat.search_batch(queries, K)),
    ):
        ms = best_ms(run, count)
        print(f"  {name:<17} {ms:8.4f}  ({loop / ms:.1f}x vs loop)")

    sq8 = SQ8Index(DIM, METRIC)
    sq8.add_batch(list(range(len(data))), data)
    truth = [flat.search(q, K) for q in queries]
    found = [sq8.search(q, K) for q in queries]
    sq8_ms = best_ms(lambda: [sq8.search(q, K) for q in queries], count)
    vectors = (data.nbytes, sq8.store.codes.nbytes)
    total = (deep_size(flat), deep_size(sq8))
    print(f"\nSQ8 vs Flat (N={len(data):,})")
    print(f"  Recall@10         {recall(found, truth):.4f}")
    print(f"  latency ms        flat {loop:.4f}  sq8 {sq8_ms:.4f}")
    for name, (a, b) in (("vector data MB", vectors), ("whole index MB", total)):
        print(f"  {name:<17} flat {a / 2**20:.2f}  sq8 {b / 2**20:.2f}  ({a / b:.1f}x smaller)")


def bench_hnsw(data: np.ndarray, queries: np.ndarray, seed: int) -> None:
    print(f"\nHNSW NumPy vs Numba (N={len(data):,})")
    if not NUMBA_AVAILABLE:
        print("  numba is not installed: skipped (pip install numba)")
        return
    results = {}
    for name, use_numba in (("NumPy", False), ("Numba", True)):
        index = HNSWIndex(
            DIM, METRIC, ef_construction=100, ef_search=64, seed=seed, use_numba=use_numba
        )
        start = time.perf_counter()
        index.add_batch(list(range(len(data))), data)
        build_s = time.perf_counter() - start
        ms = best_ms(lambda: [index.search(q, K) for q in queries], len(queries))
        results[name] = (build_s, ms, [index.search(q, K) for q in queries])
    flat, _ = build("flat", data, seed)
    truth = [flat.search(q, K) for q in queries]
    for name, (build_s, ms, found) in results.items():
        print(
            f"  {name}: build {build_s:7.2f}s  query {ms:.4f} ms"
            f"  Recall@10 {recall(found, truth):.4f}"
        )
    old, new = results["NumPy"], results["Numba"]
    print(f"  speedup: build {old[0] / new[0]:.1f}x, query {old[1] / new[1]:.1f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", type=int, default=100_000, help="size for IVF, Flat and SQ8")
    parser.add_argument("--hnsw-n", type=int, default=10_000)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.n, args.hnsw_n) < 100 or math.isqrt(args.n) < 1 or args.queries < 1:
        parser.error("sizes must be at least 100 and queries at least 1")

    data, queries = make_data(args.n, args.queries, 2.0, args.seed)
    bench_ivf(data, queries, args.seed)
    bench_flat_and_sq8(data, queries, args.seed)
    bench_hnsw(*make_data(args.hnsw_n, args.queries, 2.0, args.seed), args.seed)


if __name__ == "__main__":
    main()