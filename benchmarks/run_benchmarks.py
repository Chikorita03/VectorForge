"""Scaling benchmarks and parameter sweeps for Flat, IVF and HNSW."""

from __future__ import annotations

import argparse
import csv
import gc
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import HNSWIndex
from vectorforge.indexes.ivf import IVFIndex

DIM, K, METRIC = 128, 10, "cosine"
NPROBES = [1, 2, 4, 8, 16, 32, 64]
EF_SEARCHES = [16, 32, 64, 128, 256]
SWEEP_N = 10_000


def make_data(n: int, num_queries: int, std: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Overlapping Gaussian clusters; queries are held out from the same mixture."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((50, DIM)).astype(np.float32)

    def sample(count: int) -> np.ndarray:
        out = np.empty((count, DIM), dtype=np.float32)
        for start in range(0, count, 50_000):
            block = out[start : start + 50_000]
            block[:] = rng.standard_normal(block.shape, dtype=np.float32) * std
            block += centers[rng.integers(len(centers), size=len(block))]
        return out

    queries = sample(num_queries)
    return sample(n), queries


def deep_size(obj: Any, seen: set[int] | None = None) -> int:
    """Bytes held by an object graph: array buffers plus Python containers."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        return obj.nbytes if obj.base is None else deep_size(obj.base, seen)
    size = sys.getsizeof(obj)
    if isinstance(obj, dict):
        size += sum(deep_size(k, seen) + deep_size(v, seen) for k, v in obj.items())
    elif isinstance(obj, (list, tuple, set)):
        size += sum(deep_size(item, seen) for item in obj)
    elif hasattr(obj, "__dict__"):
        size += deep_size(vars(obj), seen)
    return size


def rss_mb() -> float:
    """Resident memory in MB, or NaN if unavailable.

    Linux reports current usage. macOS only offers the peak, so a delta there is
    0 when a build fits under an earlier high-water mark.
    """
    try:
        if sys.platform == "darwin":
            import resource

            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / 2**20
    except (ImportError, OSError, ValueError, AttributeError):
        return math.nan


def build(kind: str, data: np.ndarray, seed: int) -> tuple[Any, dict[str, Any]]:
    n = len(data)
    ids = list(range(n))
    gc.collect()
    rss_before = rss_mb()
    start = time.perf_counter()
    if kind == "flat":
        index = FlatIndex(DIM, METRIC, initial_capacity=n)
        params = ""
    elif kind == "ivf":
        nlist = round(math.sqrt(n))
        index = IVFIndex(DIM, METRIC, nlist=nlist, nprobe=8, seed=seed, initial_capacity=n)
        # Train on a sample (40 points per list) to keep large builds practical.
        rng = np.random.default_rng(seed)
        index.train(data[rng.choice(n, size=min(n, 40 * nlist), replace=False)])
        params = f"nlist={nlist};nprobe=8"
    else:
        index = HNSWIndex(
            DIM, METRIC, M=16, ef_construction=100, ef_search=64, seed=seed, initial_capacity=n
        )
        params = "M=16;efC=100;efS=64"
    index.add_batch(ids, data)
    build_time = time.perf_counter() - start
    info = {
        "params": params,
        "build_time_s": round(build_time, 3),
        "memory_mb": round(deep_size(index) / 2**20, 2),
        "rss_delta_mb": round(rss_mb() - rss_before, 2),
    }
    return index, info


def measure(
    index: Any, queries: np.ndarray, truth: list[set] | None, **kwargs: Any
) -> tuple[dict[str, float], list[set]]:
    """Single-threaded latency per query, and recall against ``truth``."""
    for q in queries[:5]:
        index.search(q, K, **kwargs)
    found = []
    start = time.perf_counter()
    for q in queries:
        found.append(index.search(q, K, **kwargs))
    latency = (time.perf_counter() - start) * 1000 / len(queries)
    ids = [{vec_id for vec_id, _ in hits} for hits in found]
    reference = ids if truth is None else truth
    recall = sum(len(a & b) for a, b in zip(ids, reference)) / sum(map(len, reference))
    stats = {
        "recall_at_10": round(recall, 4),
        "latency_ms": round(latency, 4),
        "qps": round(1000 / latency, 1),
    }
    return stats, ids


def batch_qps(index: Any, queries: np.ndarray, workers: int) -> float:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        start = time.perf_counter()
        list(pool.map(lambda q: index.search(q, K), queries))
        return round(len(queries) / (time.perf_counter() - start), 1)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_table(title: str, rows: list[dict[str, Any]], columns: list[str]) -> None:
    widths = [max(len(c), *(len(str(r[c])) for r in rows)) for c in columns]
    print(f"\n{title}")
    print("  ".join(c.rjust(w) for c, w in zip(columns, widths)))
    for r in rows:
        print("  ".join(str(r[c]).rjust(w) for c, w in zip(columns, widths)))


def run_scaling(args: argparse.Namespace, sizes: list[int]) -> None:
    rows: list[dict[str, Any]] = []
    for n in sizes:
        num_queries = min(args.queries, args.large_queries) if n >= 100_000 else args.queries
        data, queries = make_data(n, num_queries, args.cluster_std, args.seed)
        truth, flat_latency = None, 0.0
        # Flat always runs first: it supplies the ground truth and the speedup baseline.
        for kind in ["flat", *(k for k in args.indexes if k != "flat")]:
            print(f"N={n:,} {kind}: building...", flush=True)
            index, info = build(kind, data, args.seed)
            stats, ids = measure(index, queries, truth)
            if kind == "flat":
                truth, flat_latency = ids, stats["latency_ms"]
            rows.append(
                {
                    "index": kind,
                    "N": n,
                    "dim": DIM,
                    "metric": METRIC,
                    **info,
                    **stats,
                    "batch_qps": batch_qps(index, queries, args.workers),
                    "speedup": round(flat_latency / stats["latency_ms"], 2),
                    "num_queries": num_queries,
                    "cluster_std": args.cluster_std,
                    "seed": args.seed,
                }
            )
            write_csv(args.output / "scaling_results.csv", rows)
            del index
    columns = ["index", "N", "recall_at_10", "latency_ms", "qps", "batch_qps"]
    print_table("Scaling", rows, columns + ["build_time_s", "memory_mb", "speedup"])


def run_sweep(args: argparse.Namespace) -> None:
    data, queries = make_data(SWEEP_N, args.queries, args.cluster_std, args.seed)
    rows: list[dict[str, Any]] = []
    truth, flat_latency = None, 0.0
    sweeps = {"flat": ("", [0]), "ivf": ("nprobe", NPROBES), "hnsw": ("ef_search", EF_SEARCHES)}
    for kind, (name, values) in sweeps.items():
        print(f"Sweep {kind}: building...", flush=True)
        index, _ = build(kind, data, args.seed)
        for value in values:
            stats, ids = measure(index, queries, truth, **({name: value} if name else {}))
            if kind == "flat":
                truth, flat_latency = ids, stats["latency_ms"]
            rows.append(
                {
                    "index": kind,
                    "param_name": name,
                    "param_value": value,
                    "N": SWEEP_N,
                    **stats,
                    "speedup": round(flat_latency / stats["latency_ms"], 2),
                }
            )
        write_csv(args.output / "sweep_results.csv", rows)
    print_table("Parameter sweep", rows, list(rows[0]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1_000, 10_000, 100_000])
    parser.add_argument("--include-1m", action="store_true")
    parser.add_argument(
        "--indexes", nargs="+", choices=["flat", "ivf", "hnsw"], default=["flat", "ivf", "hnsw"]
    )
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--large-queries", type=int, default=100, help="queries for N >= 100k")
    parser.add_argument("--cluster-std", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if not args.skip_sweep:
        run_sweep(args)
    sizes = args.sizes + ([1_000_000] if args.include_1m else [])
    run_scaling(args, sorted(set(sizes)))
    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()