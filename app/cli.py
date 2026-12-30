"""Command-line interface: build, search and inspect indexes."""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

from vectorforge.engine import INDEX_TYPES, VectorForgeEngine
from vectorforge.metrics import VALID_METRICS


def cmd_build(args: argparse.Namespace) -> None:
    data = np.load(args.input, allow_pickle=False)
    if data.ndim != 2 or len(data) == 0:
        raise ValueError(f"Input must be a non-empty (N, D) array, got shape {data.shape}.")
    params: dict[str, int] = {}
    if args.index == "ivf":
        nlist = args.nlist if args.nlist is not None else round(math.sqrt(len(data)))
        params = {"nlist": nlist, "nprobe": args.nprobe or 8}
    elif args.index == "hnsw":
        params = {
            "M": args.M,
            "ef_construction": args.ef_construction,
            "ef_search": args.ef_search or 64,
        }
    engine = VectorForgeEngine(data.shape[1], args.index, args.metric, **params)
    start = time.perf_counter()
    engine.add_batch(list(range(len(data))), data)
    engine.save(args.output)
    print(f"Built {args.index} over {len(engine):,} vectors in {time.perf_counter() - start:.2f}s")


def cmd_search(args: argparse.Namespace) -> None:
    engine = VectorForgeEngine.load(args.index)
    if args.vector is not None:
        query = np.array([float(x) for x in args.vector.split(",")], dtype=np.float32)
    elif args.query_file is not None:
        query = np.load(args.query_file, allow_pickle=False)
    else:
        query = np.random.default_rng(args.seed).standard_normal(engine.index.dim)
    start = time.perf_counter()
    results = engine.search(query, args.k, nprobe=args.nprobe, ef_search=args.ef_search)
    elapsed = (time.perf_counter() - start) * 1000
    for rank, (vec_id, score) in enumerate(results, 1):
        print(f"{rank:>3}  id={vec_id!r}  score={score:.6f}")
    print(f"{len(results)} results in {elapsed:.2f} ms")


def cmd_stats(args: argparse.Namespace) -> None:
    for name, value in VectorForgeEngine.load(args.index).stats().items():
        print(f"{name:>10}: {value}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="vectorforge", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="build an index from a .npy file")
    build.add_argument("--input", required=True)
    build.add_argument("--output", required=True)
    build.add_argument("--index", choices=sorted(INDEX_TYPES), default="hnsw")
    build.add_argument("--metric", choices=VALID_METRICS, default="cosine")
    build.add_argument("--nlist", type=int)
    build.add_argument("--nprobe", type=int)
    build.add_argument("--M", type=int, default=16)
    build.add_argument("--ef-construction", type=int, default=100)
    build.add_argument("--ef-search", type=int)
    build.set_defaults(func=cmd_build)

    search = sub.add_parser("search", help="query a saved index")
    search.add_argument("--index", required=True, help="path given to build --output")
    source = search.add_mutually_exclusive_group()
    source.add_argument("--vector", help="comma-separated values")
    source.add_argument("--query-file", help=".npy file holding one vector")
    source.add_argument("--random", action="store_true", help="random query (default)")
    search.add_argument("--seed", type=int, default=7)
    search.add_argument("-k", type=int, default=10)
    search.add_argument("--nprobe", type=int)
    search.add_argument("--ef-search", type=int)
    search.set_defaults(func=cmd_search)

    stats = sub.add_parser("stats", help="describe a saved index")
    stats.add_argument("--index", required=True)
    stats.set_defaults(func=cmd_stats)

    args = parser.parse_args()
    try:
        args.func(args)
    except (OSError, ValueError, TypeError) as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()