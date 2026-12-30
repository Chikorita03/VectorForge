"""Embed data/papers.json and build the Flat, HNSW and SQ8 indexes."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from vectorforge.engine import VectorForgeEngine

ROOT = Path(__file__).resolve().parent.parent
PAPERS = ROOT / "data" / "papers.json"
INDEX_DIR = ROOT / "data" / "indexes"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
META = INDEX_DIR / "meta.json"
INDEX_SPECS: dict[str, dict[str, Any]] = {
    "flat": {},
    "hnsw": {"M": 16, "ef_construction": 100, "ef_search": 64},
    "sq8": {},
}


def disk_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.parent.glob(path.name + ".*"))


def corpus_fingerprint() -> dict[str, str]:
    """Identifies the model and corpus an index set was built from."""
    return {"model": MODEL_NAME, "papers_sha1": hashlib.sha1(PAPERS.read_bytes()).hexdigest()}


def main() -> None:
    if not PAPERS.exists():
        sys.exit(f"{PAPERS} not found. Run: python -m app.fetch_hf_papers")
    records = json.loads(PAPERS.read_text(encoding="utf-8"))
    if len(records) < 100:
        sys.exit(f"Need at least 100 records (SQ8 training), found {len(records)}.")

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)
    start = time.perf_counter()
    vectors = model.encode(
        [f"{r['title']}. {r['title']}. {r['abstract']}" for r in records],
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)
    embed_time = time.perf_counter() - start

    ids = [r["id"] for r in records]
    metadata = [{k: r[k] for k in ("field", "category", "source", "year")} for r in records]
    print(f"\nRecords: {len(records):,}   dim: {vectors.shape[1]}   embedding: {embed_time:.1f}s\n")
    print(f"{'index':<7}{'build s':>9}{'disk MB':>10}{'vector data MB':>17}")
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    META.unlink(missing_ok=True)  # a partial rebuild must not look valid
    for kind, params in INDEX_SPECS.items():
        engine = VectorForgeEngine(vectors.shape[1], kind, "cosine", **params)
        start = time.perf_counter()
        engine.add_batch(ids, vectors, metadata)
        build_time = time.perf_counter() - start
        path = INDEX_DIR / f"papers_{kind}"
        engine.save(path)
        data_bytes = engine.index.store.codes.nbytes if kind == "sq8" else vectors.nbytes
        print(
            f"{kind:<7}{build_time:>9.2f}{disk_bytes(path) / 2**20:>10.2f}"
            f"{data_bytes / 2**20:>17.2f}"
        )
    META.write_text(json.dumps(corpus_fingerprint()), encoding="utf-8")
    print("\nDisk size includes IDs and metadata, which SQ8 does not compress.")


if __name__ == "__main__":
    main()