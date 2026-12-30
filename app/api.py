"""REST API over one in-memory engine. No authentication: keep it on localhost."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StrictInt, StrictStr

from vectorforge.engine import VectorForgeEngine

app = FastAPI(title="VectorForge")
_engine: VectorForgeEngine | None = None

ALLOWED_PARAMS = {
    "flat": set(),
    "sq8": {"min_train"},
    "ivf": {"nlist", "nprobe", "max_iter", "seed"},
    "hnsw": {"M", "M0", "ef_construction", "ef_search", "seed"},
}
Scalar = StrictStr | StrictInt | float | bool | None


class CreateRequest(BaseModel):
    dim: int = Field(ge=1, le=4096)
    index_type: Literal["flat", "ivf", "hnsw", "sq8"] = "hnsw"
    metric: Literal["cosine", "euclidean", "dot"] = "cosine"
    params: dict[str, int] = Field(default_factory=dict)
    overwrite: bool = False


class VectorItem(BaseModel):
    id: StrictInt | StrictStr
    vector: list[float]
    metadata: dict[str, Any] | None = None


class AddRequest(BaseModel):
    vectors: list[VectorItem] = Field(min_length=1, max_length=10_000)


class SearchRequest(BaseModel):
    vector: list[float]
    k: int = Field(default=10, ge=1, le=1000)
    filter: dict[str, Scalar] | None = None
    nprobe: int | None = Field(default=None, ge=1)
    ef_search: int | None = Field(default=None, ge=1, le=10_000)


def get_engine() -> VectorForgeEngine:
    if _engine is None:
        raise HTTPException(409, "No index yet. Call POST /index/create first.")
    return _engine


@app.post("/index/create", status_code=201)
def create_index(req: CreateRequest) -> dict[str, Any]:
    global _engine
    if _engine is not None and not req.overwrite:
        raise HTTPException(409, "An index exists. Send overwrite=true to replace it.")
    unknown = set(req.params) - ALLOWED_PARAMS[req.index_type]
    if unknown:
        raise HTTPException(400, f"Unsupported params for {req.index_type}: {sorted(unknown)}")
    if any(not 0 <= value <= 10_000 for value in req.params.values()):
        raise HTTPException(400, "Parameter values must be between 0 and 10000.")
    try:
        _engine = VectorForgeEngine(req.dim, req.index_type, req.metric, **req.params)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _engine.stats()


@app.post("/vectors/add")
def add_vectors(req: AddRequest) -> dict[str, int]:
    engine = get_engine()
    try:
        if any(len(item.vector) != engine.index.dim for item in req.vectors):
            raise ValueError(f"Every vector must have {engine.index.dim} values.")
        engine.add_batch(
            [item.id for item in req.vectors],
            np.array([item.vector for item in req.vectors], dtype=np.float32),
            [item.metadata for item in req.vectors],
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"added": len(req.vectors), "count": len(engine)}


@app.post("/search")
def search(req: SearchRequest) -> dict[str, Any]:
    engine = get_engine()
    wanted = req.filter

    def matches(metadata: dict[str, Any]) -> bool:
        return all(key in metadata and metadata[key] == value for key, value in wanted.items())

    try:
        hits = engine.search(
            np.array(req.vector, dtype=np.float32),
            req.k,
            filter_fn=matches if wanted else None,
            nprobe=req.nprobe,
            ef_search=req.ef_search,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"results": [{"id": vec_id, "score": score} for vec_id, score in hits]}


@app.delete("/vectors/{vec_id:path}")
def delete_vector(vec_id: str, id_type: Literal["auto", "str", "int"] = "auto") -> dict[str, Any]:
    """``auto`` tries the string ID first, then the integer with the same text."""
    engine = get_engine()
    candidates: list[str | int] = [] if id_type == "int" else [vec_id]
    if id_type != "str":
        try:
            candidates.append(int(vec_id))
        except ValueError:
            pass
    for candidate in candidates:
        try:
            engine.delete(candidate)
        except KeyError:
            continue
        return {"deleted": candidate, "count": len(engine)}
    raise HTTPException(404, f"Vector {vec_id!r} not found.")


@app.get("/stats")
def stats() -> dict[str, Any]:
    return get_engine().stats()