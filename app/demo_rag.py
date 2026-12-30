"""Streamlit semantic search over the 20-field corpus, powered by VectorForge."""

from __future__ import annotations

import html
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # `streamlit run` only adds app/ to the path

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from app.bm25 import BM25Index, reciprocal_rank_fusion  # noqa: E402
from app.build_app_index import (  # noqa: E402
    INDEX_DIR,
    INDEX_SPECS,
    META,
    MODEL_NAME,
    PAPERS,
    corpus_fingerprint,
)
from app.fetch_hf_papers import FIELDS  # noqa: E402
from vectorforge.engine import VectorForgeEngine  # noqa: E402

MODES = {
    "HNSW (Graph ANN)": "hnsw",
    "SQ8 (8-bit Compressed)": "sq8",
    "Flat (Exact Baseline)": "flat",
    "Compare HNSW vs Flat": "compare",
}
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
POOL_SIZE = 50
EXAMPLES = [
    "black hole entropy and Hawking radiation",
    "Shakespearean tragedy and Renaissance literature",
    "marathon training, VO2 max, and exercise physiology",
    "clinical treatment of type 2 diabetes",
]
BADGES = "".join(
    f".f{i}{{background:hsl({i * 18},65%,92%);color:hsl({i * 18},55%,28%)}}"
    for i in range(len(FIELDS))
)
CSS = f"""<style>
.block-container{{max-width:1100px;padding-top:3rem}}
.card{{border:1px solid rgba(128,128,128,.25);border-radius:14px;padding:18px 22px;
margin-bottom:14px}}
.card-head{{display:flex;justify-content:space-between;gap:16px;align-items:flex-start}}
.card-title{{font-size:1.08rem;font-weight:600;text-decoration:none!important}}
.pill{{display:inline-block;border-radius:999px;padding:2px 10px;font-size:.75rem;
white-space:nowrap}}
.score{{border:1px solid rgba(128,128,128,.35);font-variant-numeric:tabular-nums}}
.meta{{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:8px 0;
font-size:.82rem;opacity:.75}}
.abstract{{font-size:.92rem;line-height:1.55}}
.card summary{{cursor:pointer;font-size:.82rem;opacity:.7;margin-top:8px}}
{BADGES}</style>"""


@st.cache_resource(show_spinner="Loading model...")
def load_model() -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


@st.cache_resource(show_spinner="Loading corpus...")
def load_papers() -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in json.loads(PAPERS.read_text(encoding="utf-8"))}


@st.cache_resource(show_spinner="Loading indexes...")
def load_engines() -> dict[str, VectorForgeEngine]:
    return {kind: VectorForgeEngine.load(INDEX_DIR / f"papers_{kind}") for kind in INDEX_SPECS}


@st.cache_resource(show_spinner="Loading reranker...")
def load_reranker() -> Any:
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_NAME, max_length=512)


@st.cache_resource(show_spinner="Building BM25 index...")
def load_bm25() -> BM25Index:
    return BM25Index.build(list(load_papers().values()))


@st.cache_resource(show_spinner=False)
def index_matches_corpus() -> bool:
    return META.exists() and json.loads(META.read_text()) == corpus_fingerprint()


def rerank(
    query: str, candidates: list[tuple[str, float]], papers: dict[str, dict[str, Any]]
) -> list[tuple[str, float]]:
    """Re-score candidates with the cross-encoder, best first."""
    if not candidates:
        return []
    pairs = [(query, f"{papers[i]['title']}. {papers[i]['abstract']}") for i, _ in candidates]
    scores = load_reranker().predict(pairs, show_progress_bar=False)
    ranked = [(doc_id, float(s)) for (doc_id, _), s in zip(candidates, scores)]
    return sorted(ranked, key=lambda hit: -hit[1])


def truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def esc(text: str) -> str:
    """Escape for HTML; "$" is encoded so Markdown does not treat it as LaTeX."""
    return html.escape(text).replace("$", "&#36;")


def card(paper: dict[str, Any], score: str) -> str:
    url = paper["url"] if paper["url"].startswith("https://") else "#"
    if paper["pdf_url"].startswith("https://"):
        extra = f'<a href="{esc(paper["pdf_url"])}" target="_blank">[PDF]</a>'
    else:
        extra = "<span>Wikipedia</span>"
    badge = FIELDS.index(paper["field"])
    return (
        f'<div class="card"><div class="card-head">'
        f'<a class="card-title" href="{esc(url)}" target="_blank">{esc(paper["title"])}</a>'
        f'<span class="pill score">{score}</span></div>'
        f'<div class="meta"><span class="pill f{badge}">{esc(paper["field"])}</span>'
        f'<span>{paper["year"]}</span><span>{esc(truncate(paper["authors"], 90))}</span>'
        f"{extra}</div>"
        f'<div class="abstract">{esc(truncate(paper["abstract"], 260))}</div>'
        f"<details><summary>Expand abstract</summary>"
        f'<div class="abstract">{esc(paper["abstract"])}</div></details></div>'
    )


def timed_search(
    engine: VectorForgeEngine, query: np.ndarray, k: int, filter_fn: Any, **params: Any
) -> tuple[list, float]:
    """Results and the median latency of five runs, excluding embedding."""
    times = []
    for _ in range(5):
        start = time.perf_counter()
        results = engine.search(query, k, filter_fn=filter_fn, **params)
        times.append((time.perf_counter() - start) * 1000)
    return results, statistics.median(times)


def use_example(text: str) -> None:
    st.session_state["query"] = text


def main() -> None:
    st.set_page_config(page_title="VectorForge Search", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("VectorForge Search")
    st.caption("Multi-Disciplinary Semantic Search across 20 Fields — powered by VectorForge")

    needed = [PAPERS, *(INDEX_DIR / f"papers_{kind}.npz" for kind in INDEX_SPECS)]
    if not all(path.exists() for path in needed):
        st.error("Data or indexes are missing. Run these from the project root:")
        st.code("python -m app.fetch_hf_papers\npython -m app.build_app_index")
        st.stop()
    papers, engines = load_papers(), load_engines()
    if not index_matches_corpus() or any(len(e) != len(papers) for e in engines.values()):
        st.error("Indexes do not match data/papers.json. Run python -m app.build_app_index.")
        st.stop()

    years = [p["year"] for p in papers.values()]
    low, high = min(years), max(years)
    with st.sidebar:
        mode = MODES[st.selectbox("Index", list(MODES))]
        k = st.slider("Top-K", 1, 20, 8)
        source = st.radio("Source", ["All", "arXiv", "Wikipedia"], horizontal=True)
        fields = set(st.multiselect("Field", FIELDS, placeholder="All fields"))
        year_range = st.slider("Year", low, high, (low, high)) if low < high else (low, high)
        ef_search = None
        if mode in ("hnsw", "compare"):
            ef_search = st.slider("ef_search", 16, 256, 64, step=16)
        st.divider()
        hybrid = st.toggle("Enable Hybrid Search (VectorForge + BM25 via RRF)", value=True)
        reranking = st.toggle("Enable Cross-Encoder Reranking", value=True)
        threshold = st.slider(
            "Minimum Relevance Threshold",
            0.0,
            0.9,
            0.30,
            0.05,
            disabled=hybrid or reranking,
            help="Cosine similarity cut-off. Used only when hybrid and reranking are both off.",
        )
        if hybrid or reranking:
            st.caption("Threshold bypassed: RRF and reranker scores are not cosine values.")
        stats = engines["hnsw" if mode == "compare" else mode].stats()
        st.divider()
        st.markdown("**Index stats**")
        st.caption(f"{stats['count']:,} vectors · {stats['dim']} dimensions · {stats['metric']}")

    query = st.text_input("Search", key="query", placeholder="Ask about any of the 20 fields…")
    for column, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
        column.button(example, on_click=use_example, args=(example,), width="stretch")
    if not query.strip():
        return

    def matches(meta: dict[str, Any]) -> bool:
        return (
            (source == "All" or meta["source"] == source)
            and (not fields or meta["field"] in fields)
            and year_range[0] <= meta["year"] <= year_range[1]
        )

    filtered = source != "All" or bool(fields) or year_range != (low, high)
    filter_fn = matches if filtered else None
    vector = load_model().encode(QUERY_PREFIX + query, normalize_embeddings=True)
    vector = vector.astype(np.float32)
    active = "hnsw" if mode == "compare" else mode
    params = {"ef_search": ef_search} if active == "hnsw" else {}

    # Stage 1: retrieval.
    vector_hits, latency = timed_search(engines[active], vector, POOL_SIZE, filter_fn, **params)
    candidates, score_name = vector_hits, "cos"
    if hybrid:
        bm25 = load_bm25()
        allowed = (lambda doc_id: matches(papers[doc_id])) if filtered else None
        start = time.perf_counter()
        keyword_hits = bm25.search(query, POOL_SIZE, allowed)
        candidates = reciprocal_rank_fusion(vector_hits, keyword_hits, top_k=POOL_SIZE)
        bm25_latency = (time.perf_counter() - start) * 1000
        score_name = "rrf"

    # Stage 2: reranking.
    if reranking:
        load_reranker()  # keep the one-off model load out of the timing
        start = time.perf_counter()
        candidates = rerank(query, candidates, papers)
        rerank_latency = (time.perf_counter() - start) * 1000
        score_name = "rerank"
    elif not hybrid:
        candidates = [hit for hit in candidates if hit[1] >= threshold]
    results = candidates[:k]

    kpis = [("VectorForge", f"{latency:.2f} ms")]
    if hybrid:
        kpis.append(("BM25 + RRF", f"{bm25_latency:.1f} ms"))
    if reranking:
        kpis.append(("Rerank", f"{rerank_latency:.0f} ms"))
    kpis += [("Results found", str(len(results))), ("Active index", active.upper())]
    if mode == "compare":
        exact, exact_latency = timed_search(engines["flat"], vector, POOL_SIZE, filter_fn)
        # Recall of the raw vector search, before fusion and reranking.
        truth = {i for i, _ in exact[:k]}
        overlap = len(truth & {i for i, _ in vector_hits[:k]})
        kpis.append(("Speedup vs Flat", f"{exact_latency / latency:.2f}×"))
        kpis.append((f"Vector Recall@{k}", f"{overlap / len(truth):.0%}" if truth else "n/a"))
    for row_start in range(0, len(kpis), 4):
        for column, (label, value) in zip(st.columns(4), kpis[row_start : row_start + 4]):
            column.metric(label, value)
    if mode == "compare":
        st.caption(
            f"Vector search only, top {POOL_SIZE}: HNSW {latency:.2f} ms, "
            f"Flat {exact_latency:.2f} ms. A speedup below 1× means HNSW was slower."
        )

    if not results:
        st.info("No results match these filters or the relevance threshold.")
        return
    for vec_id, score in results:
        label = f"{score_name} {score:.4f}" if score_name == "rrf" else f"{score_name} {score:.3f}"
        st.markdown(card(papers[vec_id], label), unsafe_allow_html=True)


main()