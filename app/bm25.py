"""Dependency-free BM25 and Reciprocal Rank Fusion."""

from __future__ import annotations

import heapq
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from typing import Any

_TOKEN = re.compile(r"[a-z0-9]+")
# Skipped in queries only: they match nearly everything and are slow to score.
_STOPWORDS = frozenset(
    "a an and are as at be by for from how in is it of on or that the to was what which with".split()
)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    """BM25Okapi over ``title + title + abstract``.

    Uses ``log(1 + (N - df + 0.5) / (df + 0.5))`` as IDF, which is never
    negative. Each posting's score contribution is computed at build time.
    """

    def __init__(self, ids: list[str], postings: dict[str, list[tuple[int, float]]]) -> None:
        self.ids = ids
        self._postings = postings

    def __len__(self) -> int:
        return len(self.ids)

    @classmethod
    def build(
        cls, records: Sequence[dict[str, Any]], k1: float = 1.5, b: float = 0.75
    ) -> BM25Index:
        docs = [Counter(tokenize(f"{r['title']} {r['title']} {r['abstract']}")) for r in records]
        lengths = [sum(doc.values()) for doc in docs]
        average = sum(lengths) / len(lengths) if lengths else 1.0
        raw: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, doc in enumerate(docs):
            for term, tf in doc.items():
                raw[term].append((i, tf))

        postings = {}
        for term, entries in raw.items():
            idf = math.log(1 + (len(docs) - len(entries) + 0.5) / (len(entries) + 0.5))
            postings[term] = [
                (i, idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[i] / average)))
                for i, tf in entries
            ]
        return cls([r["id"] for r in records], postings)

    def search(
        self, query: str, top_k: int = 50, allowed: Callable[[str], bool] | None = None
    ) -> list[tuple[str, float]]:
        """Best ``(doc_id, score)`` pairs; ``allowed`` filters by document ID."""
        terms = Counter(tokenize(query))
        useful = {t: n for t, n in terms.items() if t not in _STOPWORDS} or terms
        scores: defaultdict[int, float] = defaultdict(float)
        for term, repeats in useful.items():
            for i, weight in self._postings.get(term, ()):
                scores[i] += repeats * weight
        hits = scores.items()
        if allowed is not None:
            hits = [(i, s) for i, s in hits if allowed(self.ids[i])]
        best = heapq.nsmallest(max(top_k, 0), hits, key=lambda hit: (-hit[1], hit[0]))
        return [(self.ids[i], s) for i, s in best]


def reciprocal_rank_fusion(
    vector_hits: Sequence[tuple[str, float]],
    bm25_hits: Sequence[tuple[str, float]],
    k: int = 60,
    top_k: int = 50,
) -> list[tuple[str, float]]:
    """Score each document by ``sum(1 / (k + rank))`` over both rankings.

    Only ranks matter, so cosine and BM25 scores need no calibration.
    """
    fused: defaultdict[str, float] = defaultdict(float)
    for ranking in (vector_hits, bm25_hits):
        for rank, (doc_id, _) in enumerate(ranking, 1):
            fused[doc_id] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda hit: -hit[1])[:top_k]