"""Stream a balanced 20-field corpus from Hugging Face into data/papers.json."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ARXIV_REPO = "UniverseTBD/arxiv-abstracts-large"
ARXIV_SHARDS = 7
ARXIV_COLUMNS = ["id", "title", "abstract", "authors", "categories", "versions"]
WIKI_REPO, WIKI_CONFIG = "wikimedia/wikipedia", "20231101.en"

ARXIV_CATEGORY_MAP = {
    "cs.LG": "Machine Learning & AI",
    "cs.CR": "Cybersecurity & Cryptography",
    "cs.RO": "Robotics",
    "quant-ph": "Quantum Physics",
    "astro-ph": "Astrophysics & Space",
    "cond-mat": "Physics & Materials",
    "physics.chem-ph": "Chemistry",
    "q-bio": "Biology & Neuroscience",
    "math": "Mathematics",
    "q-fin": "Finance",
    "econ": "Economics",
}

WIKI_FIELD_KEYWORDS = {
    "Medicine & Healthcare": [
        "medicine", "disease", "syndrome", "clinical", "patient", "treatment",
        "hospital", "pharmacology", "surgery", "pathology", "epidemiology", "health care",
    ],
    "Sports & Physical Education": [
        "sport", "athlete", "athletics", "physical education", "exercise",
        "fitness", "kinesiology", "biomechanics", "olympic", "championship", "coach", "training",
    ],
    "Literature & English": [
        "novel", "poem", "poetry", "playwright", "shakespeare", "literature",
        "author", "literary", "fiction", "essayist",
    ],
    "History": [
        "century", "empire", "dynasty", "treaty", "war", "revolution",
        "historian", "ancient", "medieval", "kingdom", "colonial",
    ],
    "Philosophy": [
        "philosopher", "philosophy", "ethics", "epistemology", "metaphysics",
        "existentialism", "stoicism", "logic", "moral",
    ],
    "Psychology": [
        "psychology", "cognitive", "behavior", "therapy", "mental",
        "psychologist", "perception", "memory", "conditioning",
    ],
    "Sociology & Social Sciences": [
        "sociology", "society", "anthropology", "culture", "demography",
        "social structure", "urbanization",
    ],
    "Arts & Music": [
        "painting", "sculpture", "composer", "symphony", "music", "cinema",
        "film", "architecture", "art movement", "theater",
    ],
    "Law & Political Science": [
        "constitution", "statute", "supreme court", "jurisprudence", "parliament",
        "democracy", "international relations", "legislation", "political",
    ],
}

FIELDS = [*ARXIV_CATEGORY_MAP.values(), *WIKI_FIELD_KEYWORDS]

# Whole words only (optionally plural), so "war" does not match "software".
_PATTERNS = {
    field: re.compile(r"\b(?:" + "|".join(map(re.escape, words)) + r")s?\b", re.IGNORECASE)
    for field, words in WIKI_FIELD_KEYWORDS.items()
}


def clean(text: str) -> str:
    return " ".join(str(text).split())


def arxiv_field(categories: str) -> tuple[str, str] | None:
    """Map a paper's primary (first) category to a field."""
    primary = categories.split()[0] if categories.split() else ""
    for key, field in ARXIV_CATEGORY_MAP.items():
        if primary == key or primary.startswith(key + "."):
            return primary, field
    return None


def arxiv_year(row: dict[str, Any]) -> int:
    """Year of the first version, falling back to the ID (YYMM)."""
    versions = row.get("versions")
    if isinstance(versions, dict):
        created = (versions.get("created") or [""])[0]
    else:
        created = versions[0].get("created", "") if versions else ""
    match = re.search(r"\b(19|20)\d{2}\b", str(created))
    if match:
        return int(match.group())
    digits = str(row["id"]).split("/")[-1][:2]
    return int(digits) + (1900 if int(digits) >= 91 else 2000)


def open_arxiv_shard(shard: int) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    url = (
        f"hf://datasets/{ARXIV_REPO}@refs%2Fconvert%2Fparquet/default/train/{shard:04d}.parquet"
    )
    return load_dataset(
        "parquet", data_files=url, split="train", streaming=True, columns=ARXIV_COLUMNS
    )


def log_progress(source: str, collected: int, scanned: int) -> None:
    if collected % 1000 == 0:
        print(f"  {source}: collected {collected:,} (scanned {scanned:,} rows)", flush=True)


def fetch_arxiv(per_field: int, max_rows: int, chunk: int = 2000) -> list[dict[str, Any]]:
    """Read the shards in rotation so that all publication years are reached.

    Each field takes a limited number of papers per visit, which spreads the
    quota over several periods instead of filling it from the oldest rows.
    """
    counts: Counter[str] = Counter()
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    per_visit = max(1, math.ceil(per_field / (2 * ARXIV_SHARDS)))
    streams: dict[int, Iterator[dict[str, Any]]] = {
        i: iter(open_arxiv_shard(i)) for i in range(ARXIV_SHARDS)
    }
    scanned = 0

    def full() -> bool:
        return all(counts[f] >= per_field for f in ARXIV_CATEGORY_MAP.values())

    while streams and not full() and scanned < max_rows:
        for shard in list(streams):
            visit: Counter[str] = Counter()
            for _ in range(chunk):
                row = next(streams[shard], None)
                if row is None:
                    del streams[shard]
                    break
                scanned += 1
                missing = set(ARXIV_COLUMNS) - set(row)
                if missing:
                    sys.exit(f"{ARXIV_REPO} is missing columns {sorted(missing)}; got {list(row)}")
                match = arxiv_field(row["categories"] or "")
                if match is None:
                    continue
                category, field = match
                if counts[field] >= per_field or visit[field] >= per_visit or row["id"] in seen:
                    continue
                title, abstract = clean(row["title"]), clean(row["abstract"])
                if not title or len(abstract) < 100:
                    continue
                seen.add(row["id"])
                counts[field] += 1
                visit[field] += 1
                records.append(
                    {
                        "id": row["id"],
                        "title": title,
                        "abstract": abstract,
                        "authors": clean(row["authors"]),
                        "category": category,
                        "field": field,
                        "year": arxiv_year(row),
                        "source": "arXiv",
                        "url": f"https://arxiv.org/abs/{row['id']}",
                        "pdf_url": f"https://arxiv.org/pdf/{row['id']}",
                    }
                )
                log_progress("arXiv", len(records), scanned)
            if scanned % 20_000 < chunk:
                print(f"  arXiv: scanned {scanned:,} rows, kept {len(records):,}", flush=True)
            if full():
                break
    return records


def wiki_field(title: str, text: str, counts: Counter, per_field: int) -> str | None:
    """Best-matching field that still has room.

    A title match counts three times. At least two points are needed, and only
    the top score qualifies, so full fields do not spill into weaker ones.
    """
    lead = text.split("\n\n", 1)[0]
    scores = {
        field: 3 * len(p.findall(title)) + len(p.findall(lead)) for field, p in _PATTERNS.items()
    }
    best = max(scores.values())
    if best < 2:
        return None
    return next((f for f, s in scores.items() if s == best and counts[f] < per_field), None)


def open_wikipedia() -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    return load_dataset(WIKI_REPO, WIKI_CONFIG, split="train", streaming=True)


def fetch_wikipedia(per_field: int, max_rows: int) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter()
    records: list[dict[str, Any]] = []
    for scanned, item in enumerate(open_wikipedia(), 1):
        if scanned == 1:
            missing = {"id", "url", "title", "text"} - set(item)
            if missing:
                sys.exit(f"{WIKI_REPO} is missing columns {sorted(missing)}; got {list(item)}")
        if scanned > max_rows:
            break
        if scanned % 20_000 == 0:
            print(f"  Wikipedia: scanned {scanned:,} rows, kept {len(records):,}", flush=True)
        title, text = clean(item["title"]), item["text"].strip()
        if len(text) < 300 or title.startswith("List of") or "may refer to" in text[:200]:
            continue
        field = wiki_field(title, text, counts, per_field)
        if field is None:
            continue
        counts[field] += 1
        records.append(
            {
                "id": f"wiki_{item['id']}",
                "title": title,
                "abstract": clean(text[:900]),
                "authors": "Wikipedia Contributors",
                "category": "wikipedia",
                "field": field,
                "year": 2024,
                "source": "Wikipedia",
                "url": item["url"],
                "pdf_url": "",
            }
        )
        log_progress("Wikipedia", len(records), scanned)
        if all(counts[f] >= per_field for f in WIKI_FIELD_KEYWORDS):
            break
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-arxiv", type=int, default=1000)
    parser.add_argument("--per-wiki", type=int, default=1000)
    parser.add_argument("--max-arxiv-rows", type=int, default=2_300_000)
    parser.add_argument("--max-wiki-rows", type=int, default=3_000_000)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "papers.json")
    args = parser.parse_args()

    records: list[dict[str, Any]] = []
    for name, fetch, per_field, limit in (
        ("arXiv", fetch_arxiv, args.per_arxiv, args.max_arxiv_rows),
        ("Wikipedia", fetch_wikipedia, args.per_wiki, args.max_wiki_rows),
    ):
        print(f"Streaming {name}...", flush=True)
        try:
            records += fetch(per_field, limit)
        except Exception as exc:  # network, auth and schema errors from `datasets`
            sys.exit(f"Failed to stream {name}: {type(exc).__name__}: {exc}")

    unique = {r["id"]: r for r in records}
    records = sorted(unique.values(), key=lambda r: r["id"])
    random.Random(42).shuffle(records)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, args.output)

    counts = Counter(r["field"] for r in records)
    sources = Counter(r["source"] for r in records)
    print(f"\n{'Field':<32}{'Count':>6}")
    for field in FIELDS:
        target = args.per_arxiv if field in ARXIV_CATEGORY_MAP.values() else args.per_wiki
        note = "  (short)" if counts[field] < target else ""
        print(f"{field:<32}{counts[field]:>6}{note}")
    for source, count in sources.items():
        print(f"{'Total ' + source:<32}{count:>6}")
    print(f"{'Total':<32}{len(records):>6}\nSaved to {args.output}")
    sys.stdout.flush()
    # Streaming readers can crash during interpreter shutdown; the file is already saved.
    os._exit(0)


if __name__ == "__main__":
    main()