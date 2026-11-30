"""Query C: Retriever (architecture §6.4).

1. Detect the scheme named in the question (alias map; longest alias wins; two or more
   different schemes → no filter).
2. With a scheme: filter to `scheme_name ∈ {scheme, "multi"}`; else no filter.
3. Embed the question with the shared embedder and over-fetch TOP_K × RETRIEVAL_OVERFETCH.
4. Boosts: statement questions → +STATEMENT_BOOST for the Investor Desk / CAS sources;
   expense ratio / TER questions → +TER_BOOST for ppfas_factsheet (the only source of
   scheme expense ratios).
5. Sort, keep TOP_K. If the top score < SIM_THRESHOLD with the scheme filter, retry once
   without it (concept questions that happen to name a scheme).
6. found = top score ≥ SIM_THRESHOLD; fallback_source_id = the scheme's page, else the
   AMFI Investor Corner.

Debug CLI: `python -m app.query.retriever "what is the exit load of flexi cap"`.
"""

from __future__ import annotations

import re
import sys
from functools import lru_cache

from app.ingestion import store
from app.ingestion.embedder import embed_query
from app.ingestion.registry import load_sources
from app.models import RetrievalResult, RetrievedChunk
from config.settings import (
    DEFAULT_FALLBACK_SOURCE_ID,
    RETRIEVAL_OVERFETCH,
    SIM_THRESHOLD,
    STATEMENT_BOOST,
    TER_BOOST,
    TOP_K,
)

SCHEME_ALIASES: dict[str, list[str]] = {
    "Parag Parikh Flexi Cap Fund": ["flexi cap", "flexicap", "flexi-cap", "ppfcf", "parag parikh flexi"],
    "Parag Parikh Large Cap Fund": ["large cap", "largecap", "large-cap", "pplcf", "bluechip"],
    "Parag Parikh ELSS Tax Saver Fund": ["elss", "tax saver", "taxsaver", "tax-saver", "ppelss", "80c"],
    "Parag Parikh Conservative Hybrid Fund": ["conservative hybrid", "hybrid", "ppchf", "chf"],
}
MULTI_SCHEME = "multi"  # factsheet sections not tied to one scheme

STATEMENT_RE = re.compile(r"\bstatements?\b|\bcas\b|\bcapital[ -]gains?\b|\baccount statement\b", re.I)
STATEMENT_SOURCE_IDS = frozenset({"ppfas_investor_desk", "amfi_download_cas", "amfi_what_is_cas"})
TER_RE = re.compile(r"\bexpense ratio\b|\bter\b|\btotal expense\b", re.I)
TER_SOURCE_IDS = frozenset({"ppfas_factsheet"})

_ALIAS_LIST = sorted(
    ((alias, scheme) for scheme, aliases in SCHEME_ALIASES.items() for alias in aliases),
    key=lambda pair: -len(pair[0]),
)


def detect_scheme(question: str) -> str | None:
    """The one scheme the question names, or None (no scheme, or several)."""
    text = question.lower()
    found: set[str] = set()
    for alias, scheme in _ALIAS_LIST:  # longest first; matched spans are blanked out
        pattern = re.compile(rf"\b{re.escape(alias)}\b")
        if pattern.search(text):
            found.add(scheme)
            text = pattern.sub(" ", text)
    return found.pop() if len(found) == 1 else None


@lru_cache(maxsize=1)
def scheme_page_ids() -> dict[str, str]:
    return {s.scheme_name: s.source_id for s in load_sources() if s.source_type == "scheme_page"}


def _boost(question: str, hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
    statement, ter = bool(STATEMENT_RE.search(question)), bool(TER_RE.search(question))
    out = []
    for h in hits:
        score = h.score
        if statement and h.chunk.source_id in STATEMENT_SOURCE_IDS:
            score += STATEMENT_BOOST
        if ter and h.chunk.source_id in TER_SOURCE_IDS:
            score += TER_BOOST
        out.append(h.model_copy(update={"score": score}))
    return sorted(out, key=lambda h: h.score, reverse=True)[:TOP_K]


def _search(question: str, vector: list[float], where: dict | None) -> list[RetrievedChunk]:
    return _boost(question, store.query(vector, k=TOP_K * RETRIEVAL_OVERFETCH, where=where))


def search(question: str) -> RetrievalResult:
    scheme = detect_scheme(question)
    vector = embed_query(question)
    where = {"scheme_name": {"$in": [scheme, MULTI_SCHEME]}} if scheme else None
    hits = _search(question, vector, where)
    if scheme and (not hits or hits[0].score < SIM_THRESHOLD):
        hits = _search(question, vector, None)  # unfiltered retry
    found = bool(hits) and hits[0].score >= SIM_THRESHOLD
    fallback = scheme_page_ids().get(scheme, DEFAULT_FALLBACK_SOURCE_ID) if scheme else DEFAULT_FALLBACK_SOURCE_ID
    return RetrievalResult(chunks=hits, scheme=scheme, found=found, fallback_source_id=fallback)


def format_result(question: str, result: RetrievalResult) -> str:
    lines = [
        f"Q: {question}",
        f"found={result.found}  scheme={result.scheme}  fallback={result.fallback_source_id}"
        f"  (threshold {SIM_THRESHOLD})",
    ]
    for i, h in enumerate(result.chunks, 1):
        header = h.chunk.text.split("\n", 1)[0]
        lines.append(f"  {i}. {h.score:.3f}  {h.chunk.source_id:22} {header}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print('usage: python -m app.query.retriever "question" ["question" ...]')
        return 2
    for q in args:
        print(format_result(q, search(q)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
