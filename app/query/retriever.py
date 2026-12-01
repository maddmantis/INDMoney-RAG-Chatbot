"""Query C: Retriever (architecture §6.4).

1. Detect the scheme named in the question (alias map; longest alias wins; two or more
   different schemes → no filter).
2. With a scheme: filter to `scheme_name ∈ {scheme, "multi"}`, plus "general" for statement
   questions (STATEMENT_RE) and concept questions (`IntentResult.general` from the intent
   classifier), so Investor Desk / AMFI / SEBI chunks stay eligible. No scheme → no filter.
3. Use the question vector passed in by the pipeline (embedded once for intent + retrieval;
   embedded here only when run standalone) and over-fetch TOP_K × RETRIEVAL_OVERFETCH.
4. Boosts: statement questions → the Investor Desk / CAS sources are always added as
   candidates (a second query on the same vector), then get +STATEMENT_BOOST;
   expense ratio / TER questions → +TER_BOOST for ppfas_factsheet (the only source of
   scheme expense ratios).
5. Comparison questions (no single scheme + "lowest / which funds / compare …", or two or
   more schemes named) instead take the best COMPARISON_PER_SCHEME chunk(s) per in-scope
   scheme, so every scheme is in context (architecture §6.8, D16).
6. Sort, keep TOP_K. If the top score < SIM_THRESHOLD with the scheme filter, retry once
   without it (concept questions that happen to name a scheme).
7. found = top score ≥ SIM_THRESHOLD; fallback_source_id = the scheme's page, else the
   AMFI Investor Corner.

Debug CLI: `python -m app.query.retriever "what is the exit load of flexi cap"`.
"""

from __future__ import annotations

import re
import sys
from functools import lru_cache
from typing import Sequence

from app.ingestion import store
from app.ingestion.embedder import embed_query
from app.ingestion.registry import load_sources
from app.models import RetrievalResult, RetrievedChunk
from config.settings import (
    COMPARISON_PER_SCHEME,
    DEFAULT_FALLBACK_SOURCE_ID,
    IN_SCOPE_SCHEMES,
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
GENERAL_SCHEME = "general"  # AMFI / SEBI / Investor Desk chunks

STATEMENT_RE = re.compile(r"\bstatements?\b|\bcas\b|\bcapital[ -]gains?\b|\baccount statement\b", re.I)
STATEMENT_SOURCE_IDS = frozenset({"ppfas_investor_desk", "amfi_download_cas", "amfi_what_is_cas"})
TER_RE = re.compile(r"\bexpense ratio\b|\bter\b|\btotal expense\b", re.I)
TER_SOURCE_IDS = frozenset({"ppfas_factsheet"})

_ALIAS_LIST = sorted(
    ((alias, scheme) for scheme, aliases in SCHEME_ALIASES.items() for alias in aliases),
    key=lambda pair: -len(pair[0]),
)

# Aliases that are also SEBI category / tax words ("hybrid funds", "ELSS funds", "large cap funds").
# Used generically they are not a scheme mention (so AMFI / SEBI chunks stay in the pool); the
# scheme abbreviations (ppfcf, chf, …) and "parag parikh flexi" always name the scheme.
CATEGORY_ALIASES = frozenset({
    "flexi cap", "flexicap", "flexi-cap", "large cap", "largecap", "large-cap", "bluechip",
    "elss", "tax saver", "taxsaver", "tax-saver", "80c", "conservative hybrid", "hybrid",
})
# Explicit reference to the PPFAS scheme: "Parag Parikh / PPFAS <alias>", or "the / this / your
# <alias> fund|scheme" (singular).
_EXPLICIT_BEFORE_RE = re.compile(r"\b(?:parag parikh|ppfas|pp)\s+$")
_EXPLICIT_DETERMINER_RE = re.compile(r"\b(?:the|this|that|your|its|my|our)\s+$")
_SINGULAR_FUND_AFTER_RE = re.compile(r"^\s+(?:fund|scheme)\b(?!s)")
# Generic use: plural "<alias> funds / schemes / categories", "types / kinds / categories of <alias>",
# or a question about SEBI / AMFI categorization.
_PLURAL_AFTER_RE = re.compile(r"^(?:\s+(?:mutual|equity|debt))?\s+(?:funds|schemes|categories)\b")
_TYPES_OF_BEFORE_RE = re.compile(r"\b(?:types?|kinds?|categor(?:y|ies)|sorts?)\s+of\s+(?:\w+\s+)?$")
_GENERIC_CONTEXT_RE = re.compile(r"\bsebi\b|\bamfi\b|\bcategori[sz]ation\b|\bcategori[sz]ed\b|\bcategories\b")


def _is_generic_mention(alias: str, before: str, after: str, question: str) -> bool:
    """A category-word alias used for the category, not the PPFAS scheme. `before` / `after`:
    the lowercased question text around the match."""
    if alias not in CATEGORY_ALIASES or _EXPLICIT_BEFORE_RE.search(before):
        return False
    if _EXPLICIT_DETERMINER_RE.search(before) and _SINGULAR_FUND_AFTER_RE.match(after):
        return False  # "the hybrid fund"
    return bool(
        _PLURAL_AFTER_RE.match(after) or _TYPES_OF_BEFORE_RE.search(before) or _GENERIC_CONTEXT_RE.search(question)
    )


def detect_schemes(question: str) -> set[str]:
    """Every in-scope scheme the question names. A category word used generically ("hybrid
    funds", "types of ELSS", "SEBI's … large cap") is not a mention (CATEGORY_ALIASES)."""
    lowered = question.lower()
    text = lowered
    found: set[str] = set()
    for alias, scheme in _ALIAS_LIST:  # longest first; matched spans are blanked out
        pattern = re.compile(rf"\b{re.escape(alias)}\b")
        for m in pattern.finditer(text):
            if not _is_generic_mention(alias, text[: m.start()], text[m.end():], lowered):
                found.add(scheme)
                break
        text = pattern.sub(lambda m: " " * len(m.group(0)), text)  # keep offsets for later aliases
    return found


def detect_scheme(question: str) -> str | None:
    """The one scheme the question names, or None (no scheme, or several)."""
    found = detect_schemes(question)
    return found.pop() if len(found) == 1 else None


# Across-scheme questions (architecture §6.8, D16): "lowest expense ratio", "which funds have no
# exit load", "compare …". Only used when the question doesn't name exactly one scheme.
COMPARISON_RE = re.compile(
    r"\b(?:lowest|highest|cheapest|costliest|least|most expensive|smallest|largest|biggest)\b"
    r"|\bwhich (?:(?:ppfas|parag parikh|pp) )?(?:funds?|schemes?)\b"
    r"|\b(?:all|each|every)(?: of)?(?: the)? (?:four |4 |ppfas |parag parikh )?(?:funds?|schemes?)\b"
    r"|\bacross (?:the )?(?:funds|schemes)\b|\bcompar(?:e|ison|ing)\b|\bvs\.?\b|\bversus\b"
    r"|\bdifference between\b",
    re.I,
)


def is_comparison(question: str) -> bool:
    """A question across schemes: two or more schemes named, or comparison wording and no single scheme."""
    schemes = detect_schemes(question)
    return len(schemes) >= 2 or (not schemes and bool(COMPARISON_RE.search(question)))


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


def _search(question: str, vector: Sequence[float], where: dict | None) -> list[RetrievedChunk]:
    vec = list(vector)
    hits = store.query(vec, k=TOP_K * RETRIEVAL_OVERFETCH, where=where)
    if STATEMENT_RE.search(question):
        # Statement sources can rank below the over-fetch window when the question names a
        # scheme ("… statement for ELSS"), so they would never get boosted: add them as candidates.
        seen = {h.chunk.chunk_id for h in hits}
        extra = store.query(vec, k=TOP_K, where={"source_id": {"$in": sorted(STATEMENT_SOURCE_IDS)}})
        hits += [h for h in extra if h.chunk.chunk_id not in seen]
    return _boost(question, hits)


def scheme_filter(scheme: str | None, include_general: bool) -> dict | None:
    if not scheme:
        return None
    allowed = [scheme, MULTI_SCHEME] + ([GENERAL_SCHEME] if include_general else [])
    return {"scheme_name": {"$in": allowed}}


def _search_per_scheme(question: str, vector: Sequence[float]) -> list[RetrievedChunk]:
    """Best COMPARISON_PER_SCHEME chunk(s) for each in-scope scheme, best first (D16)."""
    named = detect_schemes(question)
    schemes = [s for s in IN_SCOPE_SCHEMES if s in named] if len(named) >= 2 else list(IN_SCOPE_SCHEMES)
    hits: list[RetrievedChunk] = []
    for scheme in schemes:
        hits += _search(question, vector, {"scheme_name": scheme})[:COMPARISON_PER_SCHEME]
    return sorted(hits, key=lambda h: h.score, reverse=True)


def search(
    question: str, vector: Sequence[float] | None = None, general: bool | None = None
) -> RetrievalResult:
    """Retrieve for `question`. `vector`: its embedding (computed here if None). `general`: the
    intent classifier's concept flag (computed here from the same vector if None)."""
    if vector is None:
        vector = embed_query(question)
    if general is None:
        from app.query.intent_classifier import classify

        general = classify(vector).general
    if is_comparison(question):
        hits = _search_per_scheme(question, vector)
        found = bool(hits) and hits[0].score >= SIM_THRESHOLD
        return RetrievalResult(chunks=hits, scheme=None, found=found,
                               fallback_source_id=DEFAULT_FALLBACK_SOURCE_ID, comparison=True)
    include_general = general or bool(STATEMENT_RE.search(question))
    scheme = detect_scheme(question)
    where = scheme_filter(scheme, include_general)
    hits = _search(question, vector, where)
    if scheme and (not hits or hits[0].score < SIM_THRESHOLD):
        hits = _search(question, vector, None)  # unfiltered retry
    found = bool(hits) and hits[0].score >= SIM_THRESHOLD
    fallback = scheme_page_ids().get(scheme, DEFAULT_FALLBACK_SOURCE_ID) if scheme else DEFAULT_FALLBACK_SOURCE_ID
    return RetrievalResult(chunks=hits, scheme=scheme, found=found, fallback_source_id=fallback)


def format_result(question: str, result: RetrievalResult) -> str:
    lines = [
        f"Q: {question}",
        f"found={result.found}  scheme={result.scheme}  comparison={result.comparison}"
        f"  fallback={result.fallback_source_id}"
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
