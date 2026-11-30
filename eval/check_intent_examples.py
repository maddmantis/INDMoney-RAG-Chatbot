"""Check that every factual intent example points at a real answer (architecture §6.3).

For each factual entry in config/intent_examples.yaml:
- `answer_source` is a source_id in config/sources.yaml,
- `scheme` is an in-scope scheme name or "general",
- data/chunks.jsonl has at least one chunk with that source_id and section heading,
- for scheme questions, at least one of those chunks belongs to that scheme or to the
  source as a whole ("multi"/"general"), and
- `answer_quote` appears verbatim (whitespace-insensitive) in one of those eligible chunks,
  so the section really contains the answer, not just the topic.

Also reports per-intent counts. Exits 1 on any problem.

Run: `python -m eval.check_intent_examples [--table]`
  --table  print a Markdown table: question → source + section → answering quote (+ chunk_id)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from app.ingestion.registry import load_sources
from app.models import IntentExample
from app.query.intent_classifier import load_examples
from config.settings import CHUNKS_PATH, IN_SCOPE_SCHEMES

GENERAL = "general"
SOURCE_WIDE_SCHEMES = frozenset({"multi", GENERAL})

ChunkRef = tuple[str, str, str]  # (chunk_id, scheme_name, whitespace-normalized full text)


def _norm(text: str) -> str:
    return " ".join(text.split())


def section_index(chunks_path: Path = CHUNKS_PATH) -> dict[tuple[str, str], list[ChunkRef]]:
    """(source_id, section) → the chunks with that heading."""
    index: dict[tuple[str, str], list[ChunkRef]] = defaultdict(list)
    with chunks_path.open(encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c.get("section"):
                index[(c["source_id"], c["section"])].append(
                    (c["chunk_id"], c["scheme_name"], _norm(c["text"]))
                )
    return index


def find_evidence(ex: IntentExample, index: dict[tuple[str, str], list[ChunkRef]]) -> tuple[str | None, str]:
    """(chunk_id holding the quote, or None; problem description if not found)."""
    assert ex.answer_source and ex.answer_section and ex.scheme and ex.answer_quote
    chunks = index.get((ex.answer_source, ex.answer_section), [])
    if not chunks:
        return None, f"no chunk with section {ex.answer_section!r} in {ex.answer_source}"
    if ex.scheme != GENERAL:
        allowed = {ex.scheme} | SOURCE_WIDE_SCHEMES
        eligible = [c for c in chunks if c[1] in allowed]
        if not eligible:
            found = sorted({c[1] for c in chunks})
            return None, f"section {ex.answer_section!r} in {ex.answer_source} has no {ex.scheme} chunk (found {found})"
    else:
        eligible = chunks
    quote = _norm(ex.answer_quote)
    for chunk_id, _, text in eligible:
        if quote in text:
            return chunk_id, ""
    return None, f"answer_quote not found in {ex.answer_source} / {ex.answer_section!r}: {ex.answer_quote!r}"


def check(
    examples: list[IntentExample], index: dict[tuple[str, str], list[ChunkRef]]
) -> tuple[list[str], dict[str, str]]:
    """(problems, question → chunk_id holding its answer)."""
    source_ids = {s.source_id for s in load_sources()}
    valid_schemes = set(IN_SCOPE_SCHEMES) | {GENERAL}
    problems: list[str] = []
    evidence: dict[str, str] = {}
    seen: set[str] = set()
    for ex in examples:
        key = ex.question.strip().lower()
        if key in seen:
            problems.append(f"duplicate question: {ex.question!r}")
        seen.add(key)
        if ex.intent != "factual":
            continue
        if ex.scheme not in valid_schemes:
            problems.append(f"unknown scheme {ex.scheme!r}: {ex.question!r}")
        if ex.answer_source not in source_ids:
            problems.append(f"unknown answer_source {ex.answer_source!r}: {ex.question!r}")
            continue
        chunk_id, problem = find_evidence(ex, index)
        if chunk_id:
            evidence[ex.question] = chunk_id
        else:
            problems.append(f"{problem}: {ex.question!r}")
    return problems, evidence


def evidence_table(examples: list[IntentExample], evidence: dict[str, str]) -> str:
    rows = ["| # | Question | Source + section | Answering text (chunk) |", "|---|---|---|---|"]
    n = 0
    for ex in examples:
        if ex.intent != "factual":
            continue
        n += 1
        cell = lambda s: (s or "").replace("|", "\\|")  # noqa: E731
        rows.append(
            f"| {n} | {cell(ex.question)} | `{ex.answer_source}` · {cell(ex.answer_section)} | "
            f"“{cell(ex.answer_quote)}” (`{evidence.get(ex.question, 'NOT FOUND')}`) |"
        )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", action="store_true", help="print the evidence table (Markdown)")
    args = parser.parse_args(argv)

    examples = load_examples()
    problems, evidence = check(examples, section_index())
    counts = Counter(ex.intent for ex in examples)
    factual = [ex for ex in examples if ex.intent == "factual"]
    print(f"{len(examples)} examples: " + ", ".join(f"{k}={counts[k]}" for k in sorted(counts)))
    print(f"factual: {len(factual)} checked, {sum(ex.scheme == GENERAL for ex in factual)} general")
    if args.table:
        print("\n" + evidence_table(examples, evidence) + "\n")
    if problems:
        print(f"\nFAIL: {len(problems)} problem(s)")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("OK: every factual answer_source + answer_section exists and contains its answer_quote")
    return 0


if __name__ == "__main__":
    sys.exit(main())
