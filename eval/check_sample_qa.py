"""Check the golden set eval/sample_qa.yaml (Phase 10, architecture §10).

Fails (exit 1) if:
- an item is malformed (unknown expected_kind, duplicate id, answer item without key_facts / evidence),
- an evidence quote isn't found verbatim (whitespace-insensitive) in a data/chunks.jsonl chunk with
  that source_id and section (section null = a chunk with no heading), or is found in chunks of more
  than one scheme (ambiguous: e.g. "Monthly SIP: ₹ 1,000" is on every factsheet page; quote the
  chunk's "[Scheme | Source | Section]" header line too),
- a key fact isn't in the item's evidence quotes, compared with `validator.normalize_text`
  ("₹ 1,000" = "₹1,000", "2.00 %" = "2.00%", "three years" = "3 years"),
- an expected_source_id or evidence source_id isn't in config/sources.yaml, or an evidence
  source_id isn't among the item's expected_source_ids,
- a question duplicates one in config/intent_examples.yaml, eval/intent_practice.yaml or
  eval/intent_holdout.yaml (case-, whitespace- and end-punctuation-insensitive),
- a not_found item has no absent_terms, a non-not_found item has them, or an absent term appears
  in any chunk (whole-word, case- and whitespace-insensitive): the answer must really not be in our sources.

Run: `python -m eval.check_sample_qa [--table]`
  --table  print the evidence table (id, question, expected_kind, key_facts, source_id, section, quote)
           and the absent-terms table (id, term, chunks containing it)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from app.query.validator import normalize_text
from config import settings

SAMPLE_QA_PATH: Path = settings.EVAL_DIR / "sample_qa.yaml"
INTENT_FILES: tuple[Path, ...] = (
    settings.INTENT_EXAMPLES_PATH, settings.INTENT_PRACTICE_PATH, settings.INTENT_HOLDOUT_PATH,
)

ExpectedKind = Literal["answer", "refusal_advice", "refusal_performance", "out_of_scope", "not_found", "pii_blocked"]


class Evidence(BaseModel):
    source_id: str
    section: str | None
    quote: str


class SampleItem(BaseModel):
    id: str
    question: str
    category: str = ""
    expected_kind: ExpectedKind
    expected_source_ids: list[str] = Field(default_factory=list)
    key_facts: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    absent_terms: list[str] = Field(default_factory=list)
    verified: bool = False


def load_items(path: Path = SAMPLE_QA_PATH) -> list[SampleItem]:
    return [SampleItem.model_validate(raw) for raw in yaml.safe_load(path.read_text(encoding="utf-8"))]


# ── Matching helpers ─────────────────────────────────────────────────────────


def ws(text: str) -> str:
    """Whitespace-normalized text (for verbatim quote checks)."""
    return " ".join(text.split())


def fact_in(fact: str, text: str) -> bool:
    """`fact` occurs in `text` after normalize_text. A fact starting / ending with a digit must
    not continue a longer number ("2%" doesn't match "12%", "365 days" doesn't match "1365 days")."""
    f, t = normalize_text(fact), normalize_text(text)
    if not f:
        return False
    left = r"(?<![\d.])" if f[0].isdigit() else ""
    right = r"(?!\.?\d)" if f[-1].isdigit() else ""
    return re.search(left + re.escape(f) + right, t) is not None


def question_key(question: str) -> str:
    return ws(question).lower().rstrip(" ?.!")


SectionIndex = dict[tuple[str, str | None], list[tuple[str, str, str]]]  # → [(chunk_id, scheme_name, ws(text))]


def section_index(chunks_path: Path = settings.CHUNKS_PATH) -> SectionIndex:
    index: SectionIndex = defaultdict(list)
    with chunks_path.open(encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            index[(c["source_id"], c.get("section"))].append((c["chunk_id"], c["scheme_name"], ws(c["text"])))
    return index


def quote_matches(ev: Evidence, index: SectionIndex) -> list[tuple[str, str]]:
    """(chunk_id, scheme_name) of every chunk (same source_id and section) containing the quote."""
    quote = ws(ev.quote)
    return [(cid, scheme) for cid, scheme, text in index.get((ev.source_id, ev.section), []) if quote in text]


def find_quote(ev: Evidence, index: SectionIndex) -> str | None:
    """chunk_id of the first chunk containing the quote, else None."""
    matches = quote_matches(ev, index)
    return matches[0][0] if matches else None


def term_hits(term: str, index: SectionIndex) -> list[str]:
    """chunk_id of every chunk (any source / section) containing `term` as a whole word or phrase,
    ignoring case and whitespace."""
    words = ws(term).lower()
    pattern = re.compile(rf"(?<![\w-]){re.escape(words)}(?![\w-])")
    return [cid for entries in index.values() for cid, _, text in entries if pattern.search(text.lower())]


def intent_questions(paths: tuple[Path, ...] = INTENT_FILES) -> dict[str, str]:
    """question_key → file name, for every question in the intent files."""
    out: dict[str, str] = {}
    for path in paths:
        for entry in yaml.safe_load(path.read_text(encoding="utf-8")) or []:
            out.setdefault(question_key(entry["question"]), path.name)
    return out


# ── Check ────────────────────────────────────────────────────────────────────


def check(
    items: list[SampleItem], index: SectionIndex, source_ids: set[str], intent_qs: dict[str, str]
) -> tuple[list[str], dict[tuple[str, int], str]]:
    """(problems, (item id, evidence #) → chunk_id holding the quote)."""
    problems: list[str] = []
    found: dict[tuple[str, int], str] = {}
    for item_id, n in Counter(it.id for it in items).items():
        if n > 1:
            problems.append(f"{item_id}: duplicate id")
    for it in items:
        p = f"{it.id}:"
        if not it.expected_source_ids:
            problems.append(f"{p} no expected_source_ids")
        for sid in it.expected_source_ids:
            if sid not in source_ids:
                problems.append(f"{p} expected_source_id {sid!r} not in sources.yaml")
        if (dup := intent_qs.get(question_key(it.question))) is not None:
            problems.append(f"{p} question duplicates one in {dup}: {it.question!r}")
        if it.expected_kind == "answer":
            if not it.key_facts:
                problems.append(f"{p} answer item without key_facts")
            if not it.evidence:
                problems.append(f"{p} answer item without evidence")
        elif it.key_facts or it.evidence:
            problems.append(f"{p} only answer items carry key_facts / evidence")
        for i, ev in enumerate(it.evidence):
            if ev.source_id not in source_ids:
                problems.append(f"{p} evidence source_id {ev.source_id!r} not in sources.yaml")
                continue
            if ev.source_id not in it.expected_source_ids:
                problems.append(f"{p} evidence source_id {ev.source_id!r} not in expected_source_ids")
            matches = quote_matches(ev, index)
            schemes = sorted({scheme for _, scheme in matches})
            chunk_id = matches[0][0] if matches else None
            if len(schemes) > 1:
                problems.append(f"{p} quote is ambiguous, found in chunks of {len(schemes)} schemes "
                                f"({', '.join(cid for cid, _ in matches)}); include the chunk header: {ev.quote!r}")
            if chunk_id is None:
                if not index.get((ev.source_id, ev.section)):
                    problems.append(f"{p} no chunk with section {ev.section!r} in {ev.source_id}")
                else:
                    problems.append(f"{p} quote not found in {ev.source_id} / {ev.section!r}: {ev.quote!r}")
            else:
                found[(it.id, i)] = chunk_id
        if it.expected_kind == "not_found" and not it.absent_terms:
            problems.append(f"{p} not_found item without absent_terms")
        elif it.expected_kind != "not_found" and it.absent_terms:
            problems.append(f"{p} only not_found items carry absent_terms")
        for term in it.absent_terms:
            if hits := term_hits(term, index):
                problems.append(f"{p} absent term {term!r} is in {len(hits)} chunk(s): {', '.join(hits[:5])}")
        quotes = [ev.quote for ev in it.evidence]
        for fact in it.key_facts:
            if quotes and not any(fact_in(fact, q) for q in quotes):
                problems.append(f"{p} key fact {fact!r} not in its evidence quote(s)")
    return problems, found


def _cell(text: str) -> str:
    return ws(text).replace("|", "\\|")


def evidence_table(items: list[SampleItem], found: dict[tuple[str, int], str]) -> str:
    rows = [
        "| id | question | expected_kind | key_facts | source_id | section | quote | chunk |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for it in items:
        facts = ", ".join(f"`{f}`" for f in it.key_facts) or "—"
        if not it.evidence:
            rows.append(f"| {it.id} | {_cell(it.question)} | {it.expected_kind} | {facts} | "
                        f"{', '.join(it.expected_source_ids)} (link) | — | — | — |")
        for i, ev in enumerate(it.evidence):
            rows.append(f"| {it.id} | {_cell(it.question)} | {it.expected_kind} | {facts} | {ev.source_id} | "
                        f"{_cell(ev.section or '(none)')} | {_cell(ev.quote)} | {found.get((it.id, i), 'MISSING')} |")
    return "\n".join(rows)


def absent_table(items: list[SampleItem], index: SectionIndex) -> str:
    rows = ["| id | question | absent term | chunks containing it |", "|---|---|---|---|"]
    for it in items:
        for term in it.absent_terms:
            hits = term_hits(term, index)
            rows.append(f"| {it.id} | {_cell(it.question)} | `{term}` | {len(hits)}"
                        f"{' (' + ', '.join(hits[:5]) + ')' if hits else ''} |")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    from app.ingestion.registry import load_sources

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", action="store_true", help="print the evidence table")
    args = parser.parse_args(argv)

    items = load_items()
    index = section_index()
    problems, found = check(items, index, {s.source_id for s in load_sources()}, intent_questions())
    if args.table:
        print(evidence_table(items, found) + "\n")
        print(absent_table(items, index) + "\n")
    kinds = Counter(it.expected_kind for it in items)
    verified = sum(it.verified for it in items)
    print(f"{len(items)} items: " + ", ".join(f"{k} {n}" for k, n in sorted(kinds.items())))
    print(f"evidence quotes found: {len(found)}/{sum(len(it.evidence) for it in items)}; "
          f"key facts: {sum(len(it.key_facts) for it in items)}; "
          f"absent terms: {sum(len(it.absent_terms) for it in items)}; verified: {verified}/{len(items)}")
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for prob in problems:
            print(f"  - {prob}")
        return 1
    print("OK: every quote is in its chunk, every key fact is in its quote, no absent term is in any chunk, "
          "no duplicate questions.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
