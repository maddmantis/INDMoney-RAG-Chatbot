"""Stage 3: Chunker. Per-kind chunking with contextual headers (architecture §5.4, D1, D2).

Input: data/processed/{source_id}.json. Output: data/chunks.jsonl (one `Chunk` per line).

- faq   → one chunk per Q&A ("Q: …\\nA: …"); a long answer is split and the question is
          repeated at the top of every piece.
- table → consecutive rows grouped up to CHUNK_SIZE characters (one row per chunk when rows
          are long); a row that is too long is split and its first cell (the row label) is
          repeated on each piece.
- prose → RecursiveCharacterTextSplitter(CHUNK_SIZE, CHUNK_OVERLAP) applied per section.

Pieces that are mostly rotated-text fragments are dropped, and so are low-content pieces
(`low_content_reason`: cover/blank pages, sentence fragments, address lists, blank form fields,
application-form declarations, boilerplate), which are written to data/dropped_chunks.jsonl
with the reason so they can be reviewed. Every chunk's text starts with a contextual header, e.g.
`[Parag Parikh ELSS Tax Saver Fund | KIM | Exit Load]`, or for general sources
`[AMFI | Expense Ratio | What is TER]`. The header names the scheme, the source and the
section/table heading, so it also serves as the table prefix. Every chunk is ≤
MAX_CHUNK_TOKENS MiniLM tokens (counted with the model's own tokenizer, special tokens
included); oversized pieces are split again with half the character size.

Run alone: `python -m app.ingestion.chunker`.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import sys
from collections.abc import Callable
from functools import lru_cache

from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

from app.ingestion.cleaner import is_garbled_block, load_document, processed_path
from app.ingestion.registry import load_sources
from app.models import Chunk, Document, Section
from config.settings import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHUNKS_PATH,
    DROPPED_CHUNKS_PATH,
    EMBED_MODEL,
    HEADER_MAX_HEADING_CHARS,
    LOW_CONTENT_ADDRESS_LINE_FRACTION,
    LOW_CONTENT_ADDRESS_MIN_LINES,
    LOW_CONTENT_BOILERPLATE_PATTERNS,
    LOW_CONTENT_DECLARATION_MIN_FIRST_PERSON,
    LOW_CONTENT_FORM_LINE_FRACTION,
    LOW_CONTENT_FRAGMENT_MAX_WORDS,
    LOW_CONTENT_MIN_WORDS,
    MAX_CHUNK_TOKENS,
    MIN_CHUNK_BODY_CHARS,
    MIN_SPLIT_CHARS,
    TABLE_LABEL_MAX_CHARS,
)

logger = logging.getLogger(__name__)

SEPARATORS = ["\n\n", "\n", ". ", " "]
SOURCE_TYPE_LABELS = {
    "scheme_page": "Scheme page",
    "kim": "KIM",
    "faq": "FAQ",
    "factsheet": "Factsheet",
    "investor_desk": "Investor Desk",
}
GENERAL_SCHEMES = {"general", "multi"}

# Low-content filter (thresholds in settings).
_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_DIGIT_RE = re.compile(r"\d")
_LIST_MARKER_RE = re.compile(r"^[a-z][.)]\s")  # "b) Interest rate risk" is a list item, not a fragment
_FRAGMENT_START_RE = re.compile(r"^[a-z.,;:)&\-]")  # starts mid-sentence
_ADDRESS_LINE_RE = re.compile(
    r"\b\d{3}\s?\d{3}\b"  # PIN code
    r"|(?:\+91[\s-]?)?\b\d{2,5}[\s-]\d{6,8}\b|\b[6-9]\d{9}\b|\b(?:Tel|Phone|Fax)\b"  # phone
    r"|\b(?:Floor|Road|Marg|Nagar|Building|Bhavan|Street|Plot|Opp\.|Near|Complex|Chambers|Tower"
    r"|Shop No|Office No|Lane)\b"
)
_FORM_LINE_RE = re.compile(r"_{3,}|\.{5,}|[☐□]|\(\s\)")  # blank fields and checkboxes
_FIRST_PERSON_RE = re.compile(r"\bI/We\b", re.IGNORECASE)
_BOILERPLATE_RES = tuple(re.compile(p) for p in LOW_CONTENT_BOILERPLATE_PATTERNS)


@lru_cache(maxsize=1)
def get_tokenizer():
    """The MiniLM tokenizer, loaded once."""
    return AutoTokenizer.from_pretrained(EMBED_MODEL)


def count_tokens(text: str) -> int:
    """Tokens as the embedder sees them, including [CLS] and [SEP]."""
    return len(get_tokenizer()(text, add_special_tokens=True, truncation=False)["input_ids"])


def _short(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def contextual_header(doc: Document, section: Section) -> str:
    src = doc.source
    scheme = section.scheme_name or src.scheme_name
    if scheme in GENERAL_SCHEMES:
        parts = [src.publisher, src.title]
    else:
        parts = [scheme, SOURCE_TYPE_LABELS.get(src.source_type, src.title)]
    if section.heading:
        parts.append(_short(section.heading, HEADER_MAX_HEADING_CHARS))
    return "[" + " | ".join(parts) + "]"


def low_content_reason(body: str) -> str | None:
    """Why a chunk body carries no answerable content, or None to keep it."""
    body = body.strip()
    if body.startswith("Q:"):  # FAQ pairs are always kept
        return None
    words = len(_WORD_RE.findall(body))
    has_digit = bool(_DIGIT_RE.search(body))
    lines = [line for line in body.split("\n") if line.strip()]
    if any(p.search(body) for p in _BOILERPLATE_RES):
        return "boilerplate"
    if words < LOW_CONTENT_MIN_WORDS and not has_digit:
        return "little_text"
    if (
        words < LOW_CONTENT_FRAGMENT_MAX_WORDS
        and not has_digit
        and _FRAGMENT_START_RE.match(body)
        and not _LIST_MARKER_RE.match(body)
    ):
        return "fragment"
    if lines and len(_FIRST_PERSON_RE.findall(body)) >= LOW_CONTENT_DECLARATION_MIN_FIRST_PERSON:
        return "declaration"
    if lines and sum(bool(_FORM_LINE_RE.search(l)) for l in lines) / len(lines) >= LOW_CONTENT_FORM_LINE_FRACTION:
        return "form_fields"
    if (
        len(lines) >= LOW_CONTENT_ADDRESS_MIN_LINES
        and sum(bool(_ADDRESS_LINE_RE.search(l)) for l in lines) / len(lines) > LOW_CONTENT_ADDRESS_LINE_FRACTION
    ):
        return "address_list"
    return None


def _splitter(size: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=min(CHUNK_OVERLAP, size // 4), separators=SEPARATORS
    )


def _split_words_to_fit(body: str, render: Callable[[str], str]) -> list[str]:
    """Last resort: greedy word packing so that render(piece) fits the token limit."""
    pieces: list[str] = []
    current: list[str] = []
    for word in body.split():
        trial = " ".join([*current, word])
        if current and count_tokens(render(trial)) > MAX_CHUNK_TOKENS:
            pieces.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces


def split_to_fit(body: str, render: Callable[[str], str], size: int = CHUNK_SIZE) -> list[str]:
    """Split `body` so every render(piece) is ≤ MAX_CHUNK_TOKENS, halving size as needed."""
    if count_tokens(render(body)) <= MAX_CHUNK_TOKENS and len(body) <= size:
        return [body]
    if size < MIN_SPLIT_CHARS:
        return _split_words_to_fit(body, render)
    out: list[str] = []
    for piece in _splitter(size).split_text(body):
        if count_tokens(render(piece)) <= MAX_CHUNK_TOKENS:
            out.append(piece)
        else:
            out.extend(split_to_fit(piece, render, size // 2))
    return out


def _faq_bodies(section: Section, header: str) -> list[str]:
    question = section.heading or ""
    render = lambda ans: f"{header}\nQ: {question}\nA: {ans}"  # noqa: E731
    # A Q&A pair stays whole whenever it fits the token limit, regardless of CHUNK_SIZE.
    if count_tokens(render(section.text)) <= MAX_CHUNK_TOKENS:
        return [f"Q: {question}\nA: {section.text}"]
    return [f"Q: {question}\nA: {piece}" for piece in split_to_fit(section.text, render)]


def _table_bodies(section: Section, header: str) -> list[str]:
    render = lambda body: f"{header}\n{body}"  # noqa: E731
    bodies: list[str] = []
    group: list[str] = []

    def flush() -> None:
        if group:
            bodies.append("\n".join(group))
        group.clear()

    for row in section.text.split("\n"):
        if count_tokens(render(row)) > MAX_CHUNK_TOKENS or len(row) > CHUNK_SIZE:
            flush()
            label = row.split(" | ", 1)[0] if " | " in row else ""
            if len(label) > TABLE_LABEL_MAX_CHARS:
                label = ""
            pieces = split_to_fit(row, lambda p: render(f"{label} | {p}" if label else p))
            bodies.append(pieces[0])
            bodies.extend(f"{label} | {p}" if label and not p.startswith(label) else p for p in pieces[1:])
            continue
        candidate = "\n".join([*group, row])
        if group and (len(candidate) > CHUNK_SIZE or count_tokens(render(candidate)) > MAX_CHUNK_TOKENS):
            flush()
        group.append(row)
    flush()
    return bodies


def _prose_bodies(section: Section, header: str) -> list[str]:
    render = lambda body: f"{header}\n{body}"  # noqa: E731
    return [p for piece in _splitter(CHUNK_SIZE).split_text(section.text) for p in split_to_fit(piece, render)]


def chunk_document(doc: Document, dropped: list[dict] | None = None) -> list[Chunk]:
    """Chunks for one document; low-content pieces are appended to `dropped` if given."""
    src = doc.source
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for section in doc.sections:
        header = contextual_header(doc, section)
        if section.kind == "faq":
            bodies = _faq_bodies(section, header)
        elif section.kind == "table":
            bodies = _table_bodies(section, header)
        else:
            bodies = _prose_bodies(section, header)
        for body in bodies:
            body = body.strip()
            if len(body) < MIN_CHUNK_BODY_CHARS or body in seen or is_garbled_block(body):
                continue
            seen.add(body)
            reason = low_content_reason(body)
            if reason is not None:
                if dropped is not None:
                    dropped.append({"source_id": src.source_id, "section": section.heading,
                                    "page": section.page, "reason": reason, "text": body})
                continue
            text = f"{header}\n{body}"
            if count_tokens(text) > MAX_CHUNK_TOKENS:  # never expected; split_to_fit guarantees it
                raise ValueError(f"{src.source_id}: chunk over {MAX_CHUNK_TOKENS} tokens")
            chunks.append(
                Chunk(
                    chunk_id=f"{src.source_id}::{len(chunks):04d}",
                    text=text,
                    source_id=src.source_id,
                    url=str(src.url),
                    title=src.title,
                    source_type=src.source_type,
                    scheme_name=section.scheme_name or src.scheme_name,
                    publisher=src.publisher,
                    section=section.heading,
                    page=section.page,
                    fetched_at=doc.fetched_at.isoformat(),
                )
            )
    return chunks


def write_chunks(chunks: list[Chunk]) -> None:
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CHUNKS_PATH.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(c.model_dump_json() + "\n")
    tmp.replace(CHUNKS_PATH)


def load_chunks() -> list[Chunk]:
    with CHUNKS_PATH.open(encoding="utf-8") as fh:
        return [Chunk.model_validate(json.loads(line)) for line in fh if line.strip()]


def write_dropped(dropped: list[dict], only: str | None = None) -> None:
    """data/dropped_chunks.jsonl: every low-content piece with its reason, for review."""
    if only is not None and DROPPED_CHUNKS_PATH.exists():
        with DROPPED_CHUNKS_PATH.open(encoding="utf-8") as fh:
            kept = [d for d in (json.loads(line) for line in fh if line.strip()) if d["source_id"] != only]
        dropped = kept + dropped
    DROPPED_CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DROPPED_CHUNKS_PATH.open("w", encoding="utf-8") as fh:
        for d in dropped:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")


def run(only: str | None = None) -> list[Chunk]:
    """Chunk all processed documents (or one, keeping the others' existing chunks)."""
    chunks: list[Chunk] = []
    dropped: list[dict] = []
    for src in load_sources():
        if only is not None and src.source_id != only:
            continue
        if not processed_path(src.source_id).exists():
            logger.warning("%s: no processed document; skipped", src.source_id)
            continue
        chunks.extend(chunk_document(load_document(src.source_id), dropped))
    if only is not None and CHUNKS_PATH.exists():
        chunks = [c for c in load_chunks() if c.source_id != only] + chunks
    write_chunks(chunks)
    write_dropped(dropped, only)
    logger.info("low-content filter dropped %d pieces → %s", len(dropped), DROPPED_CHUNKS_PATH)
    return chunks


def print_stats(chunks: list[Chunk]) -> None:
    by_source: dict[str, list[int]] = {}
    for c in chunks:
        by_source.setdefault(c.source_id, []).append(count_tokens(c.text))
    print(f"{'source_id':24} {'chunks':>6} {'min':>5} {'avg':>6} {'max':>5}")
    for sid, toks in by_source.items():
        print(f"{sid:24} {len(toks):>6} {min(toks):>5} {statistics.mean(toks):>6.1f} {max(toks):>5}")
    allt = [t for toks in by_source.values() for t in toks]
    print(
        f"\n{'TOTAL':24} {len(allt):>6} {min(allt):>5} {statistics.mean(allt):>6.1f} {max(allt):>5}"
        f"   (limit {MAX_CHUNK_TOKENS} tokens) → {CHUNKS_PATH}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingestion stage 3: processed docs → data/chunks.jsonl")
    parser.add_argument("--only", metavar="SOURCE_ID", help="re-chunk a single source")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    print_stats(run(only=args.only))
    return 0


if __name__ == "__main__":
    sys.exit(main())
