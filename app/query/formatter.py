"""Query F: Formatter (architecture §6.7).

- `render(answer, source_id, chunks)`: the final `BotResponse(kind="answer")`. The URL comes
  from the registry (`get_source(source_id).url`), never from the LLM; `last_updated` is the
  cited chunk's `fetched_at` formatted as "22 Nov 2026". An answer citing ppfas_factsheet says
  "base expense ratio" for "expense ratio" in sentences that state a percentage
  (`label_base_expense_ratio`, the factsheet's label); concept sentences stay unchanged.
- `render_template(name, source_id, fetched_at)`: refusals / not_found / PII / small talk /
  errors, each with its one link and, when the source's download date is known, `last_updated`.
- `to_markdown(response)`: the text the UI and CLI show (answer, Source link, Last updated line).
"""

from __future__ import annotations

import re
from datetime import date
from typing import Callable, Sequence
from urllib.parse import urlparse

from app.ingestion.registry import get_source
from app.models import BotResponse, RetrievedChunk
from app.templates import TEMPLATE_SOURCE_IDS, template_response
from config.settings import DATE_DISPLAY_FORMAT, FACTSHEET_SOURCE_ID


def format_date(iso: str | None) -> str | None:
    if not iso:
        return None
    try:
        return date.fromisoformat(iso[:10]).strftime(DATE_DISPLAY_FORMAT)
    except ValueError:
        return None


# "expense ratio(s)", optionally "total …" and a trailing "(TER)", not already "base expense ratio".
_EXPENSE_RATIO_RE = re.compile(
    r"(?<![\w-])(?<!base )(?:(total) )?(expense ratio(?:s)?)(?: \(TER\))?(?![\w-])", re.IGNORECASE
)

# A percentage figure such as "1.05%" or "0.5 %"; only sentences with one state a factsheet value.
_PERCENT_RE = re.compile(r"\d(?:[\d,]*\d)?(?:\.\d+)?\s?%")
# Sentence boundary (keeps the whitespace so the text is rebuilt exactly); "1.05" has no space.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])(\s+)")


def label_base_expense_ratio(answer: str, source_id: str) -> str:
    """An expense ratio cited from ppfas_factsheet is the factsheet's "Base Expense Ratio": relabel
    "expense ratio" / "total expense ratio (TER)" as "base expense ratio", keeping the first
    letter's case, but only in sentences that contain a percentage figure (a concept sentence like
    "An expense ratio is the annual fee …" stays unchanged). Idempotent (an existing "base expense
    ratio" is left alone). Other sources unchanged."""
    if source_id != FACTSHEET_SOURCE_ID:
        return answer

    def repl(m: re.Match[str]) -> str:
        core = m.group(2)
        if core.istitle():  # "Total Expense Ratio" → "Base Expense Ratio"
            return "Base " + core
        first = m.group(1) or core
        return ("B" if first[0].isupper() else "b") + "ase " + core.lower()

    parts = _SENTENCE_SPLIT_RE.split(answer)  # sentences at even indexes, whitespace at odd
    return "".join(
        _EXPENSE_RATIO_RE.sub(repl, part) if i % 2 == 0 and _PERCENT_RE.search(part) else part
        for i, part in enumerate(parts)
    )


def render(answer: str, source_id: str, chunks: Sequence[RetrievedChunk]) -> BotResponse:
    cited = next(rc.chunk for rc in chunks if rc.chunk.source_id == source_id)
    return BotResponse(
        kind="answer",
        text=label_base_expense_ratio(answer, source_id),
        source_url=str(get_source(source_id).url),
        last_updated=format_date(cited.fetched_at),
    )


def render_template(
    name: str,
    source_id: str | None = None,
    fetched_at: Callable[[str], str | None] | None = None,
) -> BotResponse:
    """Template response; `fetched_at(source_id)` gives the source's ISO download date."""
    sid = source_id or TEMPLATE_SOURCE_IDS[name]
    last = None
    if fetched_at is not None:
        try:
            last = format_date(fetched_at(sid))
        except Exception:  # a missing date never breaks a refusal
            last = None
    return template_response(name, source_id=sid, last_updated=last)


def link_label(url: str) -> str:
    """Short "domain/path" label for a link."""
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")
    label = parsed.netloc + path
    return label if len(label) <= 70 else label[:67] + "…"


def to_markdown(response: BotResponse) -> str:
    lines = [response.text]
    if response.source_url:
        lines.append(f"Source: [{link_label(response.source_url)}]({response.source_url})")
    if response.last_updated:
        lines.append(f"Last updated from sources: {response.last_updated}")
    return "  \n".join(lines)
