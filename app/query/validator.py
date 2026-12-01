"""Query E: Validator. Deterministic checks on the generator output (architecture §6.6, §6.8, D6, D20).

`check(result, chunks, question)` returns a `ValidationOutcome`:

| status      | when |
|-------------|------|
| not_found   | found is false or the answer is empty |
| retry       | source_id not among the retrieved chunks; a number in the answer isn't in the cited
|               source's chunks / title / the question (ungrounded); a Direct/Regular figure is
|               attached to the wrong plan; a factsheet NAV / TER / AUM answer has no month + year
|               (`reason="date_missing"`, a soft check: the pipeline keeps the answer if the retry
|               still lacks it); the answer is a fragment (< MIN_ANSWER_WORDS words) or a
|               copied "<Label>: <value>" (`reason="fragment"`) |
| advice      | advice / recommendation phrasing |
| performance | return / growth claims |
| ok          | otherwise; the answer is truncated to MAX_SENTENCES sentences |

Number normalization: ₹ / Rs. / INR, thousands separators (Indian and Western), trailing
".0", "%", and number words before a unit ("three years" = "3 years"). Sentence splitting
never breaks on "Rs.", "No.", "e.g.", "i.e.", "Mr.", "Ms.", "Dr.", "vs." or decimals.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Literal, Sequence

from pydantic import BaseModel

from app.models import GenerationResult, RetrievedChunk
from config.settings import FACTSHEET_SOURCE_ID, MAX_SENTENCES, MIN_ANSWER_WORDS

Status = Literal["ok", "retry", "not_found", "advice", "performance"]


class ValidationOutcome(BaseModel):
    status: Status
    answer: str = ""
    reason: str | None = None


# ── Sentences ────────────────────────────────────────────────────────────────

_ABBREVIATIONS = ("rs", "no", "nos", "e.g", "i.e", "mr", "ms", "mrs", "dr", "vs", "approx", "viz", "sr", "st", "inc", "ltd", "pvt")
_ABBR_RE = re.compile(
    r"\b(" + "|".join(re.escape(a) for a in sorted(_ABBREVIATIONS, key=len, reverse=True)) + r")\.",
    re.IGNORECASE,
)
_DOT = "․"  # placeholder for a protected "."
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[₹A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    """Split on . ! ? followed by whitespace, except after known abbreviations (decimals have no space)."""
    protected = _ABBR_RE.sub(lambda m: m.group(1) + _DOT, text.strip())
    parts = [p.strip() for p in _SENTENCE_END_RE.split(protected) if p.strip()]
    return [p.replace(_DOT, ".") for p in parts]


def truncate_sentences(text: str, max_sentences: int = MAX_SENTENCES) -> str:
    sentences = split_sentences(text)
    return text.strip() if len(sentences) <= max_sentences else " ".join(sentences[:max_sentences])


# ── Numbers ──────────────────────────────────────────────────────────────────

_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "ninety": 90, "hundred": 100,
}
_UNITS = r"years?|months?|days?|weeks?|business days?|working days?|percent|plans?|options?|schemes?|categories|levels?|times?|installments?|instalments?"
_WORD_NUMBER_RE = re.compile(
    r"\b(" + "|".join(_NUMBER_WORDS) + r")(?=[\s-]+(?:" + _UNITS + r")\b)", re.IGNORECASE
)
_CURRENCY_RE = re.compile(r"₹|\bRs\.?|\bINR\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _canonical(raw: str) -> str | None:
    digits = raw.replace(",", "").rstrip(".")
    try:
        value = Decimal(digits)
    except InvalidOperation:
        return None
    text = format(value.normalize(), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


# ── Dates ────────────────────────────────────────────────────────────────────

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
    "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9,
    "oct": 10, "nov": 11, "dec": 12,
}
_MONTH = r"(?P<{g}>" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_DAY = r"(?P<{g}>\d{{1,2}})(?:st|nd|rd|th)?"
_DATE_RE = re.compile(
    r"\b(?:"
    + _MONTH.format(g="m1") + r"[\s-]+" + _DAY.format(g="d1") + r",?[\s-]+(?P<y1>\d{4})"  # October 30, 2026
    + r"|" + _DAY.format(g="d2") + r"[\s-]+" + _MONTH.format(g="m2") + r",?[\s-]+(?P<y2>\d{4})"  # 30 Oct 2026
    + r"|(?P<d3>\d{1,2})/(?P<m3>\d{1,2})/(?P<y3>\d{4})"  # 30/10/2026 (day first, as in the factsheet)
    + r")\b",
    re.IGNORECASE,
)


def _date_key(m: re.Match[str]) -> str | None:
    """ISO 'YYYY-MM-DD' for a _DATE_RE match, or None if it isn't a real date."""
    if m.group("y1"):
        day, month, year = m.group("d1"), _MONTHS[m.group("m1").lower()], m.group("y1")
    elif m.group("y2"):
        day, month, year = m.group("d2"), _MONTHS[m.group("m2").lower()], m.group("y2")
    else:
        day, month, year = m.group("d3"), int(m.group("m3")), m.group("y3")
    try:
        return date(int(year), int(month), int(day)).isoformat()
    except ValueError:
        return None


def _placeholder(i: int) -> str:
    """Digit-free placeholder for the i-th date: "\x00a\x00", …, "\x00ba\x00"."""
    letters = ""
    while True:
        i, r = divmod(i, 26)
        letters = chr(ord("a") + r) + letters
        if i == 0:
            return f"\x00{letters}\x00"


_PLACEHOLDER_RE = re.compile(r"\x00([a-z]+)\x00")


def _split_dates(text: str) -> tuple[str, list[str]]:
    """(text with every date replaced by a digit-free placeholder, the ISO dates in order)."""
    dates: list[str] = []

    def repl(m: re.Match[str]) -> str:
        key = _date_key(m)
        if key is None:
            return m.group(0)
        dates.append(key)
        return _placeholder(len(dates) - 1)

    return _DATE_RE.sub(repl, text), dates


def _restore_dates(text: str, dates: list[str]) -> str:
    def index(letters: str) -> int:
        n = 0
        for ch in letters:
            n = n * 26 + ord(ch) - ord("a")
        return n

    return _PLACEHOLDER_RE.sub(lambda m: dates[index(m.group(1))], text)


def extract_numbers(text: str) -> set[str]:
    """Canonical numbers in `text`: '₹1,000' / 'Rs. 1000' → '1000', '2.00%' → '2', 'three years' → '3'.
    A date counts as one item, its ISO form ('Oct 30, 2026' and '30 October 2026' → '2026-10-30'),
    so a date in an answer is grounded only by the same date in the source, in any format."""
    text, dates = _split_dates(text)
    text = _WORD_NUMBER_RE.sub(lambda m: str(_NUMBER_WORDS[m.group(1).lower()]), text)
    text = _CURRENCY_RE.sub(" ", text)
    return {c for m in _NUMBER_RE.finditer(text) if (c := _canonical(m.group(0))) is not None} | set(dates)


_QUOTE_CHARS = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def normalize_text(text: str) -> str:
    """Text with the same number normalization as `extract_numbers`, for substring checks
    (eval key facts): lowercase, dates → ISO ('30 Oct 2026' → '2026-10-30'), number words before
    a unit → digits, currency markers dropped, every number canonical ('₹ 1,000' → '1000',
    '2.00 %' → '2%'), straight quotes/dashes, whitespace collapsed."""
    text, dates = _split_dates(text)
    text = _WORD_NUMBER_RE.sub(lambda m: str(_NUMBER_WORDS[m.group(1).lower()]), text)
    text = _CURRENCY_RE.sub(" ", text)
    text = _NUMBER_RE.sub(lambda m: _canonical(m.group(0)) or m.group(0), text)
    text = re.sub(r"\s+%", "%", text.translate(_QUOTE_CHARS))
    return " ".join(_restore_dates(text, dates).lower().split())


def ungrounded_numbers(answer: str, allowed_text: str) -> set[str]:
    return extract_numbers(answer) - extract_numbers(allowed_text)


# ── Plans ────────────────────────────────────────────────────────────────────

_PLAN_RE = re.compile(r"\b(direct|regular)\b", re.IGNORECASE)


def plan_mismatches(answer: str, cited_texts: Sequence[str]) -> set[str]:
    """Numbers the answer attaches to one plan (Direct/Regular) while every source line holding
    that number names only the other plan. Numbers between two different plan mentions are
    ambiguous and skipped."""
    lines = [line.lower() for t in cited_texts for line in t.splitlines()]
    plans = [(m.start(), m.end(), m.group(1).lower()) for m in _PLAN_RE.finditer(answer)]
    if not plans:
        return set()
    bad: set[str] = set()
    text = _CURRENCY_RE.sub(lambda m: " " * len(m.group(0)), answer)
    for m in _NUMBER_RE.finditer(text):
        num = _canonical(m.group(0))
        if num is None:
            continue
        before = [p for p in plans if p[1] <= m.start()]
        after = [p for p in plans if p[0] >= m.end()]
        prev_plan = before[-1][2] if before else None
        next_plan = after[0][2] if after else None
        if prev_plan and next_plan and prev_plan != next_plan:
            continue  # ambiguous
        plan = prev_plan or next_plan
        source_lines = [ln for ln in lines if num in extract_numbers(ln) and _PLAN_RE.search(ln)]
        if source_lines and not any(re.search(rf"\b{plan}\b", ln) for ln in source_lines):
            bad.add(num)
    return bad


# ── Advice / performance / dates ─────────────────────────────────────────────

ADVICE_RE = re.compile(
    r"\b(?:we|i) (?:would )?(?:recommend|suggest|advise)\b|\byou should (?:invest|buy|sell|consider|choose|"
    r"go for|switch|hold|redeem|stay|exit|pick|start|stop)\b|\bbetter fund\b|\bgood investment\b|"
    r"\bbest (?:fund|scheme|option|choice)\b|\b(?:is|are) a (?:good|great|wise|smart|safe) "
    r"(?:choice|option|fund|investment|bet)\b|\bworth investing\b|\b(?:ideal|suitable|right) for you\b|"
    r"\bi think you\b|\bmy (?:advice|recommendation)\b",
    re.IGNORECASE,
)
PERFORMANCE_RE = re.compile(
    r"\breturned\b|\breturns? of \d|\bcagr\b|\bxirr\b|\bgrew by\b|\bhas grown\b|\boutperform|"
    r"\bunderperform|\bannuali[sz]ed returns?\b|\d(?:\.\d+)?\s*%\s*(?:returns?|gains?|growth)\b|"
    r"\bbeat(?:en|s)? (?:the|its) benchmark\b|\b(?:would|will) grow\b|\bgrown to\b",
    re.IGNORECASE,
)
_DATED_TOPIC_RE = re.compile(r"\bnav\b|net asset value|expense ratio|\bter\b|\baum\b|assets under management", re.IGNORECASE)
_MONTH_YEAR_RE = re.compile(
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+(?:\d{1,2},?\s+)?\d{4}\b",
    re.IGNORECASE,
)


def needs_date(answer: str, question: str, source_id: str) -> bool:
    """A factsheet NAV / TER / AUM answer with a figure but no "Month YYYY"."""
    return (
        source_id == FACTSHEET_SOURCE_ID
        and bool(_DATED_TOPIC_RE.search(question) or _DATED_TOPIC_RE.search(answer))
        and bool(extract_numbers(answer))
        and not _MONTH_YEAR_RE.search(answer)
    )


# ── Fragments / copied labels ────────────────────────────────────────────────

_LABEL_PART_RE = re.compile(r"^\s*([A-Za-z][^:]{0,40}?)\s*:\s*(\S.*?)\s*$", re.DOTALL)
_LABEL_VERB_RE = re.compile(
    r"\b(?:is|are|was|were|be|has|have|had|applies|apply|charged|can|will|would|must|should|means)\b",
    re.IGNORECASE,
)


def is_label_answer(answer: str) -> bool:
    """'<Label>: <value>' (or several joined by ';'), e.g. 'Exit Load: Nil' or
    'Regular Plan: 1.05%; Direct Plan: 0.53%'. A label containing a verb ('The exit load is as
    follows: …') is a sentence, not a copied label."""
    parts = [p for p in answer.strip().rstrip(".").split(";") if p.strip()]
    if not parts:
        return False
    for part in parts:
        m = _LABEL_PART_RE.match(part)
        if not m or _LABEL_VERB_RE.search(m.group(1)):
            return False
    return True


def is_fragment(answer: str) -> bool:
    """Fewer than MIN_ANSWER_WORDS words, or a copied '<Label>: <value>'."""
    return len(answer.split()) < MIN_ANSWER_WORDS or is_label_answer(answer)


# ── Check ────────────────────────────────────────────────────────────────────


def check(result: GenerationResult, chunks: Sequence[RetrievedChunk], question: str = "") -> ValidationOutcome:
    answer = (result.answer or "").strip()
    if not result.found or not answer:
        return ValidationOutcome(status="not_found", reason="not_found")
    cited = [rc.chunk for rc in chunks if rc.chunk.source_id == result.source_id]
    if not result.source_id or not cited:
        return ValidationOutcome(status="retry", answer=answer, reason="invalid_source_id")
    if ADVICE_RE.search(answer):
        return ValidationOutcome(status="advice", answer=answer, reason="advice_phrase")
    if PERFORMANCE_RE.search(answer):
        return ValidationOutcome(status="performance", answer=answer, reason="performance_claim")
    allowed = "\n".join([*(c.text for c in cited), cited[0].title, question])
    if ungrounded_numbers(answer, allowed):
        return ValidationOutcome(status="retry", answer=answer, reason="ungrounded_number")
    if plan_mismatches(answer, [c.text for c in cited]):
        return ValidationOutcome(status="retry", answer=answer, reason="plan_mismatch")
    if is_fragment(answer):
        return ValidationOutcome(status="retry", answer=answer, reason="fragment")
    answer = truncate_sentences(answer)
    if needs_date(answer, question, result.source_id):
        return ValidationOutcome(status="retry", answer=answer, reason="date_missing")
    return ValidationOutcome(status="ok", answer=answer)
