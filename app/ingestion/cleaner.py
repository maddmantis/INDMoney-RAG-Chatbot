"""Stage 2: Cleaner. Turns raw HTML/PDF bytes into a structured `Document` (architecture §5.3).

Output: data/processed/{source_id}.json (a serialized `Document`).

- HTML: the <main> container is detached first (some PPFAS pages have an unclosed <nav>
  that swallows <main>), then navigation, sidebars, buttons and comments are removed.
  Headings (h1-h6) start sections; scheme-page fact lists (label/value `.list-group-item`)
  and Bootstrap accordions become one section each; bold or heading questions ending in
  "?" become FAQ sections; tables become `kind="table"` sections.
- PDF: per page, tables are extracted as `kind="table"` sections and the remaining text
  (with table areas cut out) becomes prose sections split on heuristic headings.
  Repeated header/footer lines, page numbers, mojibake (e.g. the Hindi letterhead of
  SEBI circulars) and rotated/garbled text are dropped.
- Factsheet: each page is split into its columns before extracting text, and every
  section is tagged with the page's scheme; pages for out-of-scope schemes are dropped.
- CHF FAQ PDF: split into Q&A sections on question lines.

Run alone: `python -m app.ingestion.cleaner [--only SOURCE_ID]`.
"""

from __future__ import annotations

import argparse
import collections
import logging
import re
import sys
from datetime import date
from pathlib import Path

import pdfplumber
from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from app.ingestion.loader import load_manifest, raw_path
from app.ingestion.registry import load_sources
from app.models import Document, Section, SourceConfig
from config.settings import (
    BOLD_QUESTION_MAX_CHARS,
    FACTSHEET_COLUMN_PROBE_WIDTH,
    FACTSHEET_TITLE_LINES,
    HEADING_MIN_CAPITALIZED_FRACTION,
    CHF_FAQ_SOURCE_ID,
    FACTSHEET_GUTTER_MAX_STRADDLE_FRACTION,
    FACTSHEET_GUTTER_MIN_COLUMN_WORDS,
    FACTSHEET_GUTTER_RANGES,
    FACTSHEET_SOURCE_ID,
    GARBLED_MIN_TOKENS,
    GARBLED_NON_ASCII_FRACTION,
    GARBLED_SHORT_TOKEN_FRACTION,
    HEADING_MAX_CHARS,
    HEADING_MAX_WORDS,
    IN_SCOPE_SCHEMES,
    MIN_SECTION_CHARS,
    OTHER_PPFAS_SCHEMES,
    PROCESSED_DIR,
    REPEATED_LINE_MIN_PAGES,
    REPEATED_LINE_PAGE_FRACTION,
)

logger = logging.getLogger(__name__)

# pdfminer is very chatty about malformed PDF objects; those warnings are harmless here.
logging.getLogger("pdfminer").setLevel(logging.ERROR)

# ── Shared text helpers ──────────────────────────────────────────────────────

_WS_RE = re.compile(r"[ \t    ]+")
_ZERO_WIDTH_RE = re.compile(r"[​‌‍﻿]")
_ALLOWED_NON_ASCII = set("’‘“”–—•₹…€£°×·©®™½¼¾")
# "ff" ligatures that pdfplumber drops in some PDFs ("di er" -> "differ").
_FF_WORDS = (
    "differ", "differs", "different", "difference", "differences", "differently",
    "offer", "offers", "offered", "offering", "effect", "effective", "effectively",
    "efficient", "efficiency", "affect", "affects", "afford", "suffer", "staff", "tariff",
)
# The lost ligature extracts as a space or a NUL character depending on the PDF.
_FF_FIXES = [(re.compile(r"\b" + w.replace("ff", "[ \x00]") + r"\b"), w) for w in _FF_WORDS]


def normalize_ws(text: str) -> str:
    text = _ZERO_WIDTH_RE.sub("", text)
    return _WS_RE.sub(" ", text).strip()


def is_garbled(line: str) -> bool:
    """Mojibake (mostly non-ASCII letters) or rotated text split into 1-2 char tokens."""
    chars = [c for c in line if not c.isspace()]
    if not chars:
        return False
    odd = sum(1 for c in chars if ord(c) > 127 and c not in _ALLOWED_NON_ASCII)
    if odd / len(chars) > GARBLED_NON_ASCII_FRACTION:
        return True
    tokens = line.split()
    if len(tokens) >= GARBLED_MIN_TOKENS:
        short = sum(1 for t in tokens if len(t) <= 2)
        if short / len(tokens) >= GARBLED_SHORT_TOKEN_FRACTION:
            return True
    # Short rotated fragments ("A Th a", "T n o i r"): several tokens, all 1-2 letters.
    if len(tokens) >= 3 and all(len(t) <= 2 and t.isalpha() for t in tokens):
        return True
    return False


def is_garbled_block(text: str) -> bool:
    """A whole section made of rotated text spread over many short lines."""
    tokens = text.split()
    if len(tokens) < GARBLED_MIN_TOKENS:
        return False
    short = sum(1 for t in tokens if len(t) <= 2 and not t.rstrip(".)").isdigit())
    return short / len(tokens) >= GARBLED_SHORT_TOKEN_FRACTION


def fix_pdf_text(line: str) -> str:
    for pattern, word in _FF_FIXES:
        line = pattern.sub(word, line)
    line = line.replace("\x00", "")
    # The rupee glyph extracts as a backtick in PPFAS PDFs ("` 1,000").
    return re.sub(r"`\s?(?=\d)", "₹ ", line)


def looks_like_heading(line: str) -> bool:
    """Short Title Case / ALL CAPS line without sentence punctuation or figures."""
    if len(line) > HEADING_MAX_CHARS or line.endswith((".", ",", ";")):
        return False
    words = line.split()
    if not 1 <= len(words) <= HEADING_MAX_WORDS:
        return False
    if re.search(r"\d", line) or not re.search(r"[A-Za-z]{3}", line):
        return False
    if line[0] in "•-–*(":
        return False
    if line.isupper():
        return True
    long_words = [w for w in words if len(re.sub(r"\W", "", w)) > 3]
    if not long_words:
        return words[0][:1].isupper() and len(words) <= 3
    capitalized = sum(1 for w in long_words if w[:1].isupper())
    return words[0][:1].isupper() and capitalized / len(long_words) >= HEADING_MIN_CAPITALIZED_FRACTION


def join_lines(lines: list[str]) -> str:
    """Join soft line breaks and fix hyphenation inside a block of PDF lines."""
    out: list[str] = []
    for line in lines:
        if not out:
            out.append(line)
            continue
        prev = out[-1]
        starts_lower = line[:1].islower()
        if prev.endswith("-") and starts_lower and "http" not in prev:
            out[-1] = prev[:-1] + line
        elif (starts_lower or line[:1] in "(") and not prev.endswith((".", "?", "!", ":", ";")):
            out[-1] = prev + " " + line
        else:
            out.append(line)
    return "\n".join(out)


def finalize(sections: list[Section]) -> list[Section]:
    """Drop empty/short sections and exact duplicates (e.g. mobile + desktop copies)."""
    seen: set[tuple] = set()
    result: list[Section] = []
    for s in sections:
        text = s.text.strip()
        body_len = len(text) + (len(s.heading or "") if s.kind == "faq" else 0)
        if not text or body_len < MIN_SECTION_CHARS or is_garbled_block(text):
            continue
        key = (s.heading, text, s.kind, s.scheme_name)
        if key in seen:
            continue
        seen.add(key)
        result.append(s.model_copy(update={"text": text}))
    return result


# ── HTML ─────────────────────────────────────────────────────────────────────

_REMOVE_TAGS = [
    "script", "style", "noscript", "iframe", "svg", "nav", "header", "footer", "form",
    "template", "select", "img", "link", "meta",
]  # <button> is kept: MUI accordions put the question text inside one ("Buy" buttons match ^btn$)
_NOISE_RE = re.compile(
    r"cookie|banner|menu|breadcrumb|social|share|subscribe|sidebar-header|sidebarlinks|"
    r"shc-sidebar|^btn$",
    re.I,
)
_BLOCK_TAGS = {
    "p", "div", "li", "ul", "ol", "section", "article", "tr", "dd", "dt", "center",
    "blockquote", "summary", "details", "table", "h1", "h2", "h3", "h4", "h5", "h6",
}
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_MARK = "\x01"


def _text(el: Tag) -> str:
    return normalize_ws(el.get_text(" ", strip=True))


def _block_text(el: Tag) -> str:
    """Text of an element with line breaks at <br> and block boundaries."""
    for br in el.find_all("br"):
        br.replace_with("\n")
    for child in el.find_all(_BLOCK_TAGS):
        child.append("\n")
    lines = [normalize_ws(x) for x in el.get_text("").split("\n")]
    return "\n".join(x for x in lines if x)


def _pick_main(soup: BeautifulSoup) -> Tag:
    for selector in ("main", "article", "#content"):
        el = soup.select_one(selector)
        if el is not None and len(_text(el)) > 0:
            return el
    candidates = soup.find_all(["div", "section"]) or [soup.body or soup]
    return max(candidates, key=lambda e: len(_text(e)))


def _is_noise(el: Tag) -> bool:
    attrs = " ".join(el.get("class") or []) + " " + (el.get("id") or "")
    return any(_NOISE_RE.search(tok) for tok in attrs.split())


def _table_rows(table: Tag) -> list[str]:
    rows = table.find_all("tr")
    header: list[str] = []
    out: list[str] = []
    for i, tr in enumerate(rows):
        cells = [_text(c) for c in tr.find_all(["th", "td"])]
        if not any(cells):
            continue
        if i == 0 and tr.find("th") is not None and not tr.find("td"):
            header = cells
            continue
        if header and len(header) == len(cells):
            out.append(" | ".join(f"{h}: {v}" if h else v for h, v in zip(header, cells) if v))
        else:
            out.append(" | ".join(c for c in cells if c))
    return out


def clean_html(src: SourceConfig, path: Path) -> list[Section]:
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
        c.extract()
    main = _pick_main(soup).extract()  # detach before removing nav/header (malformed pages)
    for tag in main.find_all(_REMOVE_TAGS):
        tag.decompose()
    for el in [e for e in main.find_all(True) if _is_noise(e)]:
        if not el.decomposed:
            el.decompose()

    sections: list[Section] = []

    # Scheme-page fact lists: <span class="list-group-item"><strong>Label</strong> … value
    for item in main.select(".list-group-item"):
        label_el = item.find(["strong", "b"])
        if label_el is None:
            continue
        label = _text(label_el).rstrip("*: ").strip()
        label_el.decompose()
        value = _block_text(item)
        if label and value:
            sections.append(Section(heading=label, text=value, page=None, kind="prose"))
        item.decompose()

    # Bootstrap accordions (.card-header question + .collapse/.card-body answer)
    for card in main.select(".card"):
        head, body = card.select_one(".card-header"), card.select_one(".card-body")
        if head is None or body is None:
            continue
        sections.append(
            Section(heading=_text(head), text=_block_text(body), page=None, kind="faq")
        )
        card.decompose()

    # <details>/<summary> and <dt>/<dd> FAQs
    for det in main.find_all("details"):
        summ = det.find("summary")
        if summ is not None:
            q = _text(summ)
            summ.decompose()
            sections.append(Section(heading=q, text=_block_text(det), page=None, kind="faq"))
            det.decompose()
    for dt in main.find_all("dt"):
        dd = dt.find_next_sibling("dd")
        if dd is not None:
            sections.append(Section(heading=_text(dt), text=_block_text(dd), page=None, kind="faq"))
            dd.decompose()
        dt.decompose()

    # Replace tables, headings and bold questions with line markers, then walk the text.
    tables: list[list[str]] = []
    for table in main.find_all("table"):
        if table.find_parent("table") is not None:
            continue
        tables.append(_table_rows(table))
        table.replace_with(NavigableString(f"\n{_MARK}T{len(tables) - 1}{_MARK}\n"))
    for h in main.find_all(_HEADING_TAGS):
        text = _text(h)
        h.replace_with(NavigableString(f"\n{_MARK}H{text}{_MARK}\n" if text else "\n"))
    for b in main.find_all(["b", "strong"]):
        text = _text(b)
        if text.endswith("?") and len(text) <= BOLD_QUESTION_MAX_CHARS:
            b.replace_with(NavigableString(f"\n{_MARK}Q{text}{_MARK}\n"))
    body = _block_text(main)

    heading: str | None = None
    kind = "prose"
    buf: list[str] = []

    def flush() -> None:
        if buf:
            sections.append(Section(heading=heading, text="\n".join(buf), page=None, kind=kind))
        buf.clear()

    for line in body.split("\n"):
        m = re.fullmatch(rf"{_MARK}([HQT])(.*){_MARK}", line)
        if m is None:
            buf.append(line)
            continue
        tag, value = m.groups()
        flush()
        if tag == "T":
            rows = tables[int(value)]
            if rows:
                sections.append(Section(heading=heading, text="\n".join(rows), page=None, kind="table"))
            kind = "prose" if kind == "faq" else kind
        else:
            heading = value
            kind = "faq" if (tag == "Q" or value.endswith("?")) else "prose"
    flush()
    return sections


# ── PDF ──────────────────────────────────────────────────────────────────────

_PAGE_NO_RE = re.compile(r"^(page\s*)?\d{1,3}(\s*(of|/)\s*\d{1,3})?$", re.I)


def _norm_for_repeat(line: str) -> str:
    return re.sub(r"\d+", "#", line.lower()).strip()


def _repeated_lines(pages_lines: list[list[str]]) -> set[str]:
    if len(pages_lines) < REPEATED_LINE_MIN_PAGES:
        return set()
    counts: collections.Counter[str] = collections.Counter()
    for lines in pages_lines:
        counts.update({_norm_for_repeat(l) for l in lines if l})
    limit = REPEATED_LINE_PAGE_FRACTION * len(pages_lines)
    return {k for k, v in counts.items() if v > limit}


def _keep(line: str, repeated: set[str]) -> bool:
    return bool(line) and not _PAGE_NO_RE.match(line) and not is_garbled(line) and (
        _norm_for_repeat(line) not in repeated
    )


def _clean_lines(raw: str) -> list[str]:
    return [fix_pdf_text(normalize_ws(l)) for l in raw.splitlines()]


def _prose_sections(
    lines: list[str], page: int, heading: str | None, scheme: str | None = None
) -> tuple[list[Section], str | None]:
    """Split a page's lines into prose sections on heading lines. Returns (sections, last heading)."""
    sections: list[Section] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            sections.append(
                Section(heading=heading, text=join_lines(buf), page=page, kind="prose", scheme_name=scheme)
            )
        buf.clear()

    for line in lines:
        if looks_like_heading(line):
            flush()
            heading = line
        else:
            buf.append(line)
    flush()
    return sections, heading


def _render_pdf_table(rows: list[list[str | None]]) -> list[list[str]]:
    """Clean cells, drop empty/garbled rows, merge continuation rows (empty first cell)."""
    out: list[list[str]] = []
    for row in rows:
        cells = [fix_pdf_text(normalize_ws((c or "").replace("\n", " "))) for c in row]
        cells = ["" if is_garbled(c) else c for c in cells]
        if not any(cells):
            continue
        if out and not cells[0] and len(cells) == len(out[-1]):
            out[-1] = [f"{a} {b}".strip() for a, b in zip(out[-1], cells)]
            continue
        out.append(cells)
    return out


def _rows_to_text(rows: list[list[str]]) -> str:
    return "\n".join(" | ".join(c for c in r if c) for r in rows if any(r))


def _inside(obj: dict, bboxes: list[tuple[float, float, float, float]]) -> bool:
    cx = (obj["x0"] + obj["x1"]) / 2
    cy = (obj["top"] + obj["bottom"]) / 2
    return any(x0 <= cx <= x1 and top <= cy <= bottom for x0, top, x1, bottom in bboxes)


def clean_pdf_generic(pdf: pdfplumber.PDF) -> list[Section]:
    pages: list[tuple[int, list[str], list[list[list[str | None]]]]] = []
    for n, page in enumerate(pdf.pages, 1):
        tables = page.find_tables()
        bboxes = [t.bbox for t in tables]
        text_page = page.filter(lambda o: not ("x0" in o and _inside(o, bboxes))) if bboxes else page
        pages.append((n, _clean_lines(text_page.extract_text() or ""), [t.extract() for t in tables]))

    repeated = _repeated_lines([lines for _, lines, _ in pages])
    sections: list[Section] = []
    heading: str | None = None
    for n, lines, tables in pages:
        kept = [l for l in lines if _keep(l, repeated)]
        prose, heading = _prose_sections(kept, n, heading)
        sections.extend(prose)
        for raw_rows in tables:
            rows = _render_pdf_table(raw_rows)
            rows = [r for r in rows if not all(_norm_for_repeat(c) in repeated for c in r if c)]
            if not rows:
                continue
            # A table continuing from the previous page starts with an empty label cell.
            prev = sections[-1] if sections else None
            if prev is not None and prev.kind == "table" and rows and not rows[0][0]:
                cont = " ".join(c for c in rows[0] if c)
                prev_lines = prev.text.split("\n")
                prev_lines[-1] = f"{prev_lines[-1]} {cont}"
                sections[-1] = prev.model_copy(update={"text": "\n".join(prev_lines)})
                rows = rows[1:]
            text = _rows_to_text(rows)
            if text:
                sections.append(Section(heading=heading, text=text, page=n, kind="table"))
    return sections


# ── Factsheet (multi-column, multi-scheme) ───────────────────────────────────

_ALL_SCHEMES = IN_SCOPE_SCHEMES + OTHER_PPFAS_SCHEMES


_UNRESOLVED = "?"


def _page_scheme(text: str) -> str | None:
    """The scheme a factsheet page belongs to.

    Only scheme pages (they contain "Type of Scheme") belong to a scheme; other pages
    (cover, performance of other funds, about, contacts) are general (None). A scheme page
    whose title is unreadable (rotated text) returns _UNRESOLVED and is resolved by its
    neighbours in `_resolve_schemes`.
    """
    if "Type of Scheme" not in text and "Base Expense Ratio" not in text:
        return None
    head = " ".join(text.splitlines()[:FACTSHEET_TITLE_LINES])
    in_title = sorted((head.find(s), s) for s in _ALL_SCHEMES if s in head)
    if in_title:
        return in_title[0][1]
    counts = {s: text.count(s) for s in _ALL_SCHEMES}
    best = max(counts, key=counts.get)
    return best if counts[best] else _UNRESOLVED


def _resolve_schemes(schemes: list[str | None]) -> list[str | None]:
    """A scheme's summary page precedes its continuation pages: take the next page's scheme."""
    out = list(schemes)
    for i, s in enumerate(out):
        if s == _UNRESOLVED:
            nxt = next((x for x in out[i + 1 :] if x not in (None, _UNRESOLVED)), None)
            prv = next((x for x in reversed(out[:i]) if x not in (None, _UNRESOLVED)), None)
            out[i] = nxt or prv
            logger.info("factsheet: page %d title unreadable; assigned %s", i + 1, out[i])
    return out


def _column_bounds(page: pdfplumber.page.Page) -> list[tuple[float, float]]:
    """Split points where the fewest words cross, within the expected gutter ranges."""
    words = page.extract_words()
    cuts: list[float] = []
    for lo, hi in FACTSHEET_GUTTER_RANGES:
        best_x, best_cross = None, None
        x = lo
        while x <= hi:
            cross = sum(1 for w in words if w["x0"] < x - 1 and w["x1"] > x + 1)
            if best_cross is None or cross < best_cross:
                best_x, best_cross = x, cross
            x += 1.0
        if best_x is None or not words:
            continue
        right = sum(1 for w in words if best_x <= w["x0"] <= best_x + FACTSHEET_COLUMN_PROBE_WIDTH)
        if (best_cross or 0) <= FACTSHEET_GUTTER_MAX_STRADDLE_FRACTION * len(words) and (
            right >= FACTSHEET_GUTTER_MIN_COLUMN_WORDS
        ):
            cuts.append(best_x)
    edges = [0.0, *cuts, float(page.width) + 1]
    return list(zip(edges[:-1], edges[1:]))


# Each scheme page has a "Fund Details" block (inception, benchmark, NAV, AUM) followed by
# "Fund Manager Details", ending at "Minimum Investment". The generic heading detector
# mangles it: manager name lines and their wrapped second lines look like headings, so
# consecutive "headings" overwrite each other and most names are lost, and a wrapped
# benchmark name ("… Conservative" / "Index TRI") becomes a heading. Parse it by line
# prefix instead and emit one section per fact, each with an accurate heading.
_FUND_DETAILS_START = "Fund Details"
_FUND_DETAILS_END_RE = re.compile(r"^Minimum Investment\b")
FUND_DETAIL_FIELDS: tuple[tuple[re.Pattern[str], str], ...] = (  # (line prefix, section heading)
    (re.compile(r"^Date of Inception"), "Date of Inception / Allotment"),
    (re.compile(r"^Benchmark"), "Benchmark"),
    (re.compile(r"^NAV as on"), "NAV (Net Asset Value)"),
    (re.compile(r"^A?AUM as on"), "AUM (Assets Under Management)"),
    (re.compile(r"^(?:Fund Manager Details|Name of the Fund Managers)"), "Fund Managers"),
)
_FUND_MANAGERS = "Fund Managers"
_MANAGER_NAME_RE = re.compile(r"^(?:Mr|Ms|Mrs|Dr)\.\s")
_MANAGER_DETAIL_RE = re.compile(r"^(?:Total Experience|Managing Since)\b")


def _manager_lines(lines: list[str]) -> list[str]:
    """One line per manager: "Mr. X: Title …; Total Experience: N Years; Managing Since: …"."""
    managers: list[str] = []
    for line in lines:
        if re.match(r"^(?:Fund Manager Details|Name of the Fund Managers)", line):
            continue
        if _MANAGER_NAME_RE.match(line) or not managers:
            managers.append(line)
        elif _MANAGER_DETAIL_RE.match(line):
            managers[-1] = f"{managers[-1]}; {line}"
        else:  # wrapped title ("and Director", "Manager - Equity")
            managers[-1] = f"{managers[-1]} {line}"
    return managers


def split_fund_details(lines: list[str]) -> tuple[list[str], list[tuple[str, str]], list[str]] | None:
    """(lines before, [(heading, text), …], lines after) for a column holding the
    Fund Details block, or None if the column has no such block."""
    try:
        start = next(i for i, l in enumerate(lines) if l.strip() == _FUND_DETAILS_START)
    except StopIteration:
        return None
    end = next((i for i in range(start + 1, len(lines)) if _FUND_DETAILS_END_RE.match(lines[i])), len(lines))
    fields: list[tuple[str, list[str]]] = []
    for line in lines[start + 1 : end]:
        heading = next((h for pattern, h in FUND_DETAIL_FIELDS if pattern.match(line)), None)
        if heading and not (fields and fields[-1][0] == heading):
            fields.append((heading, [line]))
        elif fields:
            fields[-1][1].append(line)  # continuation (plan NAVs, AAUM, wrapped benchmark, managers)
    facts: list[tuple[str, str]] = []
    for heading, field_lines in fields:
        if heading == _FUND_MANAGERS:
            facts.append((heading, "\n".join(_manager_lines(field_lines))))
        elif heading == "Benchmark":
            facts.append((heading, " ".join(field_lines)))  # re-join a wrapped index name
        else:
            facts.append((heading, "\n".join(field_lines)))
    return lines[:start], facts, lines[end:]


def clean_factsheet(pdf: pdfplumber.PDF) -> list[Section]:
    pages: list[tuple[int, str | None, list[list[str]]]] = []
    for n, page in enumerate(pdf.pages, 1):
        scheme = _page_scheme(page.extract_text() or "")
        bounds = _column_bounds(page)
        cuts = [b for _, b in bounds[:-1]]
        # Words crossing a gutter go whole to the column holding their centre.
        straddlers = [
            w for w in page.extract_words() if any(w["x0"] < c < w["x1"] for c in cuts)
        ]

        def col_x(o: dict, words: list[dict] = straddlers) -> float:
            for w in words:
                if (
                    w["x0"] - 0.5 <= o["x0"] and o["x1"] <= w["x1"] + 0.5
                    and w["top"] - 1 <= o["top"] and o["bottom"] <= w["bottom"] + 1
                ):
                    return (w["x0"] + w["x1"]) / 2
            return (o["x0"] + o["x1"]) / 2

        columns = []
        for x0, x1 in bounds:
            col = page.filter(lambda o, a=x0, b=x1: "x0" not in o or a <= col_x(o) < b)
            columns.append(_clean_lines(col.extract_text() or ""))
        pages.append((n, scheme, columns))
    resolved = _resolve_schemes([s for _, s, _ in pages])
    pages = [(n, resolved[i], cols) for i, (n, _, cols) in enumerate(pages)]

    repeated = _repeated_lines([[l for col in cols for l in col] for _, _, cols in pages])
    sections: list[Section] = []
    dropped: dict[str, list[int]] = collections.defaultdict(list)
    for n, scheme, columns in pages:
        if scheme is not None and scheme not in IN_SCOPE_SCHEMES:
            dropped[scheme].append(n)
            continue
        for col in columns:
            kept = [l for l in col if _keep(l, repeated)]
            split = split_fund_details(kept) if scheme is not None else None
            if split is None:
                prose, _ = _prose_sections(kept, n, None, scheme=scheme)
                sections.extend(prose)
                continue
            before, facts, after = split
            prose, _ = _prose_sections(before, n, None, scheme=scheme)
            sections.extend(prose)
            sections.extend(
                Section(heading=h, text=t, page=n, kind="prose", scheme_name=scheme) for h, t in facts
            )
            prose, _ = _prose_sections(after, n, None, scheme=scheme)
            sections.extend(prose)
    for scheme, nums in dropped.items():
        logger.info("factsheet: dropped pages %s (out-of-scope scheme: %s)", nums, scheme)
    return sections


# ── CHF FAQ PDF ──────────────────────────────────────────────────────────────

_QUESTION_RE = re.compile(
    r"^(?:Q\.?\s*\d*[.:)]?\s+.+|\d+[.)]\s+.+\?|(?:what|how|why|when|who|which|is|are|can|"
    r"do|does|should)\b.{0,90}|.+\?)$",
    re.I,
)


def _is_question(line: str) -> bool:
    if line.endswith("."):
        return False
    if _QUESTION_RE.match(line) and not re.match(r"^\d+[.)]\s+.+[^?]$", line):
        return True
    words = line.split()  # one-to-three-word Title Case heading, e.g. "Suitability"
    return 1 <= len(words) <= 3 and line[:1].isupper() and not re.search(r"[\d:,;]", line)


def clean_chf_faq(pdf: pdfplumber.PDF) -> list[Section]:
    lines: list[tuple[int, str]] = []
    for n, page in enumerate(pdf.pages, 1):
        lines.extend((n, l) for l in _clean_lines(page.extract_text() or "") if _keep(l, set()))
    sections: list[Section] = []
    question: str | None = None
    page_no: int | None = None
    buf: list[str] = []

    def flush() -> None:
        if buf:
            kind = "faq" if question else "prose"
            sections.append(Section(heading=question, text=join_lines(buf), page=page_no, kind=kind))
        buf.clear()

    for n, line in lines:
        if _is_question(line):
            flush()
            question, page_no = line, n
        else:
            if not buf:
                page_no = page_no or n
            buf.append(line)
    flush()
    return sections


def clean_pdf(src: SourceConfig, path: Path) -> list[Section]:
    with pdfplumber.open(path) as pdf:
        if src.source_id == FACTSHEET_SOURCE_ID:
            return clean_factsheet(pdf)
        if src.source_id == CHF_FAQ_SOURCE_ID:
            return clean_chf_faq(pdf)
        return clean_pdf_generic(pdf)


# ── Entry points ─────────────────────────────────────────────────────────────


def clean(src: SourceConfig, raw_path: Path, fetched_at: date) -> Document:
    sections = clean_html(src, raw_path) if src.format == "html" else clean_pdf(src, raw_path)
    return Document(source=src, fetched_at=fetched_at, sections=finalize(sections))


def processed_path(source_id: str) -> Path:
    return PROCESSED_DIR / f"{source_id}.json"


def write_document(doc: Document) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = processed_path(doc.source.source_id)
    out.write_text(doc.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return out


def load_document(source_id: str) -> Document:
    return Document.model_validate_json(processed_path(source_id).read_text(encoding="utf-8"))


def run(only: str | None = None) -> dict[str, Document]:
    """Clean every source that has a raw file; returns {source_id: Document}."""
    manifest = load_manifest()
    docs: dict[str, Document] = {}
    for src in load_sources():
        if only is not None and src.source_id != only:
            continue
        entry = manifest.get(src.source_id)
        path = raw_path(src)
        if entry is None or entry.fetched_at is None or not path.exists():
            logger.warning("%s: no raw file in the manifest; skipped", src.source_id)
            continue
        doc = clean(src, path, entry.fetched_at)
        write_document(doc)
        docs[src.source_id] = doc
    return docs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingestion stage 2: raw → data/processed/*.json")
    parser.add_argument("--only", metavar="SOURCE_ID", help="process a single source")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    docs = run(only=args.only)
    print(f"{'source_id':24} {'sections':>8}  {'prose':>5} {'faq':>5} {'table':>5}  chars")
    for sid, doc in docs.items():
        kinds = collections.Counter(s.kind for s in doc.sections)
        chars = sum(len(s.text) for s in doc.sections)
        print(f"{sid:24} {len(doc.sections):>8}  {kinds['prose']:>5} {kinds['faq']:>5} {kinds['table']:>5}  {chars}")
    print(f"\n{len(docs)} processed files written to {PROCESSED_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
