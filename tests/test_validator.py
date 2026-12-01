"""Validator tests (Phase 8, architecture §6.6, §6.8 item 4h). Pure functions: no network, no LLM."""

from __future__ import annotations

import pytest

from app.models import Chunk, GenerationResult, RetrievedChunk
from app.query.validator import (
    check,
    extract_numbers,
    normalize_text,
    plan_mismatches,
    split_sentences,
    truncate_sentences,
    ungrounded_numbers,
)


def _chunk(source_id: str, text: str, title: str = "Some source", n: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=f"{source_id}::{n:04d}", text=text, source_id=source_id, url="https://example.com",
            title=title, source_type="kim", scheme_name="Parag Parikh Flexi Cap Fund", publisher="PPFAS",
            section="Exit Load", page=None, fetched_at="2026-11-22",
        ),
        score=0.7,
    )


EXIT_LOAD = _chunk(
    "ppfcf_kim",
    "[Parag Parikh Flexi Cap Fund | KIM | Exit Load]\n2.00% if redeemed on or before 365 days; "
    "minimum application amount Rs. 1,000 and lock-in of three years.",
)
NAV = _chunk(
    "ppfas_factsheet",
    "NAV as on October 30, 2026:\nDirect Plan - Growth 89.2332\nRegular Plan - Growth 81.2270",
    title="Monthly Factsheet (Oct 2026, all schemes)", n=1,
)
TER = _chunk(
    "ppfas_factsheet",
    "Regular Plan: 1.05%*\nDirect Plan: 0.53%*\nBase Expense Ratio (As on last business day of the month)",
    title="Monthly Factsheet (Oct 2026, all schemes)", n=2,
)
CHUNKS = [EXIT_LOAD, NAV, TER]


def _res(answer: str, source_id: str | None = "ppfcf_kim", found: bool = True) -> GenerationResult:
    return GenerationResult(found=found, answer=answer, source_id=source_id)


# ── source_id / found ────────────────────────────────────────────────────────


def test_invalid_source_id_is_retry() -> None:
    out = check(_res("The exit load is 2.00%.", source_id="ppelss_kim"), CHUNKS)
    assert (out.status, out.reason) == ("retry", "invalid_source_id")


def test_missing_source_id_is_retry() -> None:
    assert check(_res("The exit load is 2.00%.", source_id=None), CHUNKS).status == "retry"


@pytest.mark.parametrize("result", [_res("", found=True), _res("Exit load is 2%.", found=False), _res("   ")])
def test_not_found(result: GenerationResult) -> None:
    assert check(result, CHUNKS).status == "not_found"


def test_valid_answer_ok() -> None:
    out = check(_res("The exit load is 2.00% if redeemed on or before 365 days."), CHUNKS)
    assert (out.status, out.answer) == ("ok", "The exit load is 2.00% if redeemed on or before 365 days.")


# ── sentences ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text,count",
    [
        ("The minimum is Rs. 1,000. It applies to SIPs.", 2),
        ("Submit form No. 5 at the branch. Then wait.", 2),
        ("Use a document, e.g. a passport. That works.", 2),
        ("The expense ratio is 0.63% for the Direct Plan. It changes monthly.", 2),
        ("Units are locked in, i.e. they can't be redeemed. Mr. Rajeev Thakkar manages it.", 2),
        ("One. Two! Three? Four.", 4),
    ],
)
def test_split_sentences_protects_abbreviations_and_decimals(text: str, count: int) -> None:
    assert len(split_sentences(text)) == count


def test_truncate_to_three_sentences() -> None:
    text = "Rs. 1,000 is the minimum. No. 2 form, e.g. this one. The ratio is 0.63%. Extra sentence."
    assert truncate_sentences(text) == "Rs. 1,000 is the minimum. No. 2 form, e.g. this one. The ratio is 0.63%."


def test_check_truncates_long_answer() -> None:
    long = "The exit load is 2.00%. It applies within 365 days. Rs. 1,000 is the minimum. Lock-in is three years."
    out = check(_res(long), CHUNKS)
    assert out.status == "ok" and len(split_sentences(out.answer)) == 3 and out.answer.endswith("minimum.")


# ── advice / performance ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "answer",
    [
        "We recommend the Flexi Cap fund for long-term goals.",
        "You should invest in ELSS to save tax.",
        "Flexi Cap is a better fund than Large Cap.",
        "It is a good investment for most people.",
        "I suggest holding your units.",
        "This is the best fund for you.",
    ],
)
def test_advice_phrases(answer: str) -> None:
    assert check(_res(answer), CHUNKS).status == "advice"


@pytest.mark.parametrize(
    "answer",
    [
        "The fund returned 18% last year.",
        "Its 5-year CAGR is 20%.",
        "The NAV grew by 12% since launch.",
        "It has delivered 15% returns over 3 years.",
        "The scheme outperformed its benchmark.",
    ],
)
def test_performance_claims(answer: str) -> None:
    assert check(_res(answer), CHUNKS).status == "performance"


def test_expense_ratio_percentage_is_allowed() -> None:
    out = check(_res("As on the last business day of October 2026, the Direct Plan expense ratio is 0.53%.",
                     source_id="ppfas_factsheet"), CHUNKS, "What is the expense ratio?")
    assert out.status == "ok"


# ── number grounding ─────────────────────────────────────────────────────────


def test_ungrounded_number_is_retry() -> None:
    out = check(_res("The exit load is 5% if redeemed within 365 days."), CHUNKS)
    assert (out.status, out.reason) == ("retry", "ungrounded_number")


@pytest.mark.parametrize(
    "answer,source",
    [
        ("The lock-in is 3 years.", "lock-in of three years"),
        ("The lock-in is three years.", "lock-in of 3 years"),
        ("The minimum is ₹1,000.", "minimum Rs. 1000"),
        ("The minimum is Rs. 1000.", "minimum ₹1,000"),
        ("The minimum is INR 1,000.", "minimum Rs.1000/-"),
        ("AUM is ₹146784.53 crore.", "AUM ₹ 1,46,784.53 Crores"),
        ("Exit load is 2%.", "Exit load 2.00%"),
    ],
)
def test_number_normalization(answer: str, source: str) -> None:
    assert ungrounded_numbers(answer, source) == set()


def test_extract_numbers() -> None:
    assert extract_numbers("₹1,000 or Rs. 500 for three years at 0.63% (2.00%)") == {"1000", "500", "3", "0.63", "2"}


def test_numbers_from_question_and_title_are_allowed() -> None:
    q = "Can I make a one time investment of 5000 in Flexi Cap?"
    out = check(_res("Yes, 5000 is above the minimum of Rs. 1,000."), CHUNKS, q)
    assert out.status == "ok"
    out = check(_res("As on the last business day of October 2026, the Regular Plan ratio is 1.05%.",
                     source_id="ppfas_factsheet"), CHUNKS, "expense ratio?")
    assert out.status == "ok"  # 2026 comes from the title / the date in the block


def test_grounding_only_uses_the_cited_source() -> None:
    # 89.2332 is in the factsheet chunk, not the cited KIM chunk.
    out = check(_res("The NAV is 89.2332."), CHUNKS)
    assert (out.status, out.reason) == ("retry", "ungrounded_number")


# ── plan labels + dates ──────────────────────────────────────────────────────


def test_swapped_plan_figures_are_retry() -> None:
    swapped = "As of October 30, 2026, the Direct Plan - Growth NAV was ₹81.2270 and the Regular Plan - Growth NAV was ₹89.2332."
    out = check(_res(swapped, source_id="ppfas_factsheet"), CHUNKS, "What is the NAV?")
    assert (out.status, out.reason) == ("retry", "plan_mismatch")


def test_correct_plan_figures_ok() -> None:
    ok = "As of October 30, 2026, the NAV of the Direct Plan - Growth was ₹89.2332; NAV changes every business day."
    assert check(_res(ok, source_id="ppfas_factsheet"), CHUNKS, "What is the NAV?").status == "ok"
    # number before its plan: "1.05% for the Regular Plan and 0.53% for the Direct Plan"
    assert plan_mismatches("It is 1.05% for the Regular Plan and 0.53% for the Direct Plan.", [TER.chunk.text]) == set()
    assert plan_mismatches("It is 1.05% for the Direct Plan.", [TER.chunk.text]) == {"1.05"}


def test_factsheet_figure_without_date_is_retry() -> None:
    out = check(_res("The Direct Plan expense ratio is 0.53%.", source_id="ppfas_factsheet"), CHUNKS,
                "What is the expense ratio of Flexi Cap?")
    assert (out.status, out.reason) == ("retry", "date_missing")


def test_non_factsheet_answer_needs_no_date() -> None:
    assert check(_res("The exit load is 2.00%."), CHUNKS, "What is the exit load?").status == "ok"


# ── fragments / copied labels (full sentences only) ─────────────────────────

FACT_CHUNKS = [
    _chunk("pplcf_scheme", "[Parag Parikh Large Cap Fund | Scheme page | Load Structure]\nExit Load: Nil\nEntry Load: Not Applicable"),
    TER,
]


@pytest.mark.parametrize(
    "answer,source_id",
    [
        ("Exit Load: Nil", "pplcf_scheme"),
        ("Exit Load: Nil.", "pplcf_scheme"),
        ("Nil.", "pplcf_scheme"),
        ("Not applicable", "pplcf_scheme"),
        ("Regular Plan: 1.05%; Direct Plan: 0.53% (as on the last business day of October 2026).", "ppfas_factsheet"),
    ],
)
def test_fragment_or_label_is_retry(answer: str, source_id: str) -> None:
    out = check(_res(answer, source_id=source_id), FACT_CHUNKS, "What is the exit load?")
    assert (out.status, out.reason) == ("retry", "fragment")


@pytest.mark.parametrize(
    "answer,source_id",
    [
        ("The Large Cap fund has no exit load (nil).", "pplcf_scheme"),
        ("The exit load is as follows: nil for all redemptions.", "pplcf_scheme"),
        ("As on the last business day of October 2026, the base expense ratio is 0.53% for the Direct Plan "
         "and 1.05% for the Regular Plan.", "ppfas_factsheet"),
    ],
)
def test_full_sentences_pass(answer: str, source_id: str) -> None:
    assert check(_res(answer, source_id=source_id), FACT_CHUNKS, "What is the exit load?").status == "ok"


# ── dates (Phase 10 part 2a) ─────────────────────────────────────────────────


@pytest.mark.parametrize("text", [
    "October 30, 2026", "30 October 2026", "30 Oct 2026", "Oct 30, 2026",
    "Oct. 30 2026", "30th Oct, 2026", "30-Oct-2026", "30/10/2026", "OCTOBER 30, 2026",
])
def test_date_formats_normalize_to_one_form(text: str) -> None:
    assert normalize_text(text) == "2026-10-30"
    assert extract_numbers(text) == {"2026-10-30"}


def test_date_leading_zero_and_sept() -> None:
    assert normalize_text("September 01, 2025") == normalize_text("Sept 1, 2025") == "2025-09-01"


def test_date_inside_text_and_non_dates_unchanged() -> None:
    assert normalize_text("NAV as on 30 Oct 2026: ₹ 30.8526") == "nav as on 2026-10-30: 30.8526"
    assert normalize_text("October 2026") == "october 2026"  # month + year only: not a full date
    assert normalize_text("31 Feb 2026") == "31 feb 2026"  # not a real date
    assert extract_numbers("24/13/11") == {"24", "13", "11"}
    many = " ".join(f"Jan {d}, 2026" for d in range(1, 29)) + " and Feb 1, 2026"
    assert normalize_text(many).split()[-1] == "2026-02-01"  # placeholders survive > 26 dates


def test_answer_date_in_another_format_is_grounded() -> None:
    nav = "As of 30 Oct 2026, the NAV of the Direct Plan - Growth was ₹89.2332."
    assert check(_res(nav, "ppfas_factsheet"), CHUNKS, "NAV of flexi cap direct growth?").status == "ok"


def test_wrong_day_is_ungrounded_even_if_the_number_appears_elsewhere() -> None:
    chunk = _chunk("ppfas_factsheet", "NAV as on October 30, 2026:\nDirect Plan - Growth 89.2332\nNo. of stocks: 31",
                   title="Monthly Factsheet (Oct 2026, all schemes)", n=3)
    wrong = "As of October 31, 2026, the NAV of the Direct Plan - Growth was ₹89.2332."
    outcome = check(_res(wrong, "ppfas_factsheet"), [chunk], "NAV?")
    assert (outcome.status, outcome.reason) == ("retry", "ungrounded_number")
    assert ungrounded_numbers(wrong, chunk.chunk.text) == {"2026-10-31"}
