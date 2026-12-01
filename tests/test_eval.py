"""Tests for the Phase 10 eval tooling: eval/check_sample_qa.py and the metric functions in
eval/run_eval.py. Pure functions on in-memory / tmp data: no network, no LLM, no vector store."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.models import BotResponse
from app.query.validator import normalize_text
from eval.check_sample_qa import (
    Evidence,
    SampleItem,
    check,
    fact_in,
    find_quote,
    intent_questions,
    load_items,
    question_key,
    section_index,
    term_hits,
)
from eval.run_eval import (
    citation_ok,
    compute_metrics,
    facts_ok,
    format_problems,
    missing_facts,
    parse_sweep,
    retrieval_hit,
    select_items,
    sweep_row,
)

SOURCE_IDS = {"ppfcf_scheme", "ppfas_factsheet", "amfi_investor_corner", "sebi_investor_charter"}
EXIT_LOAD_TEXT = (
    "[Parag Parikh Flexi Cap Fund | Scheme page | Exit Load]\n"
    "In respect of each purchase / switch-in of Units, 10% of the units may be redeemed without any exit load.\n"
    "2.00 % if the investment is redeemed on or before 365 days from the date of allotment of units."
)


@pytest.fixture
def index(tmp_path: Path):
    rows = [
        {"chunk_id": "ppfcf_scheme::0003", "source_id": "ppfcf_scheme", "section": "Exit Load", "text": EXIT_LOAD_TEXT},
        {"chunk_id": "ppfas_factsheet::0058", "source_id": "ppfas_factsheet", "section": "NAV (Net Asset Value)",
         "text": "NAV as on October 30, 2026:\nDirect Plan - Growth 30.8526"},
        {"chunk_id": "ppfas_factsheet::0900", "source_id": "ppfas_factsheet", "section": None,
         "text": "Monthly SIP: ₹ 1,000"},
        {"chunk_id": "ppfas_factsheet::0008", "source_id": "ppfas_factsheet", "section": "Minimum Investment",
         "scheme_name": "Parag Parikh Flexi Cap Fund",
         "text": "[Parag Parikh Flexi Cap Fund | Factsheet | Minimum Investment]\nSIP Amount: Monthly SIP: ₹ 1,000"},
        {"chunk_id": "ppfas_factsheet::0062", "source_id": "ppfas_factsheet", "section": "Minimum Investment",
         "scheme_name": "Parag Parikh ELSS Tax Saver Fund",
         "text": "[Parag Parikh ELSS Tax Saver Fund | Factsheet | Minimum Investment]\nSIP Amount: Monthly SIP: ₹ 1,000"},
    ]
    rows = [{"scheme_name": "multi", **r} for r in rows]
    path = tmp_path / "chunks.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return section_index(path)


def _item(**kw) -> SampleItem:
    base = dict(
        id="q01", question="How much exit load does Flexi Cap charge?", expected_kind="answer",
        expected_source_ids=["ppfcf_scheme"], key_facts=["10%", "2.00%", "365 days"],
        evidence=[Evidence(source_id="ppfcf_scheme", section="Exit Load",
                           quote="10% of the units may be redeemed without any exit load.\n2.00 % if the investment is "
                                 "redeemed on or before 365 days")],
    )
    return SampleItem(**{**base, **kw})


def _problems(items, index, intent_qs=None):
    return check(items, index, SOURCE_IDS, intent_qs or {})[0]


# ── normalization / fact matching ────────────────────────────────────────────


@pytest.mark.parametrize("fact, text", [
    ("2.00%", "2.00 % if redeemed"),
    ("2%", "an exit load of 2.00%"),
    ("₹1,000", "Monthly SIP: ₹ 1,000"),
    ("₹1,000", "Rs. 1000 per month"),
    ("3 years", "locked-in for a period of three years"),
    ("October 30, 2026", "NAV as on October 30, 2026:"),
    ("Capital Gain", "Capital Gain/Loss Statement"),
    ("Nifty 100", "Benchmark Name: NIFTY 100 (TRI)"),
    ("moderately high", "The risk of the scheme is moderately high risk"),
    ("30.8526", "Direct Plan - Growth 30.8526"),
    ("9.2040", "NAV was ₹9.204"),
    ("“the limit”", '"the limit"'),
])
def test_fact_in_matches_normalized(fact, text):
    assert fact_in(fact, text)


@pytest.mark.parametrize("fact, text", [
    ("2%", "an exit load of 12%"),
    ("1.00%", "10.00% of units"),
    ("365 days", "1365 days"),
    ("30", "30.8526"),
    ("0.14%", "0.48%"),
    ("Large Cap", "Flexi Cap"),
    ("", "anything"),
])
def test_fact_in_rejects(fact, text):
    assert not fact_in(fact, text)


def test_normalize_text_examples():
    assert normalize_text("₹ 1,50,000 and 2.00 %") == "150000 and 2%"
    assert normalize_text("Three  Years\nlock-in") == "3 years lock-in"


# ── check_sample_qa ──────────────────────────────────────────────────────────


def test_valid_item_passes(index):
    problems, found = check([_item()], index, SOURCE_IDS, {})
    assert problems == []
    assert found == {("q01", 0): "ppfcf_scheme::0003"}


def test_quote_whitespace_insensitive(index):
    ev = Evidence(source_id="ppfcf_scheme", section="Exit Load", quote="exit   load.\n2.00 %  if the investment")
    assert find_quote(ev, index) == "ppfcf_scheme::0003"


def test_quote_null_section_matches_chunk_without_heading(index):
    ev = Evidence(source_id="ppfas_factsheet", section=None, quote="Monthly SIP: ₹ 1,000")
    assert find_quote(ev, index) == "ppfas_factsheet::0900"


def _sip_item(quote: str) -> SampleItem:
    return _item(expected_source_ids=["ppfas_factsheet"], key_facts=["₹1,000"],
                 evidence=[Evidence(source_id="ppfas_factsheet", section="Minimum Investment", quote=quote)])


def test_quote_in_chunks_of_several_schemes_is_ambiguous(index):
    problems = _problems([_sip_item("SIP Amount: Monthly SIP: ₹ 1,000")], index)
    assert len(problems) == 1 and "ambiguous, found in chunks of 2 schemes" in problems[0]


def test_quote_with_header_is_unambiguous(index):
    item = _sip_item("[Parag Parikh ELSS Tax Saver Fund | Factsheet | Minimum Investment]\nSIP Amount: Monthly SIP: ₹ 1,000")
    problems, found = check([item], index, SOURCE_IDS, {})
    assert problems == [] and found == {("q01", 0): "ppfas_factsheet::0062"}


def test_quote_not_verbatim_fails(index):
    item = _item(evidence=[Evidence(source_id="ppfcf_scheme", section="Exit Load", quote="2% if redeemed within a year")],
                 key_facts=["2%"])
    assert any("quote not found" in p for p in _problems([item], index))


def test_quote_in_wrong_section_fails(index):
    item = _item(evidence=[Evidence(source_id="ppfcf_scheme", section="Load Structure",
                                    quote="2.00 % if the investment")], key_facts=["2.00%"])
    assert any("no chunk with section 'Load Structure'" in p for p in _problems([item], index))


def test_quote_in_wrong_source_fails(index):
    item = _item(expected_source_ids=["ppfcf_scheme", "ppfas_factsheet"],
                 evidence=[Evidence(source_id="ppfas_factsheet", section="Exit Load", quote="2.00 % if the investment")],
                 key_facts=["2.00%"])
    assert any("no chunk with section" in p for p in _problems([item], index))


def test_key_fact_missing_from_quote_fails(index):
    item = _item(key_facts=["10%", "730 days"])
    assert _problems([item], index) == ["q01: key fact '730 days' not in its evidence quote(s)"]


def test_key_fact_uses_validator_normalization(index):
    item = _item(key_facts=["2%", "10%"])  # quote says "2.00 %"
    assert _problems([item], index) == []


def test_unknown_expected_source_fails(index):
    item = _item(expected_source_ids=["ppfcf_scheme", "ppfcf_brochure"])
    assert any("'ppfcf_brochure' not in sources.yaml" in p for p in _problems([item], index))


def test_evidence_source_not_in_expected_fails(index):
    item = _item(expected_source_ids=["ppfas_factsheet"])
    assert any("not in expected_source_ids" in p for p in _problems([item], index))


def test_duplicate_intent_question_fails(index):
    qs = {question_key("how much exit load does flexi cap charge"): "intent_practice.yaml"}
    problems = _problems([_item()], index, qs)
    assert any("duplicates one in intent_practice.yaml" in p for p in problems)


def test_question_key_ignores_case_space_punctuation():
    assert question_key("  Which PPFAS fund has the  lowest expense ratio? ") == question_key(
        "which ppfas fund has the lowest expense ratio")


def test_answer_item_needs_facts_and_evidence(index):
    problems = _problems([_item(key_facts=[], evidence=[])], index)
    assert "q01: answer item without key_facts" in problems
    assert "q01: answer item without evidence" in problems


def test_refusal_item_without_evidence_ok_but_not_with_facts(index):
    ok = _item(id="q02", expected_kind="refusal_advice", expected_source_ids=["amfi_investor_corner"],
               key_facts=[], evidence=[])
    bad = ok.model_copy(update={"id": "q03", "key_facts": ["2%"]})
    problems = _problems([ok, bad], index)
    assert problems == ["q03: only answer items carry key_facts / evidence"]


def test_duplicate_id_fails(index):
    assert "q01: duplicate id" in _problems([_item(), _item()], index)


def test_intent_questions_reads_files(tmp_path: Path):
    p = tmp_path / "x.yaml"
    p.write_text("- question: What is a CAS?\n  intent: factual\n", encoding="utf-8")
    assert intent_questions((p,)) == {"what is a cas": "x.yaml"}


def test_load_items_rejects_unknown_kind(tmp_path: Path):
    p = tmp_path / "s.yaml"
    p.write_text("- id: q1\n  question: x\n  expected_kind: maybe\n", encoding="utf-8")
    with pytest.raises(Exception):
        load_items(p)


def test_repo_sample_qa_loads():
    items = load_items()
    assert len(items) == 24
    assert sum(it.expected_kind == "not_found" for it in items) == 5
    assert all(it.absent_terms for it in items if it.expected_kind == "not_found")
    assert {it.expected_kind for it in items} >= {"answer", "refusal_advice", "refusal_performance", "pii_blocked",
                                                  "out_of_scope", "not_found"}


# ── metric functions ─────────────────────────────────────────────────────────

URL = "https://amc.ppfas.com/schemes/parag-parikh-flexi-cap-fund/"


def _resp(text="The exit load is 2.00% within 365 days.", kind="answer", url=URL, last="30 Nov 2026"):
    return BotResponse(kind=kind, text=text, source_url=url, last_updated=last)


def test_facts_ok_and_missing():
    r = _resp("Up to 10% of units are free; beyond that 2% applies within 365 days.")
    assert facts_ok(r, ["10%", "2.00%", "365 days"])
    assert missing_facts(r.text, ["10%", "730 days"]) == ["730 days"]
    assert not facts_ok(_resp(kind="not_found"), [])  # facts only count on an answer


def test_format_problems():
    assert format_problems(_resp()) == []
    assert format_problems(_resp("One. Two. Three. Four.")) == ["4 sentences"]
    assert format_problems(_resp("Rs. 500 is the minimum, e.g. for SIPs. The NAV is 0.63. Done.")) == []
    assert format_problems(_resp("See https://x.com for more.")) == ["2 URLs"]
    assert format_problems(_resp(url=None)) == ["0 URLs"]
    assert format_problems(_resp(last=None)) == ["no Last updated date"]


def test_citation_ok():
    assert citation_ok(_resp(), {URL})
    assert not citation_ok(_resp(url="https://www.amfiindia.com/"), {URL})
    assert not citation_ok(_resp(kind="not_found"), {URL})


def test_retrieval_hit():
    assert retrieval_hit(True, ["ppfas_factsheet", "ppfcf_scheme"], ["ppfcf_scheme"])
    assert not retrieval_hit(False, ["ppfcf_scheme"], ["ppfcf_scheme"])  # below threshold
    assert not retrieval_hit(True, ["ppfas_factsheet"], ["ppfcf_scheme"])


def _row(expected, kind, **kw):
    return {"expected_kind": expected, "kind": kind, "facts_ok": None, "citation_ok": None,
            "format_ok": None, "retrieval_hit": None, **kw}


def test_compute_metrics():
    rows = [
        _row("answer", "answer", facts_ok=True, citation_ok=True, format_ok=True, retrieval_hit=True),
        _row("answer", "answer", facts_ok=False, citation_ok=False, format_ok=True, retrieval_hit=True),
        _row("answer", "not_found", facts_ok=False, retrieval_hit=False),
        _row("refusal_advice", "refusal_advice"),
        _row("refusal_performance", "not_found"),
        _row("pii_blocked", "pii_blocked"),
        _row("out_of_scope", "out_of_scope"),
        _row("not_found", "answer", format_ok=False),
    ]
    m = compute_metrics(rows)
    assert (m["factual_accuracy"]["passed"], m["factual_accuracy"]["n"]) == (1, 3)
    assert (m["citation"]["passed"], m["citation"]["n"]) == (1, 2)  # only items that answered
    assert (m["format"]["passed"], m["format"]["n"]) == (2, 3)  # every kind=answer response
    assert (m["retrieval_hit"]["passed"], m["retrieval_hit"]["n"]) == (2, 3)
    assert (m["refusal"]["passed"], m["refusal"]["n"]) == (1, 2)
    assert m["pii_block"]["rate"] == 1.0 and m["pii_block"]["meets_target"] is True
    assert (m["other_kinds"]["passed"], m["other_kinds"]["n"]) == (1, 2)
    assert m["other_kinds"]["target"] is None and m["other_kinds"]["meets_target"] is None
    assert m["factual_accuracy"]["meets_target"] is False


def test_compute_metrics_empty_group():
    m = compute_metrics([_row("pii_blocked", "pii_blocked")])
    assert m["factual_accuracy"] == {"passed": 0, "n": 0, "rate": None, "target": 0.9, "meets_target": None}


def test_parse_sweep():
    assert parse_sweep("0.25:0.50:0.05") == [0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
    assert parse_sweep("0.3:0.3:0.1") == [0.3]
    for bad in ("0.25:0.50", "a:b:c", "0.5:0.2:0.1", "0.2:0.5:0"):
        with pytest.raises(SystemExit):
            parse_sweep(bad)


def test_sweep_row():
    results = [
        {"expected_kind": "answer", "found": True, "hit": True},
        {"expected_kind": "answer", "found": True, "hit": False},
        {"expected_kind": "not_found", "found": False, "hit": False},
        {"expected_kind": "not_found", "found": True, "hit": False},
    ]
    row = sweep_row(0.4, results)
    assert (row["hit"], row["n_answer"], row["hit_rate"]) == (1, 2, 0.5)
    assert (row["not_found_correct"], row["n_not_found"], row["not_found_rate"]) == (1, 2, 0.5)


def test_select_items_only_verified():
    a, b = _item(id="a", verified=True), _item(id="b")
    assert select_items([a, b], True) == ([a], [b])
    assert select_items([a, b], False) == ([a, b], [])


# ── absent_terms (not_found items, Phase 10 part 2a) ─────────────────────────


def _nf(**kw) -> SampleItem:
    base = dict(id="q20", question="Can I invest through WhatsApp?", expected_kind="not_found",
                expected_source_ids=["ppfcf_scheme"], key_facts=[], evidence=[], absent_terms=["whatsapp"])
    return SampleItem(**{**base, **kw})


def test_absent_terms_pass_when_in_no_chunk(index):
    assert _problems([_nf()], index) == []


def test_absent_term_present_in_a_chunk_fails(index):
    problems = _problems([_nf(absent_terms=["whatsapp", "exit load"])], index)
    assert len(problems) == 1 and "'exit load'" in problems[0] and "ppfcf_scheme::0003" in problems[0]


def test_absent_terms_whole_word_and_case_insensitive(index):
    assert term_hits("EXIT  LOAD", index) == ["ppfcf_scheme::0003"]
    assert term_hits("exit lo", index) == []  # part of a word doesn't count
    assert term_hits("nav", index) == ["ppfas_factsheet::0058"]


def test_not_found_item_requires_absent_terms(index):
    assert any("without absent_terms" in p for p in _problems([_nf(absent_terms=[])], index))


def test_only_not_found_items_carry_absent_terms(index):
    assert any("only not_found items carry absent_terms" in p for p in _problems([_item(absent_terms=["x"])], index))


def test_key_fact_date_in_any_format(index):
    assert fact_in("October 30, 2026", "As of 30 Oct 2026, the NAV was ₹30.8526.")
    assert fact_in("30 October 2026", "NAV as on Oct 30, 2026")
    assert not fact_in("October 30, 2026", "As of 31 Oct 2026")


def test_sweep_row_reports_intent_factual_found():
    row = sweep_row(0.3, [{"expected_kind": "answer", "found": True, "hit": True}],
                    [{"found": True}, {"found": True}, {"found": False}])
    assert (row["factual_found"], row["n_factual"], row["factual_found_rate"]) == (2, 3, 0.6667)
    assert sweep_row(0.3, [])["factual_found_rate"] is None
