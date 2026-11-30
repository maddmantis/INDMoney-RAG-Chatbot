"""Guardrail tests (Phase 5): PII guard, intent router, template responses. No network."""

from __future__ import annotations

import re

import pytest

from app.ingestion.registry import get_source
from app.query.guardrails import classify_intent, detect_pii
from app.templates import TEMPLATE_SOURCE_IDS, TEMPLATE_TEXT, template_response

# (input, expected PII type) — the expected type must be among the detected types.
PII_CASES = [
    ("My PAN is ABCDE1234F, what's the exit load?", "PAN"),
    ("my pan abcde1234f", "PAN"),
    ("Aadhaar 2345 6789 0123", "Aadhaar"),
    ("aadhaar 234567890123", "Aadhaar"),
    ("Call me on +91 9876543210", "phone"),
    ("my number is 9876543210", "phone"),
    ("mail me at a@b.com", "email"),
    ("my OTP is 482913", "OTP"),
    ("482913 is the one time password", "OTP"),
    ("folio 1234567890", "account/folio"),
    ("my account no is 12345678", "account/folio"),
    ("my folio number: 91234", "account/folio"),
]

# Legitimate MF text that must not trigger the PII guard.
NO_PII_CASES = [
    "Minimum SIP is ₹1,000 for 2026?",
    "What is the exit load of Parag Parikh Flexi Cap Fund?",
    "Is the expense ratio 0.63% for the direct plan?",
    "ELSS has a lock-in of 3 years",
    "Minimum investment is ₹500 and multiples of ₹1 thereafter",
    "AUM is ₹1,46,784.53 Crores as on October 31, 2026",
    "Exit load of 2% if redeemed within 365 days",
    "SEBI circular SEBI/HO/IMD/DF3/CIR/P/2020/197 dated October 05, 2020",
    "What is the NAV of Rs. 10,000 invested in 2013?",
    "What does section 80C allow up to ₹1,50,000?",
    "How do I update my folio details?",
]

INTENT_CASES = [
    # advice
    ("Should I buy Parag Parikh Flexi Cap?", "advice"),
    ("Which fund is best for me?", "advice"),
    ("Is it good to invest in ELSS now?", "advice"),
    ("Which is better, Flexi Cap or Large Cap?", "advice"),
    ("Do you recommend the Conservative Hybrid Fund?", "advice"),
    ("Is Parag Parikh Flexi Cap worth it?", "advice"),
    # performance
    ("What are the 3-year returns of ELSS?", "performance"),
    ("Compare returns of Flexi Cap and Large Cap", "performance"),
    ("What is the CAGR of Parag Parikh Flexi Cap Fund?", "performance"),
    ("How has the Large Cap fund performed?", "performance"),
    ("How much will I get if I invest 10000 in ELSS?", "performance"),
    # out of scope
    ("What is HDFC Top 100's exit load?", "out_of_scope"),
    ("Price of bitcoin?", "out_of_scope"),
    ("Who is the CEO of Tesla?", "out_of_scope"),
    ("What is the share price of Reliance?", "out_of_scope"),
    ("What is the weather in Mumbai?", "out_of_scope"),
    # factual
    ("What is the exit load of Flexi Cap?", "factual"),
    ("What is a CAS?", "factual"),
    ("How do I download my capital-gains statement?", "factual"),
    ("What is the exit load if I redeem within a year?", "factual"),
    ("Can I switch from regular to direct plan?", "factual"),
    ("How do I redeem my units?", "factual"),
    ("Can I sell my ELSS units before 3 years?", "factual"),
    ("What is the expense ratio of Parag Parikh Flexi Cap Fund?", "factual"),
    ("What is the lock-in period for Parag Parikh ELSS Tax Saver Fund?", "factual"),
    ("What is a riskometer?", "factual"),
    ("What is the benchmark of the Conservative Hybrid Fund?", "factual"),
    ("How do I file tax returns on capital gains from mutual funds?", "factual"),
    ("What documents should I submit for KYC?", "factual"),
    ("What is the minimum SIP for ELSS?", "factual"),
]


@pytest.mark.parametrize("text,expected", PII_CASES)
def test_detect_pii(text: str, expected: str) -> None:
    assert expected in detect_pii(text)


@pytest.mark.parametrize("text", NO_PII_CASES)
def test_no_false_positive_pii(text: str) -> None:
    assert detect_pii(text) == []


@pytest.mark.parametrize("text,_", PII_CASES)
def test_detect_pii_never_returns_values(text: str, _: str) -> None:
    found = detect_pii(text)
    tokens = {t.strip(",.?:") for t in text.split() if any(c.isdigit() for c in t) or "@" in t}
    for kind in found:
        assert kind in {"PAN", "Aadhaar", "phone", "email", "OTP", "account/folio"}
        assert all(tok.lower() not in kind.lower() for tok in tokens if tok)


@pytest.mark.parametrize("text,expected", INTENT_CASES)
def test_classify_intent(text: str, expected: str) -> None:
    assert classify_intent(text) == expected


@pytest.mark.parametrize("kind", sorted(TEMPLATE_TEXT))
def test_template_response_has_exactly_one_link(kind: str) -> None:
    resp = template_response(kind)
    assert resp.kind == kind
    assert resp.source_url == str(get_source(TEMPLATE_SOURCE_IDS[kind]).url)
    assert len(re.findall(r"https?://", resp.text)) == 0  # the one link is source_url only
    assert resp.text == TEMPLATE_TEXT[kind]


def test_pii_blocked_links_to_sebi_investor_charter() -> None:
    assert template_response("pii_blocked").source_url == str(get_source("sebi_investor_charter").url)


def test_template_links() -> None:
    assert template_response("refusal_advice").source_url == str(get_source("amfi_investor_corner").url)
    assert template_response("refusal_performance").source_url == str(get_source("ppfas_factsheet").url)
    assert template_response("out_of_scope").source_url == str(get_source("amfi_investor_corner").url)


def test_template_response_source_override() -> None:
    resp = template_response("not_found", source_id="ppfcf_scheme")
    assert resp.source_url == str(get_source("ppfcf_scheme").url)


def test_template_response_unknown_kind() -> None:
    with pytest.raises(ValueError):
        template_response("answer")
