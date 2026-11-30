"""Query A + B: PII detection and deterministic intent routing (architecture §6.2, §6.3, D4).

- `detect_pii(text)` runs first on the raw message and returns the *types* of personal
  data found (never the values), so callers can block the message before it is logged,
  stored or sent anywhere.
- `classify_intent(text)` is rules only (no LLM). Order: performance → advice →
  out_of_scope → factual. Anything no rule matches is factual; the validator (§6.6) is
  the second safety net.

Run alone: `python -m app.query.guardrails "question"`.
"""

from __future__ import annotations

import re
import sys
from typing import Literal

Intent = Literal["factual", "advice", "performance", "out_of_scope"]

# ── A: PII guard ─────────────────────────────────────────────────────────────

_I = re.IGNORECASE
PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "PAN": re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", _I),
    "Aadhaar": re.compile(r"(?<![\d,.])[2-9][0-9]{3}[ -]?[0-9]{4}[ -]?[0-9]{4}(?![\d,.%])"),
    "phone": re.compile(r"(?<![\d,.])(?:\+?91[ -]?|0)?[6-9][0-9]{9}(?![\d,.%])"),
    "email": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", _I),
    "OTP": re.compile(
        r"\b(?:otp|one[ -]?time[ -]?(?:password|passcode|pin|code)?)\b.{0,20}?(?<![\d,.])\d{4,8}(?![\d,.%])"
        r"|(?<![\d,.])\d{4,8}(?![\d,.%]).{0,20}?\b(?:otp|one[ -]?time)\b",
        _I,
    ),
    "account/folio": re.compile(
        r"(?<![\d,.])\d{9,18}(?![\d,.%])"
        r"|\b(?:folio|a/c|acct|account)(?:\s*(?:no|number|num|#))?\.?\s*(?:is|:|-|#)?\s*[A-Z]{0,4}\d{4,}",
        _I,
    ),
}


def detect_pii(text: str) -> list[str]:
    """Types of PII present in `text` (e.g. ["PAN", "phone"]); empty if none. Never values."""
    return [kind for kind, pattern in PII_PATTERNS.items() if pattern.search(text)]


# ── B: Intent router ─────────────────────────────────────────────────────────


def normalize(text: str) -> str:
    """Lowercase, unify quotes, drop punctuation except - and %, collapse whitespace."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    text = re.sub(r"[^a-z0-9%\s'-]", " ", text)
    text = text.replace("'", "")
    return re.sub(r"\s+", " ", text).strip()


# "Returns" that are not investment returns: tax returns, filing returns.
_NON_INVESTMENT_RETURNS = re.compile(
    r"\b(?:income[ -]?)?tax returns?\b|\bitr\b|\bfil(?:e|es|ed|ing)\b(?:\s+\S+){0,4}?\s+returns?\b"
)
_PERFORMANCE = re.compile(
    r"\bcagr\b|\bxirr\b|\bperform(?:ed|ing|ance|s)?\b|\boutperform|\bunderperform"
    r"|\bhow much (?:will|would|can|could|do|did)\b|\bnav growth\b|\bgrowth of (?:my|the) (?:money|investment)\b"
    r"|\b\d+[ -]?(?:year|yr|month|day)s?\s+returns?\b"
    r"|\breturns? (?:of|on|from|for|in|over|since|given|generated|delivered|did|has|have)\b"
    r"|\b(?:fund|scheme|elss|cap|hybrid|sip|annual|annualised|annualized|historical|past|average"
    r"|expected|trailing|absolute|rolling|\d+%)\s+returns?\b"
    r"|\bcompare\b.*\breturns?\b|\breturns?\b.*\bcompare\b|\bhow (?:much|well) (?:has|did|does)\b.*\b(?:grow|earn|return)"
)
# Process questions that use "should I" factually ("what documents should I submit?").
_FACTUAL_SHOULD = (
    r"submit|provide|fill|send|attach|sign|use|contact|follow|mention|enter|write|update|"
    r"carry|bring|call|email|visit|do to|keep in mind|know|read|check|refer"
)
_ADVICE = re.compile(
    rf"\bshould (?:i|we)\b(?! (?:{_FACTUAL_SHOULD})\b)"
    r"|\bis (?:it|this|that|the fund|the scheme|now)\b(?: \w+){0,2} (?:good|bad|safe|right|wise|smart)\b"
    r"|\bis it good\b|\bgood (?:investment|time to (?:buy|invest|sell|exit))\b"
    r"|\bwhich (?:fund|scheme|plan|one|option)?\s*(?:is|are|would be|will be)?\s*(?:better|best)\b"
    r"|\bbest (?:fund|scheme|plan|option|choice) for me\b|\b(?:better|best) for me\b"
    r"|\brecommend|\bworth\b|\bsuggest\b|\badvi[cs]e me\b|\bmy advisor would\b"
)
OTHER_AMCS = (
    "hdfc", "sbi", "icici", "axis", "nippon", "kotak", "mirae", "quant", "quantum", "tata",
    "uti", "aditya birla", "birla sun life", "dsp", "franklin", "templeton", "motilal",
    "edelweiss", "invesco", "bandhan", "canara robeco", "hsbc", "baroda bnp", "sundaram",
    "lic mf", "lic mutual", "pgim", "mahindra manulife", "union mutual", "jm financial", "navi",
    "whiteoak", "360 one", "samco", "bajaj finserv mf", "bajaj finserv mutual", "helios",
    "old bridge", "trust mf", "iti mutual", "groww mutual", "zerodha fund",
)
_OTHER_AMC = re.compile(r"\b(?:" + "|".join(re.escape(a) for a in OTHER_AMCS) + r")\b")
_NON_MF_PRODUCTS = re.compile(
    r"\bbitcoin|\bcrypto|\bethereum\b|\bdogecoin\b|\bnft\b|\bshare price\b|\bstock price\b"
    r"|\bnifty stocks?\b|\bintraday\b|\bfutures\b|\boptions trading\b|\bforex\b|\bgold price\b"
    r"|\bipo\b|\bfixed deposit rate|\blottery\b"
)
MF_VOCABULARY = (
    "fund", "funds", "mutual", "mf", "amc", "scheme", "schemes", "sip", "sips", "swp", "stp", "nav",
    "elss", "kim", "sid", "factsheet", "fact sheet", "exit load", "entry load", "load", "expense",
    "ter", "riskometer", "risk-o-meter", "risk o meter", "risk", "benchmark", "cas", "statement",
    "statements", "amfi", "sebi", "ppfas", "parag", "parikh", "lock-in", "lock in", "lockin",
    "redeem", "redemption", "units", "unit", "switch", "direct plan", "regular plan", "plan",
    "plans", "folio", "kyc", "invest", "investing", "investment", "investor", "investors",
    "portfolio", "aum", "idcw", "dividend", "nfo", "lumpsum", "lump sum", "80c", "tax", "capital gain",
    "capital gains", "capital-gain", "capital-gains", "nominee", "nomination", "fund manager",
    "allotment", "purchase", "minimum", "equity", "debt", "hybrid", "flexi", "flexi cap",
    "large cap", "conservative", "elss", "tri", "index", "nifty", "crisil", "categorization",
    "categorisation", "category", "cams", "kfintech", "rta", "demat", "account statement",
    "grievance", "complaint", "investor charter", "arbitrage", "liquid", "allocation",
)
_MF_VOCAB = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in MF_VOCABULARY) + r")\b")


def classify_intent(text: str) -> Intent:
    t = normalize(text)
    perf_text = _NON_INVESTMENT_RETURNS.sub(" ", t)
    if _PERFORMANCE.search(perf_text):
        return "performance"
    if _ADVICE.search(t):
        return "advice"
    if _OTHER_AMC.search(t) or _NON_MF_PRODUCTS.search(t) or not _MF_VOCAB.search(t):
        return "out_of_scope"
    return "factual"


if __name__ == "__main__":
    q = " ".join(sys.argv[1:])
    pii = detect_pii(q)
    print(f"pii={pii}" if pii else f"pii=[] intent={classify_intent(q)}")
