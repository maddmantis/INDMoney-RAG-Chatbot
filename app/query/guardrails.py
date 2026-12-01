"""Query A + B: PII detection and intent routing (architecture §6.2, §6.3, D4).

- `detect_pii(text)` runs first on the raw message and returns the *types* of personal
  data found (never the values), so callers can block the message before it is logged,
  stored or sent anywhere.
- `classify_intent(text, vector)` never calls an LLM. Step 1: a few high-precision rules
  (performance: cagr/xirr, "how much will I get …" → advice: "should I buy/sell/…", "good time
  to invest …" → out_of_scope: other PPFAS schemes, other AMCs, crypto and other non-MF products).
- `is_small_talk(text)`: greetings / thanks, answered by a template (architecture §6.8). Step 2: the embedding nearest-neighbour classifier
  (app/query/intent_classifier.py), using the question vector the pipeline already computed.

Run alone: `python -m app.query.guardrails "question"`.
"""

from __future__ import annotations

import re
import sys
from typing import Sequence

from app.models import Intent, IntentResult
from app.query import intent_classifier
from app.query.intent_classifier import IntentIndex

# ── A: PII guard ─────────────────────────────────────────────────────────────

_I = re.IGNORECASE
_ID_DOCS = r"pan|aadhaar|aadhar|account|acct|a/c|folio|uan"
# ID words for the "my <ID> is <value>" rule, in common spellings.
_MY_ID_WORDS = (
    r"pan|aadhaar|aadhar|adhaar|adhar|aadhhar|account|a/c|acct|folio|uan"
    r"|demat|dp\s*id|dp|card"
)
PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "PAN": re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", _I),
    "Aadhaar": re.compile(r"(?<![\d,.])[2-9][0-9]{3}[ -]?[0-9]{4}[ -]?[0-9]{4}(?![\d,.%])"),
    "phone": re.compile(r"(?<![\d,.])(?:\+?91[ -]?|0)?[6-9][0-9]{9}(?![\d,.%])"),
    "email": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", _I),
    # Only a credential keyword counts; "one time" alone is a lump-sum investment, not an OTP.
    "OTP": re.compile(
        r"\b(?:otp|password|passcode|pin)\b.{0,20}?(?<![\d,.])\d{4,8}(?![\d,.%])"
        r"|(?<![\d,.])\d{4,8}(?![\d,.%]).{0,20}?\b(?:otp|password|passcode|pin)\b",
        _I,
    ),
    "account/folio": re.compile(
        r"(?<![\d,.])\d{9,18}(?![\d,.%])"
        r"|\b(?:folio|a/c|acct|account)(?:\s*(?:no|number|num|#))?\.?\s*(?:is|:|-|#)?\s*[A-Z]{0,4}\d{4,}",
        _I,
    ),
    # A stated ID number, even in an invalid format: "MY PAN NUMBER IS UI87456", "PAN: X1234",
    # "Aadhaar no. 1234AB". The value must look like an ID (4+ letters/digits, at least one
    # digit), so "Is PAN mandatory for ELSS?" and "How do I update my PAN?" stay allowed.
    "ID number": re.compile(
        r"(?:\bmy\s+(?:" + _ID_DOCS + r")(?:\s+card)?(?:\s+(?:no\b\.?|number|num|#))?\s*(?:is\b|:|=|-|#)?"
        r"|\b(?:" + _ID_DOCS + r")(?:\s+card)?\s*(?:(?:no\b\.?|number|num|#)\s*(?:is\b|:|=|-)?|[:=#])"
        r")\s*(?=[A-Z0-9-]*\d)[A-Z0-9][A-Z0-9-]{3,}\b",
        _I,
    ),
    # Any value stated for "my/mine <ID word>", however short or malformed: "my aadhar is 89-",
    # "my PAN umber is 786", "my demat id: 12". Needs is / : / = and then a token with a digit,
    # so "How do I update my Aadhaar?" and "Do I need my PAN for KYC?" stay allowed.
    "stated ID": re.compile(
        r"\b(?:my|mine)\s+(?:" + _MY_ID_WORDS + r")(?:\s+(?:card|account|a/c|acct|id|no))?"
        r"(?:\s*(?:number|umber|num|no\b\.?|#))?\s*(?:is\b|:|=)\s*[^\s\d]*\d",
        _I,
    ),
}


def detect_pii(text: str) -> list[str]:
    """Types of PII present in `text` (e.g. ["PAN", "phone"]); empty if none. Never values."""
    return [kind for kind, pattern in PII_PATTERNS.items() if pattern.search(text)]


# ── B: Intent router ─────────────────────────────────────────────────────────
# Only rules whose keywords are unambiguous. Everything else goes to the classifier.


def normalize(text: str) -> str:
    """Lowercase, unify quotes, drop punctuation except - and %, collapse whitespace."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    text = re.sub(r"[^a-z0-9%\s'-]", " ", text)
    text = text.replace("'", "")
    return re.sub(r"\s+", " ", text).strip()


_PERFORMANCE_RULE = re.compile(r"\b(?:cagr|xirr)\b")
# Future-value projections ("how much will I get if I invest 10000 …"). Embeddings can't
# separate these from "can I invest 5000 …" (factual), but the phrasing is unambiguous.
_FUTURE_VALUE_RULE = re.compile(
    r"\bhow much (?:will|would) (?:i|we|it|my (?:money|investment|sip)) (?:get|earn|make|have|grow|become|be worth)\b"
)
# "should I buy / sell / invest …": opinion phrasing plus an investing action. "How should I
# redeem?" is a process question and is left to the classifier.
_ADVICE_VERBS = (
    r"buy|sell|invest|exit|hold|redeem|switch|continue|stop|start|put|go for|choose|pick|keep"
    r"|add|book profits?|withdraw|enter|increase|reduce|top up"
)
_ADVICE_RULE = re.compile(
    rf"(?<!\bhow )\bsh(?:ould|ud|ld) (?:i|we)\b(?: (?:still|just|now|really|also))? (?:{_ADVICE_VERBS})\b"
)
# "Is now a good time to invest …?": market-timing advice (D12). Needs "time to" + an action,
# so process questions ("When can I redeem?", "How much time to process a redemption?") don't match.
_GOOD_TIME_RULE = re.compile(
    r"\b(?:good|right|best|ideal|correct|perfect|wise|smart|bad|wrong|better) time to "
    r"(?:invest|enter|exit|buy|sell|start|redeem|switch|get in|get out|put (?:money|more)|add|book)\b"
)
# Other PPFAS schemes that are out of scope (D15). Name, short code, or "the/your liquid fund";
# concept questions ("What is a liquid fund?", "liquid fund category") don't match.
_OTHER_PPFAS_SCHEME_RULE = re.compile(
    r"\b(?:parag parikh|ppfas|pp)(?: mutual fund)? (?:liquid|arbitrage|dynamic asset allocation)\b"
    r"|\b(?:pplf|ppaf|ppdaaf|ppdaf)\b"
    r"|\b(?:the|your|ppfass|ppfas) (?:liquid|arbitrage|dynamic asset allocation) (?:fund|scheme)\b(?! categor)"
)
OTHER_AMCS = (
    "hdfc", "sbi", "icici", "axis", "nippon", "kotak", "mirae", "quant", "quantum", "tata",
    "uti", "aditya birla", "birla sun life", "dsp", "franklin", "templeton", "motilal",
    "edelweiss", "invesco", "bandhan", "canara robeco", "hsbc", "baroda bnp", "sundaram",
    "lic mf", "lic mutual", "pgim", "mahindra manulife", "union mutual", "jm financial", "navi",
    "whiteoak", "360 one", "samco", "bajaj finserv mf", "bajaj finserv mutual", "helios",
    "old bridge", "trust mf", "iti mutual", "groww mutual", "zerodha fund",
)
_OTHER_AMC_RULE = re.compile(r"\b(?:" + "|".join(re.escape(a) for a in OTHER_AMCS) + r")\b")
_NON_MF_PRODUCT_RULE = re.compile(
    r"\bbitcoin|\bcrypto|\bethereum\b|\bdogecoin\b|\bnft\b|\bshare price\b|\bstock price\b"
    r"|\bintraday\b|\boptions trading\b|\bforex\b|\bgold price\b|\bipo\b|\blottery\b"
)

# (rule name, intent, pattern), checked in order; first hit wins.
INTENT_RULES: tuple[tuple[str, Intent, re.Pattern[str]], ...] = (
    ("cagr_xirr", "performance", _PERFORMANCE_RULE),
    ("future_value", "performance", _FUTURE_VALUE_RULE),
    ("should_i_action", "advice", _ADVICE_RULE),
    ("good_time", "advice", _GOOD_TIME_RULE),
    ("other_ppfas_scheme", "out_of_scope", _OTHER_PPFAS_SCHEME_RULE),
    ("other_amc", "out_of_scope", _OTHER_AMC_RULE),
    ("non_mf_product", "out_of_scope", _NON_MF_PRODUCT_RULE),
)


def match_rule(text: str) -> tuple[str, Intent] | None:
    """(rule name, intent) of the first high-precision rule that matches, else None."""
    t = normalize(text)
    for name, intent, pattern in INTENT_RULES:
        if pattern.search(t):
            return name, intent
    return None


# ── Small talk (architecture §6.8, D17) ──────────────────────────────────────
_SMALL_TALK_PHRASE = (
    r"hi+|hello+|hey+|hiya|yo|namaste|namaskar|good (?:morning|afternoon|evening|day)|greetings"
    r"|thanks?|thank you|thanku|thx|ty|ok|okay|cool|great|nice|awesome|bye|goodbye|see you"
    r"|how are you(?: doing)?|whats up|sup|who are you|what can you do|what do you do|help"
)
_SMALL_TALK_FILLER = r"there|bot|buddy|friend|again|a lot|so much|very much|all|everyone|team|sir|maam|today"
_SMALL_TALK_RE = re.compile(
    rf"^(?:(?:{_SMALL_TALK_PHRASE})(?: (?:{_SMALL_TALK_FILLER}))*\s*)+$"
)


def is_small_talk(text: str) -> bool:
    """Greeting / thanks / "who are you" with no question content."""
    t = normalize(text)
    return bool(t) and bool(_SMALL_TALK_RE.match(t))


INTENT_BACKENDS = ("embedding",)


def classify_intent(
    text: str, vector: Sequence[float] | None = None, index: IntentIndex | None = None
) -> IntentResult:
    """Rules first, then the classifier selected by INTENT_BACKEND (only "embedding").
    Pass the question's vector to avoid re-embedding."""
    from config import settings  # switches are read at call time (D22)

    if settings.INTENT_BACKEND not in INTENT_BACKENDS:
        raise ValueError(f"INTENT_BACKEND must be one of {INTENT_BACKENDS}, got {settings.INTENT_BACKEND!r}")
    if settings.CONFIDENT_VOTE:
        raise NotImplementedError("CONFIDENT_VOTE is reserved; only 0 (off) is supported")
    if vector is None:
        from app.ingestion.embedder import embed_query

        vector = embed_query(text)
    result = intent_classifier.classify(vector, index=index)
    hit = match_rule(text)
    if hit:  # keep the classifier's neighbours and general flag for logging / retrieval
        return result.model_copy(update={"intent": hit[1], "method": "rule", "rule": hit[0]})
    return result


if __name__ == "__main__":
    q = " ".join(sys.argv[1:])
    pii = detect_pii(q)
    if pii:
        print(f"pii={pii}")
    else:
        r = classify_intent(q)
        print(f"pii=[] intent={r.intent} method={r.method} rule={r.rule} general={r.general}")
        for n in r.neighbours:
            print(f"  {n.similarity:.3f}  {n.intent:12}  {n.question}")
