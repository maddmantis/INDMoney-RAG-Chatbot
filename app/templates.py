"""User-facing fixed text: welcome line, disclaimer, refusal / PII / fallback templates.

Text follows PRD §8 (response templates), FR-12 (example questions) and FR-13 (disclaimer).
Each template's link is given as a `source_id`; URLs are always looked up from the
registry (config/sources.yaml), never written here.
"""

from __future__ import annotations

WELCOME: str = "Hi! Ask me factual questions about PPFAS mutual funds."

DISCLAIMER: str = "Facts-only. No investment advice."

ADVICE_REFUSAL: str = (
    "I can only share factual information about mutual fund schemes and can't give "
    "investment advice or recommendations. To learn how to evaluate funds yourself, "
    "see AMFI's investor resources."
)

PERFORMANCE_REFUSAL: str = (
    "I don't compute or compare returns. You can see official performance data in the "
    "latest PPFAS factsheet."
)

OUT_OF_SCOPE: str = (
    "I can only answer factual questions about four PPFAS Mutual Fund schemes (Flexi Cap, "
    "Large Cap, ELSS Tax Saver and Conservative Hybrid) and general mutual fund topics "
    "from official AMFI and SEBI sources. For questions about the INDMoney app or your "
    "account, please contact INDMoney's in-app support. For general investor education, "
    "see AMFI's investor resources."
)

NOT_FOUND: str = (
    "I don't have that information in my official sources. "
    "The source below is the most relevant place to check."
)

PII_BLOCKED: str = (
    "For your safety, please don't share personal details like PAN, Aadhaar, account "
    "numbers, OTPs, email addresses, or phone numbers. Please rephrase your question "
    "without them."
)

ERROR: str = (
    "Sorry, something went wrong while looking that up. Please try again in a moment."
)

LLM_BUSY: str = (
    "Sorry, I'm a little busy right now and couldn't look that up. Please try again in a minute."
)

OUT_OF_SCOPE_SCHEME: str = (
    "I cover only four PPFAS Mutual Fund schemes: Flexi Cap, Large Cap, ELSS Tax Saver and "
    "Conservative Hybrid, so I can't share details of other PPFAS schemes. For general "
    "investor education, see AMFI's investor resources."
)

SMALL_TALK: str = (
    "Hi! I answer factual questions about four PPFAS Mutual Fund schemes (Flexi Cap, Large Cap, "
    "ELSS Tax Saver and Conservative Hybrid) and general mutual fund topics, with one official "
    "source per answer. Facts only, no investment advice: try asking about an exit load, "
    "expense ratio or lock-in."
)

EMPTY_INPUT: str = "Please type a question about PPFAS mutual funds, for example its exit load or lock-in."


def too_long_text(max_chars: int) -> str:
    return (
        f"Your question is a bit long. Please keep it under {max_chars} characters and ask "
        "one thing at a time."
    )


EXAMPLE_QUESTIONS: list[str] = [
    "What is the expense ratio of Parag Parikh Flexi Cap Fund?",
    "What is the lock-in period for Parag Parikh ELSS Tax Saver Fund?",
    "How do I download my capital-gains statement?",
]

# Each template: (BotResponse kind, text, fixed link source_id). Template names equal the
# kind except for variants (out_of_scope_scheme, llm_busy, empty_input, too_long).
# not_found's link is only a default; the retriever normally supplies a more specific
# fallback (the detected scheme's page).
TEMPLATES: dict[str, tuple[str, str, str]] = {
    "refusal_advice": ("refusal_advice", ADVICE_REFUSAL, "amfi_investor_corner"),
    "refusal_performance": ("refusal_performance", PERFORMANCE_REFUSAL, "ppfas_factsheet"),
    "out_of_scope": ("out_of_scope", OUT_OF_SCOPE, "amfi_investor_corner"),
    "out_of_scope_scheme": ("out_of_scope", OUT_OF_SCOPE_SCHEME, "amfi_investor_corner"),
    "not_found": ("not_found", NOT_FOUND, "amfi_investor_corner"),
    "pii_blocked": ("pii_blocked", PII_BLOCKED, "sebi_investor_charter"),
    "error": ("error", ERROR, "amfi_investor_corner"),
    "llm_busy": ("error", LLM_BUSY, "amfi_investor_corner"),
    "small_talk": ("small_talk", SMALL_TALK, "amfi_investor_corner"),
    "empty_input": ("invalid_input", EMPTY_INPUT, "amfi_investor_corner"),
    "too_long": ("invalid_input", "", "amfi_investor_corner"),  # text built from MAX_QUESTION_CHARS
}

TEMPLATE_SOURCE_IDS: dict[str, str] = {name: t[2] for name, t in TEMPLATES.items()}
TEMPLATE_KIND: dict[str, str] = {name: t[0] for name, t in TEMPLATES.items()}


def template_text(name: str) -> str:
    if name == "too_long":
        from config.settings import MAX_QUESTION_CHARS

        return too_long_text(MAX_QUESTION_CHARS)
    return TEMPLATES[name][1]


TEMPLATE_TEXT: dict[str, str] = {name: template_text(name) for name in TEMPLATES}


def template_response(
    name: str, source_id: str | None = None, last_updated: str | None = None
) -> "BotResponse":
    """A templated BotResponse with exactly one link, looked up from the registry.

    `name` is a template name (usually the BotResponse kind; see TEMPLATES for variants).
    `source_id` overrides the template's fixed link (e.g. the retriever's not_found
    fallback). `last_updated` is filled in by the formatter when known.
    """
    from app.ingestion.registry import get_source
    from app.models import BotResponse

    if name not in TEMPLATES:
        raise ValueError(f"unknown template: {name}")
    src = get_source(source_id or TEMPLATE_SOURCE_IDS[name])
    return BotResponse(
        kind=TEMPLATE_KIND[name], text=template_text(name), source_url=str(src.url),
        last_updated=last_updated,
    )
