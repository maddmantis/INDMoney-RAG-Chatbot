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
    "from official AMFI and SEBI sources. For general investor education, see AMFI's "
    "investor resources."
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

EXAMPLE_QUESTIONS: list[str] = [
    "What is the expense ratio of Parag Parikh Flexi Cap Fund?",
    "What is the lock-in period for Parag Parikh ELSS Tax Saver Fund?",
    "How do I download my capital-gains statement?",
]

# Fixed link (source_id) for each templated BotResponse kind.
# not_found uses this only as a default; the retriever normally supplies a more
# specific fallback (the detected scheme's page).
TEMPLATE_SOURCE_IDS: dict[str, str] = {
    "refusal_advice": "amfi_investor_corner",
    "refusal_performance": "ppfas_factsheet",
    "out_of_scope": "amfi_investor_corner",
    "not_found": "amfi_investor_corner",
    "pii_blocked": "sebi_investor_charter",
    "error": "amfi_investor_corner",
}

TEMPLATE_TEXT: dict[str, str] = {
    "refusal_advice": ADVICE_REFUSAL,
    "refusal_performance": PERFORMANCE_REFUSAL,
    "out_of_scope": OUT_OF_SCOPE,
    "not_found": NOT_FOUND,
    "pii_blocked": PII_BLOCKED,
    "error": ERROR,
}
