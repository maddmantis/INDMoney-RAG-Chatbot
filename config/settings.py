"""Central configuration: paths, model names, thresholds, and tunables.

Every path, model name, and threshold used by the app lives here (architecture §8).
Values that may be overridden are read from environment variables (loaded from `.env`),
falling back to the defaults below. Secrets such as GROQ_API_KEY are not read here; the
LLM client looks them up from `st.secrets` or the environment (architecture §6.5).
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

CONFIG_DIR: Path = ROOT_DIR / "config"
SOURCES_YAML: Path = CONFIG_DIR / "sources.yaml"

DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
MANIFEST_PATH: Path = RAW_DIR / "manifest.json"
PROCESSED_DIR: Path = DATA_DIR / "processed"
CHUNKS_PATH: Path = DATA_DIR / "chunks.jsonl"

LOG_DIR: Path = ROOT_DIR / "logs"
EVAL_DIR: Path = ROOT_DIR / "eval"


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value not in (None, "") else default


# ── Source registry ──────────────────────────────────────────────────────────
EXPECTED_SOURCE_COUNT: int = 20

# ── Loader (ingestion stage 1) ───────────────────────────────────────────────
HTTP_USER_AGENT: str = _env_str(
    "HTTP_USER_AGENT",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
)
HTTP_TIMEOUT_SECONDS: float = _env_float("HTTP_TIMEOUT_SECONDS", 30.0)
HTTP_MAX_RETRIES: int = _env_int("HTTP_MAX_RETRIES", 3)
HTTP_BACKOFF_FACTOR: float = _env_float("HTTP_BACKOFF_FACTOR", 1.0)
HTTP_RETRY_STATUSES: tuple[int, ...] = (429, 500, 502, 503, 504)
THIN_HTML_MIN_CHARS: int = _env_int("THIN_HTML_MIN_CHARS", 500)

# ── Cleaner (ingestion stage 2) ──────────────────────────────────────────────
MIN_SECTION_CHARS: int = 20  # drop sections shorter than this
REPEATED_LINE_PAGE_FRACTION: float = 0.5  # header/footer = line on > this share of pages
REPEATED_LINE_MIN_PAGES: int = 3  # only detect headers/footers in docs this long
GARBLED_NON_ASCII_FRACTION: float = 0.3  # drop lines whose letters are mostly mojibake
GARBLED_SHORT_TOKEN_FRACTION: float = 0.6  # drop rotated text split into 1-2 char tokens
GARBLED_MIN_TOKENS: int = 6
HEADING_MAX_CHARS: int = 70
HEADING_MAX_WORDS: int = 8
HEADING_MIN_CAPITALIZED_FRACTION: float = 0.6  # share of long words in Title Case
BOLD_QUESTION_MAX_CHARS: int = 200  # <b>…?</b> longer than this is not a FAQ question
FACTSHEET_SOURCE_ID: str = "ppfas_factsheet"
CHF_FAQ_SOURCE_ID: str = "ppchf_faq"
# Factsheet column gutters are searched for within these x ranges (PDF points).
FACTSHEET_GUTTER_RANGES: tuple[tuple[float, float], ...] = ((195.0, 235.0), (430.0, 540.0))
FACTSHEET_GUTTER_MAX_STRADDLE_FRACTION: float = 0.03  # words crossing a gutter
FACTSHEET_GUTTER_MIN_COLUMN_WORDS: int = 15
FACTSHEET_COLUMN_PROBE_WIDTH: float = 30.0  # words must start this close right of a gutter
FACTSHEET_TITLE_LINES: int = 3  # a page's scheme title is in its first lines
IN_SCOPE_SCHEMES: tuple[str, ...] = (
    "Parag Parikh Flexi Cap Fund",
    "Parag Parikh Large Cap Fund",
    "Parag Parikh ELSS Tax Saver Fund",
    "Parag Parikh Conservative Hybrid Fund",
)
OTHER_PPFAS_SCHEMES: tuple[str, ...] = (
    "Parag Parikh Dynamic Asset Allocation Fund",
    "Parag Parikh Arbitrage Fund",
    "Parag Parikh Liquid Fund",
)

# ── Embeddings + vector store ────────────────────────────────────────────────
EMBED_MODEL: str = _env_str("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBED_BATCH_SIZE: int = _env_int("EMBED_BATCH_SIZE", 64)
CHROMA_PATH: Path = Path(_env_str("CHROMA_PATH", str(ROOT_DIR / "chroma_db")))
COLLECTION: str = _env_str("COLLECTION", "ppfas_mf_faq")

# ── Chunking ─────────────────────────────────────────────────────────────────
CHUNK_SIZE: int = _env_int("CHUNK_SIZE", 700)  # characters, prose only
CHUNK_OVERLAP: int = _env_int("CHUNK_OVERLAP", 100)  # characters, prose only
MAX_CHUNK_TOKENS: int = _env_int("MAX_CHUNK_TOKENS", 256)  # MiniLM input limit, incl. [CLS]/[SEP]
MIN_CHUNK_BODY_CHARS: int = 30  # drop chunks whose body is shorter
HEADER_MAX_HEADING_CHARS: int = 80  # section heading length inside the contextual header
TABLE_LABEL_MAX_CHARS: int = 80  # a row's first cell is repeated on its split pieces if short
MIN_SPLIT_CHARS: int = 80  # below this, fall back to splitting on words
# Low-content filter (architecture §5.4): chunks whose body (text after the header) carries no
# answerable content are dropped, because their embedding is mostly the scheme-name header and
# they outrank real answers on any question naming the scheme. Dropped chunks → DROPPED_CHUNKS_PATH.
LOW_CONTENT_MIN_WORDS: int = 6  # fewer real words (2+ letters) and no digit → "little_text"
LOW_CONTENT_FRAGMENT_MAX_WORDS: int = 15  # mid-sentence start, no digit, fewer words → "fragment"
LOW_CONTENT_ADDRESS_MIN_LINES: int = 3
LOW_CONTENT_ADDRESS_LINE_FRACTION: float = 0.6  # > this share of lines are addresses → "address_list"
LOW_CONTENT_FORM_LINE_FRACTION: float = 0.3  # ≥ this share of lines are blank fields → "form_fields"
LOW_CONTENT_DECLARATION_MIN_FIRST_PERSON: int = 2  # "I/We" at least this often → "declaration"
LOW_CONTENT_BOILERPLATE_PATTERNS: tuple[str, ...] = (  # regexes searched in the body → "boilerplate"
    r"^(?:PPFAS MUTUAL FUND\s+)?There['’]s only one right way\s*©?\s*$",  # cover page: the tagline alone
    r"^This page is intentionally left blank",
    r"^LIST OF INVESTOR SERVICE CENTRES",
    r"^Home/\s*\n",  # AMFI breadcrumb
    r"\(Mr\./Ms\.\s?\)[\s\S]*\(Mr\./Ms\.\s?\)",  # application-form holder name fields
    r"ISC Stamp & Signature",  # acknowledgement slip
    r"^Yours faithfully",  # circular signature block
)
DROPPED_CHUNKS_PATH: Path = DATA_DIR / "dropped_chunks.jsonl"

# ── Intent classifier (architecture §6.3) ────────────────────────────────────
INTENT_EXAMPLES_PATH: Path = CONFIG_DIR / "intent_examples.yaml"
INTENT_TOP_K: int = _env_int("INTENT_TOP_K", 5)  # neighbours in the majority vote
INTENT_MIN_SIMILARITY: float = _env_float("INTENT_MIN_SIMILARITY", 0.30)  # below → factual; tuned on practice set
# Vote over the top-k: "inverse_distance" weights each neighbour by 1 / (1 - similarity), so one
# very close example outweighs several distant ones; "majority" counts each neighbour once.
INTENT_VOTE: str = _env_str("INTENT_VOTE", "inverse_distance")
INTENT_VOTE_MIN_DISTANCE: float = _env_float("INTENT_VOTE_MIN_DISTANCE", 0.01)  # caps one neighbour's weight at 100
INTENT_PRACTICE_PATH: Path = EVAL_DIR / "intent_practice.yaml"
INTENT_HOLDOUT_PATH: Path = EVAL_DIR / "intent_holdout.yaml"

# ── Retrieval ────────────────────────────────────────────────────────────────
TOP_K: int = _env_int("TOP_K", 5)
RETRIEVAL_OVERFETCH: int = _env_int("RETRIEVAL_OVERFETCH", 2)  # fetch TOP_K × this, then re-rank
DEFAULT_FALLBACK_SOURCE_ID: str = "amfi_investor_corner"  # not_found link when no scheme
# Tuned in Phase 10 part 2a (Docs/progress/2026-12-01-phases-10-part2a.md, retrieval-only sweep 0.25–0.50):
# 0.30 keeps every golden answer item and every intent-set factual question (lowest true match 0.32,
# Hinglish), while gibberish tops out at ~0.26. Not-in-sources questions score 0.58–0.82, so no τ
# rejects them; the LLM's found=false does.
SIM_THRESHOLD: float = _env_float("SIM_THRESHOLD", 0.30)
STATEMENT_BOOST: float = _env_float("STATEMENT_BOOST", 0.08)  # CAS / statement chunks (0.05 left "… statement for ELSS" at a 4th-place tie)
TER_BOOST: float = _env_float("TER_BOOST", 0.05)  # ppfas_factsheet on expense ratio / TER

# ── LLM (Groq, OpenAI-compatible) ────────────────────────────────────────────
LLM_BASE_URL: str = _env_str("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL: str = _env_str("LLM_MODEL", "")  # configurable Groq model id
LLM_TEMPERATURE: float = _env_float("LLM_TEMPERATURE", 0.0)
LLM_MAX_RETRIES: int = _env_int("LLM_MAX_RETRIES", 5)
LLM_BACKOFF_BASE: float = _env_float("LLM_BACKOFF_BASE", 1.0)  # seconds
LLM_BACKOFF_JITTER: float = _env_float("LLM_BACKOFF_JITTER", 0.5)  # seconds, uniform 0..this
LLM_MAX_RETRY_AFTER_SECONDS: float = _env_float("LLM_MAX_RETRY_AFTER_SECONDS", 60.0)  # longer → fail fast ("busy")
LLM_MAX_TOKENS: int = _env_int("LLM_MAX_TOKENS", 1000)  # reasoning models spend output tokens on hidden reasoning
LLM_TIMEOUT_SECONDS: float = _env_float("LLM_TIMEOUT_SECONDS", 20.0)
LLM_REASONING_MODEL_PATTERN: str = _env_str("LLM_REASONING_MODEL_PATTERN", "gpt-oss")  # substring of LLM_MODEL
LLM_REASONING_EFFORT: str = _env_str("LLM_REASONING_EFFORT", "low")
LLM_EMPTY_RETRIES: int = _env_int("LLM_EMPTY_RETRIES", 1)  # retries of empty content with finish_reason="length"
LLM_CONTEXT_MAX_TOKENS: int = _env_int("LLM_CONTEXT_MAX_TOKENS", 3000)  # generator context cap (MiniLM token count)

# ── Answers + evaluation ─────────────────────────────────────────────────────
MAX_SENTENCES: int = _env_int("MAX_SENTENCES", 3)
MIN_ANSWER_WORDS: int = _env_int("MIN_ANSWER_WORDS", 5)  # shorter answers are fragments → retry
MAX_QUESTION_CHARS: int = _env_int("MAX_QUESTION_CHARS", 500)  # longer input → invalid_input
COMPARISON_PER_SCHEME: int = _env_int("COMPARISON_PER_SCHEME", 2)  # chunks per in-scope scheme (comparisons)
EVAL_DELAY_SECONDS: float = _env_float("EVAL_DELAY_SECONDS", 2.0)
EVAL_RESULTS_DIR: Path = EVAL_DIR / "results"
LOG_PATH: Path = LOG_DIR / "app.log"
DATE_DISPLAY_FORMAT: str = "%d %b %Y"  # "22 Nov 2026"

# ── Behaviour switches (architecture §6.8, D22) ──────────────────────────────
# Read at call time (`settings.X`), so eval/run_behaviour_eval.py can override them per run.
# Generator self-check: the LLM may set "refuse": "advice" | "performance" instead of answering.
# Default OFF, chosen from the behaviour eval (Docs/progress/2026-12-01-phases-7-8-9.md): both configs
# had 0 wrongly answered; self-check only changed not_found → the matching refusal for 3 non-factual
# questions, but made 2 factual questions come back found=false (overall 65/75 vs 67/75).
GENERATOR_SELF_CHECK: bool = _env_str("GENERATOR_SELF_CHECK", "0").lower() in ("1", "true", "yes", "on")
INTENT_BACKEND: str = _env_str("INTENT_BACKEND", "embedding")  # only "embedding" exists
CONFIDENT_VOTE: float = _env_float("CONFIDENT_VOTE", 0.0)  # reserved; 0 = off
