"""Query pipeline: orchestrates A → F and returns a BotResponse (architecture §6.1, §6.8, §9).

    A  detect_pii                     → pii_blocked (before anything is logged)
       input limits                   → invalid_input (empty / > MAX_QUESTION_CHARS)
       small talk                     → small_talk
       embed the question once
    B  classify_intent (rules + kNN)  → refusal / out_of_scope templates
    C  retriever.search               → not_found (with fallback link)
    D  generate                       → refuse (self-check) → refusal template
    E  validator.check                → retry once → not_found
    F  formatter.render               → answer + one source link + Last updated

LLM failures: `LLMUnavailable` (429 / timeout / outage after backoff) → "busy" error text;
any other exception → generic error text. Only the exception type is logged.

Dependencies (embedder, intent index, retriever, LLM client, source dates) are injected via
`Deps`, or loaded lazily once, so the UI can cache them and tests can stub them.

Debug CLI: `python -m app.query.pipeline "question"`.
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

from app.llm.client import LLMClient, LLMEmptyResponse, LLMUnavailable
from app.models import BotResponse, GenerationResult, IntentResult, RetrievalResult
from app.query.formatter import render, render_template
from app.query.generator import RETRY_INSTRUCTION, generate
from app.query.guardrails import classify_intent, detect_pii, is_small_talk
from app.query.intent_classifier import IntentIndex
from app.query.validator import ValidationOutcome, check
from config import settings

log = logging.getLogger("indmoney.pipeline")

DATE_RETRY_INSTRUCTION = (
    "Your previous answer omitted the \"as on\" date. Answer again strictly from the context and "
    "state the month and year (from the date in the block or its title)."
)
FRAGMENT_RETRY_INSTRUCTION = (
    "Your previous answer was a fragment or a copied label. Answer again strictly from the context, "
    "in complete sentences."
)
RETRY_INSTRUCTIONS = {"date_missing": DATE_RETRY_INSTRUCTION, "fragment": FRAGMENT_RETRY_INSTRUCTION}
INTENT_TEMPLATES = {"advice": "refusal_advice", "performance": "refusal_performance", "out_of_scope": "out_of_scope"}
RULE_TEMPLATES = {"other_ppfas_scheme": "out_of_scope_scheme"}
REFUSE_TEMPLATES = {"advice": "refusal_advice", "performance": "refusal_performance"}
VALIDATION_TEMPLATES = {"advice": "refusal_advice", "performance": "refusal_performance"}


def setup_logging() -> None:
    """File log at LOG_PATH (git-ignored), configured once."""
    logger = logging.getLogger("indmoney")
    if any(isinstance(h, logging.FileHandler) for h in logger.handlers):
        return
    settings.LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(settings.LOG_PATH, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


@dataclass
class Deps:
    """Heavy dependencies; any left as None are loaded lazily on first use."""

    embed: Callable[[str], Sequence[float]] | None = None
    index: IntentIndex | None = None
    retrieve: Callable[[str, Sequence[float], bool], RetrievalResult] | None = None
    llm: LLMClient | None = None
    fetched_at: Callable[[str], str | None] | None = None

    def get_embed(self) -> Callable[[str], Sequence[float]]:
        if self.embed is None:
            from app.ingestion.embedder import embed_query

            self.embed = embed_query
        return self.embed

    def get_index(self) -> IntentIndex:
        if self.index is None:
            from app.query.intent_classifier import load_index

            self.index = load_index()
        return self.index

    def get_retrieve(self) -> Callable[[str, Sequence[float], bool], RetrievalResult]:
        if self.retrieve is None:
            from app.query.retriever import search

            self.retrieve = lambda q, v, general: search(q, v, general=general)
        return self.retrieve

    def get_llm(self) -> LLMClient:
        if self.llm is None:
            from app.llm.client import get_llm_client

            self.llm = get_llm_client()
        return self.llm

    def get_fetched_at(self) -> Callable[[str], str | None]:
        if self.fetched_at is None:
            from app.ingestion.store import source_fetched_at

            self.fetched_at = source_fetched_at
        return self.fetched_at


_default_deps: Deps | None = None


def default_deps() -> Deps:
    global _default_deps
    if _default_deps is None:
        _default_deps = Deps()
    return _default_deps


@dataclass
class Trace:
    """What happened to one question (for logs, the eval, and debugging). Never holds PII."""

    stage: str = ""  # where the response was decided
    template: str | None = None
    intent: IntentResult | None = None
    retrieved: list[tuple[str, float]] = field(default_factory=list)
    generations: list[GenerationResult] = field(default_factory=list)
    validations: list[str] = field(default_factory=list)
    error: str | None = None
    daily_limit: bool = False  # LLMUnavailable because a per-day Groq limit was hit
    latency_ms: int = 0

    @property
    def llm_calls(self) -> int:
        return len(self.generations)


def _validate_with_retry(
    question: str, retrieval: RetrievalResult, deps: Deps, trace: Trace
) -> tuple[ValidationOutcome, GenerationResult]:
    """Generate → check; on `retry`, generate once more with a corrective instruction."""
    self_check = settings.GENERATOR_SELF_CHECK
    llm = deps.get_llm()
    first = generate(question, retrieval.chunks, llm, self_check=self_check)
    trace.generations.append(first)
    if first.refuse:
        return ValidationOutcome(status="ok", reason=f"refuse:{first.refuse}"), first
    outcome = check(first, retrieval.chunks, question)
    trace.validations.append(outcome.reason or outcome.status)
    if outcome.status != "retry":
        return outcome, first
    instruction = RETRY_INSTRUCTIONS.get(outcome.reason or "", RETRY_INSTRUCTION)
    second = generate(question, retrieval.chunks, llm, self_check=self_check, extra_instruction=instruction)
    trace.generations.append(second)
    if second.refuse:
        return ValidationOutcome(status="ok", reason=f"refuse:{second.refuse}"), second
    outcome2 = check(second, retrieval.chunks, question)
    trace.validations.append(outcome2.reason or outcome2.status)
    if outcome2.status != "retry":
        return outcome2, second
    if outcome.reason == "date_missing":  # first answer passed every hard check; keep it
        return ValidationOutcome(status="ok", answer=outcome.answer, reason="date_missing_kept"), first
    if outcome2.reason == "date_missing":
        return ValidationOutcome(status="ok", answer=outcome2.answer, reason="date_missing_kept"), second
    return ValidationOutcome(status="not_found", reason=f"retry_failed:{outcome2.reason}"), second


def _run(question: str, deps: Deps, trace: Trace) -> BotResponse:
    fetched_at = deps.get_fetched_at()

    def template(name: str, source_id: str | None = None, stage: str = "") -> BotResponse:
        trace.template, trace.stage = name, stage
        return render_template(name, source_id, fetched_at)

    q = question.strip()
    if not q:
        return template("empty_input", stage="input")
    if len(q) > settings.MAX_QUESTION_CHARS:
        return template("too_long", stage="input")
    if is_small_talk(q):
        return template("small_talk", stage="small_talk")

    vector = deps.get_embed()(q)
    intent = classify_intent(q, vector, index=deps.get_index())
    trace.intent = intent
    if intent.intent != "factual":
        name = RULE_TEMPLATES.get(intent.rule or "", INTENT_TEMPLATES[intent.intent])
        return template(name, stage="intent")

    retrieval = deps.get_retrieve()(q, vector, intent.general)
    trace.retrieved = [(rc.chunk.source_id, round(rc.score, 3)) for rc in retrieval.chunks]
    if not retrieval.found:
        return template("not_found", retrieval.fallback_source_id, stage="retrieval")

    outcome, result = _validate_with_retry(q, retrieval, deps, trace)
    if result.refuse:
        return template(REFUSE_TEMPLATES[result.refuse], stage="self_check")
    if outcome.status in VALIDATION_TEMPLATES:
        return template(VALIDATION_TEMPLATES[outcome.status], stage="validator")
    if outcome.status == "not_found":
        return template("not_found", retrieval.fallback_source_id, stage="generation")
    trace.stage = "answer"
    return render(outcome.answer, result.source_id or "", retrieval.chunks)


def answer_with_trace(question: str, deps: Deps | None = None) -> tuple[BotResponse, Trace]:
    """Answer one question; also return what happened (never containing a PII message)."""
    start = time.perf_counter()
    trace = Trace()
    deps = deps or default_deps()
    if detect_pii(question):  # first, before anything is logged, stored or sent
        trace.stage, trace.template = "pii", "pii_blocked"
        response = render_template("pii_blocked", fetched_at=deps.get_fetched_at())
        trace.latency_ms = int((time.perf_counter() - start) * 1000)
        log.info("kind=pii_blocked latency_ms=%d", trace.latency_ms)  # no text, no PII types
        return response, trace
    try:
        response = _run(question, deps, trace)
    except LLMUnavailable as exc:
        trace.stage, trace.template, trace.error = "llm", "llm_busy", type(exc).__name__
        trace.daily_limit = exc.daily_limit
        response = render_template("llm_busy", fetched_at=deps.get_fetched_at())
    except LLMEmptyResponse as exc:
        trace.stage, trace.template, trace.error = "llm", "error", type(exc).__name__
        response = render_template("error", fetched_at=deps.get_fetched_at())
    except Exception as exc:  # never surface a stack trace to the user
        trace.stage, trace.template, trace.error = "error", "error", type(exc).__name__
        response = render_template("error", fetched_at=deps.get_fetched_at())
    trace.latency_ms = int((time.perf_counter() - start) * 1000)
    intent = trace.intent
    log.info(
        "question=%r intent=%s method=%s rule=%s retrieved=%s validations=%s kind=%s template=%s "
        "error=%s latency_ms=%d",
        question[: settings.MAX_QUESTION_CHARS],
        intent.intent if intent else None, intent.method if intent else None, intent.rule if intent else None,
        trace.retrieved, trace.validations, response.kind, trace.template, trace.error, trace.latency_ms,
    )
    return response, trace


def answer(question: str, deps: Deps | None = None) -> BotResponse:
    """The bot's response to one question (single-turn)."""
    return answer_with_trace(question, deps)[0]


def main(argv: list[str] | None = None) -> int:
    from app.query.formatter import to_markdown

    args = sys.argv[1:] if argv is None else argv
    if not args:
        print('usage: python -m app.query.pipeline "question" ["question" ...]')
        return 2
    setup_logging()
    for q in args:
        response, trace = answer_with_trace(q)
        print(f"Q: {q}\n[{response.kind} | stage={trace.stage} | {trace.latency_ms} ms]\n"
              f"{to_markdown(response).replace('  ', '')}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
