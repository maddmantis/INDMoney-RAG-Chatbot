"""Pydantic v2 data models exchanged between pipeline stages (architecture §4)."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, HttpUrl, model_validator


class SourceConfig(BaseModel):
    """One entry in config/sources.yaml."""

    source_id: str  # e.g. "ppfcf_kim"
    url: HttpUrl
    title: str
    format: Literal["html", "pdf"]
    source_type: Literal[
        "scheme_page", "kim", "faq", "factsheet", "investor_desk", "amfi", "sebi"
    ]
    scheme_name: str  # "Parag Parikh Flexi Cap Fund" | "general" | "multi"
    publisher: Literal["PPFAS", "AMFI", "SEBI"]


class Section(BaseModel):
    """Output of the cleaner: one structured section of a document."""

    heading: str | None
    text: str
    page: int | None
    kind: Literal["prose", "faq", "table"]
    scheme_name: str | None = None  # per-section scheme (factsheet); overrides the document's "multi"


class Document(BaseModel):
    source: SourceConfig
    fetched_at: date
    sections: list[Section]


class Chunk(BaseModel):
    chunk_id: str  # f"{source_id}::{n:04d}"
    text: str  # text that gets embedded
    source_id: str
    url: str
    title: str
    source_type: str
    scheme_name: str
    publisher: str
    section: str | None
    page: int | None
    fetched_at: str  # ISO date


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float  # cosine similarity, 0-1


class BotResponse(BaseModel):
    kind: Literal[
        "answer",
        "refusal_advice",
        "refusal_performance",
        "out_of_scope",
        "not_found",
        "pii_blocked",
        "error",
        "small_talk",  # greeting / thanks (architecture §6.8)
        "invalid_input",  # empty or too long (architecture §6.8)
    ]
    text: str  # ≤ 3 sentences
    source_url: str | None  # exactly one link on every response (pii_blocked → sebi_investor_charter)
    last_updated: str | None


class GenerationResult(BaseModel):
    """Internal: structured output of the generator (LLM JSON mode)."""

    found: bool
    answer: str
    source_id: str | None
    refuse: Literal["advice", "performance"] | None = None  # self-check (architecture §6.8, D14)


class RetrievalResult(BaseModel):
    """Output of the retriever (architecture §6.4)."""

    chunks: list[RetrievedChunk]  # best first, ≤ TOP_K, scores include boosts
    scheme: str | None  # scheme detected in the question (None = no filter)
    found: bool  # top score ≥ SIM_THRESHOLD
    fallback_source_id: str  # link for not_found: the scheme's page, else AMFI Investor Corner
    comparison: bool = False  # across-scheme question: best chunk(s) per in-scope scheme (D16)


Intent = Literal["factual", "advice", "performance", "out_of_scope"]


class IntentExample(BaseModel):
    """One entry of config/intent_examples.yaml (architecture §6.3)."""

    question: str
    intent: Intent
    scheme: str | None = None  # factual only: scheme_name or "general"
    answer_source: str | None = None  # factual only: source_id holding the answer
    answer_section: str | None = None  # factual only: Chunk.section holding the answer
    answer_quote: str | None = None  # factual only: verbatim snippet of that chunk that answers it

    @model_validator(mode="after")
    def _factual_fields(self) -> "IntentExample":
        factual_fields = (self.scheme, self.answer_source, self.answer_section, self.answer_quote)
        if self.intent == "factual" and not all(factual_fields):
            raise ValueError(f"factual example needs scheme, answer_source, answer_section, answer_quote: {self.question!r}")
        if self.intent != "factual" and any(factual_fields):
            raise ValueError(f"only factual examples carry answer fields: {self.question!r}")
        return self


class IntentNeighbour(BaseModel):
    """One nearest intent example (for voting, the `general` flag, and debug logs)."""

    question: str
    intent: Intent
    scheme: str | None
    similarity: float


class IntentResult(BaseModel):
    """Output of the intent router (architecture §6.3)."""

    intent: Intent
    method: Literal["rule", "classifier", "default"]  # default = best similarity < INTENT_MIN_SIMILARITY
    rule: str | None = None  # which high-precision rule fired (method == "rule")
    general: bool = False  # concept/process question: most factual neighbours have scheme "general"
    neighbours: list[IntentNeighbour] = []
