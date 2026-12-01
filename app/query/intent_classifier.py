"""Query B (step 2): embedding nearest-neighbour intent classifier (architecture §6.3, D4).

The examples in config/intent_examples.yaml are embedded once with the shared embedder
(app/ingestion/embedder.py) and kept in memory as a normalized matrix. Not in ChromaDB.
`classify(vector)` scores the question vector against every example (dot product, which is
cosine similarity because all vectors are normalized), takes the top INTENT_TOP_K, and:

- best similarity < INTENT_MIN_SIMILARITY → "factual" (method="default");
- otherwise a vote over the top k (INTENT_VOTE):
  "inverse_distance" (default) sums 1 / max(1 - similarity, INTENT_VOTE_MIN_DISTANCE) per intent,
  so closer neighbours count more; "majority" counts neighbours, ties broken by summed similarity.

`general` is true when most factual neighbours have scheme "general" (a concept or process
question); the retriever then also searches the general AMFI / SEBI / Investor Desk chunks.

Run alone: `python -m app.query.intent_classifier "question" ["question" ...]`.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import yaml

from app.models import Intent, IntentExample, IntentNeighbour, IntentResult
from config.settings import (
    INTENT_EXAMPLES_PATH,
    INTENT_MIN_SIMILARITY,
    INTENT_TOP_K,
    INTENT_VOTE,
    INTENT_VOTE_MIN_DISTANCE,
)

GENERAL = "general"
FALLBACK_INTENT: Intent = "factual"


@dataclass(frozen=True)
class IntentIndex:
    examples: tuple[IntentExample, ...]
    matrix: np.ndarray  # (n_examples, dim), rows L2-normalized


def load_examples(path: Path = INTENT_EXAMPLES_PATH) -> list[IntentExample]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    return [IntentExample.model_validate(item) for item in raw]


def build_index(examples: Sequence[IntentExample], vectors: Sequence[Sequence[float]]) -> IntentIndex:
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.shape[0] != len(examples):
        raise ValueError(f"{len(examples)} examples but {matrix.shape[0]} vectors")
    return IntentIndex(examples=tuple(examples), matrix=matrix)


@lru_cache(maxsize=1)
def load_index() -> IntentIndex:
    """Embed the question bank once per process (the UI warms this at startup)."""
    from app.ingestion.embedder import embed_texts  # lazy: keeps model loading out of imports

    examples = load_examples()
    return build_index(examples, embed_texts([ex.question for ex in examples]))


VOTE_METHODS = ("inverse_distance", "majority")


def _vote(neighbours: list[IntentNeighbour], method: str = INTENT_VOTE) -> Intent:
    if method not in VOTE_METHODS:
        raise ValueError(f"INTENT_VOTE must be one of {VOTE_METHODS}, got {method!r}")
    counts: dict[str, int] = defaultdict(int)
    sims: dict[str, float] = defaultdict(float)
    weights: dict[str, float] = defaultdict(float)
    for n in neighbours:
        counts[n.intent] += 1
        sims[n.intent] += n.similarity
        weights[n.intent] += 1.0 / max(1.0 - n.similarity, INTENT_VOTE_MIN_DISTANCE)
    if method == "inverse_distance":
        return max(weights, key=lambda intent: weights[intent])  # type: ignore[return-value]
    return max(counts, key=lambda intent: (counts[intent], sims[intent]))  # type: ignore[return-value]


def _is_general(neighbours: list[IntentNeighbour]) -> bool:
    schemes = [n.scheme for n in neighbours if n.intent == "factual"]
    return bool(schemes) and sum(s == GENERAL for s in schemes) * 2 > len(schemes)


def classify(
    vector: Sequence[float],
    index: IntentIndex | None = None,
    top_k: int = INTENT_TOP_K,
    min_similarity: float = INTENT_MIN_SIMILARITY,
    vote: str = INTENT_VOTE,
) -> IntentResult:
    index = index or load_index()
    sims = index.matrix @ np.asarray(vector, dtype=np.float32)
    order = np.argsort(-sims)[:top_k]
    neighbours = [
        IntentNeighbour(
            question=index.examples[i].question,
            intent=index.examples[i].intent,
            scheme=index.examples[i].scheme,
            similarity=round(float(sims[i]), 4),
        )
        for i in order
    ]
    general = _is_general(neighbours)
    if not neighbours or neighbours[0].similarity < min_similarity:
        return IntentResult(intent=FALLBACK_INTENT, method="default", general=general, neighbours=neighbours)
    return IntentResult(intent=_vote(neighbours, vote), method="classifier", general=general, neighbours=neighbours)


def format_result(question: str, result: IntentResult) -> str:
    lines = [f"Q: {question}", f"intent={result.intent}  method={result.method}  general={result.general}"
             + (f"  rule={result.rule}" if result.rule else "")]
    for n in result.neighbours:
        lines.append(f"  {n.similarity:.3f}  {n.intent:12}  {n.question}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from app.ingestion.embedder import embed_query

    args = sys.argv[1:] if argv is None else argv
    if not args:
        print('usage: python -m app.query.intent_classifier "question" ["question" ...]')
        return 2
    for q in args:
        print(format_result(q, classify(embed_query(q))) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
