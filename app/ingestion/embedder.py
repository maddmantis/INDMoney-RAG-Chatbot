"""Stage 4: Embedder. The single all-MiniLM-L6-v2 instance shared by ingestion and query.

Architecture §5.5 / D3: vectors are computed here only (never by Chroma), normalized, on
CPU, so ingestion and retrieval can never use different models. Nothing else in the app
may instantiate SentenceTransformer.
"""

from __future__ import annotations

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from config.settings import EMBED_BATCH_SIZE, EMBED_MODEL


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    """The process-wide SentenceTransformer, loaded on first use."""
    return SentenceTransformer(EMBED_MODEL, device="cpu")


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Normalized 384-d vectors, one per text."""
    if not texts:
        return []
    vectors = get_embedder().encode(
        texts,
        batch_size=EMBED_BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
