"""Stage 5: Store. ChromaDB wrapper (architecture §5.6, D3, D11).

- Persistent client at CHROMA_PATH, collection COLLECTION in cosine space.
- Embeddings are always passed in explicitly; the collection has no embedding function.
- Idempotent upsert: per source, delete all its vectors, then add the new ones.
- Chroma metadata can't hold None, so None is stored as "" and turned back on read.
- Chroma returns cosine *distance*; `query` reports similarity = 1 - distance.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from typing import Any

import chromadb
from chromadb.config import Settings

from app.models import Chunk, RetrievedChunk
from config.settings import CHROMA_PATH, COLLECTION

_NULLABLE = ("section", "page")  # Chunk fields that may be None


@lru_cache(maxsize=1)
def _client() -> chromadb.ClientAPI:
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(CHROMA_PATH), settings=Settings(anonymized_telemetry=False)
    )


def get_collection() -> chromadb.Collection:
    return _client().get_or_create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None
    )


def _to_metadata(chunk: Chunk) -> dict[str, str | int]:
    meta = chunk.model_dump(exclude={"chunk_id", "text"})
    return {k: ("" if v is None else v) for k, v in meta.items()}


def _from_record(chunk_id: str, document: str, meta: dict[str, Any]) -> Chunk:
    data = dict(meta)
    for key in _NULLABLE:
        if data.get(key) == "":
            data[key] = None
    return Chunk(chunk_id=chunk_id, text=document, **data)


def upsert_chunks(chunks: list[Chunk], vectors: list[list[float]]) -> None:
    """Replace each source's vectors with the given ones (delete, then add)."""
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    collection = get_collection()
    by_source: dict[str, list[int]] = defaultdict(list)
    for i, chunk in enumerate(chunks):
        by_source[chunk.source_id].append(i)
    for source_id, idx in by_source.items():
        collection.delete(where={"source_id": source_id})
        collection.add(
            ids=[chunks[i].chunk_id for i in idx],
            embeddings=[vectors[i] for i in idx],
            documents=[chunks[i].text for i in idx],
            metadatas=[_to_metadata(chunks[i]) for i in idx],
        )


def delete_sources(source_ids: set[str]) -> None:
    collection = get_collection()
    for source_id in source_ids:
        collection.delete(where={"source_id": source_id})


def query(vector: list[float], k: int, where: dict | None = None) -> list[RetrievedChunk]:
    """Top-k chunks by cosine similarity (1 - Chroma's cosine distance), best first."""
    result = get_collection().query(
        query_embeddings=[vector],
        n_results=k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    return [
        RetrievedChunk(chunk=_from_record(cid, doc, meta), score=1.0 - dist)
        for cid, doc, meta, dist in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


def count() -> int:
    return get_collection().count()


def list_source_ids() -> set[str]:
    metas = get_collection().get(include=["metadatas"])["metadatas"] or []
    return {m["source_id"] for m in metas}


@lru_cache(maxsize=64)
def source_fetched_at(source_id: str) -> str | None:
    """ISO download date of a source (from any of its chunks), for template "Last updated" lines."""
    got = get_collection().get(where={"source_id": source_id}, limit=1, include=["metadatas"])
    metas = got.get("metadatas") or []
    return str(metas[0].get("fetched_at")) if metas and metas[0].get("fetched_at") else None
