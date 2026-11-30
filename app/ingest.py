"""Ingestion CLI (`python -m app.ingest`): runs stages 1-5 in order (architecture §5.7).

    python -m app.ingest                   # all sources; reuses existing data/raw files
    python -m app.ingest --force           # re-fetch every source (a failed fetch keeps the old file)
    python -m app.ingest --only SOURCE_ID  # one source only

Every run processes loader → cleaner → chunker → embedder + store for every source (or
the one given with --only). There is no change detection; re-embedding is fast. The store
upsert is per source (delete, then add), so running twice leaves the collection unchanged.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import Counter

from app.ingestion import chunker, cleaner, loader, store
from app.ingestion.embedder import embed_texts
from app.ingestion.registry import load_sources

logger = logging.getLogger("app.ingest")


def run(force: bool = False, only: str | None = None) -> dict:
    start = time.monotonic()
    manifest, http_requests = loader.run(force=force, only=only)  # stage 1
    docs = cleaner.run(only=only)  # stage 2
    chunker.run(only=only)  # stage 3 (writes data/chunks.jsonl)
    chunks = [c for c in chunker.load_chunks() if only is None or c.source_id == only]
    vectors = embed_texts([c.text for c in chunks])  # stage 4
    store.upsert_chunks(chunks, vectors)  # stage 5
    if only is None:  # drop vectors of sources no longer in the registry
        stale = store.list_source_ids() - {s.source_id for s in load_sources()}
        store.delete_sources(stale)
    return {
        "manifest": manifest,
        "http_requests": http_requests,
        "docs": docs,
        "chunk_counts": Counter(c.source_id for c in chunks),
        "total_vectors": store.count(),
        "seconds": time.monotonic() - start,
    }


def print_summary(result: dict, only: str | None) -> None:
    manifest = result["manifest"]
    ids = [s.source_id for s in load_sources() if only is None or s.source_id == only]
    statuses = Counter(manifest[i].status for i in ids if i in manifest)
    print(f"\n{'source_id':24} {'fetch':8} {'sections':>8} {'chunks':>7}")
    for sid in ids:
        entry = manifest.get(sid)
        doc = result["docs"].get(sid)
        print(
            f"{sid:24} {entry.status if entry else '-':8} "
            f"{len(doc.sections) if doc else 0:>8} {result['chunk_counts'].get(sid, 0):>7}"
        )
    print(
        f"\nfetched={statuses['fetched']} cached={statuses['cached']} failed={statuses['failed']}"
        f" | HTTP requests: {result['http_requests']}"
        f" | chunks embedded: {sum(result['chunk_counts'].values())}"
        f" | total vectors in Chroma: {result['total_vectors']}"
        f" | {result['seconds']:.1f}s"
    )
    failed = [i for i in ids if i in manifest and manifest[i].status == "failed"]
    if failed:
        print(f"failed fetches (existing files kept where present): {', '.join(failed)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run ingestion stages 1-5.")
    parser.add_argument("--force", action="store_true", help="re-fetch all sources")
    parser.add_argument("--only", metavar="SOURCE_ID", help="process a single source")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if args.only and args.only not in {s.source_id for s in load_sources()}:
        parser.error(f"unknown source_id: {args.only}")
    result = run(force=args.force, only=args.only)
    print_summary(result, args.only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
