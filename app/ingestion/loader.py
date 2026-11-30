"""Stage 1: Loader. Downloads the 20 registered sources to data/raw/ (architecture §5.2).

Rules:
- Fetches only the exact URLs in config/sources.yaml. Links are never followed, and HTTP
  redirects are not followed either (a redirect would fetch a URL outside the registry);
  a 3xx response is recorded as a failure with its Location so the page can be saved
  manually.
- Plain `requests` only, no headless browser.
- An existing `data/raw/{source_id}.{html,pdf}` is used as is (status "cached") unless
  `force=True`. This is also how a manually saved copy of a page is supplied.
- Downloads go to a temp file in data/raw/ and replace the target with `os.replace` only on
  success (HTTP 200, non-empty, PDFs start with %PDF). A failed fetch never overwrites or
  deletes an existing file.
- HTML with too little visible text is flagged `thin` (likely JS-rendered).

Run alone: `python -m app.ingestion.loader [--force] [--only SOURCE_ID]`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from datetime import date
from pathlib import Path
from typing import Literal

import requests
from bs4 import BeautifulSoup
from pydantic import BaseModel
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from app.ingestion.registry import load_sources
from app.models import SourceConfig
from config.settings import (
    HTTP_BACKOFF_FACTOR,
    HTTP_MAX_RETRIES,
    HTTP_RETRY_STATUSES,
    HTTP_TIMEOUT_SECONDS,
    HTTP_USER_AGENT,
    MANIFEST_PATH,
    RAW_DIR,
    THIN_HTML_MIN_CHARS,
)

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF"


class ManifestEntry(BaseModel):
    """One source's record in data/raw/manifest.json."""

    url: str
    status: Literal["fetched", "cached", "failed"]
    fetched_at: date | None  # date the file on disk was actually downloaded
    bytes: int | None
    thin: bool
    error: str | None


class FetchError(Exception):
    """A download that must not replace the existing file."""


def raw_path(src: SourceConfig, raw_dir: Path = RAW_DIR) -> Path:
    return raw_dir / f"{src.source_id}.{src.format}"


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, ManifestEntry]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {sid: ManifestEntry.model_validate(entry) for sid, entry in data.items()}


def save_manifest(manifest: dict[str, ManifestEntry], path: Path = MANIFEST_PATH) -> None:
    payload = {sid: entry.model_dump(mode="json") for sid, entry in sorted(manifest.items())}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def make_session() -> requests.Session:
    """Session with a generic browser User-Agent and urllib3 retries on 429/5xx."""
    retry = Retry(
        total=HTTP_MAX_RETRIES,
        connect=HTTP_MAX_RETRIES,
        read=HTTP_MAX_RETRIES,
        status=HTTP_MAX_RETRIES,
        backoff_factor=HTTP_BACKOFF_FACTOR,
        status_forcelist=HTTP_RETRY_STATUSES,
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
        raise_on_status=False,
        redirect=0,
    )
    session = requests.Session()
    session.headers.update({"User-Agent": HTTP_USER_AGENT})
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def visible_text_length(html: bytes) -> int:
    """Characters of visible text in an HTML document (scripts/styles removed)."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()
    return len(" ".join(soup.get_text(separator=" ").split()))


def is_thin(src: SourceConfig, path: Path) -> bool:
    if src.format != "html":
        return False
    return visible_text_length(path.read_bytes()) < THIN_HTML_MIN_CHARS


def _download(session: requests.Session, src: SourceConfig, target: Path) -> int:
    """Download to a temp file and atomically replace `target` only on success.

    Returns the number of bytes written. Raises FetchError (target untouched) otherwise.
    """
    url = str(src.url)
    try:
        resp = session.get(url, timeout=HTTP_TIMEOUT_SECONDS, allow_redirects=False)
    except requests.RequestException as exc:
        raise FetchError(f"{type(exc).__name__}: {exc}") from exc

    if 300 <= resp.status_code < 400:
        location = resp.headers.get("Location", "?")
        raise FetchError(
            f"HTTP {resp.status_code} redirect to {location} (redirects are not followed)"
        )
    if resp.status_code != 200:
        raise FetchError(f"HTTP {resp.status_code}")
    content = resp.content
    if not content:
        raise FetchError("empty response body")
    if src.format == "pdf" and not content.startswith(PDF_MAGIC):
        ctype = resp.headers.get("Content-Type", "?")
        raise FetchError(f"expected a PDF but body does not start with %PDF (Content-Type: {ctype})")

    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{src.source_id}.", suffix=".part")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(content)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()
    return len(content)


def fetch_source(
    src: SourceConfig,
    force: bool,
    session: requests.Session | None = None,
    previous: ManifestEntry | None = None,
    raw_dir: Path = RAW_DIR,
) -> ManifestEntry:
    """Fetch one source (or reuse its existing raw file) and return its manifest entry."""
    target = raw_path(src, raw_dir)
    url = str(src.url)

    def existing_fetched_at() -> date | None:
        if previous is not None and previous.fetched_at is not None:
            return previous.fetched_at
        if target.exists():  # e.g. a manually saved copy with no manifest entry yet
            return date.fromtimestamp(target.stat().st_mtime)
        return None

    if target.exists() and not force:
        thin = is_thin(src, target)
        if thin:
            logger.warning("%s: thin HTML (< %d visible chars)", src.source_id, THIN_HTML_MIN_CHARS)
        return ManifestEntry(
            url=url, status="cached", fetched_at=existing_fetched_at(),
            bytes=target.stat().st_size, thin=thin, error=None,
        )

    session = session or make_session()
    try:
        size = _download(session, src, target)
    except FetchError as exc:
        logger.error("%s: fetch failed: %s", src.source_id, exc)
        has_file = target.exists()
        return ManifestEntry(
            url=url, status="failed", fetched_at=existing_fetched_at() if has_file else None,
            bytes=target.stat().st_size if has_file else None,
            thin=is_thin(src, target) if has_file else False, error=str(exc),
        )

    thin = is_thin(src, target)
    if thin:
        logger.warning("%s: thin HTML (< %d visible chars); save it manually", src.source_id, THIN_HTML_MIN_CHARS)
    return ManifestEntry(
        url=url, status="fetched", fetched_at=date.today(), bytes=size, thin=thin, error=None,
    )


def run(force: bool = False, only: str | None = None) -> tuple[dict[str, ManifestEntry], int]:
    """Load all (or one) sources, update the manifest, and return (manifest, http_requests)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    sources = load_sources()
    if only is not None:
        sources = [s for s in sources if s.source_id == only]
        if not sources:
            raise SystemExit(f"unknown source_id: {only!r}")

    manifest = load_manifest()
    session = make_session()
    http_requests = 0
    for src in sources:  # one failing URL never stops the others
        will_fetch = force or not raw_path(src).exists()
        http_requests += int(will_fetch)
        manifest[src.source_id] = fetch_source(
            src, force=force, session=session, previous=manifest.get(src.source_id)
        )
        save_manifest(manifest)
    return manifest, http_requests


def _print_summary(manifest: dict[str, ManifestEntry], ids: list[str], http_requests: int) -> None:
    print(f"{'source_id':24} {'status':8} {'bytes':>10} {'fetched_at':10}  thin  error")
    for sid in ids:
        e = manifest[sid]
        print(
            f"{sid:24} {e.status:8} {e.bytes if e.bytes is not None else '-':>10} "
            f"{e.fetched_at.isoformat() if e.fetched_at else '-':10}  "
            f"{'YES ' if e.thin else '    '}  {e.error or ''}"
        )
    counts = {s: sum(manifest[i].status == s for i in ids) for s in ("fetched", "cached", "failed")}
    thin = [i for i in ids if manifest[i].thin]
    print(
        f"\nfetched={counts['fetched']} cached={counts['cached']} failed={counts['failed']} "
        f"thin={len(thin)} | sources fetched over HTTP: {http_requests}"
    )
    if thin:
        print("Thin pages (save manually to data/raw/{source_id}.html, then re-run): " + ", ".join(thin))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingestion stage 1: download sources to data/raw/")
    parser.add_argument("--force", action="store_true", help="re-fetch even if a raw file exists")
    parser.add_argument("--only", metavar="SOURCE_ID", help="process a single source")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    manifest, http_requests = run(force=args.force, only=args.only)
    ids = [args.only] if args.only else [s.source_id for s in load_sources()]
    _print_summary(manifest, ids, http_requests)
    return 1 if any(manifest[i].status == "failed" for i in ids) else 0


if __name__ == "__main__":
    sys.exit(main())
