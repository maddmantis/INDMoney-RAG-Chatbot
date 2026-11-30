"""Source registry helper: loads and validates config/sources.yaml (architecture §5.1, D9).

`load_sources()` is the only way the app learns which URLs exist; the loader fetches
nothing else, and citation URLs are always looked up here via `get_source()`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from app.models import SourceConfig
from config.settings import EXPECTED_SOURCE_COUNT, SOURCES_YAML


class RegistryError(ValueError):
    """Raised when config/sources.yaml is invalid."""


def _validate(sources: list[SourceConfig]) -> None:
    if len(sources) != EXPECTED_SOURCE_COUNT:
        raise RegistryError(
            f"expected exactly {EXPECTED_SOURCE_COUNT} sources, found {len(sources)}"
        )
    ids = [s.source_id for s in sources]
    dup_ids = sorted({i for i in ids if ids.count(i) > 1})
    if dup_ids:
        raise RegistryError(f"duplicate source_ids: {dup_ids}")
    urls = [str(s.url) for s in sources]
    dup_urls = sorted({u for u in urls if urls.count(u) > 1})
    if dup_urls:
        raise RegistryError(f"duplicate URLs: {dup_urls}")


def load_sources(path: Path = SOURCES_YAML) -> list[SourceConfig]:
    """Read and validate the registry: exactly 20 entries, unique source_ids and URLs."""
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, list):
        raise RegistryError(f"{path} must contain a YAML list of sources")
    sources = [SourceConfig.model_validate(entry) for entry in raw]
    _validate(sources)
    return sources


@lru_cache(maxsize=1)
def _sources_by_id() -> dict[str, SourceConfig]:
    return {s.source_id: s for s in load_sources()}


def get_source(source_id: str) -> SourceConfig:
    """Look up one registered source; raises KeyError for an unknown source_id."""
    try:
        return _sources_by_id()[source_id]
    except KeyError:
        raise KeyError(f"unknown source_id: {source_id!r}") from None


if __name__ == "__main__":
    for s in load_sources():
        print(f"{s.source_id:24} {s.format:4} {s.publisher:5} {s.url}")
