# CLAUDE.md — INDMoney MF Bot

A facts-only RAG chatbot for PPFAS mutual fund schemes. It answers only from 20 fixed official sources (PPFAS, AMFI, SEBI), gives exactly one citation per answer, and never gives advice.

## Key docs (read before changing anything)
- `Docs/PRD.md`: requirements (FR-1 – FR-14, success metrics §11, deliverables §12).
- `Docs/architecture.md`: module boundaries, data models, settings, design decisions. **This is the source of truth.**
- `Docs/implementation.md`: the phase-by-phase build plan (Phase 0 – 11).

## Workflow
- Build phases from `Docs/implementation.md` in order. Usually the user asks for one phase, runs `/clear` between phases, and pastes that phase's prompt.
- The user may ask for several phases at once. Do them in order, and finish each phase's **Done when** checklist before you start the next one.
- Do only the phases you were asked for. Don't start a later phase or add features that aren't in the architecture.
- A phase is finished only when every item in its **Done when** checklist passes. Report any item that doesn't, with the output. If an item fails, stop there and don't start the next phase.
- After finishing the requested phases (or stopping on a failure), write a report to `Docs/progress/<YYYY-MM-DD>-phases-<numbers>.md` with: phases attempted, files created or changed, each Done-when item with pass/fail and relevant output, errors in full, and anything the user must do manually. Never include API keys or `.env` contents.
- The user commits after each phase. Don't commit unless asked.

## Commands
```bash
python -m app.ingest                 # ingestion stages 1–5 (reuses existing data/raw files)
python -m app.ingest --force         # re-fetch all sources (a failed fetch keeps the existing file)
streamlit run app/ui.py              # chat UI
python -m app.query.pipeline "…"     # answer one question from the CLI
pytest                               # unit tests (no network, no real LLM)
python -m eval.run_eval              # PRD §11 metrics
```

## Global rules
- Follow `Docs/architecture.md` exactly for file names, module boundaries, and data models.
- Python 3.10+, type hints everywhere, Pydantic v2 models from `app/models.py`.
- Each RAG stage is its own module with a typed input/output, and can be run on its own.
- All paths, model names, and thresholds come from `config/settings.py`. No magic numbers in modules.
- **Sources:** never fetch any URL that isn't in `config/sources.yaml`, and never follow links.
- **Loader:** plain `requests` only, no headless browser. If `data/raw/{source_id}.{pdf,html}` exists, use it rather than re-fetching (unless `--force`). Download to a temp file and replace the target only on success; a failed fetch never overwrites or deletes an existing file.
- **Privacy:** never log, store, or send to the LLM any message that fails the PII check. `detect_pii` runs first in `pipeline.answer`.
- **Embeddings:** computed only by `app/ingestion/embedder.py` (all-MiniLM-L6-v2, normalized). ChromaDB gets explicit vectors (no Chroma embedding function). Cosine similarity = `1 - distance`.
- **Citations:** the LLM returns a `source_id`; URLs are always looked up from the registry, never generated.
- **LLM:** Groq through its OpenAI-compatible API (`openai` SDK, `base_url=LLM_BASE_URL`). Use JSON mode (`response_format={"type": "json_object"}`, and the prompt must say "JSON"). `LLM_MODEL` is configurable. Read `GROQ_API_KEY` / `LLM_MODEL` from `st.secrets`, falling back to `.env` / the environment. Retry 429 and 5xx with exponential backoff (honour `retry-after`) up to `LLM_MAX_RETRIES`. No other LLM providers or SDKs.
- **Eval:** sleep `EVAL_DELAY_SECONDS` between questions.
- **Vector store:** `chroma_db/` is committed to git. The UI never runs ingestion; if the collection is empty, it shows an error telling the user to run `python -m app.ingest`.
- **Secrets:** `.env` and `.streamlit/secrets.toml` are git-ignored. Never print or commit keys.
- **Tests:** write pytest unit tests **only** for the guardrails, validator, and pipeline (`tests/test_guardrails.py`, `tests/test_validator.py`, `tests/test_pipeline.py`). Don't add tests for other modules. Tests must not hit the network or a real LLM; use fixtures and `FakeLLMClient`.
- Answers: ≤ 3 sentences, exactly one source link, and the line `Last updated from sources: <date>`. No advice, and no computing or comparing returns.
