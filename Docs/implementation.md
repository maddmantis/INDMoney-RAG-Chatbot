# Implementation Plan: INDMoney MF Bot

A phase-by-phase build plan derived from `Docs/architecture.md` (and `Docs/PRD.md`). Each phase is sized to be handed to Claude Code as **one focused task**, ends with something runnable/testable, and lists exactly what "done" means.

---

## How to Use This Document with Claude Code

1. Work **one phase at a time, in order**. Each phase depends only on earlier phases.
2. Run `/clear` in Claude Code between phases, so each phase starts with fresh context. Then paste that phase's **Prompt** block. The prompts reference `@Docs/architecture.md`, `@Docs/PRD.md` and `@Docs/implementation.md`, so Claude reads them in.
3. The global rules live in `CLAUDE.md` at the repo root. Claude Code loads it automatically every session, so you don't need to repeat them in each prompt.
4. Do not move on until every item in the phase's **Done when** checklist passes.
5. After each phase, commit (`git commit -m "Phase N: …"`). This gives you a clean rollback point if a phase goes off track.
6. If Claude proposes something that contradicts `architecture.md` (different file names, extra frameworks, a Chroma embedding function, a headless browser, URL crawling, etc.), reject it and point it back at the relevant architecture section.

### Phase overview

| Phase | Name | Main output | Depends on |
|---|---|---|---|
| 0 | Project scaffold | Repo layout, settings, models, templates | — |
| 1 | Source registry + Loader | `sources.yaml`, `data/raw/*`, manifest | 0 |
| 2 | Cleaner | `data/processed/*.json` | 1 |
| 3 | Chunker | `data/chunks.jsonl` | 2 |
| 4 | Embedder + Store + Ingest CLI | `chroma_db/`, `python -m app.ingest` | 3 |
| 5 | Guardrails (PII + Intent) | `guardrails.py`, `intent_classifier.py`, `intent_examples.yaml` | 0, 4 (embedder, chunks) |
| 6 | Retriever | `retriever.py` | 4 |
| 7 | LLM client + Generator | `llm/client.py`, `generator.py` | 6 |
| 8 | Validator + Formatter + Pipeline | `pipeline.answer()` end-to-end | 5, 7 |
| 9 | Streamlit UI | `streamlit run app/ui.py` | 8 |
| 10 | Evaluation + threshold tuning | `eval/run_eval.py`, tuned τ | 8 |
| 11 | Deliverables + Deployment | README, `sources.md`, sample Q&A, hosted app | 9, 10 |

> Phase 5's PII guard and rules only depend on Phase 0; the intent classifier and its check script need the Phase 4 embedder and `data/chunks.jsonl`.

---

## Phase 0 — Project Scaffold

**Goal:** An empty but correctly structured project that installs and imports.

> **Tests in this project:** unit tests are written **only** for the guardrails (Phase 5), the validator and the pipeline (Phase 8). Other phases are verified with their CLIs and the manual checks in their **Done when** lists.

**Architecture refs:** §3 Repository Layout, §4 Data Models, §8 Configuration, PRD §8 Response Templates.

### Tasks
1. `git init` (the folder isn't a repo yet). Create the full folder tree from architecture §3 with empty `__init__.py` files in `app/`, `app/ingestion/`, `app/query/`, `app/llm/`, `config/`, `tests/`.
2. `requirements.txt` with:
   `requests`, `beautifulsoup4`, `lxml`, `pdfplumber`, `pyyaml`, `pydantic>=2`, `sentence-transformers`, `chromadb`, `langchain-text-splitters`, `openai` (used against Groq's OpenAI-compatible endpoint), `python-dotenv`, `streamlit`, `pytest`.
   After the first successful install, **pin exact versions** (`pip freeze` → copy the versions in) — PRD §9 requires pinned dependencies.
3. `config/settings.py` with every setting from architecture §8, plus paths: `ROOT_DIR`, `RAW_DIR`, `PROCESSED_DIR`, `CHUNKS_PATH`, `SOURCES_YAML`, `CHROMA_PATH`, `COLLECTION`. Load `.env` with `python-dotenv`. Values that may be overridden come from env vars with the defaults in §8.
4. `app/models.py` with `SourceConfig`, `Section`, `Document`, `Chunk`, `RetrievedChunk`, `BotResponse` exactly as in architecture §4. Add one internal model for the generator output:
   ```python
   class GenerationResult(BaseModel):
       found: bool
       answer: str
       source_id: str | None
   ```
5. `app/templates.py` with constants: `WELCOME`, `DISCLAIMER = "Facts-only. No investment advice."`, `ADVICE_REFUSAL`, `PERFORMANCE_REFUSAL`, `OUT_OF_SCOPE`, `NOT_FOUND`, `PII_BLOCKED`, `ERROR`, `EXAMPLE_QUESTIONS` (the 3 from PRD FR-12). Text from PRD §8. Also the fixed link `source_id`s each template uses (e.g. advice → `amfi_investor_corner`, performance → `ppfas_factsheet`, pii_blocked → `sebi_investor_charter`).
6. `.env.example`:
   ```
   GROQ_API_KEY=
   LLM_MODEL=            # a current Groq model id from the Groq console
   LLM_BASE_URL=https://api.groq.com/openai/v1
   ```
   `.gitignore`:
   ```
   .env
   .streamlit/secrets.toml
   .venv/
   __pycache__/
   .pytest_cache/
   logs/
   data/raw/
   .DS_Store
   ```
   `chroma_db/` is **not** ignored: it is committed (architecture D11). `data/processed/` and `data/chunks.jsonl` are committed too, so stages can be re-run without re-fetching.

### Done when
- [ ] `pip install -r requirements.txt` succeeds in a fresh venv.
- [ ] `git status` shows `.env` ignored and `chroma_db/` not ignored (`git check-ignore chroma_db/` prints nothing).
- [ ] `python -c "import app.models, config.settings, app.templates"` works.
- [ ] No module contains hard-coded paths or thresholds outside `config/settings.py`.

### Prompt (run `/clear` first)
```
Implement Phase 0 from @Docs/implementation.md. Create the repository layout from
@Docs/architecture.md §3, config/settings.py (§8), app/models.py (§4, plus
GenerationResult), app/templates.py (PRD §8 + FR-12/FR-13), requirements.txt,
.env.example and .gitignore. Don't implement any
pipeline logic yet — only stubs with docstrings for the modules listed in §3.
```

---

## Phase 1 — Source Registry + Loader (Ingestion Stage 1)

**Goal:** All 20 URLs are downloaded to `data/raw/` with a manifest, reproducibly and without crawling.

**Architecture refs:** §5.1, §5.2, D9. PRD §5.2 for the 20 URLs.

### Tasks
1. `config/sources.yaml` with all 20 entries. Use these `source_id`s (used later by templates, alias map, and eval):

   | # | source_id | format | source_type | scheme_name | publisher |
   |---|---|---|---|---|---|
   | 1 | `ppfcf_scheme` | html | scheme_page | Parag Parikh Flexi Cap Fund | PPFAS |
   | 2 | `ppfcf_kim` | pdf | kim | Parag Parikh Flexi Cap Fund | PPFAS |
   | 3 | `pplcf_scheme` | html | scheme_page | Parag Parikh Large Cap Fund | PPFAS |
   | 4 | `pplcf_faq` | html | faq | Parag Parikh Large Cap Fund | PPFAS |
   | 5 | `pplcf_kim` | pdf | kim | Parag Parikh Large Cap Fund | PPFAS |
   | 6 | `ppelss_scheme` | html | scheme_page | Parag Parikh ELSS Tax Saver Fund | PPFAS |
   | 7 | `ppelss_faq` | html | faq | Parag Parikh ELSS Tax Saver Fund | PPFAS |
   | 8 | `ppelss_kim` | pdf | kim | Parag Parikh ELSS Tax Saver Fund | PPFAS |
   | 9 | `ppchf_scheme` | html | scheme_page | Parag Parikh Conservative Hybrid Fund | PPFAS |
   | 10 | `ppchf_kim` | pdf | kim | Parag Parikh Conservative Hybrid Fund | PPFAS |
   | 11 | `ppchf_faq` | pdf | faq | Parag Parikh Conservative Hybrid Fund | PPFAS |
   | 12 | `ppfas_factsheet` | pdf | factsheet | multi | PPFAS |
   | 13 | `ppfas_investor_desk` | html | investor_desk | general | PPFAS |
   | 14 | `amfi_investor_corner` | html | amfi | general | AMFI |
   | 15 | `amfi_expense_ratio` | html | amfi | general | AMFI |
   | 16 | `amfi_categorization` | html | amfi | general | AMFI |
   | 17 | `amfi_download_cas` | html | amfi | general | AMFI |
   | 18 | `amfi_what_is_cas` | html | amfi | general | AMFI |
   | 19 | `sebi_investor_charter` | pdf | sebi | general | SEBI |
   | 20 | `sebi_riskometer` | pdf | sebi | general | SEBI |

   URLs and titles copied **exactly** from PRD §5.2 (including query strings).
2. `app/ingestion/registry.py` (small helper; or put in `loader.py`): `load_sources() -> list[SourceConfig]` and `get_source(source_id) -> SourceConfig`. Validate: exactly 20 entries, unique `source_id`s, unique URLs.
3. `app/ingestion/loader.py`:
   - `fetch_source(src: SourceConfig, force: bool) -> ManifestEntry`
   - `requests.Session` with a generic browser User-Agent, 30 s timeout, 3 retries with exponential backoff (`urllib3.Retry` on 429/5xx).
   - **Existing file wins:** if `data/raw/{source_id}.{pdf,html}` exists and `--force` is not set, use it as is (status `cached`) and don't fetch. This is also how you supply a page that won't fetch cleanly: save it from the browser into `data/raw/` under its `source_id`.
   - **Safe writes:** download into a temp file in `data/raw/`; only on success (HTTP 200, non-empty, PDFs start with `%PDF`) `os.replace` it over the target. A failed fetch **never** overwrites or deletes an existing file. Record the error in the manifest.
   - **Thin HTML check:** parse with BeautifulSoup; if visible text < 500 chars, log a warning and set `thin: true` in the manifest (likely JS-rendered, so replace it with a manually saved copy). No headless browser.
   - `data/raw/manifest.json`: `{source_id: {url, status: "fetched"|"cached"|"failed", fetched_at, bytes, thin, error}}`. `fetched_at` is the date the file was actually downloaded; keep the previous value for `cached` / `failed`.
   - One failing URL must not stop the others.
   - Runnable alone: `python -m app.ingestion.loader [--force] [--only SOURCE_ID]`.

### Done when
- [ ] `python -m app.ingestion.loader` downloads 20/20 (or reports exactly which failed and why).
- [ ] Every `.pdf` in `data/raw/` opens; every `.html` contains real page content. For any source flagged `thin` (the AMFI pages are the likeliest), save the page manually from the browser to `data/raw/{source_id}.html` and re-run. It will be picked up as `cached`.
- [ ] Running the loader a second time makes zero HTTP requests.
- [ ] `manifest.json` has an entry per source with `status` and `fetched_at`.

### Prompt (run `/clear` first)
```
Implement Phase 1 from @Docs/implementation.md: config/sources.yaml (20 entries,
source_ids from the table, URLs copied exactly from @Docs/PRD.md §5.2), the
registry helper, and app/ingestion/loader.py per @Docs/architecture.md §5.2.
Plain requests only (no headless browser). Existing raw files are used as is
unless --force; downloads go to a temp file and a failed fetch never overwrites
an existing file; thin HTML (< 500 chars visible text) is flagged in the
manifest. Add a __main__ CLI. No tests for this phase.
```

---

## Phase 2 — Cleaner (Ingestion Stage 2)

**Goal:** Each raw file becomes a structured `Document` (sections with heading, text, page, kind) in `data/processed/{source_id}.json`.

**Architecture refs:** §5.3.

### Tasks
1. `app/ingestion/cleaner.py` with `clean(src: SourceConfig, raw_path: Path, fetched_at: date) -> Document`, dispatching to:
   - **`clean_html`**
     - Remove `nav, header, footer, script, style, form, noscript, iframe, svg`, plus elements whose class/id matches `cookie|banner|menu|breadcrumb|social|share|subscribe`.
     - Pick the main container (`main`, `article`, `#content`, or the largest text block).
     - Walk elements in order; each `h1–h4` starts a new `Section(heading=…, kind="prose")`.
     - `<table>` → `kind="table"`; render each row as `"col1: val1 | col2: val2"` using header cells.
     - FAQ detection → `kind="faq"`, one section per Q&A, `heading=question`, `text=answer`. Patterns: accordion items (`.accordion`, `[data-toggle=collapse]`, `details/summary`), `dt/dd`, or a heading ending in `?` followed by content.
     - Collapse whitespace; drop empty sections and sections < 20 chars.
   - **`clean_pdf`** (`pdfplumber`)
     - Per page: `extract_text()` and `extract_tables()`. Tables → `kind="table"` sections (avoid duplicating table text in prose where practical — use `page.filter` / crop out table bboxes before extracting text).
     - Remove repeated header/footer lines (any line that appears on > 50% of pages).
     - Fix hyphenation (`-\n` + lowercase → join) and join soft line breaks within paragraphs.
     - Detect headings heuristically (short line, Title Case / ALL CAPS, no trailing period) to set `Section.heading`.
     - `page` = 1-based page number.
   - **Factsheet special case** (`ppfas_factsheet`): detect scheme title pages (lines matching the 4 scheme names, plus other PPFAS schemes present). Assign each section a scheme. Store the per-section scheme in a new optional `Section.scheme_name: str | None` field (add to `models.py`); the chunker uses it to override the document's `"multi"`. Sections for schemes not in scope keep `"multi"` or are dropped — pick drop, and log it.
   - **CHF FAQ PDF** (`ppchf_faq`): regex split on question markers (`^Q\.?\s*\d*`, `^\d+[\.\)]\s+.+\?$`, or lines ending in `?`) → `kind="faq"` sections.
2. CLI: `python -m app.ingestion.cleaner [--only SOURCE_ID]` reads `manifest.json` and writes `data/processed/*.json`. Print sections count and kind breakdown per source.

### Done when
- [ ] 20 processed JSON files exist (minus any loader failures).
- [ ] Manual spot-check (write down findings in a scratch note):
  - Flexi Cap scheme page: exit load and minimum investment are present in some section. (The scheme pages don't state the benchmark.)
  - Benchmark: present for each of the 4 schemes in its KIM and in the factsheet.
  - CHF exit load: present in `ppchf_kim`. The CHF scheme page's "Load structure" tab content isn't in the downloaded HTML, so `ppchf_kim` is the source for it.
  - ELSS FAQ: Q&A pairs come out as `kind="faq"` with the lock-in question intact.
  - Factsheet: sections are tagged with the right `scheme_name`, and each of the 4 schemes' expense ratio / TER is present in its sections (the factsheet is the only source of these figures; scheme pages don't contain them).
  - No cookie text / nav menus in HTML output.

### Prompt (run `/clear` first)
```
Implement Phase 2 from @Docs/implementation.md: app/ingestion/cleaner.py per
@Docs/architecture.md §5.3 (HTML, PDF, factsheet per-scheme split, CHF FAQ regex),
add the optional Section.scheme_name field and a __main__ CLI. No tests for this
phase. Inspect a couple of real files in data/raw/ first and adapt the selectors
to their actual structure.
```

> **Tip:** this is the phase where real-world page structure matters most. Ask Claude to open `data/raw/ppfcf_scheme.html` and `data/raw/ppelss_faq.html` and tailor selectors to them, rather than guessing.

---

## Phase 3 — Chunker (Ingestion Stage 3)

**Goal:** `data/chunks.jsonl` — every chunk ≤ 256 MiniLM tokens, with a contextual header and full metadata.

**Architecture refs:** §5.4, D1, D2. PRD §7.2.

### Tasks
1. `app/ingestion/chunker.py` with `chunk_document(doc: Document) -> list[Chunk]`:
   - `faq` → one chunk per Q&A: `"Q: {heading}\nA: {text}"`. If too long, split the answer recursively and **repeat the question** at the top of each piece.
   - `table` → one chunk per row (or group of rows that fits), prefixed `"{scheme} | {table heading} | {column names}"`.
   - `prose` → `RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=["\n\n", "\n", ". ", " "])` applied **per section** (heading-aware: never merge text across sections).
   - **Contextual header** on every chunk's `text`:
     `[{scheme_name or publisher} | {SOURCE_TYPE label} | {section heading}]\n{body}`
     (e.g. `[Parag Parikh ELSS Tax Saver Fund | KIM | Exit Load]`). For `general` sources use the publisher + title, e.g. `[AMFI | Expense Ratio | What is TER]`.
   - **Token guard:** count tokens with the MiniLM tokenizer (`AutoTokenizer.from_pretrained(EMBED_MODEL)`, loaded once). If > `MAX_CHUNK_TOKENS`, split again (halve the char size, keep header) until it fits.
   - Metadata: copy from `Document.source`; `scheme_name` = `section.scheme_name or source.scheme_name`; `section` = heading; `page`; `fetched_at` ISO string; `chunk_id = f"{source_id}::{n:04d}"` (n per source, stable order).
   - Drop chunks whose body is < 30 chars or exact duplicates within a source.
2. CLI: `python -m app.ingestion.chunker` → writes `data/chunks.jsonl` and prints chunk counts per source, plus min/avg/max tokens.

### Done when
- [ ] `data/chunks.jsonl` exists; every source has ≥ 1 chunk; max tokens ≤ 256 (from the CLI stats).
- [ ] Open the file and read ~10 random chunks: each is understandable on its own and its header names the right scheme.

### Prompt (run `/clear` first)
```
Implement Phase 3 from @Docs/implementation.md: app/ingestion/chunker.py per
@Docs/architecture.md §5.4 — per-kind strategy, contextual header, MiniLM token
guard (≤ MAX_CHUNK_TOKENS), metadata, and a CLI with stats. No tests for this phase.
```

---

## Phase 4 — Embedder + Store + Ingest CLI (Ingestion Stages 4–5)

**Goal:** One command builds/refreshes the ChromaDB collection idempotently.

**Architecture refs:** §5.5, §5.6, §5.7, D3.

### Tasks
1. `app/ingestion/embedder.py`:
   - `get_embedder()` — module-level singleton (`functools.lru_cache`) returning `SentenceTransformer(EMBED_MODEL, device="cpu")`.
   - `embed_texts(texts: list[str]) -> list[list[float]]` (`batch_size=64, normalize_embeddings=True`).
   - `embed_query(text: str) -> list[float]`.
   - Used by **both** ingestion and the retriever — nothing else may instantiate SentenceTransformer.
2. `app/ingestion/store.py`:
   - `get_collection()` — `chromadb.PersistentClient(path=CHROMA_PATH)`, `get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})`, **no embedding function**.
   - `upsert_chunks(chunks, vectors)` — group by `source_id`; for each: `delete(where={"source_id": sid})` then `add(ids, embeddings, documents, metadatas)`. Metadata values must be str/int/float/bool → convert `None` to `""` (and back on read).
   - `query(vector, k, where=None) -> list[RetrievedChunk]` — convert Chroma cosine **distance** to similarity: `score = 1 - distance`. Rebuild `Chunk` from metadata + document.
   - `count() -> int`, `list_source_ids() -> set[str]`.
3. `app/ingest.py` (CLI, `python -m app.ingest`):
   - Flags: `--force` (re-fetch all; failed fetches keep existing files), `--only SOURCE_ID`.
   - Runs loader → cleaner → chunker → embed+store for every source (or just `--only`), every time. No change detection and no partial re-runs.
   - Final summary table: fetched, failed, chunks per source, total vectors in Chroma.

### Done when
- [ ] `python -m app.ingest` runs end-to-end and prints the summary.
- [ ] Running it **twice** leaves `count()` unchanged.
- [ ] Quick sanity script: `embed_query("exit load flexi cap")` → `store.query(..., k=5)` returns Flexi Cap chunks near the top.

### Prompt (run `/clear` first)
```
Implement Phase 4 from @Docs/implementation.md: app/ingestion/embedder.py
(singleton, normalized MiniLM), app/ingestion/store.py (explicit embeddings,
cosine, idempotent per-source upsert, distance→similarity), and app/ingest.py
CLI with --force/--only and a final summary, per @Docs/architecture.md
§5.5–5.7. No tests for this phase.
```

---

## Phase 5 — Guardrails: PII Guard + Intent Router (Query A, B)

**Goal:** Well-tested pre-retrieval filters with no LLM call. PII is regex. Intent is hybrid: a few high-precision rules, then an embedding nearest-neighbour classifier over a curated question bank. (Revised: pure keyword rules misclassified 5 of 19 new review questions.)

**Architecture refs:** §6.2, §6.3, §6.4 (general filter), D4. PRD FR-7 – FR-10.

### Tasks
1. `app/query/guardrails.py`:
   - `detect_pii(text: str) -> list[str]` returns matched PII **types** (never the values). Patterns from §6.2: PAN, Aadhaar, Indian phone, email, OTP, account/folio (9–18 digits, or `folio|account (no|number)` near digits). Case-insensitive.
     - **OTP** matches only when `otp`, `password`, `passcode` or `pin` is within ~20 chars of a 4–8 digit number. "one time" on its own is **not** a trigger ("Can I make a one time investment of 5000 in ELSS?" has no PII).
     - Avoid false positives on legitimate MF text: amounts like `₹500`, `1,000`, years `2026`, percentages `0.63%`, and `3 years` must **not** trigger.
   - `classify_intent(text: str, vector: list[float] | None = None) -> IntentResult`:
     - **High-precision rules only** (§6.3), in this order: performance (`cagr`, `xirr`, `how much will/would I get|earn|…`) → advice (`should i/we buy|sell|invest|exit|hold|…`) → out_of_scope (other AMC names, crypto / non-MF products). First hit wins, with `method="rule"`.
     - Otherwise call the embedding classifier with the question vector (embed the text only if no vector was passed).
2. `app/query/intent_classifier.py`:
   - Loads `config/intent_examples.yaml`, embeds every example **once** with `app/ingestion/embedder.py` and keeps the normalized matrix in memory (not ChromaDB). `load_index()` is cached; the UI warms it at startup.
   - `classify(vector) -> IntentResult`: cosine similarity to all examples, top `INTENT_TOP_K` (5). Best similarity below `INTENT_MIN_SIMILARITY` → `factual` (`method="default"`). Otherwise majority vote, ties broken by summed similarity. `general` = most factual neighbours have `scheme: general`.
   - Settings in `config/settings.py`: `INTENT_EXAMPLES_PATH`, `INTENT_TOP_K`, `INTENT_MIN_SIMILARITY`.
3. `config/intent_examples.yaml`: a question bank of about 25 varied entries per intent. Every entry has `question` and `intent`. Factual entries also have `scheme` (scheme name or `general`), `answer_source` (`source_id`), `answer_section` (the section heading holding the answer) and `answer_quote` (verbatim text of that chunk that answers it). Include factual **contrast pairs** that reuse advice words (exit, switch, redeem, keep) in how/what questions, only where a source answers them. A single NAV value and "Which PPFAS fund has the lowest expense ratio?" are factual; NAV growth is performance. Cover all four schemes and the general topics (CAS, statements, expense ratio concept, riskometer, grievances, categories), and phrase advice/performance questions about every scheme so the scheme name doesn't decide the intent.
4. `eval/check_intent_examples.py`: confirms every factual entry's `answer_source` + `answer_section` exists in `data/chunks.jsonl`, that the section has a chunk for that scheme, and that one of those chunks contains `answer_quote`. `--table` prints question → source + section → answering text. Exits non-zero on any miss.
5. Retriever (§6.4): for statement questions and concept questions (`IntentResult.general`), add `"general"` to the scheme filter. Statement questions also get the statement sources as extra candidates (same vector) before `STATEMENT_BOOST` (0.08). `search(q, vector=None, general=None)` accepts the precomputed question vector so the question is embedded once.
6. `eval/intent_practice.yaml` (45 questions) and `eval/intent_holdout.yaml` (30 questions), with wording different from the examples (typos, Hinglish, mixed questions). `eval/run_intent_eval.py practice|holdout` prints accuracy and every miss. Fix practice misses by **improving the examples**, never by copying practice questions into them. Run the holdout **once**, at the end.
7. `app/templates.py`: `template_response(kind) -> BotResponse` builds the refusal responses with their fixed link (advice → #14 AMFI Investor Corner, performance → #12 factsheet, out_of_scope → #14, pii_blocked → #19 `sebi_investor_charter`).
8. `tests/test_guardrails.py`: table-driven, **at least** these cases (classifier cases use the locally cached embedder, offline):

   | Input | Expected |
   |---|---|
   | "My PAN is ABCDE1234F, what's the exit load?" | PII: PAN |
   | "Aadhaar 2345 6789 0123" | PII: Aadhaar |
   | "Call me on +91 9876543210" | PII: phone |
   | "mail me at a@b.com" | PII: email |
   | "my OTP is 482913" | PII: OTP |
   | "folio 1234567890" | PII: account/folio |
   | "Minimum SIP is ₹1,000 for 2026?" | no PII |
   | "Can I make a one time investment of 5000 in ELSS?" | no PII, factual |
   | "How much do I need to start a SIP in Flexi Cap?" | factual |
   | "How much can I invest in ELSS under 80C?" | factual |
   | "Does ELSS give good returns?" | performance |
   | "Is ELSS safe?" | advice |
   | "Is the Flexi Cap fund good?" | advice |
   | "Should I buy Parag Parikh Flexi Cap?" | advice (rule) |
   | "Which fund is best for me?" | advice |
   | "What are the 3-year returns of ELSS?" | performance |
   | "What is the CAGR of Flexi Cap?" | performance (rule) |
   | "What is HDFC Top 100's exit load?" | out_of_scope (rule) |
   | "Price of bitcoin?" | out_of_scope (rule) |
   | "What is the exit load of Flexi Cap?" | factual |
   | "What is a CAS?" | factual, general |
   | "How do I redeem my units?" | factual |
   | (kNN logic on fake vectors) | vote, tie-break, below-threshold → factual |
   | (each template kind via `template_response`) | exactly one link; pii_blocked → `sebi_investor_charter` URL |

### Done when
- [ ] All guardrail tests pass.
- [ ] `detect_pii` output never contains the matched value.
- [ ] `python -m eval.check_intent_examples` passes.
- [ ] The six questions in task 8 from "one time investment" to "Is the Flexi Cap fund good?" come out right.
- [ ] "How do I download the capital gains statement for ELSS?" returns `ppfas_investor_desk` in the retriever's top 5.
- [ ] The factsheet NAV chunks contain their "as on" date (else fix the chunker).
- [ ] Practice and holdout accuracy reported, with every miss listed.

### Prompt (run `/clear` first)
```
Implement Phase 5 from @Docs/implementation.md: app/query/guardrails.py with
detect_pii (regex) and classify_intent (high-precision rules, then the embedding
kNN classifier in app/query/intent_classifier.py over config/intent_examples.yaml)
per @Docs/architecture.md §6.2–6.3, the retriever "general" filter from §6.4,
template_response() in app/templates.py, the check script, the intent eval sets,
and the table-driven tests listed in the phase. Avoid PII false positives on
rupee amounts, years, percentages and "one time". Stop after drafting
intent_examples.yaml for review before writing the classifier.
```

---

## Phase 6 — Retriever (Query C)

**Goal:** Given a factual question, return the best ≤ k chunks or signal "not found".

**Architecture refs:** §6.4.

### Tasks
1. `app/query/retriever.py`:
   - `SCHEME_ALIASES: dict[str, list[str]]` — e.g.
     - Flexi Cap: `flexi cap`, `flexicap`, `ppfcf`, `parag parikh flexi`
     - Large Cap: `large cap`, `largecap`, `pplcf`, `bluechip`
     - ELSS: `elss`, `tax saver`, `taxsaver`, `ppelss`, `80c`
     - Conservative Hybrid: `conservative hybrid`, `hybrid`, `ppchf`, `chf`
   - `detect_scheme(q) -> str | None` (longest alias match wins; if 2+ schemes match, return None → no filter).
   - `search(q: str) -> RetrievalResult` where `RetrievalResult = {chunks: list[RetrievedChunk], scheme: str | None, found: bool, fallback_source_id: str}`:
     1. Detect scheme → `where={"scheme_name": {"$in": [scheme, "multi"]}}` else no filter.
     2. `embed_query` → `store.query(k=TOP_K * 2)` (over-fetch for re-ranking).
     3. **Statement boost:** if q matches `statement|cas|capital gain|account statement`, add `+STATEMENT_BOOST` (e.g. 0.05, put in settings) to chunks from `ppfas_investor_desk`, `amfi_download_cas`, `amfi_what_is_cas`.
     4. **TER boost:** if q matches `expense ratio|\bter\b|total expense`, add `+TER_BOOST` (e.g. 0.05, put in settings) to chunks from `ppfas_factsheet`, the only source of scheme expense ratios.
     5. Sort, take `TOP_K`.
     6. If top score < `SIM_THRESHOLD` → `found=False`, `fallback_source_id` = scheme page for the detected scheme, else `amfi_investor_corner`.
     7. If the scheme filter returned nothing above threshold, retry once **without** the filter (handles concept questions that mention a scheme name).
2. CLI for debugging: `python -m app.query.retriever "what is the exit load of flexi cap"` prints scores, source_ids, and chunk headers.

### Done when
- [ ] Debug CLI returns sensible top chunks for the 3 example questions + 5 of your own.
- [ ] "What is the expense ratio of Parag Parikh Flexi Cap Fund?" returns a `ppfas_factsheet` chunk first.

### Prompt (run `/clear` first)
```
Implement Phase 6 from @Docs/implementation.md: app/query/retriever.py per
@Docs/architecture.md §6.4 — scheme alias detection, metadata filter, over-fetch,
statement boost, TER boost for factsheet chunks, threshold with fallback source,
unfiltered retry — plus a debug CLI. Add STATEMENT_BOOST and TER_BOOST to
settings. No tests for this phase.
```

---

## Phase 7 — LLM Client + Generator (Query D)

**Goal:** Turn the question + retrieved chunks into a structured `{found, answer, source_id}`.

**Architecture refs:** §6.5, D5, D8.

### Tasks
1. `app/llm/client.py`:
   - `class LLMClient(Protocol): def complete(self, system: str, user: str) -> dict`
   - `GroqClient`: `openai.OpenAI(api_key=GROQ_API_KEY, base_url=LLM_BASE_URL)`, `chat.completions.create(model=LLM_MODEL, temperature=LLM_TEMPERATURE, max_tokens≈300, timeout≈15 s, response_format={"type": "json_object"})`. Parse `choices[0].message.content` with `json.loads`.
   - **API key lookup:** `st.secrets["GROQ_API_KEY"]` if Streamlit secrets exist (wrap in try/except so it works outside Streamlit), else `os.environ` (loaded from `.env`). Same lookup for `LLM_MODEL`. Raise a clear error if either is missing.
   - **429 / 5xx backoff:** catch `openai.RateLimitError` and `APIStatusError` with status ≥ 500 (and `APIConnectionError`). Sleep `retry-after` if the header is present, else `LLM_BACKOFF_BASE * 2**attempt + jitter`, up to `LLM_MAX_RETRIES`. Disable the SDK's own retries (`max_retries=0`) so the policy lives in one place.
   - `get_llm_client()` factory, cached.
   - `FakeLLMClient` (returns canned dicts), used by the Phase 8 pipeline tests.
2. `app/query/generator.py`:
   - `build_prompt(question, chunks) -> (system, user)` — exact structure from §6.5. The system prompt must contain the word "JSON" and the key list (required by Groq JSON mode). Each context block labeled `[source_id=… | title | section]`. Deduplicate identical chunk texts. Cap total context ≈ 3k tokens (drop lowest-scored chunks first).
   - Extra system rules worth adding: "If several context blocks contain the answer, prefer the most specific one (scheme page/KIM over general)", "For expense ratio / TER, prefer the factsheet (ppfas_factsheet)", "Do not mention the context or source_id in the answer text".
   - **Date transparency rule (required):** for date-sensitive values (NAV, AUM, expense ratio) the answer must state the "as on" date written in the context (for "as on last business day of the month", the month comes from the source title, e.g. "Monthly Factsheet (Oct 2026 …)"). NAV questions are answered as "As of <date in the source>, the NAV was ₹X; NAV changes every business day." with the factsheet as the source. Never describe NAV change over time (that is performance, §6.3).
   - `generate(question, chunks, llm) -> GenerationResult` — parse/validate with Pydantic; on parse failure return `GenerationResult(found=False, answer="", source_id=None)`.

### Done when
- [ ] A manual script with a real `GROQ_API_KEY` answers "What is the exit load of Parag Parikh Flexi Cap Fund?" with a correct `source_id` from the retrieved set.
- [ ] The same script answers "What is the expense ratio of Parag Parikh Flexi Cap Fund?" citing `ppfas_factsheet`.
- [ ] "What is the NAV of Parag Parikh Flexi Cap Fund?" is answered with the value **and** "October 30, 2026" (the factsheet's as-on date), citing `ppfas_factsheet`; the expense ratio answer names the factsheet month.

### Prompt (run `/clear` first)
```
Implement Phase 7 from @Docs/implementation.md: app/llm/client.py (Protocol,
GroqClient via the openai SDK with base_url=LLM_BASE_URL, JSON mode,
GROQ_API_KEY/LLM_MODEL from st.secrets or .env, exponential backoff on 429/5xx
honouring retry-after, FakeLLMClient) and
app/query/generator.py with the prompt from @Docs/architecture.md §6.5, including
the date-transparency rule for NAV/AUM/expense ratio. No tests for this phase.
```

---

## Phase 8 — Validator + Formatter + Pipeline (Query E, F, orchestration)

**Goal:** `pipeline.answer(question) -> BotResponse` works end-to-end for every response kind.

**Architecture refs:** §6.1, §6.6, §6.7, §9, D6.

### Tasks
1. `app/query/validator.py` — `check(result, chunks) -> ValidationOutcome` where outcome is one of `ok | retry | not_found | advice | performance` plus a possibly-modified answer. Checks from §6.6:
   - `source_id` ∈ retrieved chunk source_ids → else `retry`.
   - `found` and non-empty answer → else `not_found`.
   - Sentence count ≤ `MAX_SENTENCES` → else truncate (sentence splitter that doesn't break on `Rs.`, `e.g.`, `No.`, decimals like `0.63`).
   - Advice phrases (`we recommend`, `you should invest`, `better fund`, `good investment`, `i suggest`, …) → `advice`.
   - Return/growth claims (`returned`, `CAGR`, `grew by`, `% returns`, `outperform`) → `performance`. Percentages are allowed only if they literally appear in the cited chunk (expense ratio, exit load, allocation).
   - **Number grounding:** every number in the answer (normalize `₹`, `Rs.`, commas, `%`) must appear in the text of a chunk from the cited `source_id` → else `retry`.
2. `app/query/formatter.py` — `render(result, chunks) -> BotResponse`: look up URL via the registry (`get_source(result.source_id).url`), `last_updated` = `fetched_at` of the cited chunk formatted as `"22 Nov 2026"`. Also `render_template(kind, source_id)` for refusals/not-found so they also show `Last updated` when they carry a link.
3. `app/query/pipeline.py` — `answer(question: str) -> BotResponse`, exactly the flow in §6.1:
   1. `detect_pii` → `pii_blocked` (return before **any** logging of the text).
   2. Embed the question once (`embed_query`), then `classify_intent(q, v)` → template for advice / performance / out_of_scope.
   3. `retriever.search(q, v, general=intent.general)` → `not_found` (with fallback link) if not found.
   4. `generate` → `validator.check`; on `retry` call generate once more with an added instruction ("Your previous answer cited an invalid source or ungrounded number; answer again strictly from the context"); second failure → `not_found`.
   5. `formatter.render`.
   - Wrap everything in try/except → `BotResponse(kind="error")` with a friendly message; log the exception type only.
   - **Logging (§9):** stdlib `logging` to `logs/app.log` (git-ignored): timestamp, intent, retrieved source_ids + scores, response kind, latency ms. Question text only after the PII check passes.
   - Dependencies (embedder, collection, LLM) injected or lazily loaded once, so the UI can cache them.
4. Debug CLI: `python -m app.query.pipeline "question"` prints the formatted response.
5. Tests:
   - `tests/test_validator.py`: each §6.6 check (invalid source_id → `retry`; empty/`found=false` → `not_found`; > 3 sentences truncated without breaking on `Rs.`, `e.g.`, `0.63`; advice phrases → `advice`; return claims → `performance`; ungrounded number → `retry`).
   - `tests/test_pipeline.py` with stubbed retriever + `FakeLLMClient`: one test per `BotResponse.kind`; PII message never reaches the fake LLM nor the log (use `caplog`); invalid source_id triggers exactly one retry; ungrounded number → `not_found`; **every** response has exactly one URL, including `pii_blocked` (→ `sebi_investor_charter`).

### Done when
- [ ] `python -m app.query.pipeline "What is the lock-in period for Parag Parikh ELSS Tax Saver Fund?"` prints a ≤ 3-sentence answer, one source URL, and a "Last updated" date.
- [ ] Advice, performance, PII, and out-of-scope questions return the right templates.
- [ ] Typical latency < 5 s (PRD §9).
- [ ] All tests pass.

### Prompt (run `/clear` first)
```
Implement Phase 8 from @Docs/implementation.md: app/query/validator.py (§6.6),
app/query/formatter.py (§6.7) and app/query/pipeline.py orchestrating A→F with one
retry, error handling, and PII-safe logging (§9) per @Docs/architecture.md. Add a
debug CLI, tests/test_validator.py, and tests/test_pipeline.py covering every
BotResponse.kind with FakeLLMClient (every response has exactly one URL).
```

---

## Phase 9 — Streamlit UI

**Goal:** The minimal chat UI from architecture §7, satisfying FR-11 – FR-14.

**Architecture refs:** §7, D7.

### Tasks
1. `app/ui.py`:
   - `st.set_page_config(page_title="INDMoney MF Bot")`, title, `WELCOME` line, and a persistent `st.info("ⓘ " + DISCLAIMER)` at the top (also in the sidebar or footer so it's always visible while scrolling).
   - Three example-question buttons (`EXAMPLE_QUESTIONS`); clicking one submits it as if typed.
   - `st.chat_input` + `st.chat_message` history from `st.session_state.messages`.
   - Render each bot reply as:
     ```
     <answer text>
     Source: [<domain/path>](<url>)        ← clickable (FR-14)
     Last updated from sources: 22 Nov 2026
     ```
   - **PII-blocked turns:** show the warning, but do **not** append the user's message (or the warning pair) to `session_state` history.
   - `@st.cache_resource` for embedder, intent example index (`intent_classifier.load_index()`), Chroma collection, and LLM client; pass them into the pipeline.
   - `st.spinner("Looking that up in official sources…")` while answering.
   - If the Chroma collection is empty/missing on startup, show an error telling the user to run `python -m app.ingest` and commit `chroma_db/`. Never ingest from the UI.
   - Single-turn: each question is answered independently (history is display-only).
2. Small "About" expander: scope (AMC + 4 schemes), the 20 sources link (`sources.md`), and the disclaimer.

### Done when
- [ ] `streamlit run app/ui.py` shows welcome line, disclaimer, 3 working example buttons.
- [ ] Each example returns an answer with a clickable link and the date line.
- [ ] Typing a PAN shows the warning and the message does not appear in history after the next turn.

### Prompt (run `/clear` first)
```
Implement Phase 9 from @Docs/implementation.md: app/ui.py per
@Docs/architecture.md §7 — welcome line, persistent disclaimer, 3 example buttons,
chat history (display only, PII turns never stored), cached resources, clickable
source link + "Last updated from sources" line, and an empty-index error state
(no auto-ingest).
```

---

## Phase 10 — Evaluation + Threshold Tuning

**Goal:** Measured proof against PRD §11 targets, and a tuned `SIM_THRESHOLD`.

**Architecture refs:** §10. PRD §11.

### Tasks
1. `eval/sample_qa.yaml` — 15–20 items (the deliverable uses 5–10 of them). Schema:
   ```yaml
   - id: q01
     question: What is the exit load of Parag Parikh Flexi Cap Fund?
     expected_kind: answer
     expected_source_ids: [ppfcf_scheme, ppfcf_kim, ppfas_factsheet]   # any of
     key_facts: ["365 days", "2%"]       # fill in from the real source after ingestion
   ```
   Cover: expense ratio, exit load, minimum SIP, ELSS lock-in, riskometer, benchmark, fund manager, CAS / capital-gains statement, "what is an expense ratio" (AMFI), riskometer levels (SEBI), categorization (AMFI) — plus refusals: 2 advice, 2 performance, 2 PII, 1 out-of-scope, 1 not-in-sources.
   > Fill `key_facts` by reading the actual ingested sources — don't let Claude invent them.
2. `eval/run_eval.py`:
   - Runs `pipeline.answer()` for each item; also calls `retriever.search()` directly for retrieval hit rate.
   - Sleeps `EVAL_DELAY_SECONDS` between questions (`--delay` overrides it) to stay within Groq rate limits; the client's 429 backoff handles any remaining bursts. Questions answered by templates (PII / advice / performance) make no LLM call, but sleeping on every item is simpler and fine.
   - `--sweep-threshold` only needs retrieval, so it makes no LLM calls and needs no delay.
   - Metrics from §10: retrieval hit rate, citation correctness, factual accuracy (all `key_facts` substrings present, normalized), format compliance (≤ 3 sentences, exactly 1 URL, date present), refusal accuracy, PII block rate.
   - Prints a table with pass/fail vs PRD targets; writes `eval/results.json` and `eval/sample_qa_results.md` (question → answer → link).
   - `--sweep-threshold 0.25:0.50:0.05` mode: for each τ, compute retrieval hit rate and correct `not_found` rate, and print the best value.
3. Set `SIM_THRESHOLD` in settings to the tuned value; re-run.

### Done when
- [ ] `python -m eval.run_eval` meets PRD §11: factual accuracy ≥ 90%, citation 100%, format 100%, refusals 100%, PII 100%, retrieval hit ≥ 90%.
- [ ] If a target misses, fix root causes in this order: cleaner (missing text) → chunker (split facts) → aliases/boost → prompt. Don't lower targets.

### Prompt (run `/clear` first)
```
Implement Phase 10 from @Docs/implementation.md: eval/sample_qa.yaml (structure
and questions; leave key_facts as TODO for me to fill from the sources) and
eval/run_eval.py computing the metrics in @Docs/architecture.md §10 vs
@Docs/PRD.md §11, with EVAL_DELAY_SECONDS between questions, a retrieval-only --sweep-threshold
mode, and markdown export of the sample Q&A.
```

---

## Phase 11 — Deliverables + Deployment

**Goal:** Everything in PRD §12 is shipped.

**Architecture refs:** §11. PRD §12, §13.

### Tasks
1. **`sources.md`** — generated, not hand-written: `python -m app.ingestion.registry --export-md` writes a table (#, source_id, title, publisher, format, URL) from `sources.yaml`.
2. **Sample Q&A deliverable** — pick 5–10 items from `eval/sample_qa_results.md` → `sample_qa.md` at repo root (question, answer, link, "Last updated").
3. **README.md** — overview; scope (PPFAS + 4 schemes, 20 sources); architecture diagram (copy from architecture §2); setup:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env   # add GROQ_API_KEY and LLM_MODEL
   python -m app.ingest
   streamlit run app/ui.py
   ```
   plus how to run tests and eval; the disclaimer snippet (deliverable #5); how to refresh sources (re-run ingest → re-run eval → commit `chroma_db/`); how to supply a page manually in `data/raw/` if it won't fetch; known limitations from PRD §13 (stale facts, PDF tables, JS-rendered pages need a manual save, small embedding model, single-turn, `Last updated` = download date, Groq rate limits).
4. **Deployment (Streamlit Community Cloud or HF Spaces):**
   - `chroma_db/` is committed to git (along with `data/processed/` and `data/chunks.jsonl`). The host serves this prebuilt index. **No auto-ingest on startup**: if the collection is missing or empty, the UI shows the Phase 9 error.
   - Before deploying: run `python -m app.ingest`, run the eval, then `git add chroma_db/ && git commit`. Check that `git ls-files chroma_db/` lists the SQLite file and the segment folders.
   - Put `GROQ_API_KEY` and `LLM_MODEL` in the platform secrets (Streamlit Cloud: app settings → Secrets; locally `.streamlit/secrets.toml`, which is git-ignored). The client reads `st.secrets` first, then the environment.
   - The MiniLM model is downloaded on first query embedding (cached by `@st.cache_resource`); expect a slower first request.
   - Smoke-test the hosted URL with the 3 example questions and a PII message.
5. **Fallback:** if hosting fails, record a ≤ 3-minute demo: example questions → advice refusal → performance refusal → PII block → a not-in-sources question.

### Done when
- [ ] Repo has `README.md`, `sources.md`, `sample_qa.md`, disclaimer in the UI.
- [ ] Hosted link works (or demo video recorded).
- [ ] A fresh clone following the README reaches a working chat.

### Prompt (run `/clear` first)
```
Implement Phase 11 from @Docs/implementation.md: sources.md export from the
registry, sample_qa.md from eval results, README.md (setup, scope, architecture,
tests/eval, disclaimer, known limitations from @Docs/PRD.md §13), and deployment
prep per @Docs/architecture.md §11 (chroma_db/ committed, no auto-ingest,
GROQ_API_KEY/LLM_MODEL via st.secrets).
```

---

## Appendix A — Traceability (Phase → PRD Requirement)

| PRD item | Phase |
|---|---|
| §7.1 Loading | 1, 2 |
| §7.2 Chunking | 3 |
| §7.3 Embedding, §7.4 Storing | 4 |
| FR-7, FR-8, FR-9, FR-10 | 5 (+ validator in 8) |
| FR-1, FR-2, FR-6 | 6, 7 |
| FR-3, FR-4, FR-5 | 7, 8 |
| FR-11 – FR-14 | 9 |
| §11 Success metrics | 10 |
| §12 Deliverables | 11 |

## Appendix B — Common Pitfalls to Watch for in Claude's Output

| Pitfall | What to check |
|---|---|
| Uses Chroma's default embedding function | `get_or_create_collection` must not pass `embedding_function`; vectors always come from `embedder.py`. |
| Treats Chroma distance as similarity | With cosine space, `similarity = 1 - distance`. |
| Chunks exceed 256 tokens silently | Chunker stats must print max tokens, and the max must be ≤ 256. |
| LLM writes URLs | URL must come only from `get_source(source_id).url`. |
| PII text logged before the check | `detect_pii` is the first line of `pipeline.answer`; test with `caplog`. |
| Factsheet chunks all tagged `multi` | Cleaner must assign per-scheme `scheme_name`. |
| Over-eager "returns" regex refuses factual questions | Test "how do I file tax returns on capital gains" style phrasing. |
| Advice regex matches bare buy/sell/switch/redeem | "How do I redeem my units?" and "Can I switch from regular to direct plan?" must be `factual`. |
| None in Chroma metadata | Convert to `""` before `add`, back to `None` on read. |
| Tests hitting network / real LLM | All tests use mocks / `FakeLLMClient`. |
| Hard-coded thresholds in modules | Everything tunable lives in `config/settings.py`. |
| A headless browser sneaks back in | No headless-browser package in `requirements.txt` or code; thin pages are saved manually. |
| Loader clobbers good raw files | Writes go to a temp file + `os.replace` on success only; check the code path for a failed `--force` fetch. |
| JSON mode errors from Groq | The prompt must mention "JSON"; handle `json.loads` failure as `found=False`. |
| Eval hammers the API | `EVAL_DELAY_SECONDS` between questions; client backs off on 429. |
| `chroma_db/` ignored or ingest added to the UI | `git check-ignore chroma_db/` prints nothing; `ui.py` never calls ingestion. |
