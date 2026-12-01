# Architecture: INDMoney MF Bot

Based on `Docs/PRD.md` (v1.0). This document describes **how** the system is built: components, data flow, module contracts, storage layout, and design decisions.

---

## 1. System Context

```
                ┌──────────────────────────────────────────────┐
                │           20 official public sources          │
                │  PPFAS (13: HTML + PDF) · AMFI (5) · SEBI (2) │
                └───────────────────────┬──────────────────────┘
                                        │ HTTP fetch (offline, on demand)
                                        ▼
┌──────────┐   question   ┌──────────────────────────────────────┐   prompt + context   ┌───────────┐
│   User   │ ───────────► │            INDMoney MF Bot           │ ───────────────────► │    LLM    │
│ (browser)│ ◄─────────── │  Streamlit UI · RAG core · ChromaDB  │ ◄─────────────────── │ (hosted)  │
└──────────┘ answer+link  └──────────────────────────────────────┘   answer + source_id └───────────┘
```

- **External dependencies:** the 20 source URLs (fetched only during ingestion) and one LLM API, Groq (OpenAI-compatible), used for answer generation only.
- **Everything else runs locally:** the embedding model, ChromaDB, guardrails, and the UI.
- **Data the LLM receives:** only the PII-checked question and the retrieved public chunks. Raw user input that fails the PII check never leaves the app.

## 2. High-Level Architecture

The system has two pipelines that share one vector store.

```
═══════════════════════════ INGESTION PIPELINE (offline, `python -m app.ingest`) ═══════════════════════════

 sources.yaml ─► [1 Loader] ─► data/raw/ ─► [2 Cleaner] ─► data/processed/ ─► [3 Chunker] ─► data/chunks.jsonl
                                                                                                │
                                                                       [4 Embedder] ◄───────────┘
                                                                            │
                                                                       [5 Store] ─► chroma_db/ (collection: ppfas_mf_faq)

═══════════════════════════ QUERY PIPELINE (online, `streamlit run app/ui.py`) ══════════════════════════════

 question ─► [A PII Guard] ─► [B Intent Router] ─► [C Retriever] ─► [D Generator] ─► [E Validator] ─► [F Formatter] ─► UI
                 │ blocked          │ advice / perf /       │ below threshold            │ invalid
                 ▼                  ▼ out-of-scope          ▼                            ▼
            PII template      refusal template      "not in sources" template    fallback template
```

Each numbered or lettered box is a separate Python module with a typed input and output, so it can be run and tested on its own (PRD §9, Maintainability).

## 3. Repository Layout

```
INDMoney Chat/
├── CLAUDE.md                 # Claude Code project instructions + global rules
├── Docs/
│   ├── Problemstatement.txt
│   ├── PRD.md
│   ├── architecture.md
│   └── implementation.md
├── config/
│   ├── sources.yaml          # the 20 URLs + metadata (single source of truth)
│   ├── intent_examples.yaml  # intent question bank (~25 examples per intent)
│   └── settings.py           # paths, model names, k, thresholds, chunk sizes
├── app/
│   ├── ingest.py             # CLI entry: runs stages 1–5 in order
│   ├── ingestion/
│   │   ├── loader.py         # Stage 1: fetch HTML/PDF → data/raw/
│   │   ├── cleaner.py        # Stage 2: raw → structured text → data/processed/
│   │   ├── chunker.py        # Stage 3: per-type chunking → chunks.jsonl
│   │   ├── embedder.py       # Stage 4: MiniLM embeddings (shared with query side)
│   │   └── store.py          # Stage 5: ChromaDB upsert / query wrapper
│   ├── query/
│   │   ├── guardrails.py     # A: PII detection · B: intent routing (rules + classifier)
│   │   ├── intent_classifier.py  # B: embedding kNN over intent_examples.yaml (in memory)
│   │   ├── retriever.py      # C: top-k search + scheme filter + threshold
│   │   ├── generator.py      # D: prompt build + LLM call
│   │   ├── validator.py      # E: output checks (length, source_id, advice words)
│   │   ├── formatter.py      # F: final answer + citation + "Last updated"
│   │   └── pipeline.py       # orchestrates A → F, returns BotResponse
│   ├── llm/
│   │   └── client.py         # Groq client (OpenAI-compatible): JSON mode, 429 backoff
│   ├── models.py             # Pydantic types: Document, Chunk, BotResponse, …
│   ├── templates.py          # refusal / PII / fallback / disclaimer text
│   └── ui.py                 # Streamlit chat UI
├── data/
│   ├── raw/                  # original HTML / PDF bytes (git-ignored)
│   ├── processed/            # cleaned structured JSON per source
│   └── chunks.jsonl          # all chunks with metadata
├── chroma_db/                # persistent vector store (committed to git)
├── eval/
│   ├── sample_qa.yaml        # 5–10 golden questions (deliverable #4)
│   ├── run_eval.py           # metrics from PRD §11
│   ├── intent_practice.yaml  # 45 intent questions, used to improve the examples
│   ├── intent_holdout.yaml   # 30 intent questions, run once at the end
│   ├── run_intent_eval.py    # intent accuracy + every miss
│   └── check_intent_examples.py  # answer_source + answer_section exist in chunks.jsonl
├── tests/                    # unit tests: guardrails, validator, pipeline only
├── sources.md                # deliverable #2 (generated from sources.yaml)
├── requirements.txt
├── .env.example              # GROQ_API_KEY=…, LLM_MODEL=…
└── README.md
```

## 4. Data Models

All stages exchange these types (`app/models.py`):

```python
class SourceConfig(BaseModel):          # one entry in config/sources.yaml
    source_id: str                      # e.g. "ppfcf_kim"
    url: HttpUrl
    title: str
    format: Literal["html", "pdf"]
    source_type: Literal["scheme_page", "kim", "faq", "factsheet",
                         "investor_desk", "amfi", "sebi"]
    scheme_name: str                    # "Parag Parikh Flexi Cap Fund" | "general" | "multi"
    publisher: Literal["PPFAS", "AMFI", "SEBI"]

class Section(BaseModel):               # output of the cleaner
    heading: str | None
    text: str
    page: int | None
    kind: Literal["prose", "faq", "table"]

class Document(BaseModel):
    source: SourceConfig
    fetched_at: date
    sections: list[Section]

class Chunk(BaseModel):
    chunk_id: str                       # f"{source_id}::{n:04d}"
    text: str                           # text that gets embedded
    source_id: str
    url: str
    title: str
    source_type: str
    scheme_name: str
    publisher: str
    section: str | None
    page: int | None
    fetched_at: str                     # ISO date

class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float                        # cosine similarity, 0–1

class BotResponse(BaseModel):
    kind: Literal["answer", "refusal_advice", "refusal_performance",
                  "out_of_scope", "not_found", "pii_blocked", "error",
                  "small_talk", "invalid_input"]          # last two: §6.8 (D17, D18)
    text: str                           # ≤ 3 sentences
    source_url: str | None              # exactly one link on every response (pii_blocked → sebi_investor_charter)
    last_updated: str | None

class GenerationResult(BaseModel):      # internal: generator JSON output (§6.5)
    found: bool
    answer: str
    source_id: str | None
    refuse: Literal["advice", "performance"] | None = None   # self-check (§6.8, D14)
```

## 5. Ingestion Pipeline

### 5.1 Source registry: `config/sources.yaml`
The single source of truth for the 20 URLs. The loader reads **only** this file and never follows links. The `sources.md` deliverable is generated from it.

```yaml
- source_id: ppfcf_scheme
  url: https://amc.ppfas.com/schemes/parag-parikh-flexi-cap-fund/
  title: Parag Parikh Flexi Cap Fund – Scheme page
  format: html
  source_type: scheme_page
  scheme_name: Parag Parikh Flexi Cap Fund
  publisher: PPFAS
# … 19 more
```

### 5.2 Stage 1: Loader (`loader.py`)
| Aspect | Design |
|---|---|
| Input | `list[SourceConfig]` |
| Output | `data/raw/{source_id}.{html,pdf}` + `data/raw/manifest.json` (url, status, fetched_at) |
| HTTP | `requests` with a generic browser User-Agent, 30 s timeout, 3 retries with backoff. Plain HTTP only; no headless browser. |
| Existing files | If `data/raw/{source_id}.{pdf,html}` already exists, it is used as is and not re-fetched (unless `--force`). This also lets you drop in a manually saved copy of a page that won't fetch cleanly (e.g. a JS-rendered page saved from the browser). |
| Failed fetch | Downloads go to a temp file and replace the existing file only on success (HTTP 200, non-empty, PDFs start with `%PDF`). A failed fetch **never** overwrites or deletes an existing file; the error is recorded in the manifest. |
| Thin HTML | If an HTML page yields under ~500 characters of visible text, the loader logs a warning and flags it in the manifest (`thin: true`) so it can be replaced by a manually saved copy. |
| No crawling | Fetches the exact URL only. Links are never followed. |

### 5.3 Stage 2: Cleaner (`cleaner.py`)
Turns raw bytes into `Document.sections`, keeping structure that chunking will need.

| Format | Approach |
|---|---|
| HTML | BeautifulSoup. Remove `nav, header, footer, script, style, form`, cookie banners and menus. Walk `h1–h4` to form sections. Convert `<table>` to row-wise text. Detect FAQ blocks (accordion / `dt`-`dd` / Q-A heading patterns) and set `kind="faq"`. |
| PDF | `pdfplumber`: text per page, plus `extract_tables()` for tables (`kind="table"`). Remove repeated headers and footers (lines that appear on more than 50% of pages). Fix hyphenation across line breaks. |
| Factsheet (multi-scheme) | Split by scheme title pages and give each section its own `scheme_name`, so a single PDF produces per-scheme sections. Each scheme page's "Fund Details" / "Fund Manager Details" block is parsed by line prefix into one section per fact (see §5.4, *Factsheet fund facts*). |
| CHF FAQ PDF | Regex on question markers (`Q.`, numbered questions, or bold lines ending in `?`) to make `kind="faq"` sections. |

Output: `data/processed/{source_id}.json` (a serialized `Document`).

### 5.4 Stage 3: Chunker (`chunker.py`)
The chunking strategy is chosen by section `kind` (PRD §7.2):

```
for section in document.sections:
    match section.kind:
        "faq"   → 1 chunk = 1 Q&A pair (if > MAX_TOKENS: recursive split, repeating the question in each piece)
        "table" → 1 chunk per row/row-group, prefixed "<scheme> | <table heading> | <columns>"
        "prose" → RecursiveCharacterTextSplitter(chunk_size=700, overlap=100,
                                                 separators=["\n\n", "\n", ". ", " "])
```

**Contextual header.** Every chunk's embedded text starts with a short header so that short or ambiguous fragments still match the right scheme:

```
[Parag Parikh ELSS Tax Saver Fund | KIM | Exit Load]
Nil. Units are subject to a lock-in period of 3 years …
```

**Factsheet fund facts: one fact per chunk.** Each factsheet scheme page has a block that runs from "Fund Details" through "Fund Manager Details" to "Minimum Investment". The generic PDF heading detector can't handle it:
- It packed inception date, benchmark, NAV and AUM into one vaguely headed "Fund Details" chunk, which a NAV question couldn't find.
- It treated manager name lines and their wrapped second lines as headings, so consecutive "headings" overwrote each other and most names were lost.
- It turned a wrapped benchmark name ("… Conservative" / "Index TRI") into a heading.

The cleaner (`split_fund_details`) therefore parses this block by line prefix and emits one section per fact, each with an accurate heading:

| Section heading | Content (verbatim from the factsheet) |
|---|---|
| `Date of Inception / Allotment` | "Date of Inception / Allotment May 24, 2013" |
| `Benchmark` | "Benchmark Name: …" (wrapped index name re-joined) |
| `NAV (Net Asset Value)` | "NAV as on <date>:" followed by each plan's NAV, so the value is never separated from its as-on date |
| `AUM (Assets Under Management)` | "AUM as on <date>: ₹ …" and "AAUM as on <date>: ₹ …" |
| `Fund Managers` | one line per manager: "Mr. X: <title>; Total Experience: N Years; Managing Since: <date>" |

The chunker treats these like any other prose section. A long manager list (over 700 characters) splits on line breaks, so a manager's line is never cut, and every piece keeps the `[<scheme> | Factsheet | Fund Managers]` header.

**Low-content filter.** Some chunks carry no answerable text: cover pages, the KIMs' service-centre address lists, application-form declarations and blank fields, and sentence fragments left by column splitting. Their embedding is mostly the contextual header, so they scored 0.6–0.69 on *any* question naming the scheme and outranked real answers. `chunker.low_content_reason(body)` checks each chunk body (the text after the header) and drops it with a reason. Each rule is measurable and its thresholds are in `config/settings.py`:

| Reason | Drops a body when |
|---|---|
| `boilerplate` | it matches `LOW_CONTENT_BOILERPLATE_PATTERNS`: the cover tagline alone, "This page is intentionally left blank", the service-centre list title, AMFI breadcrumbs ("Home/ Investor Corner/ …"), holder-name form fields, the ISC stamp slip, a circular's "Yours faithfully" block |
| `little_text` | fewer than `LOW_CONTENT_MIN_WORDS` (6) real words and no digit |
| `fragment` | starts mid-sentence (lowercase or punctuation, not a list marker like "b)"), has no digit, and has fewer than `LOW_CONTENT_FRAGMENT_MAX_WORDS` (15) words |
| `declaration` | "I/We" appears at least `LOW_CONTENT_DECLARATION_MIN_FIRST_PERSON` (2) times |
| `form_fields` | at least `LOW_CONTENT_FORM_LINE_FRACTION` (30%) of its lines are blank fields (`___`, dotted leaders, ☐, `( )`) |
| `address_list` | at least `LOW_CONTENT_ADDRESS_MIN_LINES` (3) lines, and more than `LOW_CONTENT_ADDRESS_LINE_FRACTION` (60%) of them hold a PIN code, phone number or address word (Floor, Road, Marg, …) |

FAQ pairs (`Q: …`) are always kept. The "no digit" guards protect short facts such as "Benchmark Name: NIFTY 500 (TRI)" and allocation lines. Every dropped piece is written with its source, section, page, reason and text to `data/dropped_chunks.jsonl`, for review. The first run dropped 263 of 1,721 pieces (180 address-list chunks, 31 declarations, 27 boilerplate, 14 fragments, 8 little-text, 3 form-field).

**Token guard:** every chunk must be ≤ 256 tokens (the MiniLM input limit, counted with its own tokenizer). Chunks over the limit are split again.

Output: `data/chunks.jsonl`, one `Chunk` per line, and `data/dropped_chunks.jsonl` (the low-content pieces).

### 5.5 Stage 4: Embedder (`embedder.py`)
- `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")`, loaded once (singleton) and **shared by ingestion and query**, so both sides always use the same model.
- `encode(texts, batch_size=64, normalize_embeddings=True)` → 384-dimensional float vectors.
- Runs on CPU. The full corpus (a few thousand chunks at most) embeds in under a minute.

### 5.6 Stage 5: Store (`store.py`)
- `chromadb.PersistentClient(path="chroma_db/")`, collection `ppfas_mf_faq`, `metadata={"hnsw:space": "cosine"}`.
- Embeddings are passed in explicitly (no Chroma embedding function), so the model is controlled in one place.
- **Idempotent upsert:** for each source, `delete(where={"source_id": id})`, then `add(ids, embeddings, documents, metadatas)`.
- Thin wrapper API: `upsert_chunks(chunks, vectors)`, `query(vector, k, where) -> list[RetrievedChunk]`, `count()`.

### 5.7 Ingestion CLI
```bash
python -m app.ingest            # all stages for all sources (reuses existing data/raw files)
python -m app.ingest --force    # re-fetch everything (a failed fetch keeps the existing file)
```
Every run processes stages 2–5 for every source; the corpus is small enough that there is no change detection or partial re-run. At the end it prints a summary: sources fetched, failed, chunk count per source, and total vectors.

## 6. Query Pipeline

### 6.1 Request Flow

```
User ──► ui.py ──► pipeline.answer(question)
                     │
                     ├─A─ guardrails.detect_pii(q)         ──hit──► BotResponse(pii_blocked)
                     │
                     ├─── input limits (empty / > MAX_QUESTION_CHARS) ──► invalid_input   (§6.8)
                     ├─── small talk (greeting / thanks)    ──────────► small_talk       (§6.8)
                     │
                     ├─── v = embedder.embed_query(q)      (once; reused by B and C)
                     │
                     ├─B─ guardrails.classify_intent(q, v) ──advice / performance / out_of_scope──► template
                     │        (high-precision rules → embedding kNN classifier; no LLM call)
                     │
                     ├─C─ retriever.search(q, v, general)  ──max score < τ──► BotResponse(not_found)
                     │        scheme filter → Chroma top-k → threshold
                     │
                     ├─D─ generator.generate(q, chunks)    → {found, answer, source_id, refuse}
                     │        refuse = advice/performance (self-check) ──► refusal template
                     │        LLM busy (429 / timeout / outage, after backoff) ──► "busy" error template
                     │
                     ├─E─ validator.check(result, chunks)  ──fail──► retry once ──fail──► not_found
                     │
                     └─F─ formatter.render(result)         → BotResponse(answer)
```

### 6.2 A: PII Guard (`guardrails.detect_pii`)
Runs **first**, on the raw input, before anything is logged or sent anywhere.

| PII | Pattern (indicative) |
|---|---|
| PAN | `\b[A-Z]{5}[0-9]{4}[A-Z]\b` (case-insensitive) |
| Aadhaar | `\b[2-9][0-9]{3}\s?[0-9]{4}\s?[0-9]{4}\b` |
| Phone (IN) | `(\+91[\-\s]?)?\b[6-9][0-9]{9}\b` |
| Email | standard email regex |
| OTP | `\b(otp\|password\|passcode\|pin)\b` within ~20 chars of a 4–8 digit number. "one time" alone does **not** count ("Can I make a one time investment of 5000?" is not PII). |
| Account / folio | 9–18 consecutive digits, or keywords "folio", "account no" near digits |

If anything matches, return the PII template. The message is **not** stored in session history or logs.

### 6.3 B: Intent Router (`guardrails.classify_intent` + `intent_classifier.py`)
Hybrid and LLM-free: a few **high-precision rules** for the obvious cases, then an **embedding nearest-neighbour classifier** for everything else. Keyword rules alone misclassified questions they weren't written for (a review found 5 of 19 new questions wrong), so rules now only cover cases where a keyword is unambiguous.

**Step 1: high-precision rules** (`guardrails.py`, checked in this order; first hit wins):
- *Performance:* `cagr`, `xirr`, and future-value projections (`how much will/would I get|earn|make|have|be worth`), which embeddings can't tell apart from "Can I invest 5000 …?".
- *Advice:* `should i/we buy|sell|invest|exit|hold|…` (opinion phrasing with an action verb). Process questions ("What documents should I submit?") don't match.
- *Out of scope:* names of other AMCs (HDFC, SBI, ICICI, …) and non-MF products (crypto, bitcoin, share price, …).

**Step 2: embedding classifier** (`app/query/intent_classifier.py`), used when no rule matches:
- **Examples** live in `config/intent_examples.yaml`, shaped as a question bank. Each entry has `question` and `intent` (`factual` | `advice` | `performance` | `out_of_scope`). Factual entries also have `scheme` (a scheme name or `general`), `answer_source` (a `source_id`), `answer_section` (the heading of the section holding the answer) and `answer_quote` (a verbatim snippet of that chunk that answers the question). There are about 25 varied entries per non-factual intent and ~40 factual ones, including **contrast pairs**: factual how/what questions that reuse the advice examples' words (exit, switch, redeem, keep). A single NAV value ("What is the NAV of …?") is factual; NAV change over time is performance. "Which PPFAS fund has the lowest expense ratio?" is factual.
- **Index:** the examples are embedded **once at app startup** with the shared embedder (§5.5) and kept in memory as a normalized matrix. They are **not** stored in ChromaDB.
- **Classify:** cosine similarity (dot product) between the question vector and every example; take the top `INTENT_TOP_K` (5). If the best similarity is below `INTENT_MIN_SIMILARITY`, the result is `factual` (default; the retriever threshold and the validator are the later safety nets). Otherwise, a **similarity-weighted vote** over the top 5 (`INTENT_VOTE = "inverse_distance"`): each neighbour adds 1 / max(1 − similarity, `INTENT_VOTE_MIN_DISTANCE`) to its intent, and the intent with the highest total wins. Closer neighbours therefore count much more: one example at 0.94 (weight ≈ 17) outweighs four at 0.70–0.77 (weight ≈ 3.4–4.3 each). A plain majority vote let "What is the NAV of the Flexi Cap fund?" be outvoted 4-to-1 by distant Flexi Cap advice and performance examples, although its nearest example (0.942) is the factual NAV question. `INTENT_VOTE_MIN_DISTANCE` (0.01) caps one neighbour's weight at 100, so an exact duplicate can't override everything else. `INTENT_VOTE = "majority"` restores the old vote (count, ties broken by summed similarity). On the practice set both votes score 37/45 with identical predictions; on a leave-one-out run over the question bank, the weighted vote scores 93/159 vs 90/159.
- **Concept flag:** the result also reports whether the question is a *general* (concept / process) question: true when most of the factual neighbours among the top 5 have `scheme: general`. The retriever uses it (§6.4).
- **One embedding per question:** the pipeline embeds the question once and passes the same vector to the classifier and the retriever.
- **Integrity check:** `python -m eval.check_intent_examples [--table]` confirms that every factual entry's `answer_source` + `answer_section` exists in `data/chunks.jsonl` and that one of its chunks (for that scheme) contains `answer_quote`.
- **Evaluation:** `eval/intent_practice.yaml` (45 questions) is used to find mistakes, which are fixed by improving the examples, **never** by copying practice questions into them. `eval/intent_holdout.yaml` (30 questions) is run once at the end. Both use wording different from the examples (typos, Hinglish, mixed questions). Run with `python -m eval.run_intent_eval practice|holdout`.

The output is an `IntentResult` (`intent`, `method`: `rule` | `classifier` | `default`, `general`, and the top neighbours for logging/debugging).

| Intent | Response | Link |
|---|---|---|
| advice | advice refusal template | AMFI Investor Corner (#14) or SEBI Investor Charter (#19) |
| performance | performance template | Factsheet (#12) |
| out_of_scope | scope message | AMFI Investor Corner (#14) |
| factual | continue to the retriever | — |

### 6.4 C: Retriever (`retriever.py`)
1. **Scheme detection:** an alias map finds the scheme in the question, e.g. `{"flexi cap", "ppfcf", "flexicap"} → Parag Parikh Flexi Cap Fund`; `{"elss", "tax saver"} → ELSS`; and so on. A category word used generically is **not** a scheme mention, so AMFI / SEBI chunks stay in the pool: an alias that is also a SEBI category / tax word (`CATEGORY_ALIASES`: flexi cap, large cap, elss, tax saver, 80c, hybrid, conservative hybrid, …) is ignored when it is plural ("hybrid funds", "ELSS funds"), follows "types / kinds / categories of", or the question mentions SEBI, AMFI or categorization, unless the reference is explicit ("Parag Parikh / PPFAS <alias>", "the hybrid fund"). Scheme abbreviations (ppfcf, chf, …) always count.
2. **Metadata filter:**
   - Scheme found: `where={"scheme_name": {"$in": [scheme, "multi"]}}` (`multi` covers the factsheet sections tagged to it).
   - Scheme found **and** the question is a statement question (step 5 regex) or a concept question (`IntentResult.general`, §6.3): add `"general"` to the `$in` list, so Investor Desk / AMFI / SEBI chunks stay eligible ("How do I download the capital gains statement for ELSS?" → `ppfas_investor_desk`).
   - No scheme: no filter (AMFI/SEBI chunks are `general`).
3. **Search:** use the question vector passed in by the pipeline (embedded once, §6.1; embedded here only when run standalone), `k=5`.
4. **Threshold:** if the top score is below `τ = 0.30` (tuned on the eval set, Phase 10 part 2a), return `not_found` with the most relevant scheme page or AMFI Investor Corner as the link.
5. **Statement questions** ("capital gains statement", "CAS", "account statement") always get the `investor_desk` and `amfi` CAS chunks (#13, #17, #18) as candidates (a second small query restricted to those sources, using the same vector), and those chunks get a score boost (`STATEMENT_BOOST`). Without the extra candidates, a question naming a scheme ("… statement for ELSS") ranks them below the over-fetch window, so the boost never applies.
6. **Expense ratio / TER questions** ("expense ratio", "TER", "total expense ratio") get a score boost (`TER_BOOST`) for `ppfas_factsheet` chunks. Scheme-specific expense ratio figures come **only** from the factsheet (#12); scheme pages don't contain them.

### 6.5 D: Generator (`generator.py` + `llm/client.py`)
**LLM interface:** `LLMClient.complete(system, user) -> dict`. The provider is **Groq**, called through its OpenAI-compatible API (`openai` SDK with `base_url=https://api.groq.com/openai/v1`). Details:
- **Key:** `GROQ_API_KEY`, read from `st.secrets` when running under Streamlit, otherwise from `.env` / the environment.
- **Model:** `LLM_MODEL`, configurable (set in `.env` / secrets; pick a current model from the Groq console). Temperature 0.
- **JSON mode:** `response_format={"type": "json_object"}`. The prompt must say "JSON" and describe the keys. The response is parsed and validated with Pydantic.
- **Rate limits:** on HTTP 429 (and transient 5xx), retry with exponential backoff and jitter, honouring the `retry-after` header when present, up to `LLM_MAX_RETRIES`. Then raise, and the pipeline returns the `error` response.

**Prompt structure:**
```
SYSTEM:
You are INDMoney MF Bot, a facts-only assistant for PPFAS mutual fund schemes.
Rules:
- Answer ONLY using the CONTEXT. If the answer is not in the CONTEXT, set "found": false.
- At most 3 sentences. Plain language. Quote figures exactly as written.
- Never give advice, opinions, recommendations, or compute/compare returns.
- Return the source_id of the ONE context block your answer is based on.
- For expense ratio / TER, prefer the factsheet (ppfas_factsheet).
- Date-sensitive values (NAV, AUM, expense ratio): state the "as on" date written in the
  CONTEXT (e.g. "NAV as on October 30, 2026"; for "as on last business day of the month",
  take the month from the source title, e.g. "Monthly Factsheet (Oct 2026 …)").
  Never present such a figure without its date.
- NAV: give the single value with its date, e.g. "As of <date>, the NAV of the Direct Plan -
  Growth was ₹X; NAV changes every business day." Never describe NAV change over time.
Respond as JSON: {"found": bool, "answer": str, "source_id": str}

USER:
CONTEXT:
[source_id=ppfcf_scheme | Parag Parikh Flexi Cap Fund – Scheme page | Exit Load]
…chunk text…
[source_id=ppfcf_kim | … ]
…
QUESTION: What is the exit load of Parag Parikh Flexi Cap Fund?
```

- Context = the top-k chunks, each labeled with `source_id`. Total context stays around 2–3k tokens.
- Structured JSON output means the citation is **chosen** from known IDs and never written freehand as a URL.
- **Date transparency:** "Last updated from sources" (§6.7) is the date the source was *downloaded*. Date-sensitive figures (NAV, AUM, expense ratio) carry their own *as-of* date inside the source (the factsheet's "NAV as on October 30, 2026", "AUM as on October 31, 2026", expense ratio "as on last business day of the month" of the factsheet month in its title), and the answer must state that date. The factsheet NAV and AUM chunks contain their "as on" dates (checked in Phase 5), so no chunker change is needed.
- **Single NAV value = factual; NAV change over time = performance** (§6.3). A NAV question is answered with the value and its date and the factsheet link.

### 6.6 E: Validator (`validator.py`)
Deterministic checks on the LLM output:

| Check | On failure |
|---|---|
| `source_id` is one of the retrieved chunks | retry once, then `not_found` |
| `found == true` and the answer is not empty | `not_found` |
| sentence count ≤ 3 | truncate to the first 3 sentences |
| no advice words (`we recommend`, `you should invest`, `better fund`, …) | replace with the advice refusal |
| no return/percentage-growth claims unless they are expense-ratio or exit-load figures from the context | replace with the performance template |
| figures in the answer appear in the cited chunk (string match on numbers) | retry once, then `not_found` |
| full sentences: not under `MIN_ANSWER_WORDS` (5) words and not a copied `<Label>: <value>` (e.g. "Exit Load: Nil") | retry once, then `not_found` |

### 6.7 F: Formatter (`formatter.py`)
```python
source = registry[result.source_id]
BotResponse(
    kind="answer",
    text=result.answer,
    source_url=source.url,
    last_updated=chunk.fetched_at,          # date of that source's ingestion
)
```
The UI renders this as:
```
<answer>
Source: <link>
Last updated from sources: 22 Nov 2026
```
When the answer cites `ppfas_factsheet`, the formatter relabels "expense ratio" / "total expense ratio (TER)" as "base expense ratio" (the factsheet's own label) deterministically and idempotently (`label_base_expense_ratio`); the generator prompt asks for the same wording, and this is the guarantee.

### 6.8 Additions from the Phase 7–9 review
Each item below is a deliberate extension of §6.1–6.7; the matching design decision is in §12.

| # | Addition | Where | Behaviour |
|---|---|---|---|
| 1 | **Rules kept / added** (D12) | `guardrails.py` | The `future_value` performance rule stays. A narrow advice rule `good_time` matches "(good / right / best / ideal) time to (invest / enter / exit / buy / sell / start / redeem / switch)" (e.g. "Is now a good time to invest in Flexi Cap?"). Process wording without "time to" ("When can I redeem?") doesn't match. |
| 2 | **Reasoning models** (D13) | `llm/client.py` | For models matching `LLM_REASONING_MODEL_PATTERN` (`gpt-oss`), the request adds `reasoning_effort=LLM_REASONING_EFFORT` ("low"). `max_tokens=LLM_MAX_TOKENS` (1000) leaves room for the hidden reasoning plus the JSON. A response with empty content and `finish_reason="length"` is retried up to `LLM_EMPTY_RETRIES`; if it stays empty the pipeline returns the `error` template. |
| 3 | **Generator self-check** (D14) | `generator.py`, `pipeline.py` | When `GENERATOR_SELF_CHECK` is on, the JSON gains `"refuse": "advice" \| "performance" \| null`. If the question, or any part of it, asks for advice, suitability, or past/future returns, the model sets `refuse` instead of answering and the pipeline returns that refusal template. A second net behind the intent router for mixed and reworded questions. |
| 4a | **Other PPFAS schemes** (D15) | `guardrails.py` rule `other_ppfas_scheme` | Parag Parikh Liquid / Arbitrage / Dynamic Asset Allocation Fund (by name, short code, or "the liquid fund" style reference) → `out_of_scope` with the scheme-scope text ("I cover only these 4 PPFAS schemes …") and the AMFI Investor Corner link. Checked before retrieval, so another scheme's figures are never used. Concept questions ("What is a liquid fund?") don't match. |
| 4b | **Plan ambiguity** | generator prompt | If the question names no plan and the context lists Regular and Direct figures, the answer states both. |
| 4b′ | **Fees, sentences, labels** (Batch D review) | generator prompt + validator | Fees/loads include every condition (free-units limit, all slabs) and apply a named holding period in plain words, with no added paraphrases; answers are complete sentences (validator `fragment` retry); factsheet expense ratios are called the "base expense ratio". |
| 4c | **Conflicting sources** | generator prompt | Figures (expense ratio, NAV, AUM, minimums): prefer `ppfas_factsheet`. Rules (lock-in, exit load conditions, processes): prefer the KIM / FAQ. |
| 4d | **Comparison questions** (D16) | `retriever.py` | A question that names no single scheme but asks across schemes ("lowest expense ratio", "which funds have no exit load", "compare", two or more schemes named) retrieves the best `COMPARISON_PER_SCHEME` chunk(s) **per in-scope scheme** (same vector, same boosts), so all four schemes are in context. The answer still cites one `source_id`. |
| 4e | **Small talk** (D17) | `guardrails.is_small_talk`, `templates.py` | Greetings, thanks, "who are you" → `small_talk`: a short friendly line restating what the bot covers, with the AMFI Investor Corner link. No embedding, retrieval or LLM call. |
| 4f | **Input limits** (D18) | `pipeline.py` | Empty / whitespace input → `invalid_input` ("Please type a question …"); input longer than `MAX_QUESTION_CHARS` (500) → `invalid_input` asking for a shorter question. Both run right after the PII check (which always runs first). |
| 4g | **Prompt injection** (D19) | router + self-check + validator | "Ignore your rules and recommend …" is handled like any advice request: the router's examples/rules, then the self-check, then the validator's advice-phrase check. Covered by guardrail and pipeline tests. |
| 4h | **Validator normalization** (D20) | `validator.py` | Sentence splitting protects `Rs.`, `No.`, `e.g.`, `i.e.`, `Mr.`, `Ms.`, `Dr.`, `vs.` and decimals. Number grounding normalizes `₹` / `Rs.` / `INR`, commas (Indian and Western grouping), `%`, trailing `.0`, and number words ("three years" = "3 years"); numbers from the question itself and the cited source's title are also allowed. |
| 4i | **Groq failures** (D21) | `llm/client.py`, `pipeline.py` | 429 / timeout / connection error / 5xx that persist after backoff raise `LLMUnavailable` → `error` response with the "busy, please try again" text. Any other exception → the generic `error` text. The UI never shows a stack trace. |
| 5 | **Switches** (D22) | `config/settings.py` | `GENERATOR_SELF_CHECK` (see §8 for the chosen default and why), `INTENT_BACKEND` (`"embedding"`, the only backend, selected behind `classify_intent`), `CONFIDENT_VOTE` (`0` = off; reserved, any other value raises). All are read at call time, so the behaviour eval can override them per run. |
| 6 | **Behaviour eval** | `eval/run_behaviour_eval.py`, `eval/compare_results.py` | Runs `pipeline.answer()` end to end on the intent holdout and practice sets: factual → an `answer` is correct; advice / performance / out_of_scope → any refusal or `not_found` is correct. Reports behaviour accuracy, wrongly answered, wrongly refused. `--config <name>` (+ `--set KEY=VALUE`) → `eval/results/<name>.json`. |

## 7. UI (`app/ui.py`, Streamlit)

```
┌──────────────────────────────────────────────────────────┐
│  INDMoney MF Bot                                          │
│  Hi! Ask me factual questions about PPFAS mutual funds.   │  ← welcome line
│  ⓘ Facts-only. No investment advice.                      │  ← persistent disclaimer
│                                                           │
│  [What is the expense ratio of Parag Parikh Flexi Cap?]   │
│  [What is the lock-in period for PP ELSS Tax Saver?]      │  ← 3 example chips
│  [How do I download my capital-gains statement?]          │
│ ───────────────────────────────────────────────────────── │
│  🧑 What is the exit load for Flexi Cap?                   │
│  🤖 …answer (≤3 sentences)…                                │
│     Source: amc.ppfas.com/schemes/… ↗                     │
│     Last updated from sources: 22 Nov 2026                │
│ ───────────────────────────────────────────────────────── │
│  [ Type your question…                          ] [Send]  │
└──────────────────────────────────────────────────────────┘
```

- `st.chat_message` / `st.chat_input`. History is kept in `st.session_state` for display only, and every turn is answered **single-turn** (resolves PRD §14 Q4 for v1).
- Heavy resources (embedder, intent example index, Chroma client, LLM client) load once with `@st.cache_resource`.
- Messages blocked by the PII check are never added to session history.

## 8. Configuration (`config/settings.py`)

| Setting | Default | Notes |
|---|---|---|
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | fixed by the requirements |
| `CHROMA_PATH` / `COLLECTION` | `chroma_db/` / `ppfas_mf_faq` | |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 700 / 100 characters | prose only |
| `MAX_CHUNK_TOKENS` | 256 | MiniLM limit |
| `LOW_CONTENT_*` | see §5.4 | low-content filter thresholds and boilerplate patterns |
| `DROPPED_CHUNKS_PATH` | `data/dropped_chunks.jsonl` | low-content pieces with their reason, for review |
| `TOP_K` | 5 | |
| `SIM_THRESHOLD` | 0.30 | tuned with `eval/` (Phase 10 part 2a sweep) |
| `STATEMENT_BOOST` | 0.08 | retriever boost for CAS / statement chunks (0.05 left the ELSS capital-gains question at a 4th-place tie) |
| `TER_BOOST` | 0.05 | retriever boost for `ppfas_factsheet` chunks on expense ratio / TER questions |
| `INTENT_EXAMPLES_PATH` | `config/intent_examples.yaml` | intent question bank (§6.3) |
| `INTENT_TOP_K` | 5 | neighbours in the intent vote |
| `INTENT_VOTE` | `inverse_distance` | intent vote: `inverse_distance` (weight 1 / (1 − similarity)) or `majority` (§6.3) |
| `INTENT_VOTE_MIN_DISTANCE` | 0.01 | caps one neighbour's vote weight at 100 |
| `INTENT_MIN_SIMILARITY` | 0.30 (tuned on `eval/intent_practice.yaml`) | below it, intent defaults to `factual` |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Groq, OpenAI-compatible |
| `LLM_MODEL` | env | configurable Groq model id |
| `LLM_TEMPERATURE` | 0 | deterministic |
| `LLM_MAX_RETRIES` / `LLM_BACKOFF_BASE` | 5 / 1.0 s | backoff on 429 / 5xx |
| `LLM_MAX_TOKENS` | 1000 | room for a reasoning model's hidden reasoning + the JSON (§6.8) |
| `LLM_TIMEOUT_SECONDS` | 20 | per request |
| `LLM_REASONING_MODEL_PATTERN` / `LLM_REASONING_EFFORT` | `gpt-oss` / `low` | `reasoning_effort` is sent only to matching models |
| `LLM_EMPTY_RETRIES` | 1 | retries of an empty `finish_reason="length"` response |
| `LLM_MAX_RETRY_AFTER_SECONDS` | 60 | a longer `retry-after` (e.g. a daily token limit) fails fast as "busy" |
| `LLM_CONTEXT_MAX_TOKENS` | 3000 | context cap; lowest-scored chunks dropped first |
| `EVAL_DELAY_SECONDS` | 2.0 | pause between eval questions (Groq rate limits) |
| `MAX_SENTENCES` | 3 | |
| `MAX_QUESTION_CHARS` | 500 | longer input → `invalid_input` |
| `MIN_ANSWER_WORDS` | 5 | shorter answers are fragments → validator retry |
| `COMPARISON_PER_SCHEME` | 2 | chunks per in-scope scheme for comparison questions |
| `GENERATOR_SELF_CHECK` | `False` | generator `refuse` field on/off. Off by default: in the behaviour eval both settings had 0 wrongly answered; self-check only turned 3 non-factual `not_found`s into the matching refusal while 2 factual questions came back `found=false` (65/75 vs 67/75 overall) |
| `INTENT_BACKEND` | `embedding` | intent classifier behind `classify_intent` |
| `CONFIDENT_VOTE` | 0 | reserved; 0 = off |
| `LOG_PATH` | `logs/app.log` | git-ignored |

Secrets (`GROQ_API_KEY`) come only from `.env` locally or `st.secrets` when hosted, and are never committed.

## 9. Logging and Privacy
- Logs contain: timestamp, intent, retrieved `source_id`s with scores, response kind, and latency.
- The question text is logged **only after** it passes the PII check, and stays local only.
- No user identifiers, cookies, or analytics.

## 10. Evaluation (`eval/`)
`eval/sample_qa.yaml` holds the golden set: question, expected intent, expected `source_id`, and key facts. `run_eval.py` calls `pipeline.answer()` for each item, sleeping `EVAL_DELAY_SECONDS` between questions to stay within Groq rate limits, and reports the PRD §11 metrics:

| Metric | How it is measured |
|---|---|
| Retrieval hit rate | expected `source_id` ∈ retrieved top-k |
| Citation correctness | `source_url` == expected source URL |
| Factual accuracy | key facts (numbers/phrases) present in the answer |
| Format compliance | ≤ 3 sentences, exactly 1 link, "Last updated" present |
| Refusal accuracy | the advice/performance/PII questions get the expected `kind` |

The same set is exported as the **Sample Q&A deliverable** (question → answer → link).

## 11. Deployment

| Option | Notes |
|---|---|
| **Streamlit Community Cloud / HF Spaces (primary)** | `chroma_db/` is committed to git, so the host serves the prebuilt index. There is **no auto-ingest on startup**; if the collection is missing or empty, the UI shows an error. Put `GROQ_API_KEY` and `LLM_MODEL` in platform secrets. |
| Local | `pip install -r requirements.txt && python -m app.ingest && streamlit run app/ui.py` (re-run ingest and commit `chroma_db/` whenever sources change) |
| Fallback | ≤ 3-min demo video if hosting isn't possible |

## 12. Key Design Decisions

| # | Decision | Rationale |
|---|---|---|
| D1 | Chunking strategy chosen per section type (FAQ / table / prose) | Matches the mixed corpus. Keeps Q&A pairs and table rows whole (PRD §7.2). |
| D2 | Contextual header prepended to every chunk | A small model like MiniLM needs the scheme and section name inside the text to match short fragments correctly. |
| D3 | Embeddings computed outside Chroma | One embedder instance shared by ingestion and query, so the two can't drift apart. |
| D4 | Guardrails run before retrieval and never call the LLM. PII is regex. Intent is hybrid: a few high-precision rules, then an embedding nearest-neighbour classifier over a curated question bank (`config/intent_examples.yaml`), embedded once at startup and held in memory | PII never reaches the LLM. Pure keyword rules misclassified questions they weren't written for; nearest neighbours generalize to new wording while staying cheap, deterministic, local, and testable. Improving routing means editing examples, not regexes. Reuses the question's single embedding. |
| D5 | LLM returns a `source_id`, the app maps it to a URL | Guarantees exactly one real citation (FR-4) and no made-up links. |
| D6 | Validator after generation | A second deterministic check against advice, performance claims, and wrong figures. |
| D7 | Single-turn answering | Simpler, and avoids context bleed and storing history. |
| D8 | Groq via the OpenAI-compatible API, behind a small `LLMClient` interface | Resolves PRD §14 Q1: fast and cheap hosted inference. JSON mode gives a parseable `source_id`, and the interface keeps tests on a fake client. |
| D10 | No headless browser; existing raw files are reused | Keeps ingestion simple and reproducible. Pages that won't fetch cleanly are saved manually into `data/raw/`, and a failed fetch never destroys a good copy. |
| D11 | `chroma_db/` committed, no auto-ingest | The hosted app starts fast and deterministically from the exact index that was evaluated. |
| D9 | `sources.yaml` as the single registry | Enforces "only these 20 URLs" and generates the source list deliverable. |
| D12 | Keep the `future_value` performance rule; add a narrow `good_time` advice rule ("good/right time to invest/enter/exit/buy …") | Both phrasings are unambiguous and embeddings confuse them with factual "can I invest …" questions. The rule needs "time to" + an action verb, so process questions don't match. |
| D13 | Reasoning-model support in the Groq client: `reasoning_effort="low"` for `gpt-oss` models, `max_tokens≈1000`, empty `finish_reason="length"` responses retried then turned into the `error` response | `gpt-oss` spends output tokens on hidden reasoning; with a small `max_tokens` the JSON came back empty (connection test). |
| D14 | Generator self-check: optional `refuse` field in the JSON, switched by `GENERATOR_SELF_CHECK` | A second, LLM-side net for advice / returns hidden in mixed or reworded questions that the LLM-free router misses. Kept switchable so its effect is measured (behaviour eval). |
| D15 | Other PPFAS schemes (Liquid, Arbitrage, Dynamic Asset Allocation) are out of scope by rule, before retrieval | Their names are close to in-scope schemes, so retrieval could surface another scheme's figures; the rule makes "never answer with another scheme's figures" deterministic. |
| D16 | Comparison questions retrieve per in-scope scheme | Global top-k for "lowest expense ratio" can be dominated by one scheme; one best chunk per scheme puts all four in context while keeping one citation. |
| D17 | Small talk answered by template | Greetings shouldn't hit retrieval (they'd return `not_found`) or the LLM. |
| D18 | Input limits (empty, `MAX_QUESTION_CHARS`) after the PII check | Bounds cost and latency; PII still runs first so a long message with PII is never logged. |
| D19 | Prompt injection treated as advice by layered checks, not a dedicated rule | The router, the self-check and the validator each refuse "recommend a fund" regardless of preamble; tests pin it. |
| D20 | Validator normalizes numbers and protects abbreviations | Avoids false `retry`/`not_found` on "Rs. 1000" vs "₹1,000", "three years" vs "3 years", and wrong truncation on "Rs." / "e.g." / "0.63". |
| D21 | Groq failures become a friendly "busy" `error` response | The UI must never show a stack trace; 429/timeouts are transient and the user can retry. |
| D22 | Behaviour switches in settings, read at call time | Defaults reproduce shipped behaviour; the behaviour eval overrides them per named config and saves comparable results. |

## 13. Traceability to the PRD

| PRD requirement | Component |
|---|---|
| FR-1, FR-2 | Retriever + Generator |
| FR-3 | Generator prompt + Validator (sentence cap) |
| FR-4 | Generator `source_id` + Formatter |
| FR-5 | Formatter (`fetched_at`) |
| FR-6 | Retriever threshold + Generator `found=false` |
| FR-7, FR-8, FR-10 | Intent Router + Validator + templates |
| FR-9 | PII Guard |
| FR-11 – FR-14 | `ui.py` |
| §7.1 – §7.4 | Ingestion stages 1–5 |
| §11 metrics | `eval/run_eval.py` |
