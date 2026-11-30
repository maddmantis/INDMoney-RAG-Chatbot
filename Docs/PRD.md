# PRD: INDMoney MF Bot (Facts-Only Mutual Fund FAQ Assistant)

| Field | Value |
|---|---|
| Product | INDMoney MF Bot |
| Type | RAG (Retrieval-Augmented Generation) chatbot, working prototype |
| Source of requirements | `Docs/Problemstatement.txt` |
| Status | Draft v1.1 (open questions resolved; see §14) |

---

## 1. Overview

INDMoney MF Bot is a FAQ assistant that answers **factual** questions about selected PPFAS Mutual Fund schemes and general mutual fund topics. Examples: expense ratio, exit load, minimum SIP, ELSS lock-in, riskometer, benchmark, and how to download statements.

It answers **only from a fixed set of 20 official public pages** (PPFAS AMC, AMFI, SEBI). Every answer cites exactly one source link. The bot never gives investment advice, opinions, or performance comparisons.

## 2. Problem

- Retail investors comparing schemes struggle to find basic facts spread across scheme pages, KIM PDFs, factsheets, and regulator sites.
- Support and content teams spend time answering the same mutual fund questions again and again.
- Generic chatbots can make up numbers or slip into advice, which is a compliance risk.

## 3. Goals and Non-Goals

### Goals
1. Answer factual mutual fund questions accurately, grounded only in the curated official sources.
2. Show **one clear citation link** in every answer.
3. Politely refuse advice, opinion, or portfolio questions and point to a relevant educational link.
4. Show a clear, sequential RAG pipeline (ingestion → retrieval → generation) with each stage kept separate.
5. Ship a working prototype plus the required deliverables (Section 12).

### Non-Goals
- Investment advice, recommendations, or suitability assessment.
- Computing, comparing, or projecting returns or performance.
- User accounts, portfolio linking, or transaction support.
- Crawling beyond the 20 listed URLs (internal links are **not** followed).
- Third-party blogs or aggregator sites as sources.

## 4. Target Users

| User | Need |
|---|---|
| Retail investor | Quick, trustworthy facts to compare schemes (expense ratio, exit load, lock-in, minimum SIP). |
| Support / content team | Consistent, cited answers to repetitive questions. |

## 5. Scope

### 5.1 AMC and Schemes in Scope
**AMC:** PPFAS Mutual Fund

| Scheme | Category |
|---|---|
| Parag Parikh Flexi Cap Fund | Flexi Cap (Equity) |
| Parag Parikh Large Cap Fund | Large Cap (Equity) |
| Parag Parikh ELSS Tax Saver Fund | ELSS (Equity, 3-year lock-in) |
| Parag Parikh Conservative Hybrid Fund | Conservative Hybrid |

### 5.2 Source Corpus (20 URLs, Exhaustive)

**PPFAS Mutual Fund (13)**

| # | Source | Format | URL |
|---|---|---|---|
| 1 | Flexi Cap Fund: Scheme page | HTML | https://amc.ppfas.com/schemes/parag-parikh-flexi-cap-fund/ |
| 2 | Flexi Cap Fund: KIM | PDF | https://amc.ppfas.com/downloads/parag-parikh-flexi-cap-fund/KIM_PPFCF.pdf?31082026 |
| 3 | Large Cap Fund: Scheme page | HTML | https://amc.ppfas.com/schemes/parag-parikh-large-cap-fund/ |
| 4 | Large Cap Fund: FAQ | HTML | https://amc.ppfas.com/schemes/parag-parikh-large-cap-fund/faqs/ |
| 5 | Large Cap Fund: KIM | PDF | https://amc.ppfas.com/pplcf/pdf/KIM_Parag_Parikh_Large_Cap_Fund.pdf?09012026_1 |
| 6 | ELSS Tax Saver Fund: Scheme page | HTML | https://amc.ppfas.com/schemes/parag-parikh-elss-tax-saver-fund/ |
| 7 | ELSS Tax Saver Fund: FAQ | HTML | https://amc.ppfas.com/schemes/parag-parikh-elss-tax-saver-fund/faqs/ |
| 8 | ELSS Tax Saver Fund: KIM | PDF | https://amc.ppfas.com/downloads/parag-parikh-tax-saver-fund/kim-parag-parikh-tax-saver-fund.pdf?31082026 |
| 9 | Conservative Hybrid Fund: Scheme page | HTML | https://amc.ppfas.com/schemes/parag-parikh-conservative-hybrid-fund/ |
| 10 | Conservative Hybrid Fund: KIM | PDF | https://amc.ppfas.com/downloads/parag-parikh-conservative-hybrid-fund/kim-parag-parikh-conservative-hybrid-fund.pdf |
| 11 | Conservative Hybrid Fund: FAQ | PDF | https://amc.ppfas.com/ppchf/pdf/CHF-FAQs.pdf |
| 12 | Monthly Factsheet (Oct 2026, all schemes) | PDF | https://amc.ppfas.com/downloads/factsheet/2026/ppfas-mf-factsheet-for-October-2026.pdf?20112026 |
| 13 | Investor Desk (statements) | HTML | https://amc.ppfas.com/investor-desk/ |

**AMFI (5)**

| # | Source | Format | URL |
|---|---|---|---|
| 14 | Investor Corner | HTML | https://www.amfiindia.com/investor |
| 15 | Expense Ratio | HTML | https://www.amfiindia.com/investor/knowledge-center-info?zoneName=expenseRatio |
| 16 | Categorization of MF Schemes | HTML | https://www.amfiindia.com/investor/knowledge-center-info?zoneName=CategorizationOfMutualFundSchemes |
| 17 | Download CAS | HTML | https://www.amfiindia.com/online-center/download-cas |
| 18 | What is a CAS | HTML | https://www.amfiindia.com/investor/become-mf-distributor?zoneName=consolidatedAcct |

**SEBI (2)**

| # | Source | Format | URL |
|---|---|---|---|
| 19 | Investor Charter for Mutual Funds | PDF | https://investor.sebi.gov.in/pdf/investor-charter/mf_amc_amfi.pdf |
| 20 | Risk-o-meter Circular (Oct 2020) | PDF | https://www.sebi.gov.in/sebi_data/attachdocs/oct-2020/1602580413614.pdf |

## 6. Functional Requirements

### 6.1 Question Answering
| ID | Requirement |
|---|---|
| FR-1 | Answer factual queries about in-scope schemes: expense ratio, exit load, minimum SIP/lumpsum, ELSS lock-in, riskometer, benchmark, fund manager, category, statement download, and similar. |
| FR-2 | Answer general mutual fund concept questions covered by the AMFI and SEBI sources (what an expense ratio is, what a CAS is, scheme categorization, riskometer levels). |
| FR-3 | Answers are **at most 3 sentences**. |
| FR-4 | Every answer includes **exactly one** citation link: the URL of the source the answer was taken from. |
| FR-5 | Every answer ends with `Last updated from sources: <date>`, where the date is the ingestion date of the cited source. |
| FR-6 | If the retrieved context does not contain the answer, the bot says it doesn't have that information in its official sources and links the most relevant source (such as the scheme page or AMFI Investor Corner). It must never guess. |

### 6.2 Refusals and Guardrails
| ID | Requirement |
|---|---|
| FR-7 | Detect and refuse advice or opinion questions ("Should I buy/sell X?", "Which fund is best?", "Is X good for me?") with a polite, facts-only message plus a relevant educational link (such as AMFI Investor Corner or the SEBI Investor Charter). |
| FR-8 | Do not compute, compare, or project returns. For performance questions, link to the official factsheet (source #12) without quoting or comparing returns. |
| FR-9 | **No PII:** detect PAN, Aadhaar, account/folio numbers, OTPs, emails, and phone numbers in user input. Reject the message with a warning, and never store, log, or send PII to the LLM. |
| FR-10 | Out-of-scope questions (other AMCs, stocks, crypto, unrelated topics) get a polite scope message. |

### 6.3 User Interface
| ID | Requirement |
|---|---|
| FR-11 | Minimal chat UI with a welcome line. |
| FR-12 | Three clickable example questions, e.g. "What is the expense ratio of Parag Parikh Flexi Cap Fund?", "What is the lock-in period for Parag Parikh ELSS Tax Saver Fund?", "How do I download my capital-gains statement?" |
| FR-13 | Persistent disclaimer: **"Facts-only. No investment advice."** |
| FR-14 | The citation is shown as a clickable link under each answer. |

## 7. RAG Architecture

The system follows the sequential RAG stages. Each stage is a **separate, independently runnable module** with its own inputs and outputs.

```
INGESTION (offline)                                   RETRIEVAL + GENERATION (online)
┌─────────┐   ┌──────────┐   ┌───────────┐   ┌──────────┐      ┌───────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
│ Loading │ → │ Chunking │ → │ Embedding │ → │ Storing  │      │ Guardrail │ → │ Retrieve │ → │ Generate │ → │ Format + │
│ (HTML/  │   │(recursive│   │ MiniLM-L6 │   │ ChromaDB │ ───→ │ (PII /    │   │ top-k    │   │ LLM, ≤3  │   │ citation │
│  PDF)   │   │ +semantic│   │    -v2    │   │          │      │  advice)  │   │ chunks   │   │ sentences│   │ + date   │
└─────────┘   └──────────┘   └───────────┘   └──────────┘      └───────────┘   └──────────┘   └──────────┘   └──────────┘
```

### 7.1 Stage 1: Loading
- Fetch only the 20 listed URLs. Do **not** follow internal links.
- HTML: extract the main content and strip navigation, footers, scripts, and cookie banners. Keep heading structure (h1–h4) and tables.
- PDF: extract text page by page and keep tables where possible (`pdfplumber`).
- Save raw and cleaned text to disk (e.g. `data/raw/`, `data/processed/`) so later stages can be re-run without re-scraping. If a raw file already exists it is reused, and a failed fetch never overwrites an existing file.
- Metadata per document: `source_id`, `url`, `title`, `source_type` (scheme_page / kim / faq / factsheet / investor_desk / amfi / sebi), `scheme_name` (or `general`), `publisher` (PPFAS / AMFI / SEBI), `fetched_at`.

### 7.2 Stage 2: Chunking
The strategy depends on the document type:

| Document type | Strategy | Rationale |
|---|---|---|
| FAQ pages / FAQ PDF | **Semantic, one Q&A pair per chunk** | Each Q&A is a self-contained unit of meaning. Splitting it would separate questions from their answers. |
| Scheme pages, AMFI/SEBI HTML | **Heading-aware recursive** (split by section headings, then paragraphs and sentences) | The content is organized into titled sections such as "Exit Load" and "Minimum Investment". |
| KIM, factsheet, SEBI PDFs | **Recursive character splitting** (~500–800 characters, ~100 overlap), separators `\n\n` → `\n` → `. ` → ` ` | Long, dense, semi-structured text. Overlap keeps facts that straddle a boundary. |
| Tables (e.g. factsheet scheme details) | Keep each table row or block whole, prefixed with the scheme name and table heading | Keeps "scheme → value" facts together. |

- Every chunk inherits its document's metadata, plus `chunk_id` and `section` / `page`.
- In the multi-scheme factsheet, tag each chunk with the scheme it belongs to.
- Note: all-MiniLM-L6-v2 truncates input at 256 tokens, so chunks must stay under that limit.

### 7.3 Stage 3: Embedding
- Model: **`sentence-transformers/all-MiniLM-L6-v2`** (384-dimensional, runs locally).
- Use the same model for chunks and queries. Normalize embeddings for cosine similarity.
- Embed in batches. There is no change detection: every ingestion run re-embeds all chunks, which is fast for a corpus this small (under a minute on CPU).

### 7.4 Stage 4: Storing (Vector DB)
- **ChromaDB**, persistent local client (`chroma_db/`), with a single collection (`ppfas_mf_faq`) using cosine distance. The built `chroma_db/` is committed to git and served as is by the hosted app (no ingestion on startup).
- Store the embedding, chunk text, and all metadata.
- Ingestion is idempotent: re-running replaces each source's chunks instead of duplicating them.

### 7.5 Stage 5: Query Guardrails (pre-retrieval)
1. **PII check** with regex patterns for PAN, Aadhaar, phone, email, OTP-like numbers, and account/folio numbers. If any match, block the message and show a PII warning.
2. **Intent classification**: factual / advice-opinion / performance / out-of-scope (deterministic rules only, no LLM). Advice and out-of-scope questions get a templated refusal with an educational link. Performance questions get a factsheet link.

### 7.6 Stage 6: Retrieval
- Embed the query and fetch the top-k chunks (k ≈ 4–6) from ChromaDB.
- If the query names a scheme, apply a `scheme_name` metadata filter (include `general` chunks for concept questions).
- Use a similarity threshold. If no chunk passes it, return the "not in sources" response (FR-6).

### 7.7 Stage 7: Generation
- An LLM gets the system prompt, the retrieved chunks (each with its `source_id`/URL), and the question.
- System prompt rules: answer only from the context, at most 3 sentences, no advice or opinions, no return calculations, and say "not available" if the context lacks the answer.
- The LLM returns the answer plus the `source_id` it relied on. The app maps that ID to the URL, so citation links are never invented.

### 7.8 Stage 8: Response Formatting
```
<answer, ≤3 sentences>
Source: <one URL>
Last updated from sources: <fetched_at date>
```

## 8. Response Templates

**Factual (example)**
> The exit load for Parag Parikh Flexi Cap Fund is … [per source].
> Source: https://amc.ppfas.com/schemes/parag-parikh-flexi-cap-fund/
> Last updated from sources: 22 Nov 2026

**Advice refusal**
> I can only share factual information about mutual fund schemes and can't give investment advice or recommendations. To learn how to evaluate funds yourself, see AMFI's investor resources.
> Source: https://www.amfiindia.com/investor

**Performance question**
> I don't compute or compare returns. You can see official performance data in the latest PPFAS factsheet.
> Source: https://amc.ppfas.com/downloads/factsheet/2026/ppfas-mf-factsheet-for-October-2026.pdf?20112026

**PII detected**
> For your safety, please don't share personal details like PAN, Aadhaar, account numbers, OTPs, email addresses, or phone numbers. Please rephrase your question without them.

## 9. Non-Functional Requirements

| Area | Requirement |
|---|---|
| Accuracy | Answers grounded 100% in the retrieved context. No made-up numbers or links. |
| Latency | Under ~5 s per answer on a typical laptop or hosted demo. |
| Privacy | No PII stored or logged. Query logs, if kept, are PII-scrubbed. |
| Transparency | One citation and a "Last updated" date on every answer. |
| Reproducibility | One command each for `ingest` and `run`. Pinned dependencies. |
| Maintainability | Each RAG stage is its own module (`loader`, `chunker`, `embedder`, `store`, `retriever`, `generator`, `guardrails`). |

## 10. Suggested Tech Stack

| Layer | Choice |
|---|---|
| Language | Python 3.10+ |
| Scraping | `requests` + `BeautifulSoup` (HTML), `pdfplumber` (PDF). No headless browser. |
| Chunking | LangChain `RecursiveCharacterTextSplitter` plus custom FAQ/heading splitters |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector DB | ChromaDB (persistent) |
| LLM | Groq (OpenAI-compatible API, JSON-mode output). Model set by `LLM_MODEL`; key `GROQ_API_KEY` from `.env` or `st.secrets` |
| UI | Streamlit |
| Hosting | Streamlit Community Cloud (or Hugging Face Spaces) with the committed `chroma_db/`; otherwise a ≤3-min demo video |

## 11. Success Metrics (Evaluation)

| Metric | Target |
|---|---|
| Factual accuracy on the sample Q&A set | ≥ 90% |
| Answers with exactly one valid citation | 100% |
| Answers ≤ 3 sentences with a "Last updated" line | 100% |
| Advice/performance questions correctly refused | 100% |
| PII inputs blocked | 100% |
| Retrieval hit rate (correct source in top-k) | ≥ 90% |

## 12. Deliverables

1. **Working prototype link** (app or notebook), or a ≤3-min demo video.
2. **Source list** (`sources.csv` or `sources.md`) of the 20 URLs.
3. **README** with setup steps, scope (AMC and schemes), and known limitations.
4. **Sample Q&A file** with 5–10 queries, the bot's answers, and their links.
5. **Disclaimer snippet** used in the UI ("Facts-only. No investment advice.").

## 13. Known Limitations and Risks

| Risk | Mitigation |
|---|---|
| Source pages or PDF URLs change (versioned query strings like `?31082026`) | Store the fetch date and show "Last updated". Re-run ingestion periodically. |
| Facts go stale (e.g. the expense ratio changes monthly) | Show the ingestion date. Prefer the latest factsheet for time-sensitive values. |
| "Last updated from sources" is the date the sources were **downloaded**, not the date of the figures. Date-sensitive values have their own as-of date in the source (e.g. factsheet NAV "as on October 30, 2026", AUM "as on October 31, 2026", expense ratio as on the last business day of the factsheet month), which can be weeks older than the download date. | The answer states the source's own "as on" date for NAV, AUM and expense ratio (generator prompt rule, architecture §6.5), and says NAV changes every business day. |
| PDF table extraction quality | Table-aware extraction plus manual spot checks of key facts. |
| JS-rendered pages return empty HTML | The loader flags pages with very little text. Save those pages manually from a browser into `data/raw/`; the loader reuses existing files instead of re-fetching. |
| LLM rate limits (Groq 429s) | Retry with exponential backoff (honouring `retry-after`), and pause between questions during evaluation. |
| LLM hallucination or slipping into advice | Strict system prompt, a similarity threshold, citation by `source_id`, and output checks for advice language. |
| Small embedding model misses paraphrases | Metadata filters by scheme name, tuned k, and optional query rewriting. |

## 14. Open Questions (Resolved)

| # | Question | Decision |
|---|---|---|
| 1 | Which LLM to use for generation, and what cost or latency budget applies? | **Groq** through its OpenAI-compatible API, with JSON-mode output and a configurable `LLM_MODEL`. Fast, low-cost hosted inference fits the < 5 s latency target. 429s are retried with backoff. |
| 2 | UI framework and hosting target? | **Streamlit**, hosted on Streamlit Community Cloud (Hugging Face Spaces as an alternative). The committed `chroma_db/` is served as is. |
| 3 | Should "Last updated" be the scrape date or the document's own publication date? | The **download date** of the cited source (`fetched_at`). |
| 4 | Should the bot keep conversation history, or treat each question as single-turn? | **Single-turn.** History is shown in the UI only and never sent to the LLM. |
