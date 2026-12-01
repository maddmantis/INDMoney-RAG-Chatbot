# INDMoney MF Bot

**Live demo:** https://indmoney-rag-bot.streamlit.app/  
**Repo:** https://github.com/maddmantis/INDMoney-RAG-Chatbot

A facts-only FAQ assistant for PPFAS Mutual Fund schemes. It answers short factual questions (expense ratio, exit load, lock-in, minimum SIP, NAV, benchmark, riskometer, how to get a statement) from a fixed set of official sources. Every answer has exactly one source link and a "Last updated from sources" date. It never gives investment advice and never computes or compares returns.

It was built as a showcase of what a retrieval-augmented FAQ assistant could look like for INDMoney users. **It is not affiliated with INDMoney or PPFAS Mutual Fund.**

> **Facts-only. No investment advice.** This is a showcase project, not affiliated with INDMoney or PPFAS Mutual Fund. Answers come only from the official PPFAS, AMFI and SEBI documents listed in [sources.md](sources.md) and may be out of date. Check the linked source before acting on anything.

See [sample_qa.md](sample_qa.md) for example answers.

## Scope

- **AMC:** PPFAS Mutual Fund.
- **4 schemes:** Parag Parikh Flexi Cap Fund, Parag Parikh Large Cap Fund, Parag Parikh ELSS Tax Saver Fund, Parag Parikh Conservative Hybrid Fund.
- **General topics:** CAS and account statements, what an expense ratio is, riskometer levels, scheme categories, grievances (from AMFI and SEBI pages).
- **20 official sources:** scheme pages, KIMs, FAQs, the monthly factsheet, the PPFAS Investor Desk, 5 AMFI pages and 2 SEBI documents. The full list is in [sources.md](sources.md), generated from `config/sources.yaml`. The bot never fetches anything else and never follows links.

Questions about other PPFAS schemes, other AMCs, stocks or crypto get an "outside my scope" reply. Questions about the INDMoney app or your account are pointed to INDMoney's in-app support.

## How it works

Two pipelines share one vector store:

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

Each box is its own Python module with a typed input and output, so it can be run on its own. Full design: [Docs/architecture.md](Docs/architecture.md).

### Ingestion (offline)

1. **Loader** (`app/ingestion/loader.py`): downloads the 20 URLs in `config/sources.yaml` with plain `requests` (no headless browser, no crawling) into `data/raw/`, with a manifest. An existing raw file is reused unless `--force`. Downloads go to a temp file and replace the target only on success, so a failed fetch never overwrites a good file. Pages with very little visible text (likely JavaScript-rendered) are flagged `thin`.
2. **Cleaner** (`app/ingestion/cleaner.py`): turns HTML and PDFs into structured sections (heading, text, page, kind `prose` / `table` / `faq`). It strips navigation and cookie banners, renders table rows as `column: value` pairs, detects FAQ pairs, removes repeated PDF headers and footers, and splits the multi-scheme factsheet so each section carries its own scheme name.
3. **Chunker** (`app/ingestion/chunker.py`): one chunk per FAQ pair or table row group, and heading-aware recursive splitting for prose. Every chunk gets a contextual header such as `[Parag Parikh ELSS Tax Saver Fund | KIM | Exit Load]` and stays within 256 MiniLM tokens. Low-content chunks (address lists, cover pages) are dropped.
4. **Embedder** (`app/ingestion/embedder.py`): `all-MiniLM-L6-v2` on CPU, normalized vectors. The same module embeds questions at query time.
5. **Store** (`app/ingestion/store.py`): ChromaDB with cosine distance and explicit vectors (no Chroma embedding function). Upserts replace each source's chunks, so re-running ingestion is idempotent. `chroma_db/` is committed, so the hosted app serves a prebuilt index.

### Query (online)

- **A. PII guard** (`app/query/guardrails.py`): regex checks for PAN, Aadhaar, phone, email, OTP, account or folio numbers, and "my account / PAN / Aadhaar … is <something with a digit>". A blocked message is never logged, stored in the chat history, or sent to the LLM.
- **B. Intent router** (`guardrails.py` + `intent_classifier.py`): a few high-precision rules first (CAGR / "how much will I get" → performance, "should I buy / sell …" → advice, other AMCs, other PPFAS schemes, crypto → out of scope). Then a k-nearest-neighbour vote over a curated bank of example questions (`config/intent_examples.yaml`) using the same MiniLM vectors, with no LLM call. Advice, performance and out-of-scope questions get a fixed template with one link.
- **C. Retriever** (`app/query/retriever.py`): detects the scheme from aliases and filters to it, over-fetches and re-ranks (with small boosts for statement and expense-ratio questions), and retries without the filter when nothing passes. If the best similarity is below `SIM_THRESHOLD` (0.30), the bot answers "not in my sources" and links the most relevant page.
- **D. Generator** (`app/query/generator.py`, `app/llm/client.py`): Groq through its OpenAI-compatible API in JSON mode. The model returns `{found, answer, source_id}` using only the retrieved context. Date-sensitive figures (NAV, expense ratio, AUM) must carry the "as on" date written in the source.
- **E. Validator** (`app/query/validator.py`): the cited `source_id` must be one of the retrieved chunks, every number must appear in the cited source, answers are cut to 3 sentences, and advice or return claims are refused. Fragments, swapped Direct/Regular figures and missing dates trigger one retry; a second failure gives "not in my sources".
- **F. Formatter** (`app/query/formatter.py`): looks up the URL from the registry (the LLM never writes URLs) and adds `Last updated from sources: <date>`. Factsheet expense ratios are labelled "base expense ratio", the factsheet's own term.

## Guardrails at a glance

| Guardrail | Where | What it does |
|---|---|---|
| PII block | `guardrails.detect_pii`, first step of `pipeline.answer` | Refuses the message before any logging or LLM call. It isn't added to the chat history. |
| Rules + embedding intent router | `guardrails.classify_intent`, `intent_classifier.py` | Advice, performance and out-of-scope questions get templates, with no LLM call. |
| Similarity threshold | `SIM_THRESHOLD = 0.30` (`config/settings.py`) | Weak matches give "not in my sources" instead of a guess. |
| Validator | `validator.check` | Citation must be among the retrieved sources, numbers must be grounded, ≤ 3 sentences, no advice or return claims; one retry, then "not in my sources". |
| Registry-only links | `formatter.render`, `templates.template_response` | Every response has exactly one URL, always from `config/sources.yaml`. |

## Setup

Requires Python 3.10+ (3.12 recommended) and a free [Groq](https://console.groq.com) API key.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then set GROQ_API_KEY (LLM_MODEL defaults to openai/gpt-oss-120b)
python -m app.ingest          # optional: chroma_db/ is already committed; re-run to rebuild it
streamlit run app/ui.py
```

`requirements.txt` installs CPU-only PyTorch (see [Deploying](#deploying)). Without a key, the app still starts and serves refusals and the PII block; factual answers show a "not configured" warning.

Other entry points:

```bash
python -m app.query.pipeline "What is the exit load of Parag Parikh Flexi Cap Fund?"   # one answer in the terminal
python -m app.ingest --force                  # re-fetch every source (a failed fetch keeps the old file)
python -m app.ingest --only ppfas_factsheet   # one source
python -m app.ingestion.registry --export-md  # regenerate sources.md
```

## Tests and evaluation

```bash
pytest                                        # unit tests: guardrails, validator, pipeline (no network, no real LLM)
python -m eval.check_intent_examples          # every factual example's answer exists in data/chunks.jsonl
python -m eval.run_intent_eval holdout        # intent router accuracy
python -m eval.check_sample_qa                # golden set: evidence quotes and key facts exist in the chunks
python -m eval.run_eval --sweep-threshold 0.25:0.50:0.05   # retrieval-only threshold sweep (no LLM calls)
python -m eval.run_behaviour_eval --config NAME            # end-to-end behaviour on 75 unseen questions (uses Groq)
python -m eval.run_eval                       # PRD §11 scored eval on eval/sample_qa.yaml (uses Groq)
```

Results so far:

- **Unit tests:** 423 passing.
- **Intent router:** 80.0% (24/30) on the held-out set, run once after all tuning; 82.2% (37/45) on the practice set.
- **Behaviour eval** (75 unseen questions, end to end with `openai/gpt-oss-120b`): **0 wrongly answered**. 89.3% (67/75) behaved as expected; the other 8 were refused or "not in my sources" when an answer existed.
- **Threshold sweep** (retrieval only): τ = 0.30 gives a 12/12 golden-set hit rate and 27/27 factual questions found, so `SIM_THRESHOLD = 0.30`.
- **Phase 10 scored eval** (factual accuracy, citation, format, refusal and PII rates against PRD §11): **pending**. The golden set is verified; the scored run (`python -m eval.run_eval`) hasn't been done yet.

Eval runs sleep `EVAL_DELAY_SECONDS` between questions to stay within Groq's free-tier rate limits.

## Refreshing sources

PPFAS publishes a new factsheet every month, and NAV, expense ratio and AUM answers come from it.

1. Update the factsheet URL (and any other changed URL) in `config/sources.yaml`, then run `python -m app.ingestion.registry --export-md`.
2. `python -m app.ingest --force` (or `--only ppfas_factsheet`).
3. `python -m eval.check_sample_qa`. Golden-set quotes and key facts that changed with the new month will fail here; update `eval/sample_qa.yaml` from the new source.
4. `python -m eval.run_eval` (and the behaviour eval if prompts or routing changed).
5. Commit `chroma_db/`, `data/processed/` and `data/chunks.jsonl`. The hosted app only serves the committed index and never runs ingestion.

**If a page won't download cleanly** (blocked, or flagged `thin` because it's rendered with JavaScript), open it in a browser, save it as `data/raw/<source_id>.html` (or `.pdf`), and re-run `python -m app.ingest`. Existing raw files are used as-is unless you pass `--force`.

## Deploying

Target: **Streamlit Community Cloud**.

1. Push the repo to GitHub with `chroma_db/` committed (`git ls-files chroma_db/` should list `chroma.sqlite3` and the segment folder files).
2. In Streamlit Cloud, create an app from the repo with **main file `app/ui.py`**. Under **Advanced settings**, choose **Python 3.12**. The CPU-only torch wheel in `requirements.txt` is built for Python 3.12 on Linux x86_64; other versions fall back to the default PyPI torch, which pulls in CUDA libraries and may run out of memory.
3. In the **Secrets** box, paste:

   ```toml
   GROQ_API_KEY = "your-groq-key"
   LLM_MODEL = "openai/gpt-oss-120b"
   ```

   The LLM client reads `st.secrets` first, then the environment / `.env`. Locally you can use `.streamlit/secrets.toml` (git-ignored) instead of `.env`.
4. Deploy. **The first answer is slower** because the MiniLM model (~90 MB) downloads from Hugging Face on first use. After that it's cached for the life of the app.
5. Smoke-test: the three example questions, an advice question, and a message containing a PAN.

If the index is missing or empty, the app shows an error asking you to run `python -m app.ingest` and commit `chroma_db/`. It never ingests on startup.

## Known limitations

**Scope and data**
- Only 4 of PPFAS's 7 schemes are covered. Questions about the others (e.g. Liquid, Arbitrage, Dynamic Asset Allocation) get an "outside my scope" reply.
- Facts can be stale. Answers are only as current as the last ingestion. Figures carry their own "as on" date from the source (e.g. the factsheet's month-end), while "Last updated from sources" is the date the file was **downloaded**, not the date the publisher last changed it.
- **SEBI TER slab limits aren't answerable.** On the AMFI Expense Ratio page the TER slab table is an image, so no chunk contains the percentages; the bot answers "not in my sources" rather than guessing.
- PDF table extraction is imperfect. Multi-row table headers in the SEBI and KIM PDFs come out jumbled in their first row (data rows are clean). Full-width text boxes in the factsheet are split column-wise, so their sentences are fragmented. Some PDFs' private-use bullet glyphs are kept as-is.
- JavaScript-rendered pages can't be fetched with plain `requests` and have to be saved manually into `data/raw/`.
- Some low-information chunks remain (factsheet number columns, one-line table rows).

**Retrieval and routing**
- The embedding model is small (`all-MiniLM-L6-v2`) and matches words loosely. Known misses: "Who manages the Flexi Cap fund?" (the Fund Managers chunk is outscored by other Flexi Cap chunks), "When was the ELSS fund launched?" ("launched" doesn't match "Date of Inception"), "how do i stop my sip", and "Can I get an account statement for my Flexi Cap folio?" (KIM chunks outscore the statement sources). These come back as "not in my sources", not wrong answers.
- Hinglish and heavily misspelled questions score lower and are more often refused (e.g. "kitne din mein CAS aata hai?" sits just above the threshold).
- Mixed questions ("What's the exit load, and is now a good time to enter?") often follow their factual half; the validator is the safety net against advice in the answer.
- Some questions are routed as advice when the golden set expects "not in my sources": "Can I invest in the Flexi Cap fund through WhatsApp?" gets an advice refusal. No wrong fact is given.
- Questions about the INDMoney app itself only get the "contact INDMoney's in-app support" line when the router sends them to out-of-scope; many are routed as factual and end in "not in my sources".
- The PII rule deliberately over-blocks. Any "my account / PAN / Aadhaar … is <anything with a digit>" message is refused even when it's harmless, e.g. "my account is 2 years old".

**Conversation and hosting**
- Single-turn. Each question is answered on its own; the chat history is display only, so follow-ups like "and for ELSS?" don't work.
- Groq free-tier limits. Bursts can hit per-minute limits; the client backs off and retries, and if the daily token limit is hit the app shows a "busy, try again later" message.
- sentence-transformers makes metadata requests to huggingface.co when the model loads (not source fetches). Set `HF_HUB_OFFLINE=1` once the model is cached to avoid them.

## Repository layout

```
app/            ingestion stages, query pipeline, LLM client, Streamlit UI
config/         settings.py (all paths, models, thresholds), sources.yaml, intent_examples.yaml
data/           processed/ documents and chunks.jsonl (raw downloads are git-ignored)
chroma_db/      prebuilt vector index (committed)
eval/           golden set, intent sets, eval runners and results
tests/          pytest unit tests
Docs/           PRD, architecture, implementation plan, progress reports
```

## Disclaimer

Facts-only. No investment advice. This is a showcase project and is not affiliated with, endorsed by, or connected to INDMoney or PPFAS Mutual Fund. Mutual fund investments are subject to market risks; read all scheme-related documents carefully. Always check the linked official source.
