"""Streamlit chat UI: `streamlit run app/ui.py` (architecture §7, D7, FR-11 – FR-14).

- Welcome line, persistent disclaimer (top and sidebar), three example-question buttons.
- Chat history in st.session_state for display only; every question is answered single-turn.
- Messages that fail the PII check are never stored in history (shown once, then gone).
- Heavy resources (embedder, intent index, Chroma collection, LLM client) load once via
  st.cache_resource and are passed into the pipeline.
- If the Chroma collection is empty or missing, show an error. The UI never runs ingestion.
- Every bot reply shows: answer, clickable source link, "Last updated from sources: <date>".
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # `streamlit run app/ui.py` puts app/ on the path, not the repo root
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.ingestion.registry import load_sources  # noqa: E402
from app.query.formatter import to_markdown  # noqa: E402
from app.query.pipeline import Deps, answer, setup_logging  # noqa: E402
from app.templates import DISCLAIMER, EXAMPLE_QUESTIONS, LLM_BUSY, WELCOME  # noqa: E402

st.set_page_config(page_title="INDMoney MF Bot", page_icon="📘")


# ── cached resources ────────────────────────────────────────────────────────


@st.cache_resource(show_spinner="Loading the embedding model…")
def _embed():
    from app.ingestion.embedder import embed_query, get_embedder

    get_embedder()  # load MiniLM once
    return embed_query


@st.cache_resource(show_spinner=False)
def _intent_index():
    from app.query.intent_classifier import load_index

    return load_index()


@st.cache_resource(show_spinner=False)
def _collection_count() -> int:
    """Open the Chroma collection once; its size tells whether the index was built."""
    from app.ingestion import store

    try:
        return store.count()
    except Exception:
        return 0


@st.cache_resource(show_spinner=False)
def _llm():
    """The Groq client, or None if GROQ_API_KEY / LLM_MODEL are missing (templates still work)."""
    from app.llm.client import LLMConfigError, get_llm_client

    try:
        return get_llm_client()
    except LLMConfigError:
        return None


@st.cache_resource(show_spinner=False)
def _deps() -> Deps:
    from app.ingestion.store import source_fetched_at
    from app.query.retriever import search

    setup_logging()
    return Deps(
        embed=_embed(),
        index=_intent_index(),
        retrieve=lambda q, v, general: search(q, v, general=general),
        llm=_llm(),
        fetched_at=source_fetched_at,
    )


# ── page ────────────────────────────────────────────────────────────────────

st.title("INDMoney MF Bot")
st.write(WELCOME)
st.info("ⓘ " + DISCLAIMER)

with st.sidebar:
    st.markdown("### INDMoney MF Bot")
    st.info("ⓘ " + DISCLAIMER)
    st.caption("Answers come only from 20 official PPFAS, AMFI and SEBI sources, with one source link per answer.")

with st.expander("About"):
    st.markdown(
        "**Scope:** factual questions about PPFAS Mutual Fund (AMC) and four schemes: Parag Parikh "
        "Flexi Cap, Large Cap, ELSS Tax Saver and Conservative Hybrid Fund, plus general mutual fund "
        "topics from AMFI and SEBI.\n\n"
        f"**Disclaimer:** {DISCLAIMER} The bot doesn't recommend funds or compute returns.\n\n"
        "**Sources** (the full list is in `sources.md` in the repository):"
    )
    st.markdown("\n".join(f"{i}. [{s.title}]({s.url}) ({s.publisher})" for i, s in enumerate(load_sources(), 1)))

if _collection_count() == 0:
    st.error(
        "The vector index is empty or missing. Run `python -m app.ingest`, then commit `chroma_db/` "
        "and restart the app."
    )
    st.stop()

if _llm() is None:
    st.warning("GROQ_API_KEY / LLM_MODEL are not configured, so factual answers are unavailable.")

if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role": "user"|"assistant", "content": markdown}]

cols = st.columns(len(EXAMPLE_QUESTIONS))
clicked = None
for col, question in zip(cols, EXAMPLE_QUESTIONS):
    if col.button(question, use_container_width=True):
        clicked = question

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

typed = st.chat_input("Type your question…")
question = clicked or typed

if question is not None:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Looking that up in official sources…"):
            try:
                response = answer(question, _deps())
                reply = to_markdown(response)
                kind = response.kind
            except Exception:  # the pipeline already catches errors; never show a stack trace
                reply, kind = LLM_BUSY, "error"
        if kind == "pii_blocked":
            st.warning(reply)
        else:
            st.markdown(reply)
    if kind != "pii_blocked":  # PII turns are never stored (architecture §6.2, §7)
        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append({"role": "assistant", "content": reply})
