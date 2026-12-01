"""Streamlit chat UI: `streamlit run app/ui.py` (architecture §7, D7, FR-11 – FR-14).

- Empty chat: welcome line and three example-question buttons (hidden once the chat has
  messages). The disclaimer is always visible; the footer says the project isn't affiliated.
- Chat history in st.session_state for display only; every question is answered single-turn.
- Messages that fail the PII check are never stored in history (shown once, then gone).
- Heavy resources (embedder, intent index, Chroma collection, LLM client) load once via
  st.cache_resource and are passed into the pipeline.
- If the Chroma collection is empty or missing, show an error. The UI never runs ingestion.
- Every bot reply shows: answer, one source link (its registry title as the link text) and
  "Last updated from sources: <date>" as a small caption. Refusals, PII warnings, out-of-scope
  and not-found replies use a subtle info box; answers stay plain.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # `streamlit run app/ui.py` puts app/ on the path, not the repo root
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.ingestion.registry import load_sources  # noqa: E402
from app.models import BotResponse  # noqa: E402
from app.query.formatter import link_label  # noqa: E402
from app.query.pipeline import Deps, answer, setup_logging  # noqa: E402
from app.templates import DISCLAIMER, EXAMPLE_QUESTIONS, LLM_BUSY, WELCOME  # noqa: E402

st.set_page_config(page_title="INDMoney MF Bot", page_icon=":material/menu_book:")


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


# ── display helpers ─────────────────────────────────────────────────────────

USER_AVATAR = ":material/person:"
BOT_AVATAR = ":material/menu_book:"
FOOTER = "Course project. Not affiliated with INDMoney or PPFAS Mutual Fund."
SCOPE_LINE = (
    "**What I can answer:** facts about 4 PPFAS schemes (Flexi Cap, Large Cap, ELSS Tax Saver, "
    "Conservative Hybrid) from 20 official PPFAS, AMFI and SEBI sources."
)
# Non-answers shown in a subtle info box (kind → icon); everything else is plain markdown.
NOTICE_ICONS: dict[str, str] = {
    "refusal_advice": ":material/info:",
    "refusal_performance": ":material/info:",
    "out_of_scope": ":material/info:",
    "not_found": ":material/search_off:",
    "pii_blocked": ":material/lock:",
}


@st.cache_data(show_spinner=False)
def _source_titles() -> dict[str, str]:
    """Registry URL → link text, e.g. "PPFAS Monthly Factsheet (Oct 2026, all schemes)"."""
    return {str(s.url): f"{s.publisher} {s.title}" for s in load_sources()}


def _reply(response: BotResponse) -> dict:
    return {
        "role": "assistant",
        "kind": response.kind,
        "text": response.text,
        "source_url": response.source_url,
        "last_updated": response.last_updated,
    }


def _show_reply(msg: dict) -> None:
    """Answer text (or info box), one source link titled from the registry, date caption."""
    icon = NOTICE_ICONS.get(msg["kind"])
    if icon:
        st.info(msg["text"], icon=icon)
    else:
        st.markdown(msg["text"])
    url = msg.get("source_url")
    if url:
        title = _source_titles().get(url) or link_label(url)
        st.markdown(f"Source: [{title}]({url})")
    if msg.get("last_updated"):
        st.caption(f"Last updated from sources: {msg['last_updated']}")


def _ask(question: str) -> None:
    st.session_state.pending = question


def _clear_chat() -> None:
    st.session_state.messages = []
    st.session_state.pending = None


# ── page ────────────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []  # display only: [{"role", "kind", "text", ...}]
if "pending" not in st.session_state:
    st.session_state.pending = None  # an example question clicked on the previous run

st.title("INDMoney MF Bot")
st.caption(":material/verified_user: " + DISCLAIMER)

with st.sidebar:
    st.markdown("### INDMoney MF Bot")
    st.markdown(SCOPE_LINE)
    st.caption(DISCLAIMER)
    st.button("Clear chat", icon=":material/delete_sweep:", on_click=_clear_chat, use_container_width=True)
    with st.expander("Sources"):
        st.markdown(
            "\n".join(f"{i}. [{s.title}]({s.url}) ({s.publisher})" for i, s in enumerate(load_sources(), 1))
        )

if _collection_count() == 0:
    st.error(
        "The vector index is empty or missing. Run `python -m app.ingest`, then commit `chroma_db/` "
        "and restart the app."
    )
    st.caption(FOOTER)
    st.stop()

if _llm() is None:
    st.warning("GROQ_API_KEY / LLM_MODEL are not configured, so factual answers are unavailable.")

typed = st.chat_input("Type your question…")
question = st.session_state.pending or typed
st.session_state.pending = None

if not st.session_state.messages and question is None:
    st.write(WELCOME)
    for i, example in enumerate(EXAMPLE_QUESTIONS):
        st.button(example, key=f"example_{i}", on_click=_ask, args=(example,), use_container_width=True)

for message in st.session_state.messages:
    if message["role"] == "user":
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(message["text"])
    else:
        with st.chat_message("assistant", avatar=BOT_AVATAR):
            _show_reply(message)

if question is not None:
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(question)
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        with st.spinner("Looking that up in official sources…"):
            try:
                reply = _reply(answer(question, _deps()))
            except Exception:  # the pipeline already catches errors; never show a stack trace
                reply = {"role": "assistant", "kind": "error", "text": LLM_BUSY,
                         "source_url": None, "last_updated": None}
        _show_reply(reply)
    if reply["kind"] != "pii_blocked":  # PII turns are never stored (architecture §6.2, §7)
        st.session_state.messages.append({"role": "user", "text": question})
        st.session_state.messages.append(reply)

st.divider()
st.caption(FOOTER)
