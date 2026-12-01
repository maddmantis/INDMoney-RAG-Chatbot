"""Streamlit chat UI: `streamlit run app/ui.py` (architecture §7, D7, FR-11 – FR-14).

- Empty chat: a dark hero card (disclaimer pill, title, subtitle) and three example-question
  tiles. Once the chat has messages the hero is hidden; the disclaimer then sits in a line under
  the chat input, next to the footer. The sidebar says what the bot can answer, and has
  "Clear chat" and the 20 sources.
- Chat history in st.session_state for display only; every question is answered single-turn.
- Messages that fail the PII check are never stored in history (shown once, then gone).
- Heavy resources (embedder, intent index, Chroma collection, LLM client) load once via
  st.cache_resource and are passed into the pipeline.
- If the Chroma collection is empty or missing, show an error. The UI never runs ingestion.
- Every bot reply shows: the text, one source link (a pill with the registry title) and
  "Last updated from sources · <date>". Answers are white cards; refusals, out-of-scope and
  not-found replies are grey cards with a small label; PII warnings are a pale-mint card.
- Styling: one CSS block (below); custom elements are targeted through st.container(key=…)
  (`st-key-*` classes) and this file's own HTML classes. Theme basics live in
  .streamlit/config.toml.
"""

from __future__ import annotations

import html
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
from app.templates import EXAMPLE_QUESTIONS, LLM_BUSY  # noqa: E402

st.set_page_config(page_title="INDMoney MF Bot", page_icon=":material/menu_book:")

# ── styles ──────────────────────────────────────────────────────────────────

CSS = """
<style>
:root {
  --ink: #0F1712; --forest: #0E3B2A; --mint: #7BE8A8; --pale-mint: #E4F8EC;
  --grey: #F2F3F1; --border: #E3E6E4; --muted: #56615B;
  --head: 'Space Grotesk', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif;
  --body: 'Manrope', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif;
}

/* sidebar: content starts 32px from the top (the header with the collapse button floats over it);
   every block is 16px apart (Streamlit's block gap; its -16px markdown margin is cancelled) */
[data-testid="stSidebarHeader"] { position: absolute; top: 0; left: 0; right: 0; z-index: 2;
  margin: 0; pointer-events: none; }
[data-testid="stSidebarHeader"] * { pointer-events: auto; }
[data-testid="stSidebarUserContent"] { padding-top: 32px; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 16px; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
.brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; color: var(--ink);
         margin-bottom: 12px; }  /* 16px block gap + 12px: the brand stands apart from the first section */
.brand-dot { width: 26px; height: 26px; border-radius: 50%; background: var(--mint); flex: none;
             display: flex; align-items: center; justify-content: center; }
.label { font-size: 11.5px; font-weight: 600; letter-spacing: .09em; text-transform: uppercase;
         color: var(--muted); margin: 0; }
.st-key-try { gap: 16px; }
.st-key-try [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
.label.try { margin-top: 14px; }
.stats { background: var(--pale-mint); border-radius: 24px; padding: 18px 20px;
         display: grid; grid-auto-rows: 1fr; gap: 10px; }
.stats div { display: grid; grid-template-columns: 38px 1fr; align-items: center; color: var(--ink); font-size: 14px; }
.stats b { font-family: var(--head); font-weight: 300; font-size: 22px; letter-spacing: -.02em; }
.schemes { font-size: 13px; line-height: 1.5; color: var(--muted); margin: 0; }
.st-key-clear_chat button { background: #fff; border: 1px solid var(--border); color: var(--ink); }
.st-key-clear_chat button:hover { border-color: var(--forest); color: var(--forest); }
.st-key-sources details { border: 1px solid var(--border); border-radius: 20px; background: #fff; }
.st-key-sources details:hover { border-color: var(--forest); }
.st-key-sources summary { min-height: 38px; padding: 0 16px; display: flex; align-items: center; }

/* hero (empty chat) */
.hero { position: relative; background: var(--ink); color: #fff; border-radius: 28px;
        padding: 40px 40px 44px; margin-bottom: 8px; }
.pill-mint { display: inline-block; background: var(--mint); color: var(--ink); border-radius: 999px;
             padding: 4px 14px; font-size: 13px; font-weight: 600; }
.hero-title { font-family: var(--head); font-weight: 300; letter-spacing: -.03em; line-height: 1.02;
              font-size: clamp(44px, 8vw, 68px); margin: 18px 0 22px; color: #fff; }
.hero-sub { max-width: 30rem; margin: 0; padding-right: 72px; font-size: 16px; line-height: 1.55;
            color: rgba(255,255,255,.82); }
.hero-dot { position: absolute; right: 36px; bottom: 36px; width: 56px; height: 56px; border-radius: 50%;
            background: var(--mint); display: flex; align-items: center; justify-content: center; }

/* example tiles */
[class*="st-key-example_"] button { background: var(--grey); border: none; border-radius: 24px;
  min-height: 132px; height: 100%; width: 100%; padding: 16px 18px; color: var(--ink);
  display: flex; flex-direction: column; align-items: flex-start; justify-content: flex-start; gap: 10px; }
[class*="st-key-example_"] button:hover { background: var(--pale-mint); color: var(--ink); }
[class*="st-key-example_"] button p { text-align: left; font-size: 15px; line-height: 1.4; }
[class*="st-key-example_"] button * { white-space: normal !important; overflow: visible !important;
  text-overflow: clip !important; text-align: left !important; justify-content: flex-start !important; }
[class*="st-key-example_"] button > div { width: 100%; justify-content: flex-start; margin: 0; }
/* equal tile heights: each tile fills its column, the columns stretch to the tallest */
.st-key-try [data-testid="stHorizontalBlock"] { align-items: stretch; }
.st-key-try [data-testid="stColumn"] > div, .st-key-try [class*="st-key-example_"],
.st-key-try [class*="st-key-example_"] > div { height: 100%; }
[class*="st-key-example_"] button::before { font-size: 12px; color: var(--muted); font-weight: 500; }
.st-key-example_0 button::before { content: "01"; }
.st-key-example_1 button::before { content: "02"; }
.st-key-example_2 button::before { content: "03"; }

/* chat */
.st-key-chat { padding-top: 88px; gap: 18px; }
.bubble-row { display: flex; justify-content: flex-end; }
.bubble { background: var(--ink); color: #fff; border-radius: 22px; padding: 10px 18px;
          max-width: 85%; font-size: 15px; line-height: 1.45; overflow-wrap: anywhere; }
[class*="st-key-answer_"], [class*="st-key-notice_"], [class*="st-key-pii_"] {
  border-radius: 24px; padding: 20px 22px; gap: 10px; }
[class*="st-key-answer_"] { background: #fff; border: 1px solid var(--border); }
[class*="st-key-notice_"] { background: var(--grey); }
[class*="st-key-pii_"] { background: var(--pale-mint); }
[class*="st-key-answer_"] [data-testid="stMarkdownContainer"],
[class*="st-key-notice_"] [data-testid="stMarkdownContainer"],
[class*="st-key-pii_"] [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
[class*="st-key-answer_"] p, [class*="st-key-notice_"] p { margin-bottom: 0; line-height: 1.55; }
.st-key-chat [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
.tag { display: inline-block; background: #fff; color: var(--ink); border-radius: 999px;
       padding: 3px 11px; font-size: 12px; font-weight: 500; }
.meta { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px 16px; }
a.src svg { margin-left: 6px; vertical-align: -1px; }
a.src { display: inline-block; background: var(--grey); color: var(--ink) !important;
        text-decoration: none; border-radius: 999px; padding: 5px 13px; font-size: 13px; font-weight: 600;
        max-width: 100%; }
[class*="st-key-notice_"] a.src, [class*="st-key-pii_"] a.src { background: #fff; }
a.src:hover { color: var(--forest) !important; }
.updated { font-size: 12px; color: var(--muted); }
.pii { display: flex; gap: 14px; align-items: flex-start; }
.lock { flex: none; width: 34px; height: 34px; border-radius: 50%; background: var(--forest);
        display: flex; align-items: center; justify-content: center; }
.pii-head { font-weight: 700; font-size: 14px; color: var(--ink); margin: 6px 0 4px; }
.pii-text { margin: 0; font-size: 15px; line-height: 1.5; color: var(--ink); }

/* chat input + the line under it */
.st-key-ask [data-testid="stChatInput"] > div { background: #fff; border: 1px solid var(--border);
  border-radius: 999px; }
.st-key-ask textarea { background: transparent; }
.st-key-ask textarea::placeholder { color: var(--muted); opacity: 1; }
.st-key-ask [data-testid="stChatInputSubmitButton"],
.st-key-ask [data-testid="stChatInputSubmitButton"]:disabled {
  background: var(--ink) !important; color: var(--mint) !important; border-radius: 50%; opacity: 1; }
.st-key-ask [data-testid="stChatInputSubmitButton"]:hover { background: var(--forest) !important; }
.bottom-line { text-align: center; font-size: 12px; color: var(--muted); line-height: 1.6;
               margin: 4px 0 2px; }
.bottom-line .disc { color: var(--forest); font-weight: 600; white-space: nowrap; }
.mint-dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: var(--mint);
            margin-right: 6px; vertical-align: 1px; }
.sep { margin: 0 6px; }

@media (max-width: 640px) {
  .hero { padding: 28px 24px 32px; }
  .hero-sub { padding-right: 0; padding-bottom: 64px; }
  .hero-dot { right: 24px; bottom: 24px; width: 48px; height: 48px; }
  .st-key-chat { padding-top: 24px; }
  [class*="st-key-example_"] button { min-height: 0; }
}
</style>
"""

ARROW_DOWN = ('<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0F1712" stroke-width="2" '
              'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 5v14M5 12l7 7 7-7"/></svg>')
ARROW_OUT = ('<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" '
             'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M7 17 17 7M8 7h9v9"/></svg>')
BOOK = ('<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#0F1712" stroke-width="2.2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 5.5C4.5 4 8.5 4 12 6.5'
        'c3.5-2.5 7.5-2.5 10-1v14c-2.5-1.5-6.5-1.5-10 1-3.5-2.5-7.5-2.5-10-1z"/><path d="M12 6.5v13"/></svg>')
LOCK = ('<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="5" y="11" width="14" height="10" '
        'rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>')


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

DISCLAIMER_PILL = "Facts-only · No investment advice"
FOOTER = "Showcase project. Not affiliated with INDMoney or PPFAS Mutual Fund."
HERO_SUB = (
    "Facts about four PPFAS mutual fund schemes, answered from official sources, with the source linked."
)
SCHEMES_LINE = (
    "Flexi Cap, Large Cap, ELSS Tax Saver and Conservative Hybrid. "
    "Facts from PPFAS, AMFI and SEBI pages only."
)
PII_HEADING = "Personal details blocked. Your message wasn't saved."
# Non-answers on a grey card, with a small label (kind → label).
NOTICE_LABELS: dict[str, str] = {
    "refusal_advice": "Not investment advice",
    "refusal_performance": "Not investment advice",
    "out_of_scope": "Outside my scope",
    "not_found": "Not in my sources",
}


def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def _esc(text: str) -> str:
    """User or template text placed inside this file's HTML: escaped, newlines kept."""
    return html.escape(text).replace("\n", "<br>")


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


def _meta(msg: dict) -> None:
    """The reply's one source link (a pill titled from the registry) and its date."""
    parts = []
    url = msg.get("source_url")
    if url:
        title = _source_titles().get(url) or link_label(url)
        parts.append(
            f'<a class="src" href="{html.escape(url, quote=True)}" target="_blank" rel="noopener">'
            f"{html.escape(title)}{ARROW_OUT}</a>"
        )
    if msg.get("last_updated"):
        parts.append(f'<span class="updated">Last updated from sources · {html.escape(msg["last_updated"])}</span>')
    if parts:
        _html(f'<div class="meta">{"".join(parts)}</div>')


def _show_user(text: str) -> None:
    _html(f'<div class="bubble-row"><div class="bubble">{_esc(text)}</div></div>')


def _show_reply(msg: dict, key: str) -> None:
    kind = msg["kind"]
    if kind == "pii_blocked":
        with st.container(key=f"pii_{key}"):
            _html(
                f'<div class="pii"><span class="lock">{LOCK}</span><div>'
                f'<div class="pii-head">{PII_HEADING}</div><div class="pii-text">{_esc(msg["text"])}</div></div></div>'
            )
            _meta(msg)
    elif kind in NOTICE_LABELS:
        with st.container(key=f"notice_{key}"):
            _html(f'<span class="tag">{NOTICE_LABELS[kind]}</span>')
            st.markdown(msg["text"])
            _meta(msg)
    else:
        with st.container(key=f"answer_{key}"):
            st.markdown(msg["text"])
            _meta(msg)


def _ask(question: str) -> None:
    st.session_state.pending = question


def _clear_chat() -> None:
    st.session_state.messages = []
    st.session_state.pending = None


def _bottom_line(in_chat: bool) -> None:
    """Under the chat input: the footer, joined in chat by the disclaimer (the hero is hidden)."""
    line = f"<span>{FOOTER}</span>"
    if in_chat:
        line = (f'<span class="disc"><span class="mint-dot"></span>{DISCLAIMER_PILL}</span>'
                f'<span class="sep">·</span>{line}')
    with st.bottom:  # the area the chat input is pinned to
        _html(f'<div class="bottom-line">{line}</div>')


# ── page ────────────────────────────────────────────────────────────────────

_html(CSS)

if "messages" not in st.session_state:
    st.session_state.messages = []  # display only: [{"role", "kind", "text", ...}]
if "pending" not in st.session_state:
    st.session_state.pending = None  # an example question clicked on the previous run

with st.sidebar:
    _html(f'<div class="brand"><span class="brand-dot">{BOOK}</span>INDMoney MF Bot</div>')
    _html('<div class="label">What I can answer</div>')
    _html(
        '<div class="stats"><div><b>4</b><span>PPFAS schemes</span></div>'
        "<div><b>20</b><span>official sources</span></div>"
        "<div><b>1</b><span>source link in every answer</span></div></div>"
    )
    _html(f'<div class="schemes">{SCHEMES_LINE}</div>')
    st.button("Clear chat", key="clear_chat", on_click=_clear_chat, use_container_width=True)
    sources = load_sources()
    with st.container(key="sources"):
        with st.expander(f"Sources ({len(sources)})"):
            st.markdown("\n".join(f"{i}. [{s.title}]({s.url}) ({s.publisher})" for i, s in enumerate(sources, 1)))

if _collection_count() == 0:
    st.error(
        "The vector index is empty or missing. Run `python -m app.ingest`, then commit `chroma_db/` "
        "and restart the app."
    )
    _bottom_line(in_chat=False)
    st.stop()

if _llm() is None:
    st.warning("GROQ_API_KEY / LLM_MODEL are not configured, so factual answers are unavailable.")

typed = st.chat_input("Ask about expense ratio, exit load, lock-in…", key="ask")
question = st.session_state.pending or typed
st.session_state.pending = None
in_chat = bool(st.session_state.messages) or question is not None

if not in_chat:
    _html(
        f'<div class="hero"><span class="pill-mint">{DISCLAIMER_PILL}</span>'
        '<div class="hero-title">INDMoney<br>MF Bot</div>'
        f'<div class="hero-sub">{HERO_SUB}</div><span class="hero-dot">{ARROW_DOWN}</span></div>'
    )
    with st.container(key="try"):  # label 16px above the tiles
        _html('<div class="label try">Try asking</div>')
        for i, (col, example) in enumerate(zip(st.columns(len(EXAMPLE_QUESTIONS)), EXAMPLE_QUESTIONS)):
            col.button(example, key=f"example_{i}", on_click=_ask, args=(example,), use_container_width=True)
else:
    with st.container(key="chat"):
        for i, message in enumerate(st.session_state.messages):
            if message["role"] == "user":
                _show_user(message["text"])
            else:
                _show_reply(message, key=str(i))

        if question is not None:
            asked = st.empty()  # the question's bubble; removed again if it held PII
            with asked:
                _show_user(question)
            with st.spinner("Looking that up in official sources…"):
                try:
                    reply = _reply(answer(question, _deps()))
                except Exception:  # the pipeline already catches errors; never show a stack trace
                    reply = {"role": "assistant", "kind": "error", "text": LLM_BUSY,
                             "source_url": None, "last_updated": None}
            if reply["kind"] == "pii_blocked":
                asked.empty()
            _show_reply(reply, key="live")
            if reply["kind"] != "pii_blocked":  # PII turns are never stored (architecture §6.2, §7)
                st.session_state.messages.append({"role": "user", "text": question})
                st.session_state.messages.append(reply)

_bottom_line(in_chat)
