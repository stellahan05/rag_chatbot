"""
ui/app.py  (entry point — run with: streamlit run ui/app.py)
--------------------------------------------------------------
Streamlit front-end for the PDF RAG Chatbot.

UI layout:
  ┌─────────────────────────────────────────────────────┐
  │  Sidebar: API key check + PDF uploader + stats      │
  ├─────────────────────────────────────────────────────┤
  │  Main area: chat history + input box                │
  ├─────────────────────────────────────────────────────┤
  │  Expandable: source citations per answer            │
  └─────────────────────────────────────────────────────┘
"""

import sys
import os

# ── Allow imports from project root ──────────────────────────────────────────
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st

from utils.config import load_settings, Settings
from loaders.pdf_loader import load_multiple_pdfs
from embeddings.vector_store import build_vector_store, add_documents_to_store, get_retriever
from retrieval.rag_chain import build_rag_chain, run_query, format_sources

# ─────────────────────────────────────────────────────────────────────────────
# Page config (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocMind — PDF Chat",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — clean, modern, dark-accented design
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500&display=swap');

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Page background ── */
.stApp {
    background: linear-gradient(135deg, #0f0f1a 0%, #12121f 50%, #0a0a14 100%);
    min-height: 100vh;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #14142b 0%, #0d0d1f 100%);
    border-right: 1px solid rgba(99, 102, 241, 0.2);
}

/* ── App header ── */
.app-header {
    text-align: center;
    padding: 1.5rem 0 1rem;
    border-bottom: 1px solid rgba(99,102,241,0.15);
    margin-bottom: 1.5rem;
}
.app-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #818cf8 0%, #c084fc 50%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.02em;
    margin: 0;
    line-height: 1.1;
}
.app-tagline {
    color: rgba(148,163,184,0.7);
    font-size: 0.85rem;
    font-weight: 300;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: 0.25rem;
}

/* ── Chat messages ── */
.chat-user {
    display: flex;
    justify-content: flex-end;
    margin: 0.75rem 0;
}
.chat-user-bubble {
    background: linear-gradient(135deg, #4f46e5, #7c3aed);
    color: #fff;
    padding: 0.85rem 1.2rem;
    border-radius: 18px 18px 4px 18px;
    max-width: 72%;
    font-size: 0.95rem;
    line-height: 1.55;
    box-shadow: 0 4px 24px rgba(79,70,229,0.35);
}
.chat-assistant {
    display: flex;
    justify-content: flex-start;
    margin: 0.75rem 0;
}
.chat-assistant-bubble {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(99,102,241,0.2);
    color: #e2e8f0;
    padding: 0.85rem 1.2rem;
    border-radius: 18px 18px 18px 4px;
    max-width: 80%;
    font-size: 0.95rem;
    line-height: 1.6;
    backdrop-filter: blur(8px);
}
.chat-avatar {
    width: 28px;
    height: 28px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 14px;
    flex-shrink: 0;
    margin-top: 4px;
}
.avatar-user { background: #4f46e5; margin-left: 8px; }
.avatar-bot  { background: #1e1b4b; margin-right: 8px; border: 1px solid rgba(99,102,241,0.4); }

/* ── Sources panel ── */
.source-card {
    background: rgba(99,102,241,0.07);
    border: 1px solid rgba(99,102,241,0.18);
    border-left: 3px solid #818cf8;
    border-radius: 8px;
    padding: 0.65rem 0.9rem;
    margin-bottom: 0.5rem;
    font-size: 0.82rem;
}
.source-card .source-title {
    color: #a5b4fc;
    font-weight: 600;
    font-size: 0.8rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}
.source-card .source-snippet {
    color: rgba(203,213,225,0.75);
    line-height: 1.45;
}

/* ── Upload area ── */
.upload-hint {
    font-size: 0.78rem;
    color: rgba(148,163,184,0.6);
    text-align: center;
    margin-top: 0.4rem;
}

/* ── Stat badges ── */
.stat-row {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
    margin-top: 0.5rem;
}
.stat-badge {
    background: rgba(99,102,241,0.12);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 20px;
    padding: 0.2rem 0.7rem;
    font-size: 0.75rem;
    color: #a5b4fc;
    font-weight: 500;
}

/* ── Sidebar section headers ── */
.sidebar-section {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: rgba(148,163,184,0.5);
    margin: 1.2rem 0 0.4rem;
}

/* ── Welcome screen ── */
.welcome-card {
    background: rgba(99,102,241,0.06);
    border: 1px dashed rgba(99,102,241,0.25);
    border-radius: 16px;
    padding: 2.5rem;
    text-align: center;
    margin: 2rem auto;
    max-width: 520px;
}
.welcome-icon { font-size: 3rem; margin-bottom: 1rem; }
.welcome-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.4rem;
    font-weight: 700;
    color: #c7d2fe;
    margin-bottom: 0.6rem;
}
.welcome-text {
    color: rgba(148,163,184,0.75);
    font-size: 0.9rem;
    line-height: 1.6;
}

/* ── Streamlit component overrides ── */
.stTextInput > div > div > input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
    padding: 0.75rem 1rem !important;
    font-family: 'Inter', sans-serif !important;
}
.stTextInput > div > div > input:focus {
    border-color: #818cf8 !important;
    box-shadow: 0 0 0 3px rgba(129,140,248,0.15) !important;
}
.stButton > button {
    background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 15px rgba(79,70,229,0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(79,70,229,0.45) !important;
}
[data-testid="stFileUploadDropzone"] {
    background: rgba(99,102,241,0.05) !important;
    border: 1px dashed rgba(99,102,241,0.35) !important;
    border-radius: 12px !important;
}
.stExpander {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(99,102,241,0.15) !important;
    border-radius: 10px !important;
}
.stSpinner > div { border-top-color: #818cf8 !important; }
div[data-testid="stMarkdownContainer"] p { color: #cbd5e1; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────────────────────────────────────
def init_session():
    defaults = {
        "chat_history": [],          # List of (role, content, sources) tuples
        "rag_chain": None,           # Assembled ConversationalRetrievalChain
        "vector_store": None,        # ChromaDB Chroma instance
        "indexed_files": [],         # Names of processed PDFs
        "chunk_count": 0,            # Total chunks in vector store
        "settings": None,            # Settings dataclass
        "settings_error": None,      # Error message if config fails
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()


# ─────────────────────────────────────────────────────────────────────────────
# Load settings once per session
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.settings is None and st.session_state.settings_error is None:
    try:
        st.session_state.settings = load_settings()
    except EnvironmentError as e:
        st.session_state.settings_error = str(e)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 0.5rem;">
        <div style="font-family:'Syne',sans-serif; font-size:1.5rem; font-weight:800;
                    background:linear-gradient(135deg,#818cf8,#c084fc);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
            DocMind
        </div>
        <div style="color:rgba(148,163,184,0.5); font-size:0.7rem; letter-spacing:0.1em;
                    text-transform:uppercase; margin-top:2px;">PDF Intelligence</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── API key status ────────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section">🔑 API Status</div>', unsafe_allow_html=True)
    if st.session_state.settings_error:
        st.error(f"⚠️ {st.session_state.settings_error}", icon="🔑")
        st.info("Add your key to `.env` and restart.", icon="ℹ️")
    else:
        st.success("OpenAI API key loaded ✓", icon="✅")

    # ── PDF Upload ────────────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section">📂 Upload PDFs</div>', unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        label="Drop PDFs here",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    st.markdown('<div class="upload-hint">Supports multiple PDFs · Max 200 MB each</div>',
                unsafe_allow_html=True)

    # Process PDFs when user clicks the button
    if uploaded_files:
        new_files = [f for f in uploaded_files
                     if f.name not in st.session_state.indexed_files]

        if new_files:
            if st.button("⚡ Index Documents", use_container_width=True):
                if st.session_state.settings_error:
                    st.error("Fix your API key first.")
                else:
                    cfg: Settings = st.session_state.settings
                    with st.spinner("Chunking & embedding documents…"):
                        try:
                            # ── Load + chunk ──────────────────────────────
                            chunks = load_multiple_pdfs(
                                new_files,
                                chunk_size=cfg.chunk_size,
                                chunk_overlap=cfg.chunk_overlap,
                            )

                            # ── Embed + store ─────────────────────────────
                            if st.session_state.vector_store is None:
                                vs = build_vector_store(
                                    chunks=chunks,
                                    openai_api_key=cfg.openai_api_key,
                                    embedding_model=cfg.embedding_model,
                                    persist_dir=cfg.chroma_persist_dir,
                                )
                                st.session_state.vector_store = vs
                            else:
                                add_documents_to_store(
                                    st.session_state.vector_store, chunks
                                )

                            # ── Build / rebuild chain ─────────────────────
                            retriever = get_retriever(
                                st.session_state.vector_store,
                                top_k=cfg.retrieval_top_k,
                            )
                            st.session_state.rag_chain = build_rag_chain(
                                retriever=retriever,
                                openai_api_key=cfg.openai_api_key,
                                chat_model=cfg.chat_model,
                            )

                            st.session_state.indexed_files.extend(
                                [f.name for f in new_files]
                            )
                            st.session_state.chunk_count += len(chunks)
                            st.success(f"Indexed {len(chunks):,} chunks from "
                                       f"{len(new_files)} file(s)!")

                        except ValueError as e:
                            st.error(f"PDF error: {e}")
                        except Exception as e:
                            st.error(f"Unexpected error: {e}")
        else:
            st.info("All uploaded files are already indexed.", icon="✅")

    # ── Indexed files stats ───────────────────────────────────────────────────
    if st.session_state.indexed_files:
        st.markdown('<div class="sidebar-section">📚 Indexed Knowledge</div>',
                    unsafe_allow_html=True)
        st.markdown(
            f'<div class="stat-row">'
            f'<span class="stat-badge">📄 {len(st.session_state.indexed_files)} PDFs</span>'
            f'<span class="stat-badge">🧩 {st.session_state.chunk_count:,} chunks</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        for fname in st.session_state.indexed_files:
            st.markdown(
                f'<div style="font-size:0.75rem; color:rgba(148,163,184,0.6); '
                f'padding: 2px 0; overflow:hidden; text-overflow:ellipsis; '
                f'white-space:nowrap;" title="{fname}">📎 {fname}</div>',
                unsafe_allow_html=True,
            )

    # ── Clear session ─────────────────────────────────────────────────────────
    if st.session_state.indexed_files:
        st.markdown("")
        if st.button("🗑️ Clear Session", use_container_width=True):
            for key in ["chat_history", "rag_chain", "vector_store",
                        "indexed_files", "chunk_count"]:
                st.session_state[key] = [] if key in ("chat_history", "indexed_files") \
                                        else (None if key != "chunk_count" else 0)
            import shutil
            cfg2 = st.session_state.settings
            if cfg2 and os.path.exists(cfg2.chroma_persist_dir):
                shutil.rmtree(cfg2.chroma_persist_dir)
            st.rerun()

    # ── Model info ────────────────────────────────────────────────────────────
    if st.session_state.settings:
        cfg = st.session_state.settings
        st.markdown('<div class="sidebar-section">⚙️ Config</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div style="font-size:0.73rem; color:rgba(148,163,184,0.55); line-height:1.7;">'
            f'Chat: <span style="color:#a5b4fc;">{cfg.chat_model}</span><br>'
            f'Embeddings: <span style="color:#a5b4fc;">{cfg.embedding_model}</span><br>'
            f'Top-K: <span style="color:#a5b4fc;">{cfg.retrieval_top_k}</span><br>'
            f'Chunk: <span style="color:#a5b4fc;">{cfg.chunk_size} chars</span>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Main chat area
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <div class="app-title">DocMind</div>
    <div class="app-tagline">Retrieval-Augmented Generation · PDF Intelligence</div>
</div>
""", unsafe_allow_html=True)

# ── Welcome screen (no docs indexed yet) ─────────────────────────────────────
if not st.session_state.indexed_files:
    st.markdown("""
    <div class="welcome-card">
        <div class="welcome-icon">📄</div>
        <div class="welcome-title">Upload your PDFs to begin</div>
        <div class="welcome-text">
            Drop one or more PDF files in the sidebar, then click
            <strong style="color:#a5b4fc;">Index Documents</strong>.
            Once indexed, you can ask questions and the AI will answer
            grounded in your documents — with source citations.
        </div>
    </div>
    <div style="display:flex; flex-wrap:wrap; gap:0.6rem; justify-content:center; margin-top:1rem;">
        <div style="background:rgba(99,102,241,0.08); border:1px solid rgba(99,102,241,0.2);
                    border-radius:8px; padding:0.5rem 0.9rem; font-size:0.8rem; color:#94a3b8;">
            🧩 Chunking + Embeddings
        </div>
        <div style="background:rgba(99,102,241,0.08); border:1px solid rgba(99,102,241,0.2);
                    border-radius:8px; padding:0.5rem 0.9rem; font-size:0.8rem; color:#94a3b8;">
            🔍 Semantic Vector Search
        </div>
        <div style="background:rgba(99,102,241,0.08); border:1px solid rgba(99,102,241,0.2);
                    border-radius:8px; padding:0.5rem 0.9rem; font-size:0.8rem; color:#94a3b8;">
            💬 Conversation Memory
        </div>
        <div style="background:rgba(99,102,241,0.08); border:1px solid rgba(99,102,241,0.2);
                    border-radius:8px; padding:0.5rem 0.9rem; font-size:0.8rem; color:#94a3b8;">
            📌 Source Citations
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── Chat history ──────────────────────────────────────────────────────────────
for role, content, sources in st.session_state.chat_history:
    if role == "user":
        st.markdown(
            f'<div class="chat-user">'
            f'<div class="chat-user-bubble">{content}</div>'
            f'<div class="chat-avatar avatar-user">👤</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="chat-assistant">'
            f'<div class="chat-avatar avatar-bot">🤖</div>'
            f'<div class="chat-assistant-bubble">{content}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        # Source citations expander
        if sources:
            with st.expander(f"📎 {len(sources)} source(s) used", expanded=False):
                for src in sources:
                    st.markdown(
                        f'<div class="source-card">'
                        f'<div class="source-title">📄 {src["filename"]} · Page {src["page"]}</div>'
                        f'<div class="source-snippet">{src["snippet"]}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

# ── Question input ────────────────────────────────────────────────────────────
if st.session_state.indexed_files:
    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns([6, 1])
    with col1:
        user_question = st.text_input(
            label="Ask a question",
            placeholder="Ask anything about your documents…",
            label_visibility="collapsed",
            key="question_input",
        )
    with col2:
        send = st.button("Send ➤", use_container_width=True)

    if send and user_question.strip():
        if st.session_state.rag_chain is None:
            st.warning("Please index some documents first.")
        else:
            # Append user message immediately
            st.session_state.chat_history.append(("user", user_question, []))

            with st.spinner("Searching documents and generating answer…"):
                try:
                    answer, source_docs = run_query(
                        st.session_state.rag_chain,
                        user_question,
                    )
                    formatted_sources = format_sources(source_docs)
                    st.session_state.chat_history.append(
                        ("assistant", answer, formatted_sources)
                    )
                except Exception as e:
                    err_msg = f"⚠️ Error generating response: {e}"
                    st.session_state.chat_history.append(("assistant", err_msg, []))

            st.rerun()

# ── Sample prompts (shown when docs are ready but no chat yet) ────────────────
if st.session_state.indexed_files and not st.session_state.chat_history:
    st.markdown("""
    <div style="text-align:center; margin-top:2rem;">
        <div style="font-size:0.75rem; color:rgba(148,163,184,0.45);
                    letter-spacing:0.08em; text-transform:uppercase; margin-bottom:0.8rem;">
            Sample questions to get started
        </div>
    </div>
    """, unsafe_allow_html=True)

    sample_prompts = [
        "Summarize the main points of the document",
        "What are the key findings or conclusions?",
        "List all dates or deadlines mentioned",
        "Who are the main people or organizations referenced?",
    ]

    cols = st.columns(2)
    for i, prompt in enumerate(sample_prompts):
        with cols[i % 2]:
            if st.button(f"💬 {prompt}", use_container_width=True, key=f"sample_{i}"):
                st.session_state.chat_history.append(("user", prompt, []))
                with st.spinner("Thinking…"):
                    try:
                        answer, source_docs = run_query(st.session_state.rag_chain, prompt)
                        formatted_sources = format_sources(source_docs)
                        st.session_state.chat_history.append(
                            ("assistant", answer, formatted_sources)
                        )
                    except Exception as e:
                        st.session_state.chat_history.append(
                            ("assistant", f"⚠️ {e}", [])
                        )
                st.rerun()
