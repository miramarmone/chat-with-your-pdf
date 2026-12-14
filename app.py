import hashlib

import streamlit as st

from config import get_client
from chatbot import (
    GeminiQuotaError,
    SUMMARY_MODES,
    answer_question,
    suggest_questions,
    summarize_document,
)
from pdf_processor import create_chunks, extract_text_from_pdf, page_label
from vector_store import PassageStore

st.set_page_config(page_title="Chat With Your PDF", page_icon="📚", layout="wide")
st.title("📚 Chat With Your PDF")
st.caption("Upload a text-based PDF. Gemini embeds the passages on upload. Chat answers cite the uploaded PDF.")

# ---------------------------------------------------------------- state
DEFAULTS = {
    "pages": None, "chunks": None, "store": None, "doc_hash": None, "doc_name": None,
    "messages": [], "summaries": {}, "suggestions": [],
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    show_sources = st.toggle("Show sources", value=True)
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    if st.session_state.chunks:
        st.divider()
        st.metric("Pages", len(st.session_state.pages))
        st.metric("Chunks indexed", len(st.session_state.chunks))

# ---------------------------------------------------------------- upload + processing
try:
    get_client()
except ValueError as error:
    st.warning(str(error) + " Then restart the app.")

uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

file_hash = hashlib.sha256(uploaded_file.getbuffer()).hexdigest() if uploaded_file is not None else None
if file_hash != st.session_state.doc_hash or (st.session_state.store is not None and not hasattr(st.session_state.store, "index")):
    st.session_state.update(DEFAULTS)

if uploaded_file is not None:
    already_processed = st.session_state.doc_hash == file_hash
    if not already_processed:
        with st.spinner("Reading and indexing your document..."):
            try:
                pages = extract_text_from_pdf(uploaded_file)
                chunks = []
                for page in pages:
                    for chunk in create_chunks([page]):
                        chunks.append({**chunk, "id": len(chunks)})
                if not chunks:
                    st.error("No readable text found. This may be a scanned PDF (OCR is not supported yet).")
                    st.stop()
                store = PassageStore(chunks)
            except Exception as e:
                st.error(f"Processing failed: {e}")
                st.stop()

        st.session_state.update(
            pages=pages, chunks=chunks, store=store, doc_hash=file_hash,
            doc_name=uploaded_file.name, messages=[], summaries={}, suggestions=[],
        )
        st.rerun()

    if already_processed:
        st.success(f"Ready: {st.session_state.doc_name}")


def render_sources(sources):
    with st.expander(f"📄 Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**Page {page_label(s)}**")
            st.write(s["content"])
            st.divider()


def get_summary(mode, show_progress=True):
    """Cached per document + mode."""
    if mode not in st.session_state.summaries:
        bar = st.progress(0.0, text=f"Generating {mode.lower()} summary...") if show_progress else None
        callback = (lambda done, total: bar.progress(done / total)) if bar else None
        st.session_state.summaries[mode] = summarize_document(
            st.session_state.pages, mode, progress=callback
        )
        if bar:
            bar.empty()
    return st.session_state.summaries[mode]


# ---------------------------------------------------------------- main UI
if st.session_state.store is None:
    st.info("Upload a text-based PDF to start chatting. Gemini processes document excerpts when generating suggestions and answers.")
    st.stop()

chat_tab, summary_tab = st.tabs(["💬 Chat", "📝 Summary"])

# ---- Summary tab
with summary_tab:
    mode = st.radio("Summary style", list(SUMMARY_MODES), horizontal=True)
    if st.button("Generate summary", type="primary"):
        try:
            get_summary(mode)
        except Exception as e:
            st.error(f"Could not generate summary: {e}")

    if mode in st.session_state.summaries:
        text = st.session_state.summaries[mode]
        st.markdown(text)
        st.download_button(
            "⬇️ Download as Markdown", text,
            file_name=f"{st.session_state.doc_name}-{mode.lower()}-summary.md",
        )

# ---- Chat tab
with chat_tab:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if show_sources and message.get("sources"):
                render_sources(message["sources"])

    # Suggested questions (only on an empty chat)
    pending = None
    if not st.session_state.messages and not st.session_state.suggestions and st.button("Suggest questions"):
        try:
            st.session_state.suggestions = suggest_questions(st.session_state.pages)
        except GeminiQuotaError as error:
            st.info(str(error))
    if not st.session_state.messages and st.session_state.suggestions:
        st.caption("Try asking:")
        for i, q in enumerate(st.session_state.suggestions):
            if st.button(q, key=f"sugg_{i}"):
                pending = q

    question = st.chat_input("Ask anything about your PDF...") or pending

    if question:
        history = list(st.session_state.messages)  # history *before* this question
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching the PDF index..."):
                    answer, sources = answer_question(question, st.session_state.store, history)
                st.markdown(answer)
                if show_sources and sources:
                    render_sources(sources)

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except Exception as e:
                st.session_state.messages.pop()
                st.error(f"Could not answer this question: {e}")