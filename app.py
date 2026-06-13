import streamlit as st
import tempfile
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PDF Summary & Q&A",
    page_icon="📄",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Backend stubs — replace with real implementations in backend modules
# ---------------------------------------------------------------------------

def ingest_pdf(file_path: str) -> dict:
    """Extract text, chunk, embed and store in LanceDB. Returns stats."""
    # TODO: wire to backend/ingestion.py
    raise NotImplementedError("Ingestion backend not implemented yet.")


def query_rag(question: str) -> dict:
    """Retrieve relevant chunks and answer via Claude Haiku. Returns answer + sources."""
    # TODO: wire to backend/rag.py
    raise NotImplementedError("RAG backend not implemented yet.")


# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------
if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = []   # list of file names successfully ingested
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []     # list of {"question": ..., "answer": ..., "sources": [...]}
if "ingestion_stats" not in st.session_state:
    st.session_state.ingestion_stats = {}  # filename -> {chunks, pages}

# ---------------------------------------------------------------------------
# Sidebar — upload & ingestion
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📄 PDF Summary")
    st.caption("Upload PDFs, then ask questions about them.")

    st.divider()

    st.subheader("Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Only PDF files are supported currently. EPUB/MOBI coming soon.",
    )

    if uploaded_file is not None:
        already_ingested = uploaded_file.name in st.session_state.ingested_files

        if already_ingested:
            st.success(f"✅ {uploaded_file.name} already ingested")
        else:
            if st.button("Ingest Document", use_container_width=True, type="primary"):
                with st.spinner("Extracting text and building embeddings…"):
                    try:
                        with tempfile.NamedTemporaryFile(
                            delete=False, suffix=".pdf"
                        ) as tmp:
                            tmp.write(uploaded_file.read())
                            tmp_path = tmp.name

                        stats = ingest_pdf(tmp_path)
                        os.unlink(tmp_path)

                        st.session_state.ingested_files.append(uploaded_file.name)
                        st.session_state.ingestion_stats[uploaded_file.name] = stats
                        st.success("Ingestion complete!")
                        st.rerun()
                    except NotImplementedError as e:
                        st.warning(f"⚠️ {e}")
                    except Exception as e:
                        st.error(f"Ingestion failed: {e}")

    st.divider()

    if st.session_state.ingested_files:
        st.subheader("Ingested Documents")
        for fname in st.session_state.ingested_files:
            stats = st.session_state.ingestion_stats.get(fname, {})
            label = fname
            if stats:
                label += f"  ·  {stats.get('pages', '?')} pages / {stats.get('chunks', '?')} chunks"
            st.markdown(f"- {label}")

        if st.button("Clear All", use_container_width=True):
            st.session_state.ingested_files = []
            st.session_state.ingestion_stats = {}
            st.session_state.chat_history = []
            st.rerun()
    else:
        st.info("No documents ingested yet.")

# ---------------------------------------------------------------------------
# Main area — Q&A
# ---------------------------------------------------------------------------
st.title("Ask Your Documents")

if not st.session_state.ingested_files:
    st.info("Upload and ingest a PDF from the sidebar to get started.")
else:
    # Render chat history
    for entry in st.session_state.chat_history:
        with st.chat_message("user"):
            st.markdown(entry["question"])
        with st.chat_message("assistant"):
            st.markdown(entry["answer"])
            if entry.get("sources"):
                with st.expander("Sources"):
                    for src in entry["sources"]:
                        st.markdown(
                            f"**Page {src.get('page', '?')}** — {src.get('text', '')}"
                        )

    # Query input
    question = st.chat_input("Ask a question about your documents…")

    if question:
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching and generating answer…"):
                try:
                    result = query_rag(question)
                    answer = result.get("answer", "No answer returned.")
                    sources = result.get("sources", [])
                except NotImplementedError as e:
                    answer = f"⚠️ {e}"
                    sources = []
                except Exception as e:
                    answer = f"Error: {e}"
                    sources = []

            st.markdown(answer)
            if sources:
                with st.expander("Sources"):
                    for src in sources:
                        st.markdown(
                            f"**Page {src.get('page', '?')}** — {src.get('text', '')}"
                        )

        st.session_state.chat_history.append(
            {"question": question, "answer": answer, "sources": sources}
        )
