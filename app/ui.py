import os
import time
import hashlib
import streamlit as st

from .config import settings
from .rag import (
    ensure_dirs,
    load_pdf_text,
    chunk_text,
    build_vectorstore,
    retrieve_context,
    answer_question,
)

def _collection_name_for_file(filename: str, file_bytes: bytes) -> str:
    h = hashlib.sha256(file_bytes).hexdigest()[:16]
    safe = "".join([c for c in filename if c.isalnum() or c in ("-", "_")])[:40]
    return f"{safe}-{h}"

def render_app():
    st.set_page_config(page_title="Local PDF Q&A (RAG)", layout="wide")
    st.title("📄 Local Document Q&A Assistant (RAG + Ollama)")

    ensure_dirs()

    st.sidebar.header("Settings")
    st.sidebar.write(f"**Ollama model:** {settings.ollama_model}")
    st.sidebar.write(f"**Embedding model:** {settings.embedding_model}")
    st.sidebar.write(f"**Chunk size / overlap:** {settings.chunk_size} / {settings.chunk_overlap}")
    st.sidebar.write(f"**Top-K retrieval:** {settings.top_k}")

    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])

    if "vectordb" not in st.session_state:
        st.session_state.vectordb = None
        st.session_state.collection = None
        st.session_state.pdf_name = None

    if uploaded is not None:
        pdf_bytes = uploaded.read()
        collection_name = _collection_name_for_file(uploaded.name, pdf_bytes)

        # Save PDF locally
        save_path = os.path.join(settings.upload_dir, f"{int(time.time())}_{uploaded.name}")
        with open(save_path, "wb") as f:
            f.write(pdf_bytes)

        with st.spinner("Reading PDF..."):
            text = load_pdf_text(save_path)

        if not text:
            st.error("Could not extract text from this PDF. Try another PDF or ensure it contains selectable text.")
            return

        with st.spinner("Chunking + Building local vector DB..."):
            chunks = chunk_text(text)
            vectordb = build_vectorstore(chunks, collection_name=collection_name)

        st.session_state.vectordb = vectordb
        st.session_state.collection = collection_name
        st.session_state.pdf_name = uploaded.name

        st.success(f"Indexed: {uploaded.name} ✅  (chunks: {len(chunks)})")

    st.divider()

    if st.session_state.vectordb is None:
        st.info("Upload a PDF to start asking questions.")
        return

    st.subheader("Ask questions about your document")
    question = st.text_input("Question", placeholder="e.g., What is the leave policy?")

    col1, col2 = st.columns([1, 1])

    with col1:
        if st.button("Get Answer", type="primary", use_container_width=True):
            if not question.strip():
                st.warning("Please type a question.")
                return

            with st.spinner("Retrieving relevant context..."):
                ctx_chunks = retrieve_context(st.session_state.vectordb, question, k=settings.top_k)

            with st.spinner("Generating answer (Ollama)..."):
                answer, used_context = answer_question(question, ctx_chunks)

            st.markdown("### ✅ Answer")
            st.write(answer)

            with col2:
                st.markdown("### 🔎 Retrieved Context (Top chunks)")
                st.text_area(
                    "Context used (for transparency)",
                    value=used_context,
                    height=350,
                    label_visibility="collapsed",
                )
