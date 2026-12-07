"""Streamlit interface for uploading policy PDFs and asking questions."""

import streamlit as st

from document_loader import extract_text_from_pdf
from embeddings import embed_texts
from rag_pipeline import answer_question
from text_splitter import split_text
from vector_store import VectorStore

st.set_page_config(page_title="DocuChat", page_icon="📄")
st.title("📄 DocuChat")
st.caption("Ask questions about your PDF documents.")


def create_empty_store() -> VectorStore:
    """Create a private in-memory index for the current browser session."""
    # all-MiniLM-L6-v2 returns 384-dimensional vectors.
    return VectorStore(dimension=384)


if "vector_store" not in st.session_state:
    st.session_state.vector_store = create_empty_store()
if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("1. Add PDF documents")
    uploads = st.file_uploader(
        "Choose one or more PDFs", type=["pdf"], accept_multiple_files=True
    )
    if st.button("Process new PDFs", disabled=not uploads):
        new_uploads = [file for file in uploads if file.name not in st.session_state.processed_files]
        if not new_uploads:
            st.info("These PDFs have already been processed in this session.")
        for uploaded_file in new_uploads:
            try:
                text = extract_text_from_pdf(uploaded_file.getvalue(), uploaded_file.name)
                chunks = split_text(text)
                vectors = embed_texts(chunks)
                st.session_state.vector_store.add(vectors, chunks, uploaded_file.name)
                st.session_state.processed_files.add(uploaded_file.name)
                st.success(f"Processed {uploaded_file.name} ({len(chunks)} chunks).")
            except Exception as exc:
                st.error(str(exc))

    if st.session_state.processed_files:
        st.caption("Loaded: " + ", ".join(sorted(st.session_state.processed_files)))
        if st.button("Clear documents and chat"):
            st.session_state.vector_store = VectorStore(dimension=384)
            st.session_state.processed_files = set()
            st.session_state.messages = []
            st.rerun()

st.header("2. Ask a question")
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.caption("Sources: " + ", ".join(message["sources"]))

question = st.chat_input("For example: How many vacation days do employees receive?")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents and asking Gemini..."):
                answer, sources = answer_question(question, st.session_state.vector_store)
            st.markdown(answer)
            st.caption("Sources: " + ", ".join(sources))
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as exc:
            error_message = f"I couldn't answer that: {exc}"
            st.error(error_message)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_message, "sources": []}
            )
