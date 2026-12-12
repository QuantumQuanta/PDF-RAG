import os
import re
import streamlit as st

from rag.loader import load_pdf
from rag.chunker import chunk_document
from rag.store import build_vector_store, chunks_path
from rag.retriever import build_hybrid_retriever
from rag.generator import answer_question, is_not_found

os.makedirs("data", exist_ok=True)
st.set_page_config(page_title="PDF Q&A", page_icon="📄")
st.title("📄 Chat with your PDF")


@st.cache_resource(show_spinner="Loading search index...")
def get_retriever(pdf_name: str):
    return build_hybrid_retriever(pdf_name)


def fix_math(text: str) -> str:
    """Convert \\[ ... \\] and \\( ... \\) into the $$ / $ style Streamlit renders."""
    text = re.sub(r"\\\[(.*?)\\\]", r"$$\1$$", text, flags=re.DOTALL)
    return re.sub(r"\\\((.*?)\\\)", r"$\1$", text, flags=re.DOTALL)


def index_pdf(uploaded, pdf_name: str) -> None:
    pdf_path = os.path.join("data", pdf_name)
    with open(pdf_path, "wb") as f:
        f.write(uploaded.getbuffer())

    bar = st.progress(0.0, text="Reading and cleaning PDF...")
    chunks = chunk_document(load_pdf(pdf_path))
    build_vector_store(
        chunks,
        pdf_name,
        batch_size=64,
        on_progress=lambda done, total: bar.progress(
            done / total, text=f"Embedding chunks {done}/{total}"
        ),
    )
    bar.empty()


uploaded = st.file_uploader("Upload a PDF (up to 300 MB)", type="pdf")
if uploaded is None:
    st.info("Upload a PDF to get started.")
    st.stop()

pdf_name = os.path.basename(uploaded.name)

if not os.path.exists(chunks_path(pdf_name)):
    try:
        index_pdf(uploaded, pdf_name)
    except ValueError as e:          # e.g. scanned PDF with no text
        st.error(str(e))
        st.stop()
    st.success("PDF indexed. Ask your questions below.")

retriever = get_retriever(pdf_name)
history = st.session_state.setdefault(pdf_name, [])

for msg in history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask something about this PDF"):
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching and thinking..."):
            answer, docs = answer_question(retriever, question)

        if is_not_found(answer):
            reply = answer
        else:
            pages = ", ".join(str(p) for p in sorted({d.metadata["page"] for d in docs}))
            reply = fix_math(answer) + f"\n\n*Sources: pages {pages}*"
        st.markdown(reply)

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": reply})