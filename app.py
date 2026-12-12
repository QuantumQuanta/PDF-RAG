import os
import re
import streamlit as st

from rag.loader import load_pdf
from rag.chunker import chunk_document
from rag.store import build_vector_store, list_indexed_pdfs, delete_pdf_index
from rag.retriever import build_hybrid_retriever
from rag.generator import answer_question, is_not_found

os.makedirs("data", exist_ok=True)
st.set_page_config(page_title="PDF Q&A", page_icon="📄")
st.title("Chat with your PDF")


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

    bar = st.progress(0.0, text="Reading PDF, splitting into chunks and loading the embedding model...")
    try:
        chunks = chunk_document(load_pdf(pdf_path))
        build_vector_store(
            chunks,
            pdf_name,
            batch_size=64,
            on_progress=lambda done, total: bar.progress(
                done / total, text=f"Embedding chunks {done}/{total}"
            ),
        )
    except ValueError:                 # e.g. scanned PDF with no text
        os.remove(pdf_path)
        bar.empty()
        raise
    bar.empty()


# ---------- Sidebar: upload ----------
with st.sidebar:
    st.header("Add a PDF")
    uploaded = st.file_uploader(
        "Upload a PDF (up to 300 MB)",
        type="pdf",
        key=f"uploader_{st.session_state.get('uploader_n', 0)}",
    )

# ---------- Handle a new upload (before the dropdown is drawn) ----------
if uploaded is not None:
    upload_id = f"{uploaded.name}-{uploaded.size}"
    if upload_id != st.session_state.get("last_upload"):
        st.session_state["last_upload"] = upload_id
        new_name = os.path.basename(uploaded.name)

        if new_name not in list_indexed_pdfs():
            try:
                index_pdf(uploaded, new_name)
                st.success(f"Indexed {new_name}.")
            except ValueError as e:
                st.error(str(e))
                st.stop()

        st.session_state["active_pdf"] = new_name   # make it the active document

# # ---------- Sidebar: choose / delete ----------
# indexed = list_indexed_pdfs()
# if not indexed:
#     st.info("Upload a PDF in the sidebar to get started.")
#     st.stop()

# with st.sidebar:
#     st.header("Your PDFs")
#     active = st.selectbox("Chat with", indexed, key="active_pdf")

#     if st.button("🗑️ Delete this PDF"):
#         delete_pdf_index(active)
#         get_retriever.clear()
#         st.session_state.get("histories", {}).pop(active, None)
#         st.session_state.pop("active_pdf", None)
#         st.session_state["last_upload"] = None
#         st.session_state["uploader_n"] = st.session_state.get("uploader_n", 0) + 1
#         st.rerun()
# ---------- Sidebar: choose / delete ----------
indexed = list_indexed_pdfs()
if not indexed:
    st.info("Upload a PDF in the sidebar to get started.")
    st.stop()

with st.sidebar:
    st.header("Your PDFs")
    saved = st.session_state.get("active_pdf")
    default = indexed.index(saved) if saved in indexed else 0
    active = st.selectbox("Chat with", indexed, index=default)
    st.session_state["active_pdf"] = active

    if st.button("🗑️ Delete this PDF"):
        delete_pdf_index(active)
        get_retriever.clear()
        st.session_state.get("histories", {}).pop(active, None)
        st.session_state.pop("active_pdf", None)
        st.session_state["last_upload"] = None
        st.session_state["uploader_n"] = st.session_state.get("uploader_n", 0) + 1
        st.rerun()

# ---------- Chat ----------
retriever = get_retriever(active)
history = st.session_state.setdefault("histories", {}).setdefault(active, [])

for msg in history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input(f"Ask something about {active}"):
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