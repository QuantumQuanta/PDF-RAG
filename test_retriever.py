from rag.chunker import chunk_document
from rag.loader import load_pdf
from rag.retriever import build_hybrid_retriever
from rag.store import build_vector_store

pdf_name = "data/concepts_of_physics_by_h.c._verma_volume_1.pdf"
chunks = chunk_document(load_pdf(pdf_name))
build_vector_store(chunks, pdf_name)

retriever = build_hybrid_retriever(pdf_name)

for question in ["What is the dimensional formula of force?", "Example 1.1"]:
    print(f"--- {question} ---")
    for doc in retriever.invoke(question):
        print(f"[page {doc.metadata['page']}]")
        print(doc.page_content[:200], "\n")