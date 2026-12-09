from rag.chunker import chunk_document
from rag.loader import load_pdf
from rag.store import build_vector_store


pdf = "data/concepts_of_physics_by_h.c._verma_volume_1.pdf"
chunks =chunk_document(load_pdf(pdf))
store = build_vector_store(chunks, "concepts_of_physics_by_h.c._verma_volume_1.pdf")

for question in ["What is the dimensional formula of force?", "Example 1.1"]:
    print(f"--- {question} ---")
    for doc, score in store.similarity_search_with_score(question, k=3):
        print(f"[page {doc.metadata['page']}] distance={score:.3f}")
        print(doc.page_content[:200], "\n")