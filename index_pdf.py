from rag.loader import load_pdf
from rag.chunker import chunk_document
from rag.store import build_vector_store

pdf_path = "data/concepts_of_physics_by_h.c._verma_volume_1.pdf"
pdf_name = "concepts_of_physics_by_h.c._verma_volume_1.pdf"

pages = load_pdf(pdf_path)
chunks = chunk_document(pages)
print(f"{len(pages)} pages -> {len(chunks)} chunks")

build_vector_store(chunks, pdf_name)
print("Indexing done.")
