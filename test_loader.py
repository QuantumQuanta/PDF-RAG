from rag.chunker import chunk_document
from rag.loader import load_pdf

pages = load_pdf("data/concepts_of_physics_by_h.c._verma_volume_1.pdf")
chunks = chunk_document(pages)
print(f"{len(pages)} pages->{len(chunks)} chunks")
print(chunks[50].metadata)
print("--- chunk 50 ---")
print(chunks[50].page_content)
print("--- chunk 51 ---")
print(chunks[51].page_content)
# print(f"Loaded {len(pages)} pages.")
# print(pages[0].metadata)
# print(pages[0].page_content[:500])