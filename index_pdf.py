from rag.loader import load_pdf
from rag.chunker import chunk_document
from rag.store import build_vector_store

pdf_path = "path_of_your_pdf.pdf"
pdf_name = "name_of_your_pdf.pdf"

pages = load_pdf(pdf_path)
chunks = chunk_document(pages)
print(f"{len(pages)} pages -> {len(chunks)} chunks")

build_vector_store(chunks, pdf_name)
print("Indexing done.")
