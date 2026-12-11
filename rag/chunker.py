
import os

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_document(
        pages: list[Document],
        chunk_size: int =1000,
        chunk_overlap: int =200,
        )-> list[Document]:
    """Split cleaned pages into overlapping chunks with tidy metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",
    )
    chunks = splitter.split_documents(pages)
    # chunks = [c for c in chunks if len(c.page_content.strip()) >= 50]
    chunks = [c for c in chunks if len(" ".join(c.page_content.split())) >= 50]
    for i, chunk in enumerate(chunks):
        chunk.metadata ={
            "source" : os.path.basename(chunk.metadata.get("source","")),
            "page" : chunk.metadata.get("page", 0)+1,
            "chunk_id" : i,
        }
    return chunks