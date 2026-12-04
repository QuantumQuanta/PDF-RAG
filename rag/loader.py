import re
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document

def clean_text(text: str) -> str:
    """Normalize messy PDF text."""
    text = text.replace("\x00", "")                # remove null characters
    text = re.sub(r"-\n(\w)", r"\1", text)         # join hyphenated words: "retri-\neval" -> "retrieval"
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)   # single newline -> space (keeps paragraph breaks)
    text = re.sub(r"[ \t]+", " ", text)            # collapse repeated spaces/tabs
    text = re.sub(r"\n{3,}", "\n\n", text)         # max one blank line between paragraphs
    return text.strip()

def load_pdf(path: str) -> list[Document]:
    """Load a PDF file and return a list of Document objects."""
    loader = PyMuPDFLoader(path)
    pages= []

    for doc in loader.lazy_load():
        cleaned = clean_text(doc.page_content)
        if len(cleaned)< 20:
            continue
        doc.page_content = cleaned
        pages.append(doc)
    if not pages:
        raise ValueError("No extractable text found. The PDF may be scanned (image-only).")
    return pages