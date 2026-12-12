import os
import json
import hashlib
import glob
import chromadb
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document


CHROMA_DIR = "data/chroma"
EMBED_MODEL="sentence-transformers/all-MiniLM-L6-v2"

def get_embeddings()-> HuggingFaceEmbeddings:
    """Return a HuggingFaceEmbeddings instance."""
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL, encode_kwargs={"normalize_embeddings": True})

def collection_name(pdf_name: str)-> str:
    """Chroma collection names must be simple, so hash the filename."""
    # return "pdf_"+ hashlib.md5(pdf_name.encode()).hexdigest()[:12]
    return "pdf_" + hashlib.md5(os.path.basename(pdf_name).encode()).hexdigest()[:12]

def chunks_path(pdf_name: str)-> str:
    """Return the path to the JSON file storing chunks for a given PDF."""
    return os.path.join("data",f"{collection_name(pdf_name)}_chunks.json")

def meta_path(pdf_name: str) -> str:
    return os.path.join("data", f"{collection_name(pdf_name)}_meta.json")

def save_chunks(chunks:list[Document], pdf_name: str)->None:
    data = [{"text": c.page_content, "metadata": c.metadata} for c in chunks]
    with open (chunks_path(pdf_name), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    with open(meta_path(pdf_name), "w", encoding="utf-8") as f:
        json.dump({"name": os.path.basename(pdf_name), "chunks": len(chunks)}, f)

def load_chunks(pdf_name:str)-> list[Document]:
    with open(chunks_path(pdf_name), "r", encoding="utf-8") as f:
        data = json.load(f)
        return [Document(page_content = d["text"], metadata = d["metadata"]) for d in data]
    
def build_vector_store(
        chunks: list[Document],
        pdf_name: str,
        batch_size: int= 256,
        on_progress=None
)-> Chroma:
    """Embed chunks in batches and store them in Chroma."""
    store = Chroma(
        collection_name=collection_name(pdf_name),
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start: start+batch_size]
        ids = [str(c.metadata["chunk_id"]) for c in batch]
        store.add_documents(batch, ids=ids)
        print(f"Embedded {min(start + batch_size, len(chunks))}/{len(chunks)}")
        if on_progress:
            on_progress(min(start + batch_size, len(chunks)), len(chunks))
    save_chunks(chunks, pdf_name)
    return store

def list_indexed_pdfs() -> list[str]:
    """Return the original filenames of every indexed PDF."""
    names = []
    for path in glob.glob(os.path.join("data", "*_meta.json")):
        with open(path, "r", encoding="utf-8") as f:
            names.append(json.load(f)["name"])
    return sorted(names)


def delete_pdf_index(pdf_name: str) -> None:
    """Remove a PDF's vectors, saved chunks, metadata and uploaded copy."""
    try:
        chromadb.PersistentClient(path=CHROMA_DIR).delete_collection(
            collection_name(pdf_name)
        )
    except Exception:
        pass   # the collection is already gone, which is fine

    for path in (
        chunks_path(pdf_name),
        meta_path(pdf_name),
        os.path.join("data", os.path.basename(pdf_name)),
    ):
        if os.path.exists(path):
            os.remove(path)