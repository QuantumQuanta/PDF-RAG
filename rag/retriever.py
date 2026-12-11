import re

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

from rag.store import collection_name, get_embeddings, CHROMA_DIR, load_chunks

def tokenize(text: str)-> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text.lower())

STOPWORDS = {
    "tell", "me", "about", "this", "that", "topic", "please", "can", "could",
    "you", "explain", "describe", "give", "what", "is", "are", "the", "of",
    "to", "in", "with", "how", "does", "do", "i", "want", "know", "on",
}


def clean_query(question: str) -> str:
    """Drop conversational filler so the search sees only the content words."""
    words = [
        w for w in question.split()
        if w.lower().strip("?.,:;!\"'()") not in STOPWORDS
    ]
    return " ".join(words) or question   # fall back if everything got removed

def build_hybrid_retriever(pdf_name: str, k: int =8)-> EnsembleRetriever:
    store = Chroma(
        collection_name=collection_name(pdf_name),
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )
    vector_retriever = store.as_retriever(search_kwargs={"k": k})

    bm25_retriever = BM25Retriever.from_documents(
        load_chunks(pdf_name),
        preprocess_func=tokenize,
        k=k,
    )
    return EnsembleRetriever(
        retrievers = [bm25_retriever, vector_retriever],
        weights = [0.5,0.5],
        )