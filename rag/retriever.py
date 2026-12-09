import re

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

from rag.store import collection_name, get_embeddings, CHROMA_DIR, load_chunks

def tokenize(text: str)-> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text.lower())

def build_hybrid_retriever(pdf_name: str, k: int =5)-> EnsembleRetriever:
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
        weights = [0.4,0.6],
        )