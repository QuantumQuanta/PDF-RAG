# PDF-RAG: Chat with your PDFs

A simple, readable RAG (Retrieval-Augmented Generation) app. Upload a PDF, ask questions, and get answers grounded in the document, with page citations.

![Demo of PDF-RAG: upload, ask, get page-cited answers](demo.gif)

## Features

- Upload PDFs up to **300 MB**
- Text cleaning and chunking with overlap
- **Hybrid search**: BM25 keyword search + semantic vector search, merged with weighted Reciprocal Rank Fusion
- Answers from a Groq-hosted LLM that is told to use *only* the retrieved context, and to say so when the answer isn't in the document
- Page-number sources on every answer found in the document
- Multi-PDF library: switch between indexed documents, or delete one's index
- Fully local embeddings (no embedding API costs)

## How it works

```
PDF → load & clean → chunk → embed → ChromaDB (+ saved chunks for BM25)

Question → clean query → BM25 + vector search → weighted fusion → top 8 chunks → LLM → answer + pages
```

| Part | Choice |
|---|---|
| PDF loading | PyMuPDF (page by page, lazy) |
| Chunking | `RecursiveCharacterTextSplitter` (1000 chars, 200 overlap) |
| Embeddings | `all-MiniLM-L6-v2` (local, via sentence-transformers) |
| Vector DB | ChromaDB (persistent, one collection per PDF) |
| Keyword search | BM25 (`rank_bm25`) |
| Hybrid fusion | LangChain `EnsembleRetriever`, weights 0.5 / 0.5 |
| LLM | Groq (`openai/gpt-oss-20b` by default) |
| UI | Streamlit |

## Setup

```bash
git clone https://github.com/QuantumQuanta/PDF-RAG.git
cd PDF-RAG
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

1. Get a free API key at [console.groq.com](https://console.groq.com).
2. Copy `.env.example` to `.env` and paste your key:
   ```
   GROQ_API_KEY=your_key_here
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```

The first run downloads the embedding model (~90 MB). Indexing a large PDF takes a few minutes; after that it loads instantly.

## Retrieval experiments

Semantic search alone failed on exact references. For the query "Example 1.1" on a 471-page physics textbook, the correct chunk was not retrieved at all. Adding BM25 and tuning the fusion weights changed that:

| Setup | Rank of the correct chunk for "Example 1.1" |
|---|---|
| Vector only | not found |
| Hybrid 0.4 BM25 / 0.6 vector | 9th |
| Hybrid 0.5 / 0.5 | 7th |

*Measured on an earlier version of the index. After later changes (chunk filtering, query cleaning), results for bare lookup queries vary; see Known limitations.*

Other improvements found by testing:

- **Filtering tiny chunks** (like `Figure 12.2`) removed noise from results.
- **Query cleaning**: conversational filler ("Tell me about this topic: ...") made a valid question fail. Stripping filler words before searching fixed it, with no re-indexing.
- **Sending 8 chunks to the LLM** instead of 5 gave the fused list room for keyword hits.

## Known limitations

- **Lookup-style queries** like "Explain Example 2.3" are weak, because both retrievers struggle with short numeric references.
- **Math formulas** are often garbled by PDF text extraction.
- **Scanned PDFs** (images only) are not supported; OCR is not included.
- The LLM can occasionally blend in its own knowledge despite the prompt.
- Two different files with the same filename are treated as the same document.

## Future improvements

- LLM-based query rewriting before retrieval
- A reranker on the fused results
- OCR for scanned PDFs
- Exact-reference lookup for "Example X.Y" and "Figure X.Y"
- Metadata filters (chapter, page range)

## Project structure

```
app.py               Streamlit UI
rag/
  loader.py          PDF loading and text cleaning
  chunker.py         Chunking and metadata
  store.py           Embeddings, ChromaDB, library helpers
  retriever.py       Hybrid retriever and query cleaning
  generator.py       Prompt and Groq answer generation
test_*.py            Scripts from each build step, kept as a development log
```
