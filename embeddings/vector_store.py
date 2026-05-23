"""
embeddings/vector_store.py
--------------------------
Stage 2 of the RAG pipeline: EMBEDDING & STORAGE

WHAT ARE EMBEDDINGS?
--------------------
An embedding is a list of numbers (a vector) that encodes the *meaning*
of a piece of text in a high-dimensional space.  Texts with similar
meanings end up geometrically close together — think of it as plotting
every sentence on a semantic map.

For example, the sentences:
  "What is the capital of France?"
  "Where is Paris located?"
produce vectors that are very close, even though they share few words.

WHY ARE VECTOR DATABASES IMPORTANT?
------------------------------------
Once we have vectors for every chunk (potentially millions), we need to
find the ones closest to the user's query vector — fast.  A vector
database (ChromaDB here) builds specialised index structures (HNSW graphs)
that make Approximate Nearest Neighbor search orders of magnitude faster
than brute-force cosine comparison.

This module:
1. Creates an OpenAI embedding function.
2. Stores document chunks + their vectors in ChromaDB.
3. Exposes a retriever that can be handed to the RAG chain.
"""

from typing import List

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.schema import Document


# ── Collection name inside ChromaDB ──────────────────────────────────────────
COLLECTION_NAME = "rag_pdf_store"


def build_vector_store(
    chunks: List[Document],
    openai_api_key: str,
    embedding_model: str,
    persist_dir: str,
) -> Chroma:
    """
    Embed a list of document chunks and store them in ChromaDB.

    What happens under the hood:
      1. OpenAIEmbeddings sends each chunk's text to the OpenAI
         Embeddings API, which returns a 1536-dim (or 3072-dim) vector.
      2. Chroma stores the vectors alongside the raw text and metadata.
      3. ChromaDB persists its data to `persist_dir` so you don't
         re-embed on every restart.

    Args:
        chunks:          List of Document objects (text + metadata).
        openai_api_key:  Key used for OpenAI Embeddings API calls.
        embedding_model: E.g. "text-embedding-3-small".
        persist_dir:     Local directory for ChromaDB persistence.

    Returns:
        Chroma vector store instance.
    """
    embedding_fn = OpenAIEmbeddings(
        model=embedding_model,
        openai_api_key=openai_api_key,
    )

    # Chroma.from_documents embeds all chunks in batches and writes to disk.
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_fn,
        collection_name=COLLECTION_NAME,
        persist_directory=persist_dir,
    )

    return vector_store


def load_vector_store(
    openai_api_key: str,
    embedding_model: str,
    persist_dir: str,
) -> Chroma | None:
    """
    Re-open an existing ChromaDB collection without re-embedding.

    Returns None if no persisted store exists yet.
    """
    import os

    if not os.path.exists(persist_dir):
        return None

    embedding_fn = OpenAIEmbeddings(
        model=embedding_model,
        openai_api_key=openai_api_key,
    )

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        persist_directory=persist_dir,
    )


def add_documents_to_store(
    vector_store: Chroma,
    new_chunks: List[Document],
) -> None:
    """
    Add additional document chunks to an existing vector store.

    Useful when the user uploads a second PDF mid-session without
    wiping previously indexed documents.
    """
    vector_store.add_documents(new_chunks)


def get_retriever(vector_store: Chroma, top_k: int = 4):
    """
    Return a LangChain retriever configured for top-k similarity search.

    The retriever converts a query string → query vector (via the same
    embedding model), then performs cosine-similarity search in ChromaDB
    and returns the `top_k` closest chunks.

    `top_k` is a critical tuning parameter:
      - Too low  → may miss relevant context → incomplete answers.
      - Too high → injects noise into the prompt → degraded accuracy.
      4–6 is a good default for most use cases.
    """
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )
