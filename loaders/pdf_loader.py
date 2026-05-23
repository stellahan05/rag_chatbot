"""
loaders/pdf_loader.py
---------------------
Stage 1 of the RAG pipeline: LOADING & CHUNKING

WHY CHUNKING?
-------------
Large Language Models have a fixed context window (e.g. 128 k tokens for
GPT-4o).  A 200-page PDF is far too large to fit in one prompt — and even
if it did, burying the answer in irrelevant text degrades response quality.

Chunking solves this by splitting the document into small, semantically
coherent pieces.  We later retrieve *only the chunks relevant to the user's
question*, keeping the prompt tight and the answer grounded.

CHUNK SIZE vs OVERLAP
---------------------
- chunk_size   : how many characters per chunk.  Larger = more context per
                 chunk, but coarser retrieval granularity.
- chunk_overlap: how many characters repeat between adjacent chunks.
                 Overlap prevents an answer from being split across a
                 boundary and lost.

Typical values: chunk_size=800–1200 chars, overlap=100–200 chars.
"""

import os
import tempfile
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document


def load_and_split_pdf(
    file_bytes: bytes,
    filename: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> List[Document]:
    """
    Load a PDF from raw bytes, extract text, and split into chunks.

    Args:
        file_bytes:   Raw binary content of the PDF file.
        filename:     Original filename — stored in chunk metadata for citations.
        chunk_size:   Target character count per chunk.
        chunk_overlap: Characters shared between consecutive chunks.

    Returns:
        List of LangChain Document objects, each representing one chunk.
        Every Document carries metadata: {"source": filename, "page": N}.

    Raises:
        ValueError: if the PDF contains no extractable text (e.g. scanned
                    image-only PDF without OCR).
    """
    # PyPDFLoader requires a file path, so write to a temp file.
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        # ── Step 1: Load pages from PDF ───────────────────────────────────
        loader = PyPDFLoader(tmp_path)
        pages: List[Document] = loader.load()

        if not pages:
            raise ValueError(f"No pages found in '{filename}'.")

        # Attach the original filename to every page for later citation.
        for page in pages:
            page.metadata["source"] = filename

        # ── Step 2: Split pages into overlapping chunks ───────────────────
        # RecursiveCharacterTextSplitter is the recommended default:
        # it tries to split on paragraph → sentence → word boundaries
        # before falling back to raw character splitting, preserving
        # semantic coherence as much as possible.
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            add_start_index=True,   # Records char offset in metadata.
        )
        chunks: List[Document] = splitter.split_documents(pages)

        if not chunks:
            raise ValueError(
                f"'{filename}' produced no text chunks. "
                "It may be a scanned/image-only PDF."
            )

        return chunks

    finally:
        # Always clean up the temp file.
        os.unlink(tmp_path)


def load_multiple_pdfs(
    uploaded_files,   # Streamlit UploadedFile objects
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> List[Document]:
    """
    Convenience wrapper: process a list of Streamlit uploaded files.

    Args:
        uploaded_files: List of st.UploadedFile objects.
        chunk_size:     Forwarded to load_and_split_pdf.
        chunk_overlap:  Forwarded to load_and_split_pdf.

    Returns:
        Combined list of all Document chunks across all PDFs.

    Raises:
        ValueError: if any individual PDF fails to load.
    """
    all_chunks: List[Document] = []

    for uploaded_file in uploaded_files:
        file_bytes = uploaded_file.read()
        chunks = load_and_split_pdf(
            file_bytes=file_bytes,
            filename=uploaded_file.name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        all_chunks.extend(chunks)

    return all_chunks
