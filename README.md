# DocMind — PDF RAG Chatbot

A full-stack Retrieval-Augmented Generation (RAG) application that lets you
upload PDF documents and ask natural-language questions about them.
Built with LangChain, OpenAI, ChromaDB, and Streamlit.

---

## Features

- Upload one or multiple PDF files
- Automatic chunking with configurable overlap
- OpenAI embeddings stored in a persistent ChromaDB vector database
- Conversational memory (sliding window of last 5 turns)
- Source citations showing which chunks grounded each answer
- Hallucination reduction via grounded prompt engineering

---

## Quick Start

### 1. Clone / download the project

```bash
git clone <your-repo-url>
cd rag_chatbot
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
# Open .env and set OPENAI_API_KEY=sk-...
```

### 5. Run the app

```bash
streamlit run ui/app.py
```

Open `http://localhost:8501` in your browser.

---

## Project Structure

```
rag_chatbot/
│
├── ui/
│   └── app.py              # Streamlit front-end (entry point)
│
├── loaders/
│   └── pdf_loader.py       # PDF loading + text chunking
│
├── embeddings/
│   └── vector_store.py     # OpenAI embeddings + ChromaDB management
│
├── retrieval/
│   └── rag_chain.py        # Conversational RAG chain + prompt engineering
│
├── utils/
│   └── config.py           # Environment variable loading
│
├── .env.example            # Template for environment variables
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## Environment Variables

| Variable               | Default                    | Description                                  |
|------------------------|----------------------------|----------------------------------------------|
| `OPENAI_API_KEY`       | *(required)*               | Your OpenAI API key                          |
| `OPENAI_CHAT_MODEL`    | `gpt-4o-mini`              | Chat model for answer generation             |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model for vectorisation            |
| `CHROMA_PERSIST_DIR`   | `./chroma_store`           | Local directory for ChromaDB persistence     |
| `RETRIEVAL_TOP_K`      | `4`                        | Number of chunks retrieved per query         |
| `CHUNK_SIZE`           | `800`                      | Characters per text chunk                    |
| `CHUNK_OVERLAP`        | `150`                      | Overlap characters between adjacent chunks   |

---

## Sample Test Prompts

Once you have indexed a document, try:

```
Summarize the main points of the document.
What are the key findings or conclusions?
List all dates or deadlines mentioned.
Who are the main people or organisations referenced?
What does the document say about [topic]?
Can you compare the approaches described in sections 2 and 3?
What risks or limitations are mentioned?
```

---

## End-to-End Architecture

```
User uploads PDF
      │
      ▼
[loaders/pdf_loader.py]
  PyPDFLoader  ──►  Raw pages (LangChain Documents)
      │
  RecursiveCharacterTextSplitter
      │
      ▼  List[Document]  (chunks with metadata: source, page)
      │
[embeddings/vector_store.py]
  OpenAIEmbeddings  ──►  1536-dim vector per chunk
      │
  ChromaDB.from_documents  ──►  Persisted on disk
      │
      ▼  Chroma vector store + retriever
      │
[retrieval/rag_chain.py]
  ConversationalRetrievalChain
    ├── ConversationBufferWindowMemory (last 5 turns)
    ├── Question rephrasing (resolves pronouns using history)
    ├── Retriever: cosine similarity search → top-K chunks
    └── ChatOpenAI (gpt-4o-mini) + grounded system prompt
      │
      ▼
[ui/app.py]
  Streamlit UI
    ├── Chat bubbles with conversation history
    ├── Source citations expander
    └── Sidebar: upload, index, config, stats
```

---

## How RAG Works in This Project

1. **Ingest**: PDFs are loaded page-by-page and split into ~800-char chunks.
2. **Embed**: Each chunk is sent to OpenAI's embedding API, which returns
   a 1536-dimensional vector encoding the chunk's *semantic meaning*.
3. **Store**: Vectors + raw text are persisted in ChromaDB.
4. **Query**: The user's question is embedded using the same model.
   ChromaDB performs an Approximate Nearest Neighbor search to find the
   4 most semantically similar chunks.
5. **Generate**: Retrieved chunks are injected into the system prompt.
   GPT-4o-mini generates a grounded answer and the UI shows which chunks
   (with filename + page) were used.
6. **Memory**: The last 5 Q&A turns are prepended to each prompt so the
   model can answer follow-up questions in context.

---

## Why Vector Search is Important

Traditional keyword search (BM25, SQL LIKE) matches exact words.
Vector search matches *meaning*, so:

- "What is the revenue?" matches chunks about "income", "sales", "earnings".
- Multi-lingual queries work without translation.
- Paraphrases and synonyms are handled naturally.

ChromaDB uses HNSW (Hierarchical Navigable Small World) graphs to find
the nearest vectors in milliseconds even across millions of chunks.

---

## How Hallucinations are Reduced

| Mechanism | Effect |
|---|---|
| Retrieved context injected into prompt | Model answers from evidence, not memory |
| System prompt: "Answer ONLY from the context" | Bounds knowledge source explicitly |
| System prompt: "If not found, say so" | Prevents confabulation when answer is absent |
| Low temperature (0.1) | Reduces creative/random generation |
| Source citations shown to user | User can verify every claim against the original |

Hallucinations are *reduced*, not eliminated. The model can still
misinterpret a chunk. Always verify important claims against the source.

---

## LangChain Components Used

| Component | Module | Purpose |
|---|---|---|
| `PyPDFLoader` | `langchain_community.document_loaders` | Load PDF pages as Documents |
| `RecursiveCharacterTextSplitter` | `langchain.text_splitter` | Split pages into overlapping chunks |
| `OpenAIEmbeddings` | `langchain_openai` | Convert text to embedding vectors |
| `Chroma` | `langchain_chroma` | Vector store backed by ChromaDB |
| `ChatOpenAI` | `langchain_openai` | Chat completion via GPT models |
| `ConversationalRetrievalChain` | `langchain.chains` | Combines retrieval, memory, and LLM |
| `ConversationBufferWindowMemory` | `langchain.memory` | Sliding-window chat history |
| `ChatPromptTemplate` | `langchain.prompts` | Structured system + human prompt |

---

## Possible Future Improvements

| Improvement | Description |
|---|---|
| **LangGraph agents** | Replace linear chain with a stateful agent graph; add tool use (calculator, web search) |
| **Hybrid retrieval** | Combine vector search with BM25 keyword search (ensemble retriever) for better recall |
| **Reranking** | Add a cross-encoder reranker (e.g. Cohere Rerank) to re-score retrieved chunks before prompting |
| **Local models** | Swap OpenAI for Ollama + a local model (Llama 3, Mistral) for privacy / cost |
| **Metadata filtering** | Filter retrieval by filename, date, or page range |
| **Streaming responses** | Stream tokens as they arrive for a faster-feeling UI |
| **Multi-modal** | Handle scanned PDFs via OCR (Tesseract / Azure DI) or image-understanding models |
| **Evaluation** | Add RAGAS or TruLens for automated faithfulness + relevance scoring |

---

## Notes

- The ChromaDB store persists between restarts in `./chroma_store`.
  Click **Clear Session** in the sidebar to wipe it.
- Scanned (image-only) PDFs will fail — they require OCR preprocessing.
- Each question + retrieved context consumes OpenAI API tokens.
  `gpt-4o-mini` is used by default for cost efficiency.
