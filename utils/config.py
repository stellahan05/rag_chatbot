"""
utils/config.py
---------------
Central configuration loader.

Reads environment variables (from .env or the shell) and exposes
them as a typed Settings object consumed by every other module.
Having a single source of truth for config makes it trivial to
swap models, tweak chunk sizes, or change the vector-store path
without hunting through the codebase.
"""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

# Load .env into os.environ early so all subsequent imports see it.
load_dotenv()


@dataclass(frozen=True)
class Settings:
    # ── OpenAI ────────────────────────────────────────────────
    openai_api_key: str
    chat_model: str
    embedding_model: str

    # ── ChromaDB ──────────────────────────────────────────────
    chroma_persist_dir: str

    # ── Retrieval ─────────────────────────────────────────────
    retrieval_top_k: int

    # ── Text Splitting ────────────────────────────────────────
    chunk_size: int
    chunk_overlap: int


def load_settings() -> Settings:
    """
    Read environment variables and return a validated Settings object.

    Raises:
        EnvironmentError: if OPENAI_API_KEY is missing, so the user
                          gets a clear message rather than a cryptic
                          OpenAI auth error later.
    """
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key or api_key.startswith("sk-your"):
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. "
            "Copy .env.example → .env and add your key."
        )

    return Settings(
        openai_api_key=api_key,
        chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        chroma_persist_dir=os.getenv("CHROMA_PERSIST_DIR", "./chroma_store"),
        retrieval_top_k=int(os.getenv("RETRIEVAL_TOP_K", "4")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
    )
