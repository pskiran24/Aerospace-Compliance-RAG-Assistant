
from functools import lru_cache
from pathlib import Path
import os

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


class Settings:
    app_name = os.getenv(
        "APP_NAME",
        "Aerospace Compliance RAG Assistant"
    )

    # Vector database
    qdrant_url = os.getenv(
        "QDRANT_URL",
        "http://localhost:6333"
    )
    qdrant_api_key = os.getenv("QDRANT_API_KEY", "").strip() or None
    collection = os.getenv(
        "QDRANT_COLLECTION",
        "aerospace_documents"
    )

    # Embeddings and reranking
    embedding_model = os.getenv(
        "EMBEDDING_MODEL",
        "BAAI/bge-small-en-v1.5"
    )
    reranker_model = os.getenv(
        "RERANKER_MODEL",
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    enable_reranker = (
        os.getenv("ENABLE_RERANKER", "false").lower() == "true"
    )

    # Ollama
    ollama_url = os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434"
    ).rstrip("/")
    ollama_model = os.getenv(
        "OLLAMA_MODEL",
        "llama3.2:3b"
    )

    # Generation provider
    generation_provider = os.getenv(
        "GENERATION_PROVIDER",
        "ollama"
    ).lower()

    # Gemini
    gemini_api_key = os.getenv("GEMINI_API_KEY", "")
    gemini_model = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    )
    gemini_retries = int(
        os.getenv("GEMINI_RETRIES", "2")
    )
    gemini_fallback_to_ollama = (
        os.getenv(
            "GEMINI_FALLBACK_TO_OLLAMA",
            "true"
        ).lower() == "true"
    )

    # Retrieval
    candidates = int(
        os.getenv("RETRIEVAL_CANDIDATES", "12")
    )
    top_k = int(
        os.getenv("DEFAULT_TOP_K", "5")
    )

    # Chunking
    chunk_size = int(
        os.getenv("CHUNK_SIZE", "1200")
    )
    overlap = int(
        os.getenv("CHUNK_OVERLAP", "180")
    )

    # Ingestion
    enable_api_ingest = (
        os.getenv("ENABLE_API_INGEST", "false").lower() == "true"
    )

    raw_dir = ROOT / "data" / "raw"
    index_dir = ROOT / "data" / "index"


@lru_cache
def settings():
    return Settings()
