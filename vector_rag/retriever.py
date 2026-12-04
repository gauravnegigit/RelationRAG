from functools import lru_cache
from pathlib import Path
import time
import logging
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

from pinecone import Pinecone
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from config import (
    PINECONE_API_KEY,
    GOOGLE_API_KEY,
    INDEX_NAME,
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
)

logger = logging.getLogger(__name__)

_index = None
_embeddings = None


def _get_index():
    global _index
    if _index is None:
        if not PINECONE_API_KEY:
            raise ValueError("PINECONE_API_KEY is not configured.")
        pc = Pinecone(api_key=PINECONE_API_KEY)
        _index = pc.Index(INDEX_NAME)
    return _index


def _get_embeddings():
    global _embeddings
    if _embeddings is None:
        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is not configured.")
        _embeddings = GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL,
            google_api_key=GOOGLE_API_KEY,
            output_dimensionality=EMBEDDING_DIMENSION,
        )
    return _embeddings


@lru_cache(maxsize=256)
def _embed_query_cached(query: str):
    embeddings = _get_embeddings()
    last_error = None
    for attempt in range(3):
        try:
            return tuple(embeddings.embed_query(query))
        except Exception as exc:
            last_error = exc
            msg = str(exc).lower()
            if any(k in msg for k in ("429", "rate", "resource_exhausted", "503", "timeout")):
                time.sleep(1.5 * (2**attempt))
                continue
            raise
    raise last_error


def verify_embeddings() -> int:
    """Verify Gemini embeddings are working; raises RuntimeError on failure."""
    try:
        vec = _embed_query_cached("embedding health check")
        if not vec:
            raise RuntimeError("Gemini embeddings returned an empty vector.")
        return len(vec)
    except Exception as exc:
        raise RuntimeError(f"Gemini embeddings are not working: {exc}") from exc


def retrieve_documents(query: str, top_k: int = 5):
    if not query or not query.strip():
        return []

    query_embedding = list(_embed_query_cached(query.strip()))
    index = _get_index()

    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True,
    )

    documents = []
    for match in getattr(results, "matches", []) or []:
        metadata = match.metadata or {}
        content = metadata.get("text", "")
        if not content:
            continue

        documents.append(
            {
                "content": content,
                "source_file": metadata.get("source_file", "Unknown"),
                "page_number": metadata.get("page_number"),
                "chunk_id": match.id,
                "score": float(getattr(match, "score", 0.0) or 0.0),
                "file_format": metadata.get("file_format"),
                "document_type": metadata.get("document_type"),
            }
        )

    return documents
