"""Shared Pinecone retriever used by Vector RAG and RelationRAG."""
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone
from config import (
    PINECONE_API_KEY, GOOGLE_API_KEY, INDEX_NAME,
    EMBEDDING_MODEL, EMBEDDING_DIMENSION, validate_vector_config,
)

class PineconeRetriever:
    def __init__(self):
        validate_vector_config()
        pc = Pinecone(api_key=PINECONE_API_KEY)
        available = pc.list_indexes().names()
        if INDEX_NAME not in available:
            raise RuntimeError(
                f"Pinecone index '{INDEX_NAME}' does not exist. "
                "Run your existing ingest/ingest_pinecone.py first."
            )
        description = pc.describe_index(INDEX_NAME)
        if description.dimension != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Index dimension is {description.dimension}, but "
                f"EMBEDDING_DIMENSION={EMBEDDING_DIMENSION}."
            )
        embeddings = GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL,
            google_api_key=GOOGLE_API_KEY,
            output_dimensionality=EMBEDDING_DIMENSION,
        )
        self.store = PineconeVectorStore(
            index=pc.Index(INDEX_NAME),
            embedding=embeddings,
        )

    def retrieve(self, query: str, k: int = 5, score_threshold: float | None = None):
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        hits = self.store.similarity_search_with_score(query, k=k)
        results = []
        for rank, (doc, score) in enumerate(hits, start=1):
            score = float(score)
            if score_threshold is not None and score < score_threshold:
                continue
            metadata = dict(doc.metadata or {})
            results.append({
                "rank": rank,
                "score": score,
                "text": doc.page_content,
                "metadata": metadata,
                "chunk_id": metadata.get("chunk_id"),
                "source_file": metadata.get("source_file", "unknown"),
                "page_number": metadata.get("page_number"),
            })
        return results
