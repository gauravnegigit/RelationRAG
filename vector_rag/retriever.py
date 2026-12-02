from pathlib import Path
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
    EMBEDDING_MODEL
)

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)

embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    google_api_key=GOOGLE_API_KEY,
    output_dimensionality=EMBEDDING_DIMENSION
)


def retrieve_documents(query, top_k=5):
    query_embedding = embeddings.embed_query(query)

    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )

    documents = []

    for match in results.matches:
        metadata = match.metadata or {}
        content = metadata.get("text", "")

        if not content:
            continue

        documents.append({
            "content": content,
            "source_file": metadata.get("source_file", "Unknown"),
            "page_number": metadata.get("page_number"),
            "chunk_id": match.id,
            "score": match.score
        })

    return documents