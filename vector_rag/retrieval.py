
import json
import numpy as np
import chromadb


# Step 1: Load embeddings
embeddings = np.load(
    "data/processed/embeddings.npy"
)


# Step 2: Load chunk information
with open(
    "data/processed/chunk_metadata.json",
    "r",
    encoding="utf-8"
) as file:

    chunks = json.load(file)


# Step 3: Create ChromaDB database
client = chromadb.PersistentClient(
    path="data/chroma_db"
)


# Step 4: Create or access collection
collection = client.get_or_create_collection(
    name="relationrag_chunks",
    metadata={"hnsw:space": "cosine"}
)


# Step 5: Prepare data
ids = [f"chunk_{i}" for i in range(len(chunks))]

documents = [chunk["text"] for chunk in chunks]

metadatas = [
    {
        "document_name": chunk["document_name"],
        "page_number": chunk["page_number"],
        "chunk_id": chunk["chunk_id"]
    }
    for chunk in chunks
]


# Step 6: Store vectors and information
collection.upsert(
    ids=ids,
    embeddings=embeddings.tolist(),
    documents=documents,
    metadatas=metadatas
)


print("CHROMADB STORAGE COMPLETED!")
print("Total stored chunks:", collection.count())
