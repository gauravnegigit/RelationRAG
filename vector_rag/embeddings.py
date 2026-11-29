
import json
import os
import numpy as np

from sentence_transformers import SentenceTransformer


# Load the embedding model
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# Read chunks from JSON
with open(
    "data/processed/chunks.json",
    "r",
    encoding="utf-8"
) as file:

    chunks = json.load(file)


# Extract text from every chunk
texts = [chunk["text"] for chunk in chunks]


# Convert text into embeddings
print("Creating embeddings...")

embeddings = model.encode(texts)


# Save embeddings
np.save(
    "data/processed/embeddings.npy",
    embeddings
)


# Save chunk information separately
with open(
    "data/processed/chunk_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        chunks,
        file,
        indent=4,
        ensure_ascii=False
    )


print("\nEMBEDDINGS CREATED SUCCESSFULLY!")
print("Total embeddings:", len(embeddings))
print("Vector dimensions:", embeddings.shape[1])
