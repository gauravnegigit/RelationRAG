
import chromadb

from sentence_transformers import SentenceTransformer


# Step 1: Load embedding model
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# Step 2: Connect to existing database
client = chromadb.PersistentClient(
    path="data/chroma_db"
)


# Step 3: Access stored collection
collection = client.get_collection(
    name="relationrag_chunks"
)


# Step 4: Take question from user
question = input("\nAsk your question: ")


# Step 5: Convert question into embedding
question_embedding = model.encode(question)


# Step 6: Search relevant chunks
results = collection.query(
    query_embeddings=[question_embedding.tolist()],
    n_results=min(3, collection.count())
)


# Step 7: Display results
print("\n--- RELEVANT INFORMATION ---")

for i in range(len(results["documents"][0])):

    print("\nResult:", i + 1)

    print("Document:", results["metadatas"][0][i]["document_name"])

    print("Page:", results["metadatas"][0][i]["page_number"])

    print("Text:", results["documents"][0][i])

    print("Distance:", results["distances"][0][i])


print("\nSEARCH COMPLETED!")
