from langchain_google_genai import ChatGoogleGenerativeAI
from config import GOOGLE_API_KEY, GEMINI_MODEL
from vector_rag.retriever import retrieve_documents

llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)

def vector_rag(query):
    documents = retrieve_documents(query, top_k=5)

    if not documents:
        return {
            "answer": "No relevant information was found.",
            "sources": []
        }

    context = ""
    sources = []

    for i, doc in enumerate(documents, start=1):
        source_id = f"S{i}"

        context += (
            f"\n[{source_id}]\n"
            f"Source: {doc['source_file']}\n"
            f"Page: {doc['page_number']}\n"
            f"Content: {doc['content']}\n"
        )

        sources.append({
            "id": source_id,
            "source_file": doc["source_file"],
            "page_number": doc["page_number"],
            "chunk_id": doc["chunk_id"]
        })

    prompt = f"""
You are an assistant answering questions about electric mobility in India.

Answer using ONLY the provided context.

Rules:
1. Do not invent facts.
2. If the answer is not available, say so.
3. Cite supporting sources using [S1], [S2], etc.
4. Include citations next to the claims they support.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""

    response = llm.invoke(prompt)

    return {
        "answer": response.content,
        "sources": sources
    }