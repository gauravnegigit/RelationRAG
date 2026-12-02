from langchain_google_genai import ChatGoogleGenerativeAI
from config import GOOGLE_API_KEY, GEMINI_MODEL

from graph_rag.graph_retriever import retrieve_graph_context

llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)


def graph_rag(query):
    results = retrieve_graph_context(query)

    if not results:
        return {
            "answer": "No relevant relationships were found in the knowledge graph.",
            "sources": []
        }

    context = ""
    sources = []

    for i, item in enumerate(results, start=1):
        source_id = f"G{i}"

        context += f"""
[{source_id}]
Entity: {item['start_entity']}
Relationship: {item['relation_type']}
Connected entity: {item['end_entity']}
Evidence: {item['evidence']}
Source document: {item['source_file']}
"""

        sources.append({
            "id": source_id,
            "source_file": item["source_file"],
            "chunk_id": item["chunk_id"]
        })

    prompt = f"""
You are an assistant answering questions about electric mobility in India.

Use ONLY the supplied graph evidence.

Rules:
1. Explain relationships clearly.
2. Use the evidence to answer multi-hop questions.
3. Do not invent missing relationships.
4. Cite claims using [G1], [G2], etc.
5. If the evidence is insufficient, say so.

GRAPH EVIDENCE:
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