from langchain_groq import ChatGroq
from config import GROQ_API_KEY , GROQ_MODEL

from vector_rag.retriever import retrieve_documents
from graph_rag.graph_retriever import retrieve_graph_context

llm = ChatGroq(
    model=GROQ_MODEL,
    api_key=GROQ_API_KEY,
    temperature=0
)

def relation_rag(query):
    vector_results = retrieve_documents(query, top_k=5)
    graph_results = retrieve_graph_context(query)

    if not vector_results and not graph_results:
        return {
            "answer": "No relevant information was found.",
            "vector_sources": [],
            "graph_sources": []
        }

    vector_context = ""
    graph_context = ""

    vector_sources = []
    graph_sources = []

    for i, item in enumerate(vector_results, start=1):
        source_id = f"V{i}"

        vector_context += f"""
[{source_id}]
Source: {item['source_file']}
Page: {item['page_number']}
Content: {item['content']}
"""

        vector_sources.append({
            "id": source_id,
            "source_file": item["source_file"],
            "page_number": item["page_number"],
            "chunk_id": item["chunk_id"]
        })

    for i, item in enumerate(graph_results, start=1):
        source_id = f"G{i}"

        graph_context += f"""
[{source_id}]
Entity: {item['start_entity']}
Relationship: {item['relation_type']}
Connected entity: {item['end_entity']}
Evidence: {item['evidence']}
Source: {item['source_file']}
"""

        graph_sources.append({
            "id": source_id,
            "source_file": item["source_file"],
            "chunk_id": item["chunk_id"]
        })

    prompt = f"""
You are RelationRAG, an assistant answering questions about
electric mobility in India.

You have two sources of information:

1. VECTOR CONTEXT:
Retrieved document chunks from Pinecone.

2. GRAPH CONTEXT:
Entity relationships and evidence retrieved from Neo4j.

Rules:
1. Use only the provided information.
2. Combine vector and graph evidence when useful.
3. Use graph relationships to explain multi-hop connections.
4. Do not invent facts or relationships.
5. Cite vector evidence using [V1], [V2], etc.
6. Cite graph evidence using [G1], [G2], etc.
7. If the sources disagree, explain the disagreement.
8. If evidence is insufficient, say so.

VECTOR CONTEXT:
{vector_context}

GRAPH CONTEXT:
{graph_context}

QUESTION:
{query}

ANSWER:
"""

    response = llm.invoke(prompt)

    return {
        "answer": response.content,
        "vector_sources": vector_sources,
        "graph_sources": graph_sources
    }