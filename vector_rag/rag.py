import time
from llm.resilient_llm import AllLLMsFailedError, get_generation_llm
from vector_rag.retriever import retrieve_documents


def vector_rag(query: str, top_k: int = 5):
    total_start = time.perf_counter()

    ret_start = time.perf_counter()
    try:
        documents = retrieve_documents(query, top_k=top_k)
    except Exception as exc:
        retrieval_ms = (time.perf_counter() - ret_start) * 1000.0
        return {
            "answer": f"Vector retrieval unavailable: {exc}",
            "sources": [],
            "contexts": [],
            "metrics": {
                "retrieval_latency_ms": round(retrieval_ms, 2),
                "llm_latency_ms": 0.0,
                "total_latency_ms": round((time.perf_counter() - total_start) * 1000.0, 2),
                "retrieved_count": 0,
                "error": str(exc),
            },
        }
    retrieval_ms = (time.perf_counter() - ret_start) * 1000.0

    if not documents:
        return {
            "answer": "No relevant information was found.",
            "sources": [],
            "contexts": [],
            "metrics": {
                "retrieval_latency_ms": round(retrieval_ms, 2),
                "llm_latency_ms": 0.0,
                "total_latency_ms": round((time.perf_counter() - total_start) * 1000.0, 2),
                "retrieved_count": 0,
            },
        }

    context = ""
    sources = []
    contexts = []

    for i, doc in enumerate(documents, start=1):
        source_id = f"S{i}"
        context += (
            f"\n[{source_id}]\n"
            f"Source: {doc['source_file']}\n"
            f"Page: {doc['page_number']}\n"
            f"Content: {doc['content']}\n"
        )
        contexts.append(doc["content"])
        sources.append(
            {
                "id": source_id,
                "source_file": doc["source_file"],
                "page_number": doc["page_number"],
                "chunk_id": doc["chunk_id"],
                "score": doc.get("score", 0.0),
                "content": doc["content"],
            }
        )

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

    llm_start = time.perf_counter()
    llm = get_generation_llm()
    try:
        llm_result = llm.invoke_with_metadata(prompt)
        answer = llm_result.content
        provider_used = f"{llm_result.provider}:{llm_result.model}"
        fallbacks_used = llm_result.fallbacks_used
    except AllLLMsFailedError as exc:
        answer = f"LLM generation failed across all fallback providers: {exc}"
        provider_used = "none"
        fallbacks_used = len(llm.chain)
    llm_ms = (time.perf_counter() - llm_start) * 1000.0

    return {
        "answer": answer,
        "sources": sources,
        "contexts": contexts,
        "metrics": {
            "retrieval_latency_ms": round(retrieval_ms, 2),
            "llm_latency_ms": round(llm_ms, 2),
            "total_latency_ms": round((time.perf_counter() - total_start) * 1000.0, 2),
            "retrieved_count": len(documents),
            "provider_used": provider_used,
            "fallbacks_used": fallbacks_used,
        },
    }
