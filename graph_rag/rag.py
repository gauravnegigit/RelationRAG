import time
from typing import Optional
from graph_rag.graph_retriever import retrieve_graph_context
from llm.resilient_llm import AllLLMsFailedError, get_generation_llm


def graph_rag(query: str, max_hops: int = 3, reporting_period: Optional[str] = None):
    total_start = time.perf_counter()

    ret_start = time.perf_counter()
    try:
        results = retrieve_graph_context(
            query, max_hops=max_hops, reporting_period=reporting_period
        )
    except Exception as exc:
        retrieval_ms = (time.perf_counter() - ret_start) * 1000.0
        return {
            "answer": f"Graph retrieval unavailable: {exc}",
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

    if not results:
        return {
            "answer": "No relevant relationships were found in the knowledge graph.",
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

    for i, item in enumerate(results, start=1):
        source_id = f"G{i}"
        period_str = item.get("reporting_period") or "Unspecified"
        page_str = item.get("page_number") if item.get("page_number") is not None else "N/A"
        passage_snippet = (item.get("chunk_content") or "")[:350]

        block = f"""
[{source_id}]
Path: {item.get('path_str') or (item['start_entity'] + ' -> ' + item['end_entity'])}
Entity: {item['start_entity']}
Relationship: {item['relation_type']}
Connected entity: {item['end_entity']}
Evidence: {item['evidence']}
Reporting period: {period_str}
Source document: {item['source_file']} (Page: {page_str})
"""
        if passage_snippet:
            block += f"Original passage excerpt: {passage_snippet}\n"

        context += block
        contexts.append(
            f"{item['start_entity']} {item['relation_type']} {item['end_entity']}: "
            f"{item['evidence']} (Source: {item['source_file']}, Period: {period_str})"
        )
        sources.append(
            {
                "id": source_id,
                "source_file": item["source_file"],
                "page_number": item.get("page_number"),
                "chunk_id": item["chunk_id"],
                "reporting_period": item.get("reporting_period"),
                "reported_at": item.get("reported_at"),
                "path_str": item.get("path_str"),
                "path_hops": item.get("path_hops"),
            }
        )

    prompt = f"""
You are an assistant answering questions about electric mobility in India.

Use ONLY the supplied graph evidence.

Rules:
1. Explain relationships clearly, including multi-hop paths where relevant.
2. Mention reporting periods or temporal scope when present in the evidence.
3. Do not invent missing relationships.
4. Cite claims using [G1], [G2], etc.
5. If the evidence is insufficient, say so.

GRAPH EVIDENCE:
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
            "retrieved_count": len(results),
            "provider_used": provider_used,
            "fallbacks_used": fallbacks_used,
        },
    }
