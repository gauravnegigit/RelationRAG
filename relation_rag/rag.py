import time
from typing import Any, Dict, List, Optional
from graph_rag.graph_retriever import retrieve_graph_context
from llm.resilient_llm import AllLLMsFailedError, get_generation_llm
from vector_rag.retriever import retrieve_documents


def _ground_graph_paths_with_passages(
    graph_results: List[Dict[str, Any]],
    vector_results: List[Dict[str, Any]],
    enable_targeted_vector_lookup: bool = True,
) -> List[Dict[str, Any]]:
    """
    Ground each retrieved graph path/relationship in original document passages:
    1. Direct Neo4j Chunk content linked via (:Chunk)-[:SUPPORTS]->(:Evidence).
    2. Matching Pinecone vector passages by chunk_id or source_file + lexical overlap.
    3. Optional targeted Pinecone vector query for ungrounded graph paths.
    """
    vector_by_chunk = {
        v["chunk_id"]: v for v in vector_results if v.get("chunk_id")
    }
    grounded_paths: List[Dict[str, Any]] = []

    for idx, item in enumerate(graph_results, start=1):
        passages: List[Dict[str, Any]] = []
        seen_chunks = set()

        chunk_id = item.get("chunk_id")
        if item.get("chunk_content"):
            passages.append(
                {
                    "source_file": item.get("source_file", "Unknown"),
                    "page_number": item.get("page_number"),
                    "chunk_id": chunk_id,
                    "passage": item["chunk_content"],
                    "grounding_method": "graph_chunk_link",
                }
            )
            if chunk_id:
                seen_chunks.add(chunk_id)

        if chunk_id and chunk_id in vector_by_chunk:
            v = vector_by_chunk[chunk_id]
            if chunk_id not in seen_chunks:
                passages.append(
                    {
                        "source_file": v["source_file"],
                        "page_number": v.get("page_number"),
                        "chunk_id": chunk_id,
                        "passage": v["content"],
                        "score": v.get("score"),
                        "grounding_method": "vector_chunk_match",
                    }
                )
                seen_chunks.add(chunk_id)

        # Match any vector passage from the same source_file that contains key entity/evidence terms
        if not passages:
            ev_words = {
                w.lower()
                for w in (item.get("evidence") or "").split()
                if len(w) > 4
            }
            for v in vector_results:
                if v.get("source_file") == item.get("source_file"):
                    content_lower = v["content"].lower()
                    overlap = sum(1 for w in ev_words if w in content_lower)
                    if overlap >= 2 or item["start_entity"].lower() in content_lower:
                        if v["chunk_id"] not in seen_chunks:
                            passages.append(
                                {
                                    "source_file": v["source_file"],
                                    "page_number": v.get("page_number"),
                                    "chunk_id": v["chunk_id"],
                                    "passage": v["content"],
                                    "score": v.get("score"),
                                    "grounding_method": "vector_source_overlap",
                                }
                            )
                            seen_chunks.add(v["chunk_id"])

        # Targeted vector lookup if still ungrounded
        if not passages and enable_targeted_vector_lookup and idx <= 5:
            try:
                lookup_query = (
                    f"{item['start_entity']} {item['relation_type']} "
                    f"{item['end_entity']} {item.get('evidence', '')}"
                )
                hits = retrieve_documents(lookup_query, top_k=2)
                for hit in hits:
                    if hit["chunk_id"] not in seen_chunks:
                        passages.append(
                            {
                                "source_file": hit["source_file"],
                                "page_number": hit.get("page_number"),
                                "chunk_id": hit["chunk_id"],
                                "passage": hit["content"],
                                "score": hit.get("score"),
                                "grounding_method": "targeted_vector_search",
                            }
                        )
                        seen_chunks.add(hit["chunk_id"])
            except Exception:
                pass

        grounded_paths.append(
            {
                "id": f"G{idx}",
                "path_str": item.get("path_str")
                or f"{item['start_entity']} -[{item['relation_type']}]-> {item['end_entity']}",
                "path_hops": item.get("path_hops", 1),
                "start_entity": item["start_entity"],
                "relation_type": item["relation_type"],
                "end_entity": item["end_entity"],
                "evidence": item["evidence"],
                "source_file": item["source_file"],
                "page_number": item.get("page_number"),
                "reporting_period": item.get("reporting_period"),
                "reported_at": item.get("reported_at"),
                "grounded": len(passages) > 0,
                "grounded_passages": passages,
            }
        )

    return grounded_paths


def relation_rag(
    query: str,
    top_k: int = 5,
    max_hops: int = 3,
    reporting_period: Optional[str] = None,
):
    total_start = time.perf_counter()

    ret_start = time.perf_counter()
    vector_results: List[Dict[str, Any]] = []
    graph_results: List[Dict[str, Any]] = []
    retrieval_errors: List[str] = []

    try:
        vector_results = retrieve_documents(query, top_k=top_k)
    except Exception as exc:
        retrieval_errors.append(f"vector: {exc}")

    try:
        graph_results = retrieve_graph_context(
            query, max_hops=max_hops, reporting_period=reporting_period
        )
    except Exception as exc:
        retrieval_errors.append(f"graph: {exc}")

    grounded_paths = _ground_graph_paths_with_passages(
        graph_results,
        vector_results,
        enable_targeted_vector_lookup=bool(vector_results or not retrieval_errors),
    )
    retrieval_ms = (time.perf_counter() - ret_start) * 1000.0

    if not vector_results and not graph_results:
        return {
            "answer": "No relevant information was found."
            + (f" ({'; '.join(retrieval_errors)})" if retrieval_errors else ""),
            "vector_sources": [],
            "graph_sources": [],
            "grounded_paths": [],
            "contexts": [],
            "metrics": {
                "retrieval_latency_ms": round(retrieval_ms, 2),
                "llm_latency_ms": 0.0,
                "total_latency_ms": round((time.perf_counter() - total_start) * 1000.0, 2),
                "vector_count": 0,
                "graph_count": 0,
                "path_grounding_rate": 0.0,
                "errors": retrieval_errors,
            },
        }

    vector_context = ""
    graph_context = ""
    vector_sources = []
    graph_sources = []
    contexts: List[str] = []

    for i, item in enumerate(vector_results, start=1):
        source_id = f"V{i}"
        vector_context += f"""
[{source_id}]
Source: {item['source_file']}
Page: {item.get('page_number')}
Content: {item['content']}
"""
        contexts.append(item["content"])
        vector_sources.append(
            {
                "id": source_id,
                "source_file": item["source_file"],
                "page_number": item.get("page_number"),
                "chunk_id": item["chunk_id"],
                "score": item.get("score", 0.0),
                "content": item["content"],
            }
        )

    for gp in grounded_paths:
        source_id = gp["id"]
        period_str = gp.get("reporting_period") or "Unspecified"
        passage_text = (
            gp["grounded_passages"][0]["passage"][:400]
            if gp["grounded_passages"]
            else "No original passage linked"
        )
        graph_context += f"""
[{source_id}]
Path: {gp['path_str']} (hops={gp['path_hops']})
Evidence: {gp['evidence']}
Reporting period: {period_str}
Source: {gp['source_file']} (Page: {gp.get('page_number')})
Grounded Passage: {passage_text}
"""
        contexts.append(
            f"{gp['path_str']} | Evidence: {gp['evidence']} | "
            f"Passage: {passage_text} (Period: {period_str}, Source: {gp['source_file']})"
        )
        graph_sources.append(
            {
                "id": source_id,
                "source_file": gp["source_file"],
                "page_number": gp.get("page_number"),
                "path_str": gp["path_str"],
                "reporting_period": gp.get("reporting_period"),
                "grounded": gp["grounded"],
            }
        )

    prompt = f"""
You are RelationRAG, an assistant answering questions about
electric mobility in India.

You have two complementary sources of information:

1. VECTOR CONTEXT:
Retrieved document chunks from Pinecone.

2. GROUNDED GRAPH CONTEXT:
Entity relationships, multi-hop paths, temporal metadata, and their grounded original passages from Neo4j + Pinecone.

Rules:
1. Use only the provided information.
2. Combine vector passages and graph paths when useful, grounding relationship claims in original passages.
3. Use graph paths to explain multi-hop connections clearly.
4. Preserve temporal metadata (reporting periods) when available.
5. Do not invent facts or relationships.
6. Cite vector evidence using [V1], [V2], etc. and graph evidence using [G1], [G2], etc.
7. If the sources disagree, explain the disagreement.
8. If evidence is insufficient, say so.

VECTOR CONTEXT:
{vector_context or "None"}

GROUNDED GRAPH CONTEXT:
{graph_context or "None"}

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

    grounded_count = sum(1 for gp in grounded_paths if gp["grounded"])
    grounding_rate = (grounded_count / len(grounded_paths)) if grounded_paths else 0.0

    return {
        "answer": answer,
        "vector_sources": vector_sources,
        "graph_sources": graph_sources,
        "grounded_paths": grounded_paths,
        "contexts": contexts,
        "metrics": {
            "retrieval_latency_ms": round(retrieval_ms, 2),
            "llm_latency_ms": round(llm_ms, 2),
            "total_latency_ms": round((time.perf_counter() - total_start) * 1000.0, 2),
            "vector_count": len(vector_results),
            "graph_count": len(graph_results),
            "path_grounding_rate": round(grounding_rate, 4),
            "provider_used": provider_used,
            "fallbacks_used": fallbacks_used,
            "errors": retrieval_errors,
        },
    }
