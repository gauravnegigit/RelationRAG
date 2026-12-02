"""Standalone Vector RAG baseline."""
import argparse
import json
from retriever import PineconeRetriever
from llm_utils import generate_grounded_answer

def ask_vector(question: str, k: int = 5):
    retriever = PineconeRetriever()
    hits = retriever.retrieve(question, k=k)
    evidence = [{
        "text": h["text"],
        "metadata": h["metadata"],
        "source_file": h["source_file"],
        "page_number": h["page_number"],
        "chunk_id": h["chunk_id"],
        "score": h["score"],
    } for h in hits]
    answer = generate_grounded_answer(question, evidence)
    citations = [{
        "source": h["source_file"],
        "page": h["page_number"],
        "chunk_id": h["chunk_id"],
        "score": h["score"],
    } for h in hits]
    return {"mode": "vector", "answer": answer, "citations": citations}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("What methodological changes were introduced in the India Electric Mobility Index (IEMI) 2025 compared with IEMI 2024, and why were States and Union Territories divided into separate peer groups?")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(ask_vector(args.question, args.top_k), indent=2, ensure_ascii=False, default=str))
