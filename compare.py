"""
Compare Vector RAG, GraphRAG, and RelationRAG against a user-supplied golden dataset
(e.g. data/golden_dataset.json) using DeepEval and system metrics.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from evals.deepeval_eval import (
    DEFAULT_GOLDEN_DATASET_PATH,
    ResilientDeepEvalLLM,
    evaluate_rag_response,
    load_golden_dataset,
)
from graph_rag.graph_builder import load_graph_construction_metrics
from graph_rag.rag import graph_rag
from relation_rag.rag import relation_rag
from vector_rag.rag import vector_rag
from vector_rag.retriever import verify_embeddings

PROJECT_ROOT = Path(__file__).resolve().parent
REPORT_PATH = PROJECT_ROOT / "data" / "cache" / "comparison_report.json"
SYSTEM_NAMES = ("Vector RAG", "GraphRAG", "RelationRAG")


def _new_bucket() -> Dict[str, List[float]]:
    return {
        "latency_ms": [],
        "citation_ratio": [],
        "keyword_coverage": [],
        "path_grounding_rate": [],
        "relevancy": [],
        "faithfulness": [],
        "ctx_relevancy": [],
        "correctness": [],
    }


def _avg(vals: List[float]) -> Optional[float]:
    return round(sum(vals) / len(vals), 4) if vals else None


def load_comparison_report(path: Path = REPORT_PATH) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def run_comparison(
    questions: Optional[List[Dict[str, Any]]] = None,
    golden_file: Optional[Union[str, Path]] = None,
    use_deepeval: bool = True,
    reporting_period: Optional[str] = None,
) -> Dict[str, Any]:
    # Fail fast if Gemini embeddings are not working
    verify_embeddings()

    items = questions if questions is not None else load_golden_dataset(golden_file)
    judge = ResilientDeepEvalLLM() if use_deepeval else None

    results: List[Dict[str, Any]] = []
    summary_by_system = {name: _new_bucket() for name in SYSTEM_NAMES}
    summary_by_category: Dict[str, Dict[str, Dict[str, List[float]]]] = {}

    for q in items:
        question_text = q["question"]
        category = q.get("category", "general")
        expected_output = q.get("expected_output")
        expected_keywords = q.get("expected_keywords")

        if category not in summary_by_category:
            summary_by_category[category] = {name: _new_bucket() for name in SYSTEM_NAMES}

        runners = [
            ("Vector RAG", lambda txt: vector_rag(txt)),
            ("GraphRAG", lambda txt: graph_rag(txt, reporting_period=reporting_period)),
            ("RelationRAG", lambda txt: relation_rag(txt, reporting_period=reporting_period)),
        ]

        per_question: Dict[str, Any] = {
            "id": q.get("id", ""),
            "category": category,
            "question": question_text,
            "expected_output": expected_output,
            "systems": {},
        }

        for sys_name, fn in runners:
            out = fn(question_text)
            sources = (
                out.get("sources")
                if "sources" in out
                else (out.get("vector_sources", []) + out.get("graph_sources", []))
            )
            contexts = out.get("contexts", [])
            eval_res = evaluate_rag_response(
                question=question_text,
                answer=out.get("answer", ""),
                contexts=contexts,
                sources=sources,
                expected_output=expected_output,
                expected_keywords=expected_keywords,
                use_deepeval=use_deepeval,
                judge_llm=judge,
            )

            metrics = out.get("metrics", {})
            per_question["systems"][sys_name] = {
                "answer": out.get("answer", ""),
                "metrics": metrics,
                "evaluation": eval_res,
                "grounded_paths_count": len(out.get("grounded_paths", [])),
            }

            for bucket in (
                summary_by_system[sys_name],
                summary_by_category[category][sys_name],
            ):
                if metrics.get("total_latency_ms") is not None:
                    bucket["latency_ms"].append(metrics["total_latency_ms"])
                if metrics.get("path_grounding_rate") is not None:
                    bucket["path_grounding_rate"].append(metrics["path_grounding_rate"])

                cov = eval_res.get("evidence_coverage", {})
                if cov.get("sentence_citation_ratio") is not None:
                    bucket["citation_ratio"].append(cov["sentence_citation_ratio"])
                if cov.get("keyword_coverage") is not None:
                    bucket["keyword_coverage"].append(cov["keyword_coverage"])

                de = eval_res.get("deepeval", {})
                for de_key, bucket_key in [
                    ("answer_relevancy", "relevancy"),
                    ("faithfulness", "faithfulness"),
                    ("contextual_relevancy", "ctx_relevancy"),
                    ("answer_correctness", "correctness"),
                ]:
                    score = (de.get(de_key) or {}).get("score")
                    if score is not None:
                        bucket[bucket_key].append(score)

        results.append(per_question)

    aggregate = {
        sys_name: {k: _avg(v) for k, v in bucket.items()}
        for sys_name, bucket in summary_by_system.items()
    }
    aggregate_by_category = {
        cat: {
            sys_name: {k: _avg(v) for k, v in bucket.items()}
            for sys_name, bucket in cat_systems.items()
        }
        for cat, cat_systems in summary_by_category.items()
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "golden_dataset": str(golden_file or DEFAULT_GOLDEN_DATASET_PATH),
        "question_count": len(items),
        "graph_construction_effort": load_graph_construction_metrics(),
        "aggregate_summary": aggregate,
        "aggregate_by_category": aggregate_by_category,
        "results": results,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _print_report(report: Dict[str, Any]) -> None:
    print("\n================ RAG COMPARISON SUMMARY ================")
    for sys_name, stats in report.get("aggregate_summary", {}).items():
        print(
            f"{sys_name:12s} | "
            f"Latency(ms): {stats.get('latency_ms')} | "
            f"CitationRatio: {stats.get('citation_ratio')} | "
            f"Correctness: {stats.get('correctness')} | "
            f"Faithfulness: {stats.get('faithfulness')} | "
            f"CtxRelevancy: {stats.get('ctx_relevancy')}"
        )

    effort = report.get("graph_construction_effort")
    if effort:
        print("\n---------------- GRAPH CONSTRUCTION EFFORT ----------------")
        print(json.dumps(effort, indent=2))
    print(f"\nFull report saved to: {REPORT_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Vector RAG, GraphRAG, and RelationRAG.")
    parser.add_argument(
        "--golden-file",
        type=str,
        default=str(DEFAULT_GOLDEN_DATASET_PATH),
        help="Path to golden dataset JSON file.",
    )
    parser.add_argument("--question", type=str, default=None, help="Single question to evaluate.")
    parser.add_argument(
        "--category",
        type=str,
        default="multi_hop",
        choices=["direct_lookup", "entity_linking", "multi_hop"],
        help="Category for --question.",
    )
    parser.add_argument(
        "--no-deepeval",
        action="store_true",
        help="Skip DeepEval LLM-as-judge metrics (run deterministic + latency metrics only).",
    )
    parser.add_argument(
        "--period",
        type=str,
        default=None,
        help="Optional reporting period filter for GraphRAG / RelationRAG.",
    )
    args = parser.parse_args()

    questions = None
    if args.question:
        questions = [{"id": "CUSTOM", "category": args.category, "question": args.question}]

    report = run_comparison(
        questions=questions,
        golden_file=args.golden_file,
        use_deepeval=not args.no_deepeval,
        reporting_period=args.period,
    )
    _print_report(report)


if __name__ == "__main__":
    main()
