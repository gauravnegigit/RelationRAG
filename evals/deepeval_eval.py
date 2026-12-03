"""
DeepEval-based evaluation suite for Vector RAG, GraphRAG, and RelationRAG.
Measures:
- Answer correctness (GEval + AnswerRelevancyMetric)
- Evidence coverage (FaithfulnessMetric + deterministic citation & claim coverage)
- Retrieval quality (ContextualRelevancyMetric + retrieved count / grounding rate)
- Graph construction effort & Query latency
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
try:
    from deepeval.test_case import SingleTurnParams as EvalParam
except ImportError:
    from deepeval.test_case import LLMTestCaseParams as EvalParam

from llm.resilient_llm import (
    AllLLMsFailedError,
    ResilientLLM,
    extract_json_payload,
    get_eval_llm,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GOLDEN_DATASET_PATH = PROJECT_ROOT / "data" / "golden_dataset.json"

BENCHMARK_QUESTIONS: List[Dict[str, Any]] = [
    {
        "id": "Q1",
        "category": "direct_lookup",
        "question": "What are the major challenges affecting electric vehicle adoption in India?",
        "expected_output": (
            "Major challenges include high upfront vehicle costs, limited public charging "
            "infrastructure, range anxiety, battery supply chain dependence, and grid/DISCOM readiness."
        ),
        "expected_keywords": ["charging", "cost", "battery", "infrastructure", "range"],
    },
    {
        "id": "Q2",
        "category": "entity_linking",
        "question": (
            "Which charging operators are associated with charging infrastructure in UP, "
            "and which stakeholders are involved?"
        ),
        "expected_output": (
            "Charging infrastructure in Uttar Pradesh involves oil marketing companies (OMCs) "
            "such as IOCL, BPCL, and HPCL, public sector entities like EESL/NTPC, private CPOs, "
            "and state agencies/DISCOMs."
        ),
        "expected_keywords": ["Uttar Pradesh", "charging", "OMC", "stakeholder"],
    },
    {
        "id": "Q3",
        "category": "multi_hop",
        "question": (
            "How are government EV policies, vehicle registration trends, and charging "
            "infrastructure connected in Uttar Pradesh?"
        ),
        "expected_output": (
            "Central schemes like FAME-II and PM E-DRIVE alongside state EV policies incentivize "
            "EV adoption and fund charging stations, which co-occur with rising VAHAN EV registrations "
            "in Uttar Pradesh (note: co-occurrence is descriptive, not causal)."
        ),
        "expected_keywords": ["FAME", "PM E-DRIVE", "Uttar Pradesh", "registration", "charging"],
    },
    {
        "id": "Q4",
        "category": "entity_linking",
        "question": "What role does MHI play in FAME-II and PM E-DRIVE charging infrastructure?",
        "expected_output": (
            "The Ministry of Heavy Industries (MHI) administers FAME-II and PM E-DRIVE, "
            "reporting 9,097 FAME-II charging station installations and a Rs 2,000 crore "
            "PM E-DRIVE allocation for charging infrastructure."
        ),
        "expected_keywords": ["Ministry of Heavy Industries", "FAME-II", "PM E-DRIVE", "2,000"],
    },
]


def normalize_golden_item(item: Dict[str, Any], index: int = 1) -> Dict[str, Any]:
    """Normalize user/ChatGPT-created golden dataset entries into a consistent schema."""
    question = (
        item.get("question")
        or item.get("input")
        or item.get("query")
        or ""
    ).strip()
    expected_output = (
        item.get("expected_output")
        or item.get("expected_answer")
        or item.get("ground_truth")
        or item.get("answer")
    )
    expected_context = item.get("expected_context") or item.get("context")
    if isinstance(expected_context, str):
        expected_context = [expected_context]

    return {
        "id": str(item.get("id") or f"Q{index}"),
        "category": str(item.get("category") or item.get("type") or "general").strip().lower(),
        "question": question,
        "expected_output": expected_output.strip() if isinstance(expected_output, str) else expected_output,
        "expected_context": expected_context,
        "expected_keywords": item.get("expected_keywords") or [],
    }


def load_golden_dataset(
    path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """
    Load a user-supplied golden dataset JSON file (e.g. generated via ChatGPT).
    Supports a JSON list of objects or {"items": [...]} / {"questions": [...]}.
    Falls back to BENCHMARK_QUESTIONS if the file does not exist.
    """
    target = Path(path) if path else DEFAULT_GOLDEN_DATASET_PATH
    if not target.exists():
        return list(BENCHMARK_QUESTIONS)

    raw = json.loads(target.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("items") or raw.get("questions") or raw.get("data") or []
    if not isinstance(raw, list):
        raise ValueError(f"Golden dataset at {target} must be a JSON list of question objects.")

    items = [
        normalize_golden_item(entry, idx)
        for idx, entry in enumerate(raw, start=1)
        if isinstance(entry, dict)
    ]
    return [it for it in items if it["question"]]


class ResilientDeepEvalLLM(DeepEvalBaseLLM):
    """
    DeepEval custom LLM judge backed by ResilientLLM (Gemini + Groq fallback chain).
    Handles rate limits, resource exhaustion, and JSON schema outputs cleanly.
    """

    def __init__(self, resilient_llm: Optional[ResilientLLM] = None):
        self._llm = resilient_llm or get_eval_llm()
        self._last_model = "resilient-llm"

    def load_model(self):
        return self._llm

    def generate(self, prompt: str, schema: Any = None) -> Any:
        if schema is not None:
            schema_hint = ""
            if hasattr(schema, "model_json_schema"):
                schema_hint = json.dumps(schema.model_json_schema())
            full_prompt = (
                f"{prompt}\n\n"
                f"Return ONLY valid JSON matching this schema:\n{schema_hint}"
            )
            result = self._llm.invoke_with_metadata(full_prompt)
            self._last_model = f"{result.provider}:{result.model}"
            parsed = extract_json_payload(result.content, default={})
            if hasattr(schema, "model_validate"):
                return schema.model_validate(parsed)
            return parsed

        result = self._llm.invoke_with_metadata(prompt)
        self._last_model = f"{result.provider}:{result.model}"
        return result.content

    async def a_generate(self, prompt: str, schema: Any = None) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.generate, prompt, schema)

    def get_model_name(self) -> str:
        return self._last_model


def compute_evidence_coverage(
    answer: str,
    contexts: List[str],
    sources: List[Dict[str, Any]],
    expected_keywords: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Deterministic evidence coverage metrics:
    - citation_count: number of [S#], [V#], [G#] citations in the answer
    - sentence_citation_ratio: fraction of non-trivial sentences with a citation
    - source_utilization_ratio: fraction of retrieved sources cited in the answer
    - keyword_coverage: fraction of expected keywords present in answer + contexts
    """
    if not answer or not answer.strip():
        return {
            "citation_count": 0,
            "sentence_citation_ratio": 0.0,
            "source_utilization_ratio": 0.0,
            "keyword_coverage": 0.0,
        }

    citations = re.findall(r"\[(?:S|V|G)\d+\]", answer)
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", answer.strip())
        if len(s.strip()) > 15
    ]
    cited_sentences = sum(1 for s in sentences if re.search(r"\[(?:S|V|G)\d+\]", s))
    sentence_ratio = (cited_sentences / len(sentences)) if sentences else 0.0

    source_ids = {s.get("id") for s in sources if s.get("id")}
    cited_ids = {c.strip("[]") for c in citations}
    used_sources = len(source_ids & cited_ids)
    source_util = (used_sources / len(source_ids)) if source_ids else 0.0

    kw_coverage = None
    if expected_keywords:
        combined = (answer + " " + " ".join(contexts)).lower()
        hits = sum(1 for kw in expected_keywords if kw.lower() in combined)
        kw_coverage = round(hits / len(expected_keywords), 4)

    return {
        "citation_count": len(citations),
        "sentence_citation_ratio": round(sentence_ratio, 4),
        "source_utilization_ratio": round(source_util, 4),
        "keyword_coverage": kw_coverage,
    }


def _safe_measure(metric: Any, test_case: LLMTestCase) -> Dict[str, Any]:
    try:
        metric.measure(test_case)
        return {
            "score": round(float(metric.score), 4) if metric.score is not None else None,
            "reason": getattr(metric, "reason", None),
            "success": getattr(metric, "is_successful", lambda: None)(),
            "error": None,
        }
    except AllLLMsFailedError as exc:
        return {"score": None, "reason": None, "success": False, "error": f"LLM fallback exhausted: {exc}"}
    except Exception as exc:
        return {"score": None, "reason": None, "success": False, "error": str(exc)}


def evaluate_rag_response(
    question: str,
    answer: str,
    contexts: List[str],
    sources: List[Dict[str, Any]],
    expected_output: Optional[str] = None,
    expected_keywords: Optional[List[str]] = None,
    use_deepeval: bool = True,
    judge_llm: Optional[ResilientDeepEvalLLM] = None,
) -> Dict[str, Any]:
    """
    Evaluate a single RAG response using deterministic evidence coverage
    and DeepEval LLM metrics (Correctness GEval, AnswerRelevancy, Faithfulness, ContextualRelevancy).
    """
    evidence_cov = compute_evidence_coverage(
        answer=answer,
        contexts=contexts,
        sources=sources,
        expected_keywords=expected_keywords,
    )

    deepeval_scores: Dict[str, Any] = {}
    if use_deepeval and answer and contexts:
        judge = judge_llm or ResilientDeepEvalLLM()
        test_case = LLMTestCase(
            input=question,
            actual_output=answer,
            expected_output=expected_output,
            retrieval_context=contexts,
        )

        # 1. Answer Relevancy (always)
        relevancy = AnswerRelevancyMetric(
            threshold=0.5, model=judge, include_reason=True, async_mode=False
        )
        deepeval_scores["answer_relevancy"] = _safe_measure(relevancy, test_case)

        # 2. Evidence Coverage / Grounding via Faithfulness
        faithfulness = FaithfulnessMetric(
            threshold=0.5, model=judge, include_reason=True, async_mode=False
        )
        deepeval_scores["faithfulness"] = _safe_measure(faithfulness, test_case)

        # 3. Retrieval Quality via Contextual Relevancy
        ctx_relevancy = ContextualRelevancyMetric(
            threshold=0.5, model=judge, include_reason=True, async_mode=False
        )
        deepeval_scores["contextual_relevancy"] = _safe_measure(ctx_relevancy, test_case)

        # 4. Answer Correctness via GEval (when expected_output is provided)
        if expected_output:
            correctness = GEval(
                name="Answer Correctness",
                criteria=(
                    "Determine whether the actual output is factually correct and complete "
                    "compared to the expected output, without contradicting the expected facts."
                ),
                evaluation_params=[
                    EvalParam.INPUT,
                    EvalParam.ACTUAL_OUTPUT,
                    EvalParam.EXPECTED_OUTPUT,
                ],
                threshold=0.5,
                model=judge,
                async_mode=False,
            )
            deepeval_scores["answer_correctness"] = _safe_measure(correctness, test_case)

    return {
        "evidence_coverage": evidence_cov,
        "deepeval": deepeval_scores,
    }
