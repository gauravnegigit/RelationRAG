import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import BaseModel

from compare import run_comparison
from evals.deepeval_eval import (
    ResilientDeepEvalLLM,
    compute_evidence_coverage,
    evaluate_rag_response,
    load_golden_dataset,
)
from graph_rag.entity_resolution import (
    EntityResolver,
    extract_parenthetical_aliases,
)
from llm.resilient_llm import (
    AllLLMsFailedError,
    ProviderSpec,
    ResilientLLM,
    extract_json_payload,
)
from relation_rag.rag import _ground_graph_paths_with_passages


# ------------------------------------------------------------------
# 1. RESILIENT LLM TESTS
# ------------------------------------------------------------------


class _FakeClient:
    def __init__(self, handler):
        self._handler = handler

    def invoke(self, prompt: str):
        return self._handler(prompt)


def test_resource_exhaustion_immediate_fallback_and_cooldown():
    calls = []

    def factory(spec: ProviderSpec):
        def _invoke(prompt: str):
            calls.append(spec.key)
            if spec.provider == "groq":
                raise RuntimeError("RESOURCE_EXHAUSTED: daily quota exceeded")
            return SimpleNamespace(content="Fallback Gemini answer")

        return _FakeClient(_invoke)

    router = ResilientLLM(
        chain=[
            ProviderSpec("groq", "model-a"),
            ProviderSpec("gemini", "model-b"),
        ],
        max_retries_per_model=2,
        base_delay=0.01,
        exhausted_cooldown=120.0,
        client_factory=factory,
    )

    res1 = router.invoke_with_metadata("Hello")
    assert res1.content == "Fallback Gemini answer"
    assert res1.provider == "gemini"
    assert res1.fallbacks_used == 1
    # Groq should NOT have been retried on resource exhaustion
    assert calls == ["groq:model-a", "gemini:model-b"]

    # Second call should skip cooled-down groq and go straight to gemini
    calls.clear()
    res2 = router.invoke_with_metadata("Hello again")
    assert res2.provider == "gemini"
    assert calls == ["gemini:model-b"]


def test_rate_limit_retries_then_falls_back():
    attempts = {"groq": 0}

    def factory(spec: ProviderSpec):
        def _invoke(prompt: str):
            if spec.provider == "groq":
                attempts["groq"] += 1
                raise RuntimeError("429 rate limit exceeded. retry in 0.01s")
            return SimpleNamespace(content="Recovered via fallback")

        return _FakeClient(_invoke)

    router = ResilientLLM(
        chain=[
            ProviderSpec("groq", "primary"),
            ProviderSpec("gemini", "backup"),
        ],
        max_retries_per_model=1,
        base_delay=0.01,
        client_factory=factory,
    )

    result = router.invoke("Test rate limit")
    assert result == "Recovered via fallback"
    assert attempts["groq"] == 2  # 1 initial + 1 retry before fallback
    assert router.stats.retries == 1
    assert router.stats.fallbacks == 1


def test_all_llms_failed_raises():
    def factory(spec: ProviderSpec):
        def _invoke(prompt: str):
            raise RuntimeError("401 Unauthorized")

        return _FakeClient(_invoke)

    router = ResilientLLM(
        chain=[ProviderSpec("groq", "a"), ProviderSpec("gemini", "b")],
        client_factory=factory,
    )
    with pytest.raises(AllLLMsFailedError):
        router.invoke("test")


def test_extract_json_payload_edge_cases():
    fenced = "Here is the output:\n```json\n{\"entities\": [{\"name\": \"UP\",}],}\n```"
    parsed = extract_json_payload(fenced)
    assert parsed == {"entities": [{"name": "UP"}]}

    assert extract_json_payload("not json at all", default={"empty": True}) == {"empty": True}


# ------------------------------------------------------------------
# 2. ENTITY RESOLUTION TESTS
# ------------------------------------------------------------------


def test_entity_resolution_aliases_abbreviations_and_review_flags():
    resolver = EntityResolver(auto_merge_threshold=0.90, review_threshold=0.65)

    r_up = resolver.resolve("UP", "State")
    assert r_up.canonical_name == "Uttar Pradesh"
    assert r_up.match_method == "alias_dict"
    assert r_up.needs_review is False

    r_mhi = resolver.resolve("MHI", "Ministry")
    assert r_mhi.canonical_name == "Ministry of Heavy Industries"
    assert r_mhi.confidence >= 0.9

    # Context-discovered parenthetical abbreviation
    ctx = extract_parenthetical_aliases(
        "The Bureau of Indian Standards (BIS) published charging safety norms."
    )
    r_bis = resolver.resolve("BIS", "Organization", context_aliases=ctx)
    assert r_bis.canonical_name == "Bureau of Indian Standards"
    assert r_bis.match_method == "abbreviation_context"

    # Register canonical then test uncertain fuzzy match
    resolver.register_entity("Tata Power Charging", "Organization")
    r_uncertain = resolver.resolve("Tata Power EZ Charge", "Organization")
    assert r_uncertain.needs_review is True
    assert r_uncertain.confidence < 0.90
    assert r_uncertain.review_reason is not None
    assert len(r_uncertain.candidate_matches) >= 1

    # Query term scanning catches abbreviations without LLM
    q_terms = resolver.resolve_query_terms("Which CPOs operate in UP under MHI?")
    names = {t.canonical_name for t in q_terms}
    assert "Uttar Pradesh" in names
    assert "Ministry of Heavy Industries" in names
    assert "Charge Point Operator" in names


# ------------------------------------------------------------------
# 3. HYBRID GRAPH + VECTOR GROUNDING TESTS
# ------------------------------------------------------------------


def test_ground_graph_paths_with_passages():
    graph_results = [
        {
            "start_entity": "Ministry of Heavy Industries",
            "relation_type": "FUNDS",
            "end_entity": "FAME-II",
            "evidence": "MHI funded 9,097 charging stations under FAME-II.",
            "source_file": "India_EV_GraphRAG_Corpus_Notes.md",
            "page_number": None,
            "chunk_id": "chunk-1",
            "chunk_content": "PIB reports 9,097 FAME-II installations under Ministry of Heavy Industries.",
            "reporting_period": "2025-12-16",
            "reported_at": "2025-12-16",
            "path_str": "Ministry of Heavy Industries -[FUNDS]-> FAME-II",
            "path_hops": 1,
        }
    ]
    vector_results = [
        {
            "chunk_id": "chunk-1",
            "source_file": "India_EV_GraphRAG_Corpus_Notes.md",
            "page_number": None,
            "content": "PIB reports 9,097 FAME-II installations under Ministry of Heavy Industries.",
            "score": 0.91,
        }
    ]

    grounded = _ground_graph_paths_with_passages(
        graph_results, vector_results, enable_targeted_vector_lookup=False
    )
    assert len(grounded) == 1
    assert grounded[0]["grounded"] is True
    assert grounded[0]["reporting_period"] == "2025-12-16"
    assert grounded[0]["grounded_passages"][0]["grounding_method"] == "graph_chunk_link"


# ------------------------------------------------------------------
# 4. DEEPEVAL & COMPARISON SUITE TESTS
# ------------------------------------------------------------------


class _DummySchema(BaseModel):
    verdict: str = "yes"
    score: float = 1.0


def test_deepeval_adapter_and_evidence_coverage():
    def factory(spec: ProviderSpec):
        def _invoke(prompt: str):
            # Return valid JSON for DeepEval structured metric calls
            if "schema" in prompt.lower() or "json" in prompt.lower():
                return SimpleNamespace(
                    content=json.dumps(
                        {
                            "statements": ["FAME-II funded 9,097 charging stations."],
                            "verdicts": [{"verdict": "yes", "reason": "Supported"}],
                            "truths": ["FAME-II funded 9,097 charging stations."],
                            "claims": ["FAME-II funded 9,097 charging stations."],
                            "relevant_statements": ["FAME-II funded 9,097 charging stations."],
                            "score": 9,
                            "reason": "Accurate and grounded.",
                        }
                    )
                )
            return SimpleNamespace(content="Plain text evaluation")

        return _FakeClient(_invoke)

    router = ResilientLLM(chain=[ProviderSpec("gemini", "eval-mock")], client_factory=factory)
    judge = ResilientDeepEvalLLM(resilient_llm=router)
    assert judge.generate("Return JSON", schema=_DummySchema).verdict == "yes"

    cov = compute_evidence_coverage(
        answer="FAME-II funded 9,097 charging stations [G1]. MHI oversees the scheme [V1].",
        contexts=["MHI funded 9,097 charging stations under FAME-II."],
        sources=[{"id": "G1"}, {"id": "V1"}],
        expected_keywords=["FAME-II", "MHI", "9,097"],
    )
    assert cov["citation_count"] == 2
    assert cov["sentence_citation_ratio"] == 1.0
    assert cov["source_utilization_ratio"] == 1.0
    assert cov["keyword_coverage"] == 1.0

    # Verify evaluate_rag_response runs with DeepEval metrics cleanly
    eval_out = evaluate_rag_response(
        question="What did MHI fund under FAME-II?",
        answer="FAME-II funded 9,097 charging stations [G1].",
        contexts=["MHI funded 9,097 charging stations under FAME-II."],
        sources=[{"id": "G1"}],
        expected_output="MHI funded 9,097 charging stations under FAME-II.",
        expected_keywords=["FAME-II", "9,097"],
        use_deepeval=True,
        judge_llm=judge,
    )
    assert "deepeval" in eval_out
    assert "answer_relevancy" in eval_out["deepeval"]
    assert "faithfulness" in eval_out["deepeval"]
    assert "contextual_relevancy" in eval_out["deepeval"]
    assert "answer_correctness" in eval_out["deepeval"]


def test_compare_runner_aggregates_without_network():
    fake_vec = lambda q: {
        "answer": "Vector answer [S1].",
        "sources": [{"id": "S1", "source_file": "doc.pdf"}],
        "contexts": ["Vector context"],
        "metrics": {"total_latency_ms": 12.0, "retrieval_latency_ms": 5.0, "llm_latency_ms": 7.0},
    }
    fake_graph = lambda q, reporting_period=None: {
        "answer": "Graph answer [G1].",
        "sources": [{"id": "G1", "source_file": "doc.pdf"}],
        "contexts": ["Graph context"],
        "metrics": {"total_latency_ms": 18.0, "retrieval_latency_ms": 8.0, "llm_latency_ms": 10.0},
    }
    fake_rel = lambda q, reporting_period=None: {
        "answer": "Combined answer [V1] [G1].",
        "vector_sources": [{"id": "V1", "source_file": "doc.pdf"}],
        "graph_sources": [{"id": "G1", "source_file": "doc.pdf"}],
        "grounded_paths": [{"id": "G1", "grounded": True}],
        "contexts": ["Vector context", "Graph context"],
        "metrics": {"total_latency_ms": 22.0, "retrieval_latency_ms": 10.0, "llm_latency_ms": 12.0},
    }

    with (
        patch("compare.verify_embeddings", return_value=1536),
        patch("compare.vector_rag", side_effect=fake_vec),
        patch("compare.graph_rag", side_effect=fake_graph),
        patch("compare.relation_rag", side_effect=fake_rel),
    ):
        report = run_comparison(
            questions=[{"id": "T1", "category": "multi_hop", "question": "Test question?"}],
            use_deepeval=False,
        )

    assert "aggregate_summary" in report
    assert "aggregate_by_category" in report
    assert "multi_hop" in report["aggregate_by_category"]
    assert report["aggregate_summary"]["Vector RAG"]["latency_ms"] == 12.0
    assert report["aggregate_summary"]["GraphRAG"]["latency_ms"] == 18.0
    assert report["aggregate_summary"]["RelationRAG"]["latency_ms"] == 22.0
    assert report["results"][0]["systems"]["RelationRAG"]["grounded_paths_count"] == 1


def test_compare_raises_when_embeddings_fail():
    with patch("compare.verify_embeddings", side_effect=RuntimeError("Gemini embeddings are not working: 401")):
        with pytest.raises(RuntimeError, match="Gemini embeddings are not working"):
            run_comparison(
                questions=[{"id": "T1", "category": "direct_lookup", "question": "Test?"}],
                use_deepeval=False,
            )


def test_load_golden_dataset_normalizes_chatgpt_keys(tmp_path):
    golden_path = tmp_path / "chatgpt_golden.json"
    golden_path.write_text(
        json.dumps(
            [
                {
                    "input": "What is PM E-DRIVE?",
                    "expected_answer": "A scheme supporting EV charging infrastructure.",
                    "type": "direct_lookup",
                }
            ]
        ),
        encoding="utf-8",
    )
    items = load_golden_dataset(golden_path)
    assert len(items) == 1
    assert items[0]["question"] == "What is PM E-DRIVE?"
    assert items[0]["expected_output"] == "A scheme supporting EV charging infrastructure."
    assert items[0]["category"] == "direct_lookup"
