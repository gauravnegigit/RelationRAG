import json
import streamlit as st
from pathlib import Path
from vector_rag.rag import vector_rag
from graph_rag.rag import graph_rag
from graph_rag.graph_retriever import (
    get_flagged_entities_for_review,
    inspect_relationships_by_period,
)
from graph_rag.graph_builder import (
    CORPUS_DIR,
    load_graph_construction_metrics,
    process_document,
)
from ingest.ingest_pinecone import calculate_file_hash, ingest_document
from relation_rag.rag import relation_rag
from evals.deepeval_eval import DEFAULT_GOLDEN_DATASET_PATH, load_golden_dataset
from compare import load_comparison_report, run_comparison

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="RelationRAG",
    page_icon="🔗",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = CORPUS_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

if "show_eval" not in st.session_state:
    st.session_state.show_eval = False

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.title("🔗 RelationRAG")
st.sidebar.markdown("### Select Retrieval Method")

rag_mode = st.sidebar.radio(
    "Choose RAG",
    ["Vector RAG", "GraphRAG", "RelationRAG"],
)

reporting_period_filter = st.sidebar.text_input(
    "Reporting Period Filter (optional)",
    placeholder="e.g. 2024-25 or 2025",
    help="Filter GraphRAG / RelationRAG relationships by reporting period.",
).strip() or None

st.sidebar.divider()
eval_btn_label = "🔽 Hide Eval Section" if st.session_state.show_eval else "📊 Open Eval Section"
if st.sidebar.button(eval_btn_label, use_container_width=True):
    st.session_state.show_eval = not st.session_state.show_eval
    st.rerun()

st.sidebar.divider()
st.sidebar.markdown("### Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload your documents",
    type=["pdf", "docx", "txt", "md"],
    accept_multiple_files=True,
)

if uploaded_files:
    st.sidebar.caption(f"{len(uploaded_files)} document(s) selected")

    if st.sidebar.button("Ingest Documents", use_container_width=True):
        success_count = 0
        progress = st.sidebar.progress(0)
        status = st.sidebar.empty()

        for i, uploaded_file in enumerate(uploaded_files):
            try:
                status.write(f"Processing {uploaded_file.name}...")
                file_path = UPLOAD_DIR / uploaded_file.name
                file_path.write_bytes(uploaded_file.getvalue())
                relative_path = file_path.relative_to(CORPUS_DIR).as_posix()

                if rag_mode in ["Vector RAG", "RelationRAG"]:
                    file_hash = calculate_file_hash(file_path)
                    ingest_document(
                        file_path=file_path,
                        relative_path=relative_path,
                        file_hash=file_hash,
                    )

                if rag_mode in ["GraphRAG", "RelationRAG"]:
                    process_document(file_path)

                success_count += 1
            except Exception as error:
                st.sidebar.error(f"{uploaded_file.name}: {error}")

            progress.progress((i + 1) / len(uploaded_files))

        status.empty()
        if success_count:
            st.sidebar.success(
                f"{success_count}/{len(uploaded_files)} documents ingested successfully!"
            )
        st.rerun()

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.title("🔗 RelationRAG")
st.caption(
    "Vector Search + Knowledge Graph Retrieval with Entity Resolution, "
    "Passage Grounding, Temporal Metadata, and Golden Dataset Evaluation."
)


def _render_eval_section() -> None:
    """Rendered only when the user clicks to open the Eval section."""
    st.subheader("📊 Evaluation & Comparison Results (Golden Dataset + DeepEval)")

    # Single-question quick comparison
    with st.expander("🔍 Ask & Compare a Single Question on Your Corpus", expanded=False):
        q_col1, q_col2 = st.columns([3, 1])
        with q_col1:
            custom_question = st.text_input(
                "Ask a question based on your corpus",
                placeholder="e.g. Which charging operators are active in Uttar Pradesh?",
                key="eval_custom_q",
            )
            custom_expected = st.text_input(
                "Expected answer (optional — enables DeepEval Answer Correctness)",
                placeholder="Optional ground-truth answer...",
                key="eval_custom_expected",
            )
        with q_col2:
            custom_category = st.selectbox(
                "Question Type",
                ["direct_lookup", "entity_linking", "multi_hop"],
                key="eval_custom_cat",
            )
            compare_one_clicked = st.button(
                "▶ Compare Question",
                use_container_width=True,
                key="eval_compare_one",
            )

    col_up, col_opt = st.columns([2, 1])
    with col_up:
        golden_upload = st.file_uploader(
            "Upload ChatGPT Golden Dataset JSON (optional — defaults to data/golden_dataset.json)",
            type=["json"],
            key="golden_upload",
        )
        if golden_upload is not None:
            DEFAULT_GOLDEN_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
            DEFAULT_GOLDEN_DATASET_PATH.write_bytes(golden_upload.getvalue())
            st.success(f"Saved uploaded golden dataset to {DEFAULT_GOLDEN_DATASET_PATH.name}")

    try:
        golden_items = load_golden_dataset(DEFAULT_GOLDEN_DATASET_PATH)
        st.caption(
            f"Loaded **{len(golden_items)}** golden questions from `{DEFAULT_GOLDEN_DATASET_PATH.name}`."
        )
    except Exception as exc:
        st.error(f"Invalid golden dataset: {exc}")
        golden_items = []

    with col_opt:
        use_de = st.checkbox("Run DeepEval LLM Metrics", value=True, key="eval_use_de")
        run_clicked = st.button("▶ Run Golden Dataset Eval", type="primary", use_container_width=True)

    if compare_one_clicked:
        if not custom_question.strip():
            st.warning("Please enter a question to compare.")
        else:
            try:
                with st.spinner("Comparing Vector RAG, GraphRAG, and RelationRAG on your question..."):
                    single_item = [
                        {
                            "id": "CUSTOM",
                            "category": custom_category,
                            "question": custom_question.strip(),
                            "expected_output": custom_expected.strip() or None,
                        }
                    ]
                    report = run_comparison(
                        questions=single_item,
                        use_deepeval=use_de,
                        reporting_period=reporting_period_filter,
                    )
                st.session_state.latest_eval_report = report
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")
                return
    elif run_clicked and golden_items:
        try:
            with st.spinner("Evaluating Vector RAG, GraphRAG, and RelationRAG against golden dataset..."):
                report = run_comparison(
                    questions=golden_items,
                    golden_file=DEFAULT_GOLDEN_DATASET_PATH,
                    use_deepeval=use_de,
                    reporting_period=reporting_period_filter,
                )
            st.session_state.latest_eval_report = report
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")
            return
    else:
        report = st.session_state.get("latest_eval_report") or load_comparison_report()

    if not report:
        st.info("No saved evaluation report yet. Click **▶ Run Evaluation** to generate results.")
        return

    st.caption(
        f"Report generated: {report.get('generated_at', 'N/A')} | "
        f"Questions: {report.get('question_count', len(report.get('results', [])))}"
    )

    # 1. Overall System Comparison Table
    st.markdown("#### Overall Comparison: Vector RAG vs GraphRAG vs RelationRAG")
    agg = report.get("aggregate_summary", {})
    if agg:
        rows = []
        for sys_name, stats in agg.items():
            rows.append(
                {
                    "System": sys_name,
                    "Answer Correctness": stats.get("correctness"),
                    "Answer Relevancy": stats.get("relevancy"),
                    "Faithfulness (Evidence)": stats.get("faithfulness"),
                    "Contextual Relevancy": stats.get("ctx_relevancy"),
                    "Citation Ratio": stats.get("citation_ratio"),
                    "Keyword Coverage": stats.get("keyword_coverage"),
                    "Path Grounding Rate": stats.get("path_grounding_rate"),
                    "Avg Latency (ms)": stats.get("latency_ms"),
                }
            )
        st.dataframe(rows, use_container_width=True, hide_index=True)

    # 2. Category Breakdown (direct_lookup, entity_linking, multi_hop)
    by_cat = report.get("aggregate_by_category", {})
    if by_cat:
        st.markdown("#### Breakdown by Question Type (Direct Lookup, Entity Linking, Multi-Hop)")
        cat_rows = []
        for cat, sys_map in by_cat.items():
            for sys_name, stats in sys_map.items():
                cat_rows.append(
                    {
                        "Category": cat,
                        "System": sys_name,
                        "Correctness": stats.get("correctness"),
                        "Faithfulness": stats.get("faithfulness"),
                        "Ctx Relevancy": stats.get("ctx_relevancy"),
                        "Citation Ratio": stats.get("citation_ratio"),
                        "Avg Latency (ms)": stats.get("latency_ms"),
                    }
                )
        st.dataframe(cat_rows, use_container_width=True, hide_index=True)

    # 3. Graph Construction Effort
    effort = report.get("graph_construction_effort") or load_graph_construction_metrics()
    if effort:
        st.markdown("#### Graph Construction Effort")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Documents", effort.get("documents_processed", 0))
        m2.metric("Chunks", effort.get("chunks_processed", 0))
        m3.metric("Entities", effort.get("entities_extracted", 0))
        m4.metric("Relationships", effort.get("relationships_extracted", 0))
        m5.metric("Build Time (s)", effort.get("total_build_time_sec", 0))
        with st.expander("Full Graph Construction Metrics"):
            st.json(effort)

    # 4. Per-Question Detailed Results
    st.markdown("#### Per-Question Evaluation Details")
    for item in report.get("results", []):
        with st.expander(f"[{item.get('category', 'general')}] {item.get('id', '')}: {item.get('question', '')}"):
            if item.get("expected_output"):
                st.markdown(f"**Golden Expected Answer:** {item['expected_output']}")
            for sys_name, sys_data in item.get("systems", {}).items():
                st.markdown(f"##### {sys_name}")
                st.write(sys_data.get("answer", ""))
                st.json(
                    {
                        "latency_and_retrieval": sys_data.get("metrics", {}),
                        "evaluation": sys_data.get("evaluation", {}),
                    }
                )

    st.divider()


if st.session_state.show_eval:
    _render_eval_section()

tab_chat, tab_inspect = st.tabs(["💬 Chat Q&A", "🕒 Temporal & Entity Review"])

# --------------------------------------------------
# TAB 1: CHAT Q&A
# --------------------------------------------------
with tab_chat:
    if rag_mode == "Vector RAG":
        st.info("Vector RAG: Retrieves semantically relevant document chunks using Pinecone.")
    elif rag_mode == "GraphRAG":
        st.info("GraphRAG: Retrieves resolved entities, multi-hop paths, and temporal evidence using Neo4j.")
    else:
        st.info("RelationRAG: Combines Pinecone vector retrieval with Neo4j graph paths grounded in original passages.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("metrics"):
                m = message["metrics"]
                st.caption(
                    f"Latency: {m.get('total_latency_ms', 0):.0f} ms "
                    f"(Retrieval: {m.get('retrieval_latency_ms', 0):.0f} ms, "
                    f"LLM: {m.get('llm_latency_ms', 0):.0f} ms) | "
                    f"Provider: {m.get('provider_used', 'N/A')}"
                )
            if message.get("sources"):
                with st.expander("View Sources & Grounded Paths"):
                    for source in message["sources"]:
                        st.markdown(f"**{source['id']}** — {source.get('source_file', 'Unknown')}")
                        if source.get("page_number") is not None:
                            st.write("Page:", source["page_number"])
                        if source.get("reporting_period"):
                            st.write("Reporting Period:", source["reporting_period"])
                        if source.get("path_str"):
                            st.code(source["path_str"])
                        if source.get("chunk_id"):
                            st.caption(f"Chunk ID: {source['chunk_id']}")
                        st.divider()

    query = st.chat_input("Ask a question about your documents...")

    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Retrieving and generating answer..."):
                    if rag_mode == "Vector RAG":
                        result = vector_rag(query)
                        sources = result.get("sources", [])
                    elif rag_mode == "GraphRAG":
                        result = graph_rag(query, reporting_period=reporting_period_filter)
                        sources = result.get("sources", [])
                    else:
                        result = relation_rag(query, reporting_period=reporting_period_filter)
                        sources = result.get("vector_sources", []) + result.get("graph_sources", [])

                answer = result.get("answer", "No answer generated.")
                metrics = result.get("metrics", {})

                st.markdown(answer)
                if metrics:
                    st.caption(
                        f"Latency: {metrics.get('total_latency_ms', 0):.0f} ms "
                        f"(Retrieval: {metrics.get('retrieval_latency_ms', 0):.0f} ms, "
                        f"LLM: {metrics.get('llm_latency_ms', 0):.0f} ms) | "
                        f"Provider: {metrics.get('provider_used', 'N/A')}"
                    )

                if sources:
                    with st.expander("View Sources & Grounded Paths"):
                        for source in sources:
                            st.markdown(f"**{source['id']}** — {source.get('source_file', 'Unknown')}")
                            if source.get("page_number") is not None:
                                st.write("Page:", source["page_number"])
                            if source.get("reporting_period"):
                                st.write("Reporting Period:", source["reporting_period"])
                            if source.get("path_str"):
                                st.code(source["path_str"])
                            if source.get("chunk_id"):
                                st.caption(f"Chunk ID: {source['chunk_id']}")
                            st.divider()

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "metrics": metrics,
                    }
                )
            except Exception as error:
                st.error(f"Something went wrong: {error}")

# --------------------------------------------------
# TAB 2: TEMPORAL & ENTITY REVIEW
# --------------------------------------------------
with tab_inspect:
    st.subheader("Temporal Relationship Inspector & Entity Resolution Review")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Relationships Across Reporting Periods")
        entity_filter = st.text_input("Filter by entity name (optional)", key="period_entity")
        if st.button("Inspect Reporting Periods"):
            try:
                grouped = inspect_relationships_by_period(
                    entity_name=entity_filter.strip() or None,
                    reporting_period=reporting_period_filter,
                )
                if not grouped:
                    st.info("No relationships found for the selected filter.")
                for period, rels in grouped.items():
                    with st.expander(f"Period: {period} ({len(rels)} relationships)"):
                        st.json(rels)
            except Exception as exc:
                st.error(f"Could not query Neo4j: {exc}")

    with c2:
        st.markdown("#### Flagged Uncertain Entity Matches (`needs_review`)")
        if st.button("Load Flagged Entities"):
            try:
                flagged = get_flagged_entities_for_review()
                if not flagged:
                    st.success("No uncertain entity matches currently flagged for review.")
                else:
                    st.json(flagged)
            except Exception as exc:
                st.error(f"Could not query Neo4j: {exc}")

        st.markdown("#### Latest Graph Construction Metrics")
        effort = load_graph_construction_metrics()
        if effort:
            st.json(effort)
        else:
            st.caption("No graph construction metrics recorded yet. Run `python -m graph_rag.graph_builder` to generate.")
