import streamlit as st
import hashlib
from pathlib import Path
from config import GOOGLE_API_KEY, GEMINI_MODEL
from vector_rag.rag import vector_rag
from graph_rag.rag import graph_rag
from ingest.ingest_pinecone import ingest_document, calculate_file_hash
from graph_rag.graph_builder import process_document, CORPUS_DIR
from langchain_google_genai import ChatGoogleGenerativeAI

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="RelationRAG",
    page_icon="🔗",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = CORPUS_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.title("🔗 RelationRAG")
st.sidebar.markdown("### Select Retrieval Method")

rag_mode = st.sidebar.radio(
    "Choose RAG",
    ["Vector RAG", "GraphRAG", "RelationRAG"]
)

st.sidebar.divider()
st.sidebar.markdown("### Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload your documents",
    type=["pdf", "docx", "txt", "md"],
    accept_multiple_files=True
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

                # VECTOR RAG
                if rag_mode in ["Vector RAG", "RelationRAG"]:
                    file_hash = calculate_file_hash(file_path)
                    ingest_document(
                        file_path=file_path,
                        relative_path=relative_path,
                        file_hash=file_hash
                    )

                # GRAPH RAG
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
    "A document question-answering system combining "
    "Vector Search and Knowledge Graph Retrieval."
)

if rag_mode == "Vector RAG":
    st.info("Vector RAG: Retrieves semantically relevant document chunks using Pinecone.")
elif rag_mode == "GraphRAG":
    st.info("GraphRAG: Retrieves entities, relationships and supporting evidence using Neo4j.")
else:
    st.info("RelationRAG: Combines Pinecone vector retrieval and Neo4j graph retrieval.")

# --------------------------------------------------
# RELATION RAG ANSWER GENERATION
# --------------------------------------------------
def combined_rag(query):
    vector_result = vector_rag(query)
    graph_result = graph_rag(query)

    vector_answer = vector_result.get("answer", "")
    graph_answer = graph_result.get("answer", "")

    prompt = f"""
You are RelationRAG, an assistant that combines
Vector RAG and GraphRAG.

Answer the user's question using the evidence
retrieved by both systems.

VECTOR RAG RESULT:
{vector_answer}

GRAPH RAG RESULT:
{graph_answer}

QUESTION:
{query}

RULES:
1. Combine relevant information from both systems.
2. Prioritize factual consistency.
3. Do not invent information.
4. Preserve source citations such as [S1] and [G1].
5. If the systems provide conflicting information,
   clearly mention the conflict.
6. If evidence is insufficient, say so.

FINAL ANSWER:
"""

    response = llm.invoke(prompt)
    sources = (
        vector_result.get("sources", [])
        + graph_result.get("sources", [])
    )

    return {
        "answer": response.content,
        "sources": sources
    }

# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("View Sources"):
                for source in message["sources"]:
                    st.markdown(f"**{source['id']}**")
                    st.write("Document:", source.get("source_file", "Unknown"))

                    if source.get("page_number") is not None:
                        st.write("Page:", source["page_number"])

                    if source.get("chunk_id"):
                        st.caption(f"Chunk ID: {source['chunk_id']}")

                    st.divider()

# --------------------------------------------------
# CHAT INPUT
# --------------------------------------------------
query = st.chat_input("Ask a question about your documents...")

if query:
    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving information..."):
                if rag_mode == "Vector RAG":
                    result = vector_rag(query)
                elif rag_mode == "GraphRAG":
                    result = graph_rag(query)
                else:
                    result = combined_rag(query)

            answer = result.get("answer", "No answer generated.")
            sources = result.get("sources", [])

            st.markdown(answer)

            if sources:
                with st.expander("View Sources"):
                    for source in sources:
                        st.markdown(f"**{source['id']}**")
                        st.write("Document:", source.get("source_file", "Unknown"))

                        if source.get("page_number") is not None:
                            st.write("Page:", source["page_number"])

                        if source.get("chunk_id"):
                            st.caption(f"Chunk ID: {source['chunk_id']}")

                        st.divider()

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

        except Exception as error:
            st.error(f"Something went wrong: {error}")
