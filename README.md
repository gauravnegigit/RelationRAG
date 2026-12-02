# RelationRAG — Vector RAG + Neo4j GraphRAG

A simple project using one shared EV document corpus:
- Vector RAG with Pinecone and source/page citations.
- Entity, relationship and verbatim evidence extraction with Gemini.
- Neo4j graph with stable entity IDs and source provenance.
- One/two-hop graph retrieval for relationship questions.
- Combined RelationRAG chatbot and a Vector RAG vs GraphRAG comparison script.

## Structure
`data/corpus/` contains the original supplied PDF, DOCX and Markdown files.
`relationrag/loaders.py` loads and chunks all documents with source metadata.
`ingest_vector.py` builds the Pinecone index; `ingest_graph.py` builds Neo4j.
`app.py` is the Streamlit interface; `compare.py` compares retrieval methods.

## Setup
Python 3.10+ recommended.
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
Copy `.env.example` to `.env`, then add Gemini, Pinecone and Neo4j credentials.
Pinecone index dimension must match `EMBEDDING_DIMENSION` (default 768). Neo4j Aura or local Neo4j is supported.

## Ingestion
```bash
python ingest_vector.py
python ingest_graph.py
```
Graph extraction makes one Gemini call per document chunk and may consume substantial quota. Run after checking your API limits. Graph writes use MERGE/upserts; rerunning is safe, but it redoes extraction calls.

## Run
```bash
streamlit run app.py
```
Select Combined RelationRAG, Vector RAG or GraphRAG.

## Compare
```bash
python compare.py
python compare.py --question "Which schemes support charging infrastructure and how are they connected to ministries?"
```
Tests direct lookup, entity linking and multi-hop questions. It reports result count, evidence and retrieval time. Retrieval time is not accuracy. For a rigorous evaluation, add labelled expected entities/relations/sources and calculate precision/recall.

## Graph schema
- `(:Entity {id, name, type})`
- `(:Source {id, title, path})`
- `(Entity)-[:MENTIONED_IN {chunk_id, page, evidence}]->(Source)`
- `(Entity)-[:RELATED_TO {predicate, evidence, chunk_id, source, page}]->(Entity)`

The relation predicate is stored as a property, avoiding dynamic relationship labels. Graph answers retain exact supporting evidence and source metadata.

## Limitations
- PDF page references are preserved; DOCX/Markdown citations identify filename without page.
- Scanned PDFs with no extractable text need OCR (not included).
- The supplied notes mention optional CSV datasets, but those CSVs are not in this ZIP and are not silently fabricated.
- Extraction can make mistakes; inspect evidence in Neo4j and the UI. Do not infer causation from correlation.
