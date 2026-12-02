import os
import json
import hashlib
import re
from pathlib import Path
import random
from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document as DocxDocument
from neo4j import GraphDatabase
import time 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

from config import (
    GOOGLE_API_KEY,
    GEMINI_MODEL,
    NEO4J_URI,
    NEO4J_USERNAME,
    NEO4J_PASSWORD,
    NEO4J_DATABASE
)

CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
)

llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)


def extract_graph_data_with_retry(text, max_retries=5):
    for attempt in range(max_retries):
        try:
            return extract_graph_data(text)

        except Exception as error:
            error_message = str(error).lower()

            retryable_errors = ["429","rate limit","resource exhausted","quota exceeded","503","service unavailable","500","internal error"]

            if not any(err in error_message for err in retryable_errors):
                raise

            if attempt == max_retries - 1:
                print(f"LLM failed after {max_retries} attempts: {error}")
                return {"entities": [], "relationships": []}

            wait_time = min(2 ** attempt, 30) + random.uniform(0, 1)

            print(
                f"LLM temporarily unavailable. "
                f"Retrying in {wait_time:.1f} seconds..."
            )

            time.sleep(wait_time)


def load_document(file_path):
    extension = file_path.suffix.lower()
    pages = []

    if extension == ".pdf":
        reader = PdfReader(str(file_path))

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            if text.strip():
                pages.append({
                    "text": text,
                    "page_number": page_number
                })

    elif extension == ".docx":
        doc = DocxDocument(str(file_path))

        content = [
            p.text for p in doc.paragraphs if p.text.strip()
        ]

        for table in doc.tables:
            for row in table.rows:
                content.append(
                    " | ".join(cell.text.strip() for cell in row.cells)
                )

        pages.append({
            "text": "\n".join(content),
            "page_number": None
        })

    elif extension in [".md", ".txt"]:
        text = file_path.read_text(
            encoding="utf-8",
            errors="ignore"
        )

        pages.append({
            "text": text,
            "page_number": None
        })

    return pages


def make_id(value):
    value = re.sub(r"[^a-zA-Z0-9]+", "_", value.lower())
    return value.strip("_")


def extract_graph_data(text):
    prompt = f"""
Extract entities and relationships from the following text.

Return ONLY valid JSON in this format:

{{
  "entities": [
    {{
      "name": "Uttar Pradesh",
      "type": "State"
    }}
  ],
  "relationships": [
    {{
      "subject": "Entity 1",
      "relation_type": "LOCATED_IN",
      "object": "Entity 2",
      "evidence": "Exact supporting statement from the text"
    }}
  ]
}}

Rules:
1. Extract only facts explicitly supported by the text.
2. Do not invent relationships.
3. Use consistent entity names.
4. Relationship types should be uppercase snake_case.
5. Include only entities participating in meaningful facts.
6. Keep evidence short and faithful to the source.
7. Return empty lists if no useful information exists.

TEXT:
{text}
"""

    response = llm.invoke(prompt)
    result = response.content

    raw = response.content

    if isinstance(raw, list):
        raw = "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in raw
        )

    raw = raw.strip()

    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1]
        raw = raw.rsplit("```", 1)[0]

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        print("Could not parse Gemini response.")
        return {"entities": [], "relationships": []}

    return {
        "entities": data.get("entities", []),
        "relationships": data.get("relationships", [])
    }


def save_graph_data(source_file, chunk_id, chunk_text, data):
    with driver.session(database=NEO4J_DATABASE) as session:

        session.run("""
            MERGE (d:SourceDocument {source_file: $source_file})
            MERGE (c:Chunk {chunk_id: $chunk_id})
            SET c.content = $chunk_text,
                c.source_file = $source_file
            MERGE (d)-[:HAS_CHUNK]->(c)
        """,
        source_file=source_file,
        chunk_id=chunk_id,
        chunk_text=chunk_text)

        entity_ids = {}

        for entity in data["entities"]:
            name = entity.get("name", "").strip()
            entity_type = entity.get("type", "Unknown").strip()

            if not name:
                continue

            canonical_id = make_id(entity_type + "_" + name)
            entity_ids[name.lower()] = canonical_id

            session.run("""
                MERGE (e:Entity {canonical_id: $canonical_id})
                SET e.name = $name,
                    e.type = $entity_type
            """,
            canonical_id=canonical_id,
            name=name,
            entity_type=entity_type)

        for relation in data["relationships"]:
            subject = relation.get("subject", "").strip()
            obj = relation.get("object", "").strip()
            relation_type = make_id(
                relation.get("relation_type", "RELATED")
            ).upper()
            evidence_text = relation.get("evidence", "").strip()

            subject_id = entity_ids.get(subject.lower())
            object_id = entity_ids.get(obj.lower())

            if not subject_id or not object_id or not evidence_text:
                continue

            evidence_id = hashlib.sha256(
                f"{chunk_id}:{subject_id}:{relation_type}:{object_id}:{evidence_text}".encode()
            ).hexdigest()

            session.run("""
                MATCH (s:Entity {canonical_id: $subject_id})
                MATCH (o:Entity {canonical_id: $object_id})
                MATCH (c:Chunk {chunk_id: $chunk_id})

                MERGE (ev:Evidence {evidence_id: $evidence_id})
                SET ev.relation_type = $relation_type,
                    ev.source_file = $source_file,
                    ev.chunk_id = $chunk_id,
                    ev.text = $evidence_text

                MERGE (c)-[:SUPPORTS]->(ev)
                MERGE (ev)-[:SUBJECT]->(s)
                MERGE (ev)-[:OBJECT]->(o)

                MERGE (s)-[r:RELATED {evidence_id: $evidence_id}]->(o)
                SET r.relation_type = $relation_type
            """,
            subject_id=subject_id,
            object_id=object_id,
            chunk_id=chunk_id,
            evidence_id=evidence_id,
            relation_type=relation_type,
            source_file=source_file,
            evidence_text=evidence_text)


def process_document(file_path):
    source_file = file_path.relative_to(CORPUS_DIR).as_posix()

    print(f"\nProcessing: {source_file}")

    pages = load_document(file_path)

    for page in pages:
        chunks = splitter.split_text(page["text"])

        for i, chunk in enumerate(chunks):
            chunk_id = hashlib.sha256(
                f"{source_file}:{page['page_number']}:{i}:{chunk}".encode()
            ).hexdigest()

            data = extract_graph_data_with_retry(chunk)

            save_graph_data(
                source_file,
                chunk_id,
                chunk,
                data
            )

    print(f"Completed: {source_file}")


def main():
    if not CORPUS_DIR.exists():
        raise FileNotFoundError(CORPUS_DIR)

    files = [
        path for path in CORPUS_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in [".pdf", ".docx", ".md", ".txt"]
    ]

    print(f"Found {len(files)} documents.")

    for file_path in files:
        try:
            process_document(file_path)
        except Exception as error:
            print(f"Failed: {file_path.name}: {error}")

    print("\nKnowledge graph construction completed.")


if __name__ == "__main__":
    try:
        main()
    finally:
        driver.close()