import json , time
from pathlib import Path
from dotenv import load_dotenv
from neo4j import GraphDatabase
from langchain_google_genai import ChatGoogleGenerativeAI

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

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
)

llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)


def make_id(value):
    import re
    value = re.sub(r"[^a-zA-Z0-9]+", "_", value.lower())
    return value.strip("_")


def extract_query_entities(query):
    prompt = f"""
Extract the important entities from this question.

Return ONLY JSON:

{{
    "entities": [
        {{
            "name": "Uttar Pradesh",
            "type": "State"
        }}
    ]
}}

Do not invent entities.

Question: {query}
"""

    response = llm.invoke(prompt)
    result = response.content

    if isinstance(result, list):
        result = "".join(
            item.get("text", "") if isinstance(item, dict)
            else str(item)
            for item in result
        )

    result = result.strip()
    result = result.replace("```json", "").replace("```", "").strip()

    try:
        data = json.loads(result)
        return data.get("entities", [])
    except json.JSONDecodeError:
        return []


def retrieve_graph_context(query, max_hops=3):
    entities = extract_query_entities(query)

    if not entities:
        return []

    entity_ids = [
        make_id(
            entity.get("type", "Unknown") + "_" +
            entity.get("name", "")
        )
        for entity in entities
        if entity.get("name")
    ]

    if not entity_ids:
        return []

    cypher = """
    UNWIND $entity_ids AS entity_id

    MATCH p = (start:Entity {canonical_id: entity_id})
              -[:RELATED*1..3]->(end:Entity)

    UNWIND relationships(p) AS rel

    MATCH (ev:Evidence {evidence_id: rel.evidence_id})
    MATCH (c:Chunk)-[:SUPPORTS]->(ev)
    MATCH (d:SourceDocument)-[:HAS_CHUNK]->(c)

    RETURN DISTINCT
        start.name AS start_entity,
        end.name AS end_entity,
        ev.relation_type AS relation_type,
        ev.text AS evidence,
        ev.source_file AS source_file,
        ev.chunk_id AS chunk_id

    LIMIT 30
    """

    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run(
            cypher,
            entity_ids=entity_ids
        )

        records = []

        for record in result:
            records.append({
                "start_entity": record["start_entity"],
                "end_entity": record["end_entity"],
                "relation_type": record["relation_type"],
                "evidence": record["evidence"],
                "source_file": record["source_file"],
                "chunk_id": record["chunk_id"]
            })

        return records


if __name__ == "__main__":
    query = input("Enter your question: ")

    results = retrieve_graph_context(query)

    for result in results:
        print(result)