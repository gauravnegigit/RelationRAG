import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from neo4j import GraphDatabase

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

from config import (
    NEO4J_DATABASE,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USERNAME,
)
from graph_rag.entity_resolution import EntityResolver, make_id, normalize_name
from llm.resilient_llm import AllLLMsFailedError, get_extraction_llm

_driver = None
_query_resolver = EntityResolver()


def get_driver():
    global _driver
    if _driver is None:
        if not NEO4J_URI or not NEO4J_PASSWORD:
            raise ValueError("NEO4J_URI / NEO4J_PASSWORD is not configured.")
        _driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USERNAME, NEO4J_PASSWORD),
        )
    return _driver


def extract_query_entities(query: str) -> List[Dict[str, str]]:
    """
    Extract entities from the query using resilient LLM + deterministic alias/abbreviation scan.
    """
    resolved_from_lexicon = _query_resolver.resolve_query_terms(query)
    entities: List[Dict[str, str]] = [
        {
            "name": r.canonical_name,
            "type": r.entity_type,
            "canonical_id": r.canonical_id,
            "original": r.original_name,
        }
        for r in resolved_from_lexicon
    ]
    seen_names = {normalize_name(e["name"]) for e in entities}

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
    try:
        llm = get_extraction_llm()
        data = llm.invoke_json(prompt, default={"entities": []})
        for item in (data or {}).get("entities", []):
            raw_name = (item.get("name") or "").strip()
            raw_type = (item.get("type") or "Unknown").strip()
            if not raw_name:
                continue
            res = _query_resolver.resolve(raw_name, raw_type)
            norm = normalize_name(res.canonical_name)
            if norm not in seen_names:
                seen_names.add(norm)
                entities.append(
                    {
                        "name": res.canonical_name,
                        "type": res.entity_type,
                        "canonical_id": res.canonical_id,
                        "original": raw_name,
                    }
                )
    except AllLLMsFailedError:
        # Lexicon-resolved entities remain available even if all LLMs fail
        pass

    return entities


def retrieve_graph_context(
    query: str,
    max_hops: int = 3,
    reporting_period: Optional[str] = None,
    limit: int = 30,
) -> List[Dict[str, Any]]:
    entities = extract_query_entities(query)
    if not entities:
        return []

    entity_ids: List[str] = []
    entity_names_lower: List[str] = []
    for entity in entities:
        if entity.get("canonical_id"):
            entity_ids.append(entity["canonical_id"])
        if entity.get("name"):
            entity_names_lower.append(entity["name"].lower())
            entity_ids.append(make_id(f"{entity.get('type', 'Unknown')}_{entity['name']}"))
        if entity.get("original"):
            entity_names_lower.append(entity["original"].lower())

    entity_ids = list(dict.fromkeys(entity_ids))
    entity_names_lower = list(dict.fromkeys(entity_names_lower))

    if not entity_ids and not entity_names_lower:
        return []

    hops = max(1, min(int(max_hops), 4))
    cypher = f"""
    MATCH (start:Entity)
    WHERE start.canonical_id IN $entity_ids
       OR toLower(start.name) IN $entity_names
       OR ANY(al IN coalesce(start.aliases, []) WHERE toLower(al) IN $entity_names)

    MATCH p = (start)-[:RELATED*1..{hops}]->(end:Entity)
    WITH p, relationships(p) AS rels, nodes(p) AS pnodes
    UNWIND range(0, size(rels) - 1) AS idx
    WITH p, pnodes, rels[idx] AS rel, pnodes[idx] AS hop_start, pnodes[idx + 1] AS hop_end

    MATCH (ev:Evidence {{evidence_id: rel.evidence_id}})
    OPTIONAL MATCH (c:Chunk)-[:SUPPORTS]->(ev)
    OPTIONAL MATCH (d:SourceDocument)-[:HAS_CHUNK]->(c)

    WHERE ($reporting_period IS NULL OR ev.reporting_period = $reporting_period)

    RETURN DISTINCT
        hop_start.name AS start_entity,
        hop_start.type AS start_type,
        hop_end.name AS end_entity,
        hop_end.type AS end_type,
        ev.relation_type AS relation_type,
        ev.text AS evidence,
        ev.source_file AS source_file,
        coalesce(ev.page_number, c.page_number) AS page_number,
        ev.chunk_id AS chunk_id,
        c.content AS chunk_content,
        ev.reporting_period AS reporting_period,
        ev.reported_at AS reported_at,
        ev.valid_from AS valid_from,
        ev.valid_to AS valid_to,
        ev.measure AS measure,
        [n IN pnodes | n.name] AS path_nodes,
        [r IN relationships(p) | r.relation_type] AS path_relations,
        length(p) AS path_hops

    LIMIT $limit
    """

    driver = get_driver()
    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run(
            cypher,
            entity_ids=entity_ids,
            entity_names=entity_names_lower,
            reporting_period=reporting_period,
            limit=limit,
        )

        records: List[Dict[str, Any]] = []
        for record in result:
            path_nodes = record["path_nodes"] or []
            path_relations = record["path_relations"] or []
            path_parts = []
            for i, node_name in enumerate(path_nodes):
                path_parts.append(str(node_name))
                if i < len(path_relations):
                    path_parts.append(f"-[{path_relations[i]}]->")
            path_str = " ".join(path_parts)

            records.append(
                {
                    "start_entity": record["start_entity"],
                    "start_type": record["start_type"],
                    "end_entity": record["end_entity"],
                    "end_type": record["end_type"],
                    "relation_type": record["relation_type"],
                    "evidence": record["evidence"],
                    "source_file": record["source_file"],
                    "page_number": record["page_number"],
                    "chunk_id": record["chunk_id"],
                    "chunk_content": record["chunk_content"],
                    "reporting_period": record["reporting_period"],
                    "reported_at": record["reported_at"],
                    "valid_from": record["valid_from"],
                    "valid_to": record["valid_to"],
                    "measure": record["measure"],
                    "path_nodes": path_nodes,
                    "path_relations": path_relations,
                    "path_hops": record["path_hops"],
                    "path_str": path_str,
                }
            )
        return records


def inspect_relationships_by_period(
    entity_name: Optional[str] = None,
    reporting_period: Optional[str] = None,
    limit: int = 50,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Inspect relationships grouped by reporting_period so temporal changes
    and source provenance can be audited across reporting periods.
    """
    cypher = """
    MATCH (s:Entity)-[r:RELATED]->(o:Entity)
    MATCH (ev:Evidence {evidence_id: r.evidence_id})
    WHERE ($entity_name IS NULL
           OR toLower(s.name) CONTAINS toLower($entity_name)
           OR toLower(o.name) CONTAINS toLower($entity_name))
      AND ($reporting_period IS NULL OR ev.reporting_period = $reporting_period)
    RETURN
        coalesce(ev.reporting_period, 'Unspecified') AS period,
        s.name AS subject,
        ev.relation_type AS relation_type,
        o.name AS object,
        ev.text AS evidence,
        ev.source_file AS source_file,
        ev.page_number AS page_number,
        ev.reported_at AS reported_at,
        ev.valid_from AS valid_from,
        ev.valid_to AS valid_to,
        ev.measure AS measure
    ORDER BY period DESC
    LIMIT $limit
    """
    driver = get_driver()
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    with driver.session(database=NEO4J_DATABASE) as session:
        for rec in session.run(
            cypher,
            entity_name=entity_name,
            reporting_period=reporting_period,
            limit=limit,
        ):
            period = rec["period"]
            grouped.setdefault(period, []).append(
                {
                    "subject": rec["subject"],
                    "relation_type": rec["relation_type"],
                    "object": rec["object"],
                    "evidence": rec["evidence"],
                    "source_file": rec["source_file"],
                    "page_number": rec["page_number"],
                    "reported_at": rec["reported_at"],
                    "valid_from": rec["valid_from"],
                    "valid_to": rec["valid_to"],
                    "measure": rec["measure"],
                }
            )
    return grouped


def get_flagged_entities_for_review(limit: int = 50) -> List[Dict[str, Any]]:
    """Return entities flagged with needs_review=true for human inspection."""
    cypher = """
    MATCH (e:Entity)
    WHERE e.needs_review = true
    RETURN
        e.canonical_id AS canonical_id,
        e.name AS name,
        e.type AS type,
        e.aliases AS aliases,
        e.resolution_confidence AS confidence,
        e.match_method AS match_method,
        e.review_reason AS review_reason,
        e.candidate_matches AS candidate_matches
    ORDER BY e.resolution_confidence ASC
    LIMIT $limit
    """
    driver = get_driver()
    flagged: List[Dict[str, Any]] = []
    with driver.session(database=NEO4J_DATABASE) as session:
        for rec in session.run(cypher, limit=limit):
            cands = rec["candidate_matches"]
            if isinstance(cands, str):
                try:
                    cands = json.loads(cands)
                except json.JSONDecodeError:
                    cands = []
            flagged.append(
                {
                    "canonical_id": rec["canonical_id"],
                    "name": rec["name"],
                    "type": rec["type"],
                    "aliases": rec["aliases"] or [],
                    "confidence": rec["confidence"],
                    "match_method": rec["match_method"],
                    "review_reason": rec["review_reason"],
                    "candidate_matches": cands or [],
                }
            )
    return flagged
