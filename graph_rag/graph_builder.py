import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from docx import Document as DocxDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from neo4j import GraphDatabase
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

from config import (
    NEO4J_DATABASE,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USERNAME,
)
from graph_rag.entity_resolution import EntityResolver, make_id
from llm.resilient_llm import AllLLMsFailedError, get_extraction_llm

CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_METRICS_FILE = CACHE_DIR / "graph_construction_metrics.json"
GRAPH_HASH_CACHE_FILE = CACHE_DIR / "neo4j_graph_hash_cache.json"

_driver = None

def get_driver():
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USERNAME, NEO4J_PASSWORD),
        )
    return _driver


splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100,
)


@dataclass
class GraphConstructionMetrics:
    documents_processed: int = 0
    chunks_processed: int = 0
    entities_extracted: int = 0
    entities_merged_or_aliased: int = 0
    entities_flagged_for_review: int = 0
    relationships_extracted: int = 0
    failed_chunks: int = 0
    total_build_time_sec: float = 0.0
    extraction_time_sec: float = 0.0
    neo4j_write_time_sec: float = 0.0
    llm_stats: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Path = GRAPH_METRICS_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def load_document(file_path: Path) -> List[Dict[str, Any]]:
    extension = file_path.suffix.lower()
    pages: List[Dict[str, Any]] = []

    if extension == ".pdf":
        reader = PdfReader(str(file_path))
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(
                    {
                        "text": text,
                        "page_number": page_number,
                        "file_format": "pdf",
                        "document_type": "report",
                    }
                )
    elif extension == ".docx":
        doc = DocxDocument(str(file_path))
        content = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                content.append(" | ".join(cell.text.strip() for cell in row.cells))
        text = "\n".join(content)
        if text.strip():
            pages.append(
                {
                    "text": text,
                    "page_number": None,
                    "file_format": "docx",
                    "document_type": "supplementary",
                }
            )
    elif extension in [".md", ".txt"]:
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        if text.strip():
            pages.append(
                {
                    "text": text,
                    "page_number": None,
                    "file_format": extension.lstrip("."),
                    "document_type": "supplementary",
                }
            )

    return pages


def extract_graph_data(text: str) -> Dict[str, Any]:
    prompt = f"""
Extract entities, relationships, and temporal/source metadata from the following text.

Return ONLY valid JSON in this exact format:

{{
  "entities": [
    {{
      "name": "Uttar Pradesh",
      "type": "State",
      "aliases": ["UP"]
    }}
  ],
  "relationships": [
    {{
      "subject": "Entity 1",
      "relation_type": "LOCATED_IN",
      "object": "Entity 2",
      "evidence": "Exact supporting statement from the text",
      "reporting_period": "2024-25 or null",
      "reported_at": "YYYY-MM-DD or null",
      "valid_from": "YYYY-MM-DD or null",
      "valid_to": "YYYY-MM-DD or null",
      "measure": "installed | operational | registrations | allocation | null"
    }}
  ]
}}

Rules:
1. Extract only facts explicitly supported by the text.
2. Do not invent relationships, dates, or validity periods; use null when a temporal field is not explicitly stated.
3. Use consistent entity names and include any abbreviations/aliases explicitly mentioned in the text.
4. Relationship types should be uppercase SNAKE_CASE.
5. Include only entities participating in meaningful facts.
6. Keep evidence short and faithful to the source.
7. Return empty lists if no useful information exists.

TEXT:
{text}
"""
    llm = get_extraction_llm()
    data = llm.invoke_json(prompt, default={"entities": [], "relationships": []})
    if not isinstance(data, dict):
        return {"entities": [], "relationships": []}
    return {
        "entities": data.get("entities") or [],
        "relationships": data.get("relationships") or [],
    }


def extract_graph_data_with_retry(text: str) -> Dict[str, Any]:
    try:
        return extract_graph_data(text)
    except AllLLMsFailedError as error:
        print(f"All LLMs failed during graph extraction: {error}")
        return {"entities": [], "relationships": []}


def save_graph_data(
    source_file: str,
    chunk_id: str,
    chunk_text: str,
    data: Dict[str, Any],
    resolver: Optional[EntityResolver] = None,
    page_number: Optional[int] = None,
    file_format: str = "unknown",
    document_type: str = "unknown",
    metrics: Optional[GraphConstructionMetrics] = None,
) -> None:
    resolver = resolver or EntityResolver()
    context_aliases = resolver.register_context_aliases(chunk_text)
    driver = get_driver()

    write_start = time.perf_counter()
    with driver.session(database=NEO4J_DATABASE) as session:
        session.run(
            """
            MERGE (d:SourceDocument {source_file: $source_file})
            SET d.file_format = $file_format,
                d.document_type = $document_type
            MERGE (c:Chunk {chunk_id: $chunk_id})
            SET c.content = $chunk_text,
                c.source_file = $source_file,
                c.page_number = $page_number
            MERGE (d)-[:HAS_CHUNK]->(c)
            """,
            source_file=source_file,
            file_format=file_format,
            document_type=document_type,
            chunk_id=chunk_id,
            chunk_text=chunk_text,
            page_number=page_number,
        )

        # Map mentioned entity names (lowercased) -> resolved canonical_id
        entity_ids: Dict[str, str] = {}

        for entity in data.get("entities", []):
            name = (entity.get("name") or "").strip()
            entity_type = (entity.get("type") or "Unknown").strip()
            inline_aliases = entity.get("aliases") or []
            if not name:
                continue

            if metrics:
                metrics.entities_extracted += 1

            resolution = resolver.resolve(
                name=name,
                entity_type=entity_type,
                context_aliases=context_aliases,
            )

            all_aliases = set(resolution.aliases)
            for al in inline_aliases:
                if isinstance(al, str) and al.strip():
                    all_aliases.add(al.strip())
                    resolver.register_entity(
                        resolution.canonical_name,
                        resolution.entity_type,
                        aliases=[al.strip()],
                        canonical_id=resolution.canonical_id,
                    )

            entity_ids[name.lower()] = resolution.canonical_id
            for al in all_aliases:
                entity_ids[al.lower()] = resolution.canonical_id

            if metrics:
                if resolution.match_method in (
                    "alias_dict",
                    "abbreviation_context",
                    "fuzzy_high",
                    "exact",
                ):
                    metrics.entities_merged_or_aliased += 1
                if resolution.needs_review:
                    metrics.entities_flagged_for_review += 1

            session.run(
                """
                MERGE (e:Entity {canonical_id: $canonical_id})
                SET e.name = $name,
                    e.type = $entity_type,
                    e.aliases = $aliases,
                    e.resolution_confidence = $confidence,
                    e.match_method = $match_method,
                    e.needs_review = $needs_review,
                    e.review_reason = $review_reason,
                    e.candidate_matches = $candidate_matches
                """,
                canonical_id=resolution.canonical_id,
                name=resolution.canonical_name,
                entity_type=resolution.entity_type,
                aliases=sorted(all_aliases),
                confidence=resolution.confidence,
                match_method=resolution.match_method,
                needs_review=resolution.needs_review,
                review_reason=resolution.review_reason,
                candidate_matches=json.dumps(resolution.candidate_matches),
            )

            # Link uncertain matches to candidate entities for human review
            if resolution.needs_review and resolution.candidate_matches:
                for cand in resolution.candidate_matches:
                    cand_id = cand.get("canonical_id")
                    if cand_id and cand_id != resolution.canonical_id:
                        session.run(
                            """
                            MATCH (a:Entity {canonical_id: $cid})
                            MATCH (b:Entity {canonical_id: $cand_id})
                            MERGE (a)-[r:POTENTIAL_ALIAS]->(b)
                            SET r.confidence = $score,
                                r.reason = $reason
                            """,
                            cid=resolution.canonical_id,
                            cand_id=cand_id,
                            score=cand.get("score", resolution.confidence),
                            reason=resolution.review_reason,
                        )

        for relation in data.get("relationships", []):
            subject = (relation.get("subject") or "").strip()
            obj = (relation.get("object") or "").strip()
            relation_type = make_id(relation.get("relation_type") or "RELATED").upper()
            evidence_text = (relation.get("evidence") or "").strip()

            subject_id = entity_ids.get(subject.lower())
            if not subject_id and subject:
                subject_id = resolver.resolve(subject, context_aliases=context_aliases).canonical_id

            object_id = entity_ids.get(obj.lower())
            if not object_id and obj:
                object_id = resolver.resolve(obj, context_aliases=context_aliases).canonical_id

            if not subject_id or not object_id or not evidence_text:
                continue

            reporting_period = relation.get("reporting_period")
            reported_at = relation.get("reported_at")
            valid_from = relation.get("valid_from")
            valid_to = relation.get("valid_to")
            measure = relation.get("measure")

            # Fallback regex year extraction if LLM left reporting_period empty
            if not reporting_period:
                year_match = re.search(r"\b(20[12][0-9](?:[-–](?:20)?[12][0-9])?)\b", evidence_text)
                if year_match:
                    reporting_period = year_match.group(1)

            evidence_id = hashlib.sha256(
                f"{chunk_id}:{subject_id}:{relation_type}:{object_id}:{evidence_text}".encode()
            ).hexdigest()

            if metrics:
                metrics.relationships_extracted += 1

            session.run(
                """
                MATCH (s:Entity {canonical_id: $subject_id})
                MATCH (o:Entity {canonical_id: $object_id})
                MATCH (c:Chunk {chunk_id: $chunk_id})

                MERGE (ev:Evidence {evidence_id: $evidence_id})
                SET ev.relation_type = $relation_type,
                    ev.source_file = $source_file,
                    ev.page_number = $page_number,
                    ev.chunk_id = $chunk_id,
                    ev.text = $evidence_text,
                    ev.reporting_period = $reporting_period,
                    ev.reported_at = $reported_at,
                    ev.valid_from = $valid_from,
                    ev.valid_to = $valid_to,
                    ev.measure = $measure

                MERGE (c)-[:SUPPORTS]->(ev)
                MERGE (ev)-[:SUBJECT]->(s)
                MERGE (ev)-[:OBJECT]->(o)

                MERGE (s)-[r:RELATED {evidence_id: $evidence_id}]->(o)
                SET r.relation_type = $relation_type,
                    r.source_file = $source_file,
                    r.page_number = $page_number,
                    r.reporting_period = $reporting_period,
                    r.reported_at = $reported_at,
                    r.valid_from = $valid_from,
                    r.valid_to = $valid_to,
                    r.measure = $measure
                """,
                subject_id=subject_id,
                object_id=object_id,
                chunk_id=chunk_id,
                evidence_id=evidence_id,
                relation_type=relation_type,
                source_file=source_file,
                page_number=page_number,
                evidence_text=evidence_text,
                reporting_period=reporting_period,
                reported_at=reported_at,
                valid_from=valid_from,
                valid_to=valid_to,
                measure=measure,
            )

    if metrics:
        metrics.neo4j_write_time_sec += time.perf_counter() - write_start


def process_document(
    file_path: Path,
    resolver: Optional[EntityResolver] = None,
    metrics: Optional[GraphConstructionMetrics] = None,
) -> None:
    source_file = file_path.relative_to(CORPUS_DIR).as_posix()
    resolver = resolver or EntityResolver()

    print(f"\nProcessing: {source_file}")
    pages = load_document(file_path)

    for page in pages:
        chunks = splitter.split_text(page["text"])
        for i, chunk in enumerate(chunks):
            chunk_id = hashlib.sha256(
                f"{source_file}:{page['page_number']}:{i}:{chunk}".encode()
            ).hexdigest()

            if metrics:
                metrics.chunks_processed += 1

            ext_start = time.perf_counter()
            data = extract_graph_data_with_retry(chunk)
            if metrics:
                metrics.extraction_time_sec += time.perf_counter() - ext_start
                if not data.get("entities") and not data.get("relationships"):
                    metrics.failed_chunks += 1

            save_graph_data(
                source_file=source_file,
                chunk_id=chunk_id,
                chunk_text=chunk,
                data=data,
                resolver=resolver,
                page_number=page.get("page_number"),
                file_format=page.get("file_format", "unknown"),
                document_type=page.get("document_type", "unknown"),
                metrics=metrics,
            )

    if metrics:
        metrics.documents_processed += 1

    print(f"Completed: {source_file}")


def _calculate_file_hash(file_path: Path) -> str:
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            sha256.update(block)
    return sha256.hexdigest()


def _load_hash_cache() -> Dict[str, str]:
    if not GRAPH_HASH_CACHE_FILE.exists():
        return {}
    try:
        return json.loads(GRAPH_HASH_CACHE_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _save_hash_cache(cache: Dict[str, str]) -> None:
    tmp = GRAPH_HASH_CACHE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    tmp.replace(GRAPH_HASH_CACHE_FILE)


def load_graph_construction_metrics(path: Path = GRAPH_METRICS_FILE) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def main() -> None:
    if not CORPUS_DIR.exists():
        raise FileNotFoundError(CORPUS_DIR)

    files = [
        path
        for path in CORPUS_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in [".pdf", ".docx", ".md", ".txt"]
    ]

    print(f"Found {len(files)} documents.")
    cache = _load_hash_cache()
    resolver = EntityResolver()
    metrics = GraphConstructionMetrics()
    build_start = time.perf_counter()

    for file_path in files:
        relative_path = file_path.relative_to(CORPUS_DIR).as_posix()
        try:
            file_hash = _calculate_file_hash(file_path)
            if cache.get(relative_path) == file_hash:
                print(f"Skipping unchanged file: {relative_path}")
                continue
            process_document(file_path, resolver=resolver, metrics=metrics)
            cache[relative_path] = file_hash
            _save_hash_cache(cache)
        except Exception as error:
            print(f"Failed: {file_path.name}: {error}")

    metrics.total_build_time_sec = round(time.perf_counter() - build_start, 3)
    metrics.extraction_time_sec = round(metrics.extraction_time_sec, 3)
    metrics.neo4j_write_time_sec = round(metrics.neo4j_write_time_sec, 3)
    metrics.llm_stats = get_extraction_llm().stats.to_dict()
    metrics.save()

    print("\nKnowledge graph construction completed.")
    print("Graph Construction Metrics:", json.dumps(metrics.to_dict(), indent=2))


if __name__ == "__main__":
    try:
        main()
    finally:
        if _driver is not None:
            _driver.close()
