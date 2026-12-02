import os
import json
import time
import hashlib
import logging
from pathlib import Path
from typing import List
from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document as DocxDocument
from pinecone import Pinecone, ServerlessSpec
from pinecone.exceptions import NotFoundException
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
INDEX_NAME = "relationrag-ev-index-gemini"
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 1536
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
BATCH_SIZE = 50
MAX_RETRIES = 5
INITIAL_RETRY_DELAY = 2
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".txt"}
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_FILE = CACHE_DIR / f"{INDEX_NAME}_hash_cache.json"
FAILED_FILE = CACHE_DIR / "failed_ingestion.json"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

# --------------------------------------------------
# ENVIRONMENT VARIABLES
# --------------------------------------------------
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GOOGLE_API_KEY = (
    os.getenv("GOOGLE_API_KEY")
    or os.getenv("GEMINI_API_KEY")
)
if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY is missing.")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY or GEMINI_API_KEY is missing.")

# --------------------------------------------------
# INITIALIZE PINECONE
# --------------------------------------------------
pc = Pinecone(api_key=PINECONE_API_KEY)
if INDEX_NAME not in pc.list_indexes().names():
    logging.info("Creating Pinecone index...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=EMBEDDING_DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1",
        ),
    )
index_description = pc.describe_index(INDEX_NAME)
if index_description.dimension != EMBEDDING_DIMENSION:
    raise ValueError(
        f"Index dimension mismatch. Expected {EMBEDDING_DIMENSION}, "
        f"found {index_description.dimension}. "
        "Use a separate index or migrate the existing index."
    )
index = pc.Index(INDEX_NAME)

# --------------------------------------------------
# INITIALIZE GEMINI EMBEDDINGS
# --------------------------------------------------
embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    google_api_key=GOOGLE_API_KEY,
    output_dimensionality=EMBEDDING_DIMENSION,
)
vector_store = PineconeVectorStore(
    index=index,
    embedding=embeddings,
)

# --------------------------------------------------
# RETRY HANDLER
# --------------------------------------------------

def is_retryable_error(error: Exception) -> bool:
    """
    Identify temporary failures that are worth retrying.
    """
    message = str(error).lower()
    retryable_terms = [
        "429",
        "500",
        "502",
        "503",
        "504",
        "rate limit",
        "resource_exhausted",
        "too many requests",
        "timeout",
        "timed out",
        "connection",
        "temporarily unavailable",
        "service unavailable",
    ]
    return any(term in message for term in retryable_terms)

def execute_with_retry(operation, description: str):
    """
    Retry temporary failures using exponential backoff.
    """
    for attempt in range(MAX_RETRIES + 1):
        try:
            return operation()
        except Exception as error:
            if not is_retryable_error(error):
                raise
            if attempt == MAX_RETRIES:
                raise
            delay = INITIAL_RETRY_DELAY * (2 ** attempt)
            logging.warning(
                "%s failed. Attempt %s/%s. Retrying in %s seconds. Error: %s",
                description,
                attempt + 1,
                MAX_RETRIES,
                delay,
                error,
            )
            time.sleep(delay)

# --------------------------------------------------
# FILE HASHING
# --------------------------------------------------

def calculate_file_hash(file_path: Path) -> str:

    sha256 = hashlib.sha256()
    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(8192), b""):
            sha256.update(block)
    return sha256.hexdigest()

# --------------------------------------------------
# CACHE MANAGEMENT
# --------------------------------------------------

def load_cache() -> dict:

    if not CACHE_FILE.exists():
        return {}
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        logging.warning("Cache file could not be read. Starting fresh.")
        return {}

def save_cache(cache: dict):

    temp_file = CACHE_FILE.with_suffix(".tmp")
    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(cache, file, indent=4)
    temp_file.replace(CACHE_FILE)

# --------------------------------------------------
# DOCUMENT SPLITTERS
# --------------------------------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
)
markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]
)

def split_text(text: str, metadata: dict) -> List[Document]:

    if not text.strip():
        return []
    document = Document(
        page_content=text,
        metadata=metadata,
    )
    return text_splitter.split_documents([document])

# --------------------------------------------------
# DOCUMENT PARSERS
# --------------------------------------------------

def parse_pdf(file_path: Path, relative_path: str) -> List[Document]:

    reader = PdfReader(str(file_path))
    chunks = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        metadata = {
            "source_file": relative_path,
            "file_format": "pdf",
            "document_type": "report",
            "page_number": page_number,
        }
        chunks.extend(split_text(text, metadata))
    return chunks

def parse_docx(file_path: Path, relative_path: str) -> List[Document]:

    doc = DocxDocument(str(file_path))
    content = []
    for paragraph in doc.paragraphs:
        if paragraph.text.strip():
            content.append(paragraph.text)
    # Include table content as well.
    for table in doc.tables:
        for row in table.rows:
            content.append(
                " | ".join(cell.text.strip() for cell in row.cells)
            )
    text = "\n".join(content)
    metadata = {
        "source_file": relative_path,
        "file_format": "docx",
        "document_type": "supplementary",
    }
    return split_text(text, metadata)

def parse_markdown(file_path: Path, relative_path: str) -> List[Document]:

    text = file_path.read_text(encoding="utf-8", errors="ignore")
    if not text.strip():
        return []
    sections = markdown_splitter.split_text(text)
    chunks = []
    for section in sections:
        metadata = {
            "source_file": relative_path,
            "file_format": "md",
            "document_type": "supplementary",
            **section.metadata,
        }
        chunks.extend(
            split_text(section.page_content, metadata)
        )
    return chunks

def parse_txt(file_path: Path, relative_path: str) -> List[Document]:

    text = file_path.read_text(encoding="utf-8", errors="ignore")
    metadata = {
        "source_file": relative_path,
        "file_format": "txt",
        "document_type": "supplementary",
    }
    return split_text(text, metadata)

def parse_document(file_path: Path, relative_path: str) -> List[Document]:

    extension = file_path.suffix.lower()
    if extension == ".pdf":
        return parse_pdf(file_path, relative_path)
    if extension == ".docx":
        return parse_docx(file_path, relative_path)
    if extension == ".md":
        return parse_markdown(file_path, relative_path)
    if extension == ".txt":
        return parse_txt(file_path, relative_path)
    return []

# --------------------------------------------------
# VECTOR IDS
# --------------------------------------------------

def generate_vector_ids(
    relative_path: str,
    file_hash: str,
    chunk_count: int,
) -> List[str]:
    ids = []
    for chunk_number in range(chunk_count):
        unique_string = (
            f"{relative_path}:{file_hash}:{chunk_number}"
        )
        vector_id = hashlib.sha256(
            unique_string.encode("utf-8")
        ).hexdigest()
        ids.append(vector_id)
    return ids

# --------------------------------------------------
# DELETE OLD DOCUMENT VECTORS
# --------------------------------------------------

def delete_document_vectors(relative_path: str):

    try:
        index.delete(
            filter={
                "source_file": {
                    "$eq": relative_path
                }
            }
        )
        logging.info("Deleted old vectors for %s", relative_path)
    except NotFoundException as error:
        if "Namespace not found" in str(error):
            logging.info(
                "Namespace does not exist yet. Skipping deletion for %s.",
                relative_path,
            )
            return
        raise

# --------------------------------------------------
# INGEST DOCUMENT
# --------------------------------------------------

def ingest_document(
    file_path: Path,
    relative_path: str,
    file_hash: str,
):
    logging.info("Processing: %s", relative_path)
    # Parse first so parsing failures do not delete existing vectors.
    chunks = parse_document(file_path, relative_path)
    if not chunks:
        raise ValueError("Document produced no usable text chunks.")
    vector_ids = generate_vector_ids(
        relative_path,
        file_hash,
        len(chunks),
    )
    # Remove old vectors only after successful parsing.
    delete_document_vectors(relative_path)
    # Upload in batches. Deterministic IDs make retries idempotent.
    for start in range(0, len(chunks), BATCH_SIZE):
        batch_chunks = chunks[start:start + BATCH_SIZE]
        batch_ids = vector_ids[start:start + BATCH_SIZE]
        execute_with_retry(
            lambda: vector_store.add_documents(
                documents=batch_chunks,
                ids=batch_ids,
            ),
            f"Embedding/uploading {relative_path}, batch {start // BATCH_SIZE + 1}",
        )
    logging.info(
        "Successfully ingested %s (%s chunks)",
        relative_path,
        len(chunks),
    )

# --------------------------------------------------
# MAIN INGESTION PIPELINE
# --------------------------------------------------

def main():

    if not CORPUS_DIR.exists():
        raise FileNotFoundError(
            f"Corpus directory not found: {CORPUS_DIR}"
        )
    cache = load_cache()
    updated_cache = cache.copy()
    failed_files = []
    files = [
        file_path
        for file_path in CORPUS_DIR.rglob("*")
        if file_path.is_file()
        and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    current_files = {
        file_path.relative_to(CORPUS_DIR).as_posix()
        for file_path in files
    }
    logging.info("Found %s supported documents.", len(files))
    # Remove vectors belonging to deleted source files.
    for cached_file in list(updated_cache.keys()):
        if cached_file not in current_files:
            try:
                delete_document_vectors(cached_file)
                updated_cache.pop(cached_file, None)
                logging.info("Removed deleted file: %s", cached_file)
            except Exception as error:
                failed_files.append({
                    "file": cached_file,
                    "stage": "deletion",
                    "error": str(error),
                })
                logging.error("Could not remove deleted file %s: %s",cached_file,error,)
    # Process new or modified files.
    for file_path in files:
        relative_path = file_path.relative_to(
            CORPUS_DIR
        ).as_posix()
        try:
            file_hash = calculate_file_hash(file_path)
            if cache.get(relative_path) == file_hash:
                logging.info("Skipping unchanged file: %s", relative_path)
                continue
            ingest_document(
                file_path,
                relative_path,
                file_hash,
            )
            # Update cache only after every batch succeeds.
            updated_cache[relative_path] = file_hash
        except Exception as error:
            # Ensure a failed/partially uploaded document is retried
            # on the next run instead of being treated as complete.
            updated_cache.pop(relative_path, None)
            failed_files.append({
                "file": relative_path,
                "stage": "ingestion",
                "error": str(error),
            })
            logging.exception(
                "Failed to ingest %s",
                relative_path,
            )
    # Persist successful ingestion state.
    save_cache(updated_cache)
    # Save failed documents for inspection and future retry.
    with open(FAILED_FILE, "w", encoding="utf-8") as file:
        json.dump(failed_files, file, indent=4)
    # Final statistics.
    stats = index.describe_index_stats()
    logging.info("========== INGESTION SUMMARY ==========")
    logging.info("Total files found: %s", len(files))
    logging.info("Successfully cached: %s", len(updated_cache))
    logging.info("Failed operations: %s", len(failed_files))
    logging.info("Pinecone statistics: %s", stats)
if __name__ == "__main__":
    main()


