import os
import uuid
from pathlib import Path

import fitz  # PyMuPDF
import lancedb
import pyarrow as pa
import voyageai
from dotenv import load_dotenv

load_dotenv()

_vo = voyageai.Client(api_key=os.environ["VOYAGE_API_KEY"])

EMBEDDING_MODEL = "voyage-3"
EMBEDDING_DIM = 1024
LANCEDB_PATH = os.getenv("LANCEDB_PATH", "./lancedb_data")
TABLE_NAME = "pdf_chunks"
CHUNK_SIZE = 500   # words per chunk
CHUNK_OVERLAP = 50 # words overlap between consecutive chunks
EMBED_BATCH = 100  # max texts per Gemini embed call

_SCHEMA = pa.schema([
    pa.field("chunk_id", pa.string()),
    pa.field("file_name", pa.string()),
    pa.field("page", pa.int32()),
    pa.field("text", pa.string()),
    pa.field("vector", pa.list_(pa.float32(), EMBEDDING_DIM)),
])


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def _extract_pages(file_path: str) -> list[dict]:
    doc = fitz.open(file_path)
    pages = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if text:
            pages.append({"page": i, "text": text})
    doc.close()
    return pages


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _chunk(text: str) -> list[str]:
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = min(start + CHUNK_SIZE, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def _build_chunks(pages: list[dict], file_name: str) -> list[dict]:
    chunks = []
    for p in pages:
        for text in _chunk(p["text"]):
            chunks.append({
                "chunk_id": str(uuid.uuid4()),
                "file_name": file_name,
                "page": p["page"],
                "text": text,
            })
    return chunks


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def _embed_batch(texts: list[str]) -> list[list[float]]:
    result = _vo.embed(texts, model=EMBEDDING_MODEL, input_type="document")
    return result.embeddings


def _embed_all(texts: list[str]) -> list[list[float]]:
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        vectors.extend(_embed_batch(texts[i : i + EMBED_BATCH]))
    return vectors


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def _get_or_create_table(db: lancedb.LanceDBConnection) -> lancedb.table.Table:
    if TABLE_NAME in db.table_names():
        return db.open_table(TABLE_NAME)
    return db.create_table(TABLE_NAME, schema=_SCHEMA)


def _store(chunks: list[dict]) -> None:
    db = lancedb.connect(LANCEDB_PATH)
    table = _get_or_create_table(db)

    file_name = chunks[0]["file_name"]
    # Remove stale records for this file before re-ingesting
    try:
        table.delete(f"file_name = '{file_name}'")
    except Exception:
        pass

    table.add(chunks)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ingest_pdf(file_path: str) -> dict:
    """Extract → chunk → embed → store. Returns {"pages": int, "chunks": int}."""
    file_name = Path(file_path).name

    pages = _extract_pages(file_path)
    if not pages:
        raise ValueError(f"No extractable text found in {file_name}")

    chunks = _build_chunks(pages, file_name)

    texts = [c["text"] for c in chunks]
    vectors = _embed_all(texts)

    for chunk, vector in zip(chunks, vectors):
        chunk["vector"] = [float(v) for v in vector]

    _store(chunks)

    return {"pages": len(pages), "chunks": len(chunks)}
