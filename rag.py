import os

import voyageai
import lancedb
import anthropic
from dotenv import load_dotenv

load_dotenv()

_vo = voyageai.Client(api_key=os.environ["VOYAGE_API_KEY"])
_claude = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

EMBEDDING_MODEL = "voyage-3"
LLM_MODEL = "claude-haiku-4-5-20251001"
LANCEDB_PATH = os.getenv("LANCEDB_PATH", "./lancedb_data")
TABLE_NAME = "pdf_chunks"
TOP_K = 5


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def _embed_query(query: str) -> list[float]:
    result = _vo.embed([query], model=EMBEDDING_MODEL, input_type="query")
    return result.embeddings[0]


def _retrieve(query_vector: list[float]) -> list[dict]:
    db = lancedb.connect(LANCEDB_PATH)
    table = db.open_table(TABLE_NAME)
    rows = (
        table.search(query_vector)
        .limit(TOP_K)
        .to_pandas()
    )
    return rows[["file_name", "page", "text"]].to_dict(orient="records")


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

_SYSTEM = (
    "You are a helpful assistant that answers questions strictly based on the "
    "provided document context. If the answer is not present in the context, "
    "say so clearly rather than guessing."
)


def _build_prompt(question: str, chunks: list[dict]) -> str:
    context_blocks = "\n\n".join(
        f"[{c['file_name']} — Page {c['page']}]\n{c['text']}"
        for c in chunks
    )
    return (
        f"<context>\n{context_blocks}\n</context>\n\n"
        f"<question>\n{question}\n</question>"
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def query_rag(question: str) -> dict:
    """Embed query → retrieve top-k chunks → answer with Claude Haiku.

    Returns {"answer": str, "sources": [{"page": int, "text": str, "file_name": str}]}
    """
    query_vector = _embed_query(question)
    chunks = _retrieve(query_vector)

    if not chunks:
        return {
            "answer": "No relevant content found in the uploaded documents.",
            "sources": [],
        }

    message = _claude.messages.create(
        model=LLM_MODEL,
        max_tokens=1024,
        system=_SYSTEM,
        messages=[{"role": "user", "content": _build_prompt(question, chunks)}],
    )

    return {
        "answer": message.content[0].text,
        "sources": [
            {"file_name": c["file_name"], "page": c["page"], "text": c["text"][:300]}
            for c in chunks
        ],
    }
