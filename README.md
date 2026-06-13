# PDFSUMMARY

A Retrieval-Augmented Generation (RAG) pipeline that accepts eBooks/PDFs, generates embeddings, stores them in a vector database, and answers user queries based on the uploaded documents.

## Features

- UI to upload ebook and search query 
- Upload PDFs or eBooks
- Extract text and preprocess document content
- Generate vector embeddings for document chunks
- Store embeddings in a vector database (e.g., FAISS, Milvus, Pinecone)
- Retrieve relevant passages and produce answers using RAG

## How it works

1. User uploads a PDF/eBook.
2. The system extracts text and splits it into chunks.
3. An embedding model converts chunks to vectors.
4. Vectors are stored in a vector DB for fast similarity search.
5. On user query, the system retrieves relevant chunks and generates a response using those passages.

## Supported input

- PDF (.pdf)
- eBook formats (future: EPUB, MOBI — currently PDF recommended)

## Components (examples)

- Text extraction: PyMuPDF, pdfminer.six
- Embeddings: gemini-embedding-001
- Vector DB: LanceDB
- RAG / LLM: claude haiku

## Installation (example)

Create a Python virtual environment and install required packages (example):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Basic usage

- Upload a PDF through the app or provide a file path to the ingestion script.
- Run the ingestion to extract text and create/store embeddings.
- Ask queries via the query endpoint or CLI; the system returns answers grounded in uploaded documents.

## Configuration

- Provide API keys and vector DB connection details via environment variables or a config file.
- Recommended env vars: `ANTHROPIC_API_KEY`, `VECTOR_DB_URL`, `VECTOR_DB_API_KEY` (if applicable)

## Development

- Run the ingestion script for local testing.
- Run a local dev server to test upload and query flows.

## Roadmap

- Add support for more eBook formats (EPUB, MOBI)
- Add chunking strategies and configurable preprocessing
- Add unit/integration tests and CI

## Contributing

Contributions welcome — open an issue or submit a PR.

## License

Specify license here (e.g., MIT).


