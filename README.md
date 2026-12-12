# RAG Document Pipeline

A local document ingestion and semantic-search application built with Docling, Sentence Transformers, and PostgreSQL pgvector.

The pipeline converts documents into chunks, generates embeddings, and stores them in PostgreSQL. The retriever embeds search queries and finds the most similar chunks.

## Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)
- PostgreSQL with the `pgvector` extension

## Setup

Install dependencies:

```powershell
uv sync
```

Create a `.env` file in the project directory:

```dotenv
PG_HOST=localhost
PG_PORT=5432
PG_DB=vectordb
PG_USER=postgres
PG_PASSWORD=your-password
PG_TABLE=document_chunks
EMBED_MODEL=BAAI/bge-small-en-v1.5
EMBED_DIM=384
CHUNK_MAX_TOKENS=256
PG_INDEX_TYPE=hnsw
PG_DISTANCE=cosine
```

The database user must be able to create the pgvector extension and database tables.

## Ingest Documents

Ingest one or more files or URLs:

```powershell
uv run pipeline.py "path\to\document.pdf"
```

```powershell
uv run pipeline.py "document.pdf" "document.docx" "https://example.com/page.html"
```

Supported source types include PDF, DOCX, HTML, PPTX, and other formats supported by Docling.

Useful ingestion options:

```text
--table TEXT       PostgreSQL table name
--pg-host TEXT     PostgreSQL host
--pg-port INTEGER  PostgreSQL port
--pg-db TEXT       PostgreSQL database name
--pg-user TEXT     PostgreSQL user
--pg-password TEXT PostgreSQL password
--model TEXT       Sentence Transformers model
--dim INTEGER      Embedding dimension
--tokens INTEGER   Maximum tokens per chunk
--index hnsw|ivfflat
--metric cosine|l2|ip
```

Example:

```powershell
uv run pipeline.py "documents\report.pdf" --table document_chunks --index hnsw --metric cosine
```

The pipeline creates the pgvector extension, table, and vector index automatically if they do not already exist.

## Search

Run a semantic search:

```powershell
uv run retriever.py "What are the main findings?"
```

Control result count and filter by source or section:

```powershell
uv run retriever.py "What are the main findings?" --top-k 10
uv run retriever.py "conclusion" --source "report.pdf"
uv run retriever.py "methodology" --section "Introduction"
```

Retriever options:

```text
query             Search query
--top-k INTEGER   Number of results to return (default: 5)
--source TEXT     Filter sources containing this substring
--section TEXT    Filter sections containing this substring
```

## Running Checks

Validate imports:

```powershell
uv run validate_import.py
```