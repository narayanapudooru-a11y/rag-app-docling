"""
Docling → pgvector Data Ingestion Pipeline
==========================================
Converts documents (PDF, DOCX, HTML, etc.) into semantic chunks,
embeds them, and stores them in a PostgreSQL pgvector table.
"""

import os
import json
import hashlib
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.backend_options import PdfBackendOptions
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    # PostgreSQL connection
    pg_host: str = os.getenv("PG_HOST", "localhost")
    pg_port: int = int(os.getenv("PG_PORT", "5432"))
    pg_db: str = os.getenv("PG_DB", "vectordb")
    pg_user: str = os.getenv("PG_USER", "postgres")
    pg_password: str = os.getenv("PG_PASSWORD", "")
    pg_table: str = os.getenv("PG_TABLE", "document_chunks")

    # Embedding model (any sentence-transformers compatible model)
    embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    embed_dim: int = int(os.getenv("EMBED_DIM", "384"))

    # Chunking
    chunk_max_tokens: int = int(os.getenv("CHUNK_MAX_TOKENS", "256"))
    chunk_merge_peers: bool = True

    # Index type: "hnsw" or "ivfflat"
    index_type: str = os.getenv("PG_INDEX_TYPE", "hnsw")
    # Distance metric: "cosine", "l2", "ip"
    distance_metric: str = os.getenv("PG_DISTANCE", "cosine")

    # Source paths / URLs to ingest (populated at runtime)
    sources: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------

METRIC_OPS = {
    "cosine": "vector_cosine_ops",
    "l2":     "vector_l2_ops",
    "ip":     "vector_ip_ops",
}

SEARCH_FN = {
    "cosine": "<=>",
    "l2":     "<->",
    "ip":     "<#>",
}


def get_connection(cfg: PipelineConfig):
    return psycopg2.connect(
        host=cfg.pg_host,
        port=cfg.pg_port,
        dbname=cfg.pg_db,
        user=cfg.pg_user,
        password=cfg.pg_password,
    )


def setup_schema(conn, cfg: PipelineConfig) -> None:
    """Create the pgvector extension and chunks table if they don't exist."""
    ops = METRIC_OPS[cfg.distance_metric]
    index_type = cfg.index_type.upper()
    table = cfg.pg_table

    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {table} (
                id          BIGSERIAL PRIMARY KEY,
                doc_id      TEXT        NOT NULL,   -- sha256 of source path/URL
                chunk_index INTEGER     NOT NULL,   -- ordinal within doc
                source      TEXT        NOT NULL,   -- original file path / URL
                page_no     INTEGER,                -- page number (if available)
                section     TEXT,                   -- heading path, e.g. "1 > 1.2"
                text        TEXT        NOT NULL,
                metadata    JSONB,
                embedding   vector({cfg.embed_dim}) NOT NULL,
                created_at  TIMESTAMPTZ DEFAULT now(),
                UNIQUE (doc_id, chunk_index)
            );
        """)

        # Vector index
        if cfg.index_type == "hnsw":
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS {table}_embedding_hnsw
                ON {table}
                USING hnsw (embedding {ops})
                WITH (m = 16, ef_construction = 64);
            """)
        else:
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS {table}_embedding_ivfflat
                ON {table}
                USING ivfflat (embedding {ops})
                WITH (lists = 100);
            """)

        # Fast lookup by source document
        cur.execute(f"""
            CREATE INDEX IF NOT EXISTS {table}_doc_id_idx
            ON {table} (doc_id);
        """)

    conn.commit()
    log.info("Schema ready (table=%s, index=%s, metric=%s)",
             table, cfg.index_type, cfg.distance_metric)


# ---------------------------------------------------------------------------
# Docling conversion & chunking
# ---------------------------------------------------------------------------

def convert_document(source: str) -> object:
    """Run Docling converter on a file path or URL."""
    default_converter = DocumentConverter()
    try:
        result = default_converter.convert(source, page_range="1-4")  # Limit to first 4 pages for faster fallback on large PDFs
        return result.document   # DoclingDocument
    except Exception as exc:
        log.warning(
            "Default document conversion failed for %s: %s. Retrying with lightweight PDF parser.",
            source,
            exc,
        )

    fallback_converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=PdfPipelineOptions(
                    do_ocr=False,
                    do_table_structure=False,
                    force_backend_text=True,
                ),
                backend=PyPdfiumDocumentBackend,
                backend_options=PdfBackendOptions(),
            )
        }
    )
    result = fallback_converter.convert(source)
    return result.document   # DoclingDocument


def chunk_document(doc, cfg: PipelineConfig) -> list[dict]:
    """
    Apply HybridChunker and return a list of chunk dicts with text + metadata.
    """
    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(cfg.embed_model),
        max_tokens=cfg.chunk_max_tokens,
    )
    chunker = HybridChunker(
        tokenizer=tokenizer,
        merge_peers=cfg.chunk_merge_peers,
    )

    chunks = []
    for idx, chunk in enumerate(chunker.chunk(doc)):
        # Serialise chunk to dict for easy introspection
        meta = chunk.meta.export_json_dict() if chunk.meta else {}

        # Extract heading path (e.g. "Introduction > Background")
        headings = meta.get("headings", [])
        section = " > ".join(headings) if headings else None

        # Best-effort page number
        page_no = None
        prov = meta.get("doc_items", [])
        if prov:
            prov_item = prov[0]
            locs = prov_item.get("prov", [])
            if locs:
                page_no = locs[0].get("page_no")

        chunks.append({
            "chunk_index": idx,
            "text": chunk.text,
            "section": section,
            "page_no": page_no,
            "metadata": meta,
        })

    return chunks


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

class Embedder:
    def __init__(self, model_name: str):
        log.info("Loading embedding model: %s", model_name)
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 20,
        )
        return vectors.tolist()


# ---------------------------------------------------------------------------
# Upsert helpers
# ---------------------------------------------------------------------------

def doc_id(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()


def upsert_chunks(conn, cfg: PipelineConfig,
                  source: str, chunks: list[dict],
                  embeddings: list[list[float]]) -> int:
    """Bulk-upsert chunks into pgvector. Returns number of rows inserted."""
    table = cfg.pg_table
    did = doc_id(source)

    rows = [
        (
            did,
            ch["chunk_index"],
            source,
            ch.get("page_no"),
            ch.get("section"),
            ch["text"],
            json.dumps(ch["metadata"]),
            emb,
        )
        for ch, emb in zip(chunks, embeddings)
    ]

    sql = f"""
        INSERT INTO {table}
            (doc_id, chunk_index, source, page_no, section, text, metadata, embedding)
        VALUES %s
        ON CONFLICT (doc_id, chunk_index) DO UPDATE SET
            text      = EXCLUDED.text,
            metadata  = EXCLUDED.metadata,
            embedding = EXCLUDED.embedding,
            created_at = now();
    """

    template = "(%s, %s, %s, %s, %s, %s, %s, %s::vector)"

    with conn.cursor() as cur:
        execute_values(cur, sql, rows, template=template)
    conn.commit()
    return len(rows)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def ingest(sources: list[str], cfg: PipelineConfig) -> None:
    conn = get_connection(cfg)
    setup_schema(conn, cfg)
    embedder = Embedder(cfg.embed_model)

    total_chunks = 0

    for source in sources:
        log.info("── Processing: %s", source)
        try:
            doc = convert_document(source)
        except Exception as exc:
            log.error("Conversion failed for %s: %s", source, exc)
            continue

        chunks = chunk_document(doc, cfg)
        if not chunks:
            log.warning("No chunks produced for %s", source)
            continue

        texts = [ch["text"] for ch in chunks]
        embeddings = embedder.embed(texts)

        inserted = upsert_chunks(conn, cfg, source, chunks, embeddings)
        total_chunks += inserted
        log.info("   ✓ %d chunks upserted (source=%s)", inserted, source)

    conn.close()
    log.info("Pipeline complete. Total chunks: %d", total_chunks)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Ingest documents via Docling into pgvector."
    )
    parser.add_argument(
        "sources", nargs="+",
        help="File paths or URLs to ingest (PDF, DOCX, HTML, PPTX, …)",
    )
    parser.add_argument("--table", default=os.getenv("PG_TABLE", "document_chunks"))
    parser.add_argument("--pg-host", default=os.getenv("PG_HOST", "localhost"),
                        help="PostgreSQL host")
    parser.add_argument("--pg-port", type=int, default=int(os.getenv("PG_PORT", "5432")),
                        help="PostgreSQL port")
    parser.add_argument("--pg-db", default=os.getenv("PG_DB", "vectordb"),
                        help="PostgreSQL database name")
    parser.add_argument("--pg-user", default=os.getenv("PG_USER", "postgres"),
                        help="PostgreSQL user")
    parser.add_argument("--pg-password", default=os.getenv("PG_PASSWORD", ""),
                        help="PostgreSQL password")
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--tokens", type=int, default=256,
                        help="Max tokens per chunk")
    parser.add_argument("--index", choices=["hnsw", "ivfflat"], default="hnsw")
    parser.add_argument("--metric", choices=["cosine", "l2", "ip"], default="cosine")
    args = parser.parse_args()

    cfg = PipelineConfig(
        pg_host=args.pg_host,
        pg_port=args.pg_port,
        pg_db=args.pg_db,
        pg_user=args.pg_user,
        pg_password=args.pg_password,
        pg_table=args.table,
        embed_model=args.model,
        embed_dim=args.dim,
        chunk_max_tokens=args.tokens,
        index_type=args.index,
        distance_metric=args.metric,
    )

    ingest(args.sources, cfg)