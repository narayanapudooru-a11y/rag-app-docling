"""
pgvector Retriever
==================
Semantic search over document chunks stored by the ingestion pipeline.
"""

import json
from dataclasses import dataclass
from typing import Optional

import psycopg2
from psycopg2.extras import RealDictCursor
from sentence_transformers import SentenceTransformer

from pipeline import PipelineConfig, get_connection, SEARCH_FN


@dataclass
class SearchResult:
    id: int
    source: str
    page_no: Optional[int]
    section: Optional[str]
    text: str
    score: float
    metadata: dict


class Retriever:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.conn = get_connection(cfg)
        self.model = SentenceTransformer(cfg.embed_model)
        self._op = SEARCH_FN[cfg.distance_metric]

    def search(
        self,
        query: str,
        top_k: int = 5,
        source_filter: Optional[str] = None,
        section_filter: Optional[str] = None,
    ) -> list[SearchResult]:
        """
        Perform ANN similarity search.

        Args:
            query:          Natural-language query string.
            top_k:          Number of results to return.
            source_filter:  Optional substring match on the source column.
            section_filter: Optional substring match on the section column.

        Returns:
            List of SearchResult ordered by similarity (best first).
        """
        vec = self.model.encode(query, normalize_embeddings=True).tolist()
        vec_str = "[" + ",".join(str(v) for v in vec) + "]"

        where_clauses = []
        params: list = [vec_str]

        if source_filter:
            where_clauses.append("source ILIKE %s")
            params.append(f"%{source_filter}%")
        if section_filter:
            where_clauses.append("section ILIKE %s")
            params.append(f"%{section_filter}%")

        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        params.append(top_k)

        sql = f"""
            SELECT
                id,
                source,
                page_no,
                section,
                text,
                metadata,
                embedding {self._op} %s::vector AS score
            FROM {self.cfg.pg_table}
            {where_sql}
            ORDER BY score
            LIMIT %s;
        """

        with self.conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

        return [
            SearchResult(
                id=r["id"],
                source=r["source"],
                page_no=r["page_no"],
                section=r["section"],
                text=r["text"],
                score=float(r["score"]),
                metadata=r["metadata"] if isinstance(r["metadata"], dict)
                         else json.loads(r["metadata"] or "{}"),
            )
            for r in rows
        ]

    def close(self):
        self.conn.close()


# ---------------------------------------------------------------------------
# Quick CLI demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Query the pgvector store.")
    parser.add_argument("query", help="Search query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--source", default=None, help="Filter by source substring")
    parser.add_argument("--section", default=None, help="Filter by section substring")
    args = parser.parse_args()

    cfg = PipelineConfig()
    retriever = Retriever(cfg)

    results = retriever.search(
        args.query, top_k=args.top_k,
        source_filter=args.source,
        section_filter=args.section,
    )

    print(f"\n{'─'*70}")
    print(f"Query: {args.query}")
    print(f"{'─'*70}")
    for i, r in enumerate(results, 1):
        print(f"\n[{i}] score={r.score:.4f}  source={r.source}")
        if r.section:
            print(f"    section: {r.section}")
        if r.page_no:
            print(f"    page: {r.page_no}")
        print(f"    {r.text[:300]}{'…' if len(r.text) > 300 else ''}")

    retriever.close()