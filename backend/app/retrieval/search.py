from dataclasses import dataclass

from app.db import get_conn
from app.embeddings import embed_query


@dataclass
class SearchResult:
    chunk_id: int
    filename: str
    page: int | None
    content: str
    score: float


def vector_search(query: str, k: int) -> list[SearchResult]:
    qvec = embed_query(query)
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT c.id, d.filename, c.page, c.content,
                   1 - (c.embedding <=> %s) AS score
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            ORDER BY c.embedding <=> %s
            LIMIT %s
            """,
            (qvec, qvec, k),
        ).fetchall()
    return [SearchResult(*row) for row in rows]
