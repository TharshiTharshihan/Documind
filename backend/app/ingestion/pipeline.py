import hashlib
from pathlib import Path

from app.config import get_settings
from app.db import get_conn
from app.embeddings import embed_documents
from app.ingestion.chunker import chunk_pages
from app.ingestion.loaders import load_file


def ingest_file(path: Path, filename: str | None = None) -> dict:
    settings = get_settings()
    filename = filename or path.name
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    with get_conn() as conn:
        existing = conn.execute("SELECT id FROM documents WHERE sha256 = %s", (sha256,)).fetchone()
        if existing:
            return {"document_id": existing[0], "filename": filename, "chunks": 0, "skipped": True}

        chunks = chunk_pages(load_file(path), settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            raise ValueError(f"No text found in {filename} (is it a scanned PDF?)")
        vectors = embed_documents([c.content for c in chunks])

        doc_id = conn.execute(
            "INSERT INTO documents (filename, sha256) VALUES (%s, %s) RETURNING id",
            (filename, sha256),
        ).fetchone()[0]
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (document_id, chunk_index, page, content, embedding) "
                "VALUES (%s, %s, %s, %s, %s)",
                [(doc_id, c.index, c.page, c.content, v) for c, v in zip(chunks, vectors)],
            )
    return {"document_id": doc_id, "filename": filename, "chunks": len(chunks), "skipped": False}
