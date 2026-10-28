from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.loaders import Page


@dataclass
class Chunk:
    index: int
    page: int | None
    content: str


def chunk_pages(pages: list[Page], size: int, overlap: int) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    chunks: list[Chunk] = []
    for page in pages:
        for piece in splitter.split_text(page.text):
            if piece.strip():
                chunks.append(Chunk(index=len(chunks), page=page.page, content=piece.strip()))
    return chunks
