from app.ingestion.chunker import chunk_pages
from app.ingestion.loaders import Page


def test_chunks_respect_size_and_keep_page_numbers():
    pages = [Page("word " * 500, 1), Page("other " * 10, 2)]
    chunks = chunk_pages(pages, size=200, overlap=20)

    assert all(len(c.content) <= 200 for c in chunks)
    assert chunks[-1].page == 2
    assert [c.index for c in chunks] == list(range(len(chunks)))
