from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader


@dataclass
class Page:
    text: str
    page: int | None  # None for formats without pages


def load_file(path: Path) -> list[Page]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(path)
        return [Page(p.extract_text() or "", i + 1) for i, p in enumerate(reader.pages)]
    if suffix == ".docx":
        doc = DocxDocument(path)
        return [Page("\n".join(p.text for p in doc.paragraphs), None)]
    if suffix in {".txt", ".md"}:
        return [Page(path.read_text(encoding="utf-8"), None)]
    raise ValueError(f"Unsupported file type: {suffix}")
