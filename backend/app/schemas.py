from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class Source(BaseModel):
    number: int
    filename: str
    page: int | None
    snippet: str
    score: float


class AskResponse(BaseModel):
    answer: str
    found: bool
    sources: list[Source]
    latency_ms: int


class IngestResponse(BaseModel):
    document_id: int
    filename: str
    chunks: int
    skipped: bool
