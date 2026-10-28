import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import Request
from fastapi.responses import JSONResponse
from google.genai import errors as genai_errors

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.config import get_settings
from app.db import init_db
from app.generation.answer import generate_answer
from app.ingestion.pipeline import ingest_file
from app.retrieval.search import vector_search
from app.schemas import AskRequest, AskResponse, IngestResponse, Source

ALLOWED = {".pdf", ".docx", ".txt", ".md"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()  # create tables on startup
    yield


app = FastAPI(title="DocuMind", version="0.1.0", lifespan=lifespan)

@app.exception_handler(genai_errors.APIError)
async def gemini_error_handler(request: Request, exc: genai_errors.APIError):
    status = 429 if exc.code == 429 else 502
    return JSONResponse(status_code=status, content={"detail": f"Gemini API error: {exc.message}"})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(400, f"Unsupported file type '{suffix}'. Allowed: {sorted(ALLOWED)}")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(await file.read())
        try:
            return await run_in_threadpool(ingest_file, path, file.filename)
        except ValueError as e:
            raise HTTPException(422, str(e))


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    start = time.perf_counter()
    results = vector_search(req.question, req.top_k or get_settings().top_k)
    llm_answer = generate_answer(req.question, results)
    sources = [
        Source(number=n, filename=r.filename, page=r.page, snippet=r.content[:300], score=round(r.score, 3))
        for n, r in enumerate(results, start=1)
        if n in llm_answer.cited_sources
    ]
    return AskResponse(
        answer=llm_answer.answer,
        found=llm_answer.found,
        sources=sources,
        latency_ms=int((time.perf_counter() - start) * 1000),
    )
