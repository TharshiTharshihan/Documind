from functools import lru_cache

import numpy as np
from google import genai
from google.genai import types

from app.config import get_settings

import logging
import time

from google.genai import errors


BATCH_SIZE = 100  # Gemini accepts up to 100 texts per request

MAX_RETRIES = 5

logger = logging.getLogger(__name__)



@lru_cache
def _client() -> genai.Client:
    return genai.Client(api_key=get_settings().google_api_key)


def _embed_batch(batch: list[str], task_type: str):
    settings = get_settings()
    for attempt in range(MAX_RETRIES):
        try:
            return _client().models.embed_content(
                model=settings.embedding_model,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=settings.embedding_dim,
                ),
            )
        except errors.ClientError as e:
            if e.code != 429 or attempt == MAX_RETRIES - 1:
                raise
            wait = 20 * 2 ** attempt  # 20s, 40s, 80s, 160s
            logger.warning("Rate limited by Gemini, retrying in %ss (attempt %s/%s)", wait, attempt + 1, MAX_RETRIES)
            time.sleep(wait)



def _embed(texts: list[str], task_type: str) -> list[np.ndarray]:
    
    vectors: list[np.ndarray] = []
    for start in range(0, len(texts), BATCH_SIZE):
        result = _embed_batch(texts[start:start + BATCH_SIZE], task_type)

        
        for e in result.embeddings:
            v = np.array(e.values, dtype=np.float32)
            vectors.append(v / np.linalg.norm(v))  # shortened vectors must be re-normalised
    return vectors


def embed_documents(texts: list[str]) -> list[np.ndarray]:
    return _embed(texts, "RETRIEVAL_DOCUMENT")


def embed_query(text: str) -> np.ndarray:
    return _embed([text], "RETRIEVAL_QUERY")[0]
