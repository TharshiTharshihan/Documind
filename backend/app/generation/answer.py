from functools import lru_cache

from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field

from app.config import get_settings
from app.generation.prompts import SYSTEM_PROMPT, format_sources
from app.retrieval.search import SearchResult


class LLMAnswer(BaseModel):
    answer: str = Field(description="The answer, with [n] citations after each claim")
    cited_sources: list[int] = Field(description="Source numbers actually used in the answer")
    found: bool = Field(description="False if the sources do not contain the answer")


@lru_cache
def _llm():
    s = get_settings()
    return init_chat_model(s.chat_model, google_api_key=s.google_api_key).with_structured_output(LLMAnswer)


def generate_answer(question: str, results: list[SearchResult]) -> LLMAnswer:
    if not results:
        return LLMAnswer(answer="No documents have been ingested yet.", cited_sources=[], found=False)
    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", f"Sources:\n\n{format_sources(results)}\n\nQuestion: {question}"),
    ]
    return _llm().invoke(messages)
