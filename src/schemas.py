"""Data shapes shared by every layer."""

from typing import Literal

from pydantic import BaseModel, Field

Lang = Literal["ar", "en"]


class Chunk(BaseModel):
    id: str
    source: str
    page: int
    section: str = ""
    language: Lang
    text: str  # original wording: shown to the user and the LLM
    search_text: str  # normalized wording: embedded
    position: int = 0  # order inside the document
    overlap: int = 0  # leading characters repeated from the previous chunk
    flagged: bool = False  # looks like a prompt injection; never sent to the LLM


class ScoredChunk(BaseModel):
    chunk: Chunk
    vector_score: float
    rerank_score: float | None = None


class LLMAnswer(BaseModel):
    """What the model must return. It cites passage numbers, never file names."""

    answer: str
    citations: list[int] = Field(default_factory=list)
    refused: bool = False


class Citation(BaseModel):
    source: str
    page: int
    section: str = ""
    snippet: str = ""


RefusalReason = Literal[
    "low_confidence", "prompt_injection", "model_refused", "no_valid_citation", "invalid_output"
]


class RAGResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    refused: bool
    refusal_reason: RefusalReason | None = None
    language: Lang
    request_id: str
