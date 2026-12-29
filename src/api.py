"""HTTP API: uvicorn src.api:app"""

import logging
import secrets
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, StringConstraints

from src.config import get_settings
from src.llm import LLMError
from src.rag import RAGPipeline, get_pipeline
from src.schemas import RAGResponse
from src.vectorstore import IndexNotReady

log = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=2000)]


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_pipeline()  # load the models before accepting traffic
    yield


app = FastAPI(title="Arabic RAG Assistant", version="1.0.0", lifespan=lifespan)


def check_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    expected = get_settings().api_key
    if expected and not secrets.compare_digest((x_api_key or "").encode(), expected.get_secret_value().encode()):
        raise HTTPException(401, "Invalid or missing X-API-Key")


Pipeline = Annotated[RAGPipeline, Depends(get_pipeline)]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", dependencies=[Depends(check_key)])
def ask(body: AskRequest, pipeline: Pipeline) -> RAGResponse:
    try:
        return pipeline.ask(body.question)
    except (IndexNotReady, LLMError) as e:
        log.warning("ask failed: %s", e)
        raise HTTPException(503, str(e)) from e
