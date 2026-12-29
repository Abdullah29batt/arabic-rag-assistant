"""All settings come from environment variables or a local .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8", env_ignore_empty=True, extra="ignore"
    )

    # Paths
    docs_dir: Path = ROOT / "data" / "docs"
    chroma_dir: Path = ROOT / "data" / "chroma"
    audit_log: Path = ROOT / "logs" / "audit.jsonl"

    # Chunking (characters, not tokens: ~900 chars stays below e5's 512-token limit)
    chunk_chars: int = 900
    chunk_overlap: int = 150

    # Swappable components
    embedding_provider: Literal["local", "azure"] = "local"
    vector_store: Literal["chroma", "azure"] = "chroma"
    reranker: Literal["local", "none"] = "local"
    llm_provider: Literal["ollama", "gemini", "azure"] = "ollama"

    embedding_model: str = "intfloat/multilingual-e5-small"
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    collection: str = "approved-docs"

    # Retrieval. The two thresholds are on different scales: reranker probability
    # vs. raw cosine similarity (used only when RERANKER=none).
    retrieve_k: int = 20
    top_k: int = 5
    min_rerank_score: float = 0.5
    min_vector_score: float = 0.86

    # LLMs
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_num_ctx: int = 8192
    ollama_max_tokens: int = 1024  # stops a looping model from hanging a request
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-flash-latest"
    llm_timeout_s: float = 180

    # Azure (optional)
    azure_openai_endpoint: str | None = None
    azure_openai_api_key: SecretStr | None = None
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_chat_deployment: str | None = None
    azure_openai_embedding_deployment: str | None = None
    azure_search_endpoint: str | None = None
    azure_search_api_key: SecretStr | None = None

    # API
    api_key: SecretStr | None = None  # if set, /ask requires the X-API-Key header

    def require(self, *names: str) -> None:
        """Fail early, naming the missing variables, never their values."""
        missing = [n.upper() for n in names if not getattr(self, n)]
        if missing:
            raise RuntimeError(f"Missing configuration: {', '.join(missing)} (see .env.example)")


@lru_cache
def get_settings() -> Settings:
    return Settings()
