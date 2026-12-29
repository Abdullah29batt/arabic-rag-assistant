"""Pluggable embeddings: local sentence-transformers or Azure OpenAI."""

from typing import Protocol

from src.config import Settings


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class LocalEmbedder:
    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)
        # E5 models are trained with these prefixes and lose accuracy without them.
        e5 = "e5" in model.lower()
        self.query_prefix, self.doc_prefix = ("query: ", "passage: ") if e5 else ("", "")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(
            [self.doc_prefix + t for t in texts],
            normalize_embeddings=True, batch_size=32, show_progress_bar=len(texts) > 100,
        ).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(
            self.query_prefix + text, normalize_embeddings=True, show_progress_bar=False
        ).tolist()


class AzureOpenAIEmbedder:
    def __init__(self, s: Settings):
        s.require("azure_openai_endpoint", "azure_openai_api_key", "azure_openai_embedding_deployment")
        from openai import AzureOpenAI

        self.client = AzureOpenAI(
            azure_endpoint=s.azure_openai_endpoint,
            api_key=s.azure_openai_api_key.get_secret_value(),
            api_version=s.azure_openai_api_version,
        )
        self.deployment = s.azure_openai_embedding_deployment

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), 64):
            data = self.client.embeddings.create(model=self.deployment, input=texts[i:i + 64]).data
            vectors += [d.embedding for d in sorted(data, key=lambda d: d.index)]
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def get_embedder(s: Settings) -> Embedder:
    return AzureOpenAIEmbedder(s) if s.embedding_provider == "azure" else LocalEmbedder(s.embedding_model)
