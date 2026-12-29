"""Vector search followed by cross-encoder reranking."""

from typing import Protocol

from src.config import Settings
from src.embeddings import Embedder, get_embedder
from src.schemas import Lang, ScoredChunk
from src.text import normalize
from src.vectorstore import VectorStore, get_vector_store


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model: str):
        from sentence_transformers import CrossEncoder
        from torch.nn import Sigmoid

        self.model = CrossEncoder(model, max_length=512)
        self.activation = Sigmoid()  # map raw logits to 0..1

    def score(self, query: str, passages: list[str]) -> list[float]:
        return self.model.predict(
            [(query, p) for p in passages], activation_fn=self.activation, show_progress_bar=False
        ).tolist()


class Retriever:
    def __init__(self, settings: Settings, embedder: Embedder, store: VectorStore, reranker: Reranker | None):
        self.s, self.embedder, self.store, self.reranker = settings, embedder, store, reranker

    def search(self, query: str, lang: Lang | None = None, top_k: int | None = None) -> list[ScoredChunk]:
        k = top_k or self.s.top_k
        hits = self.store.query(self.embedder.embed_query(normalize(query)), max(k, self.s.retrieve_k), lang)
        if self.reranker and hits:
            scores = self.reranker.score(query, [f"{h.chunk.section}\n{h.chunk.text}" for h in hits])
            for hit, score in zip(hits, scores, strict=True):
                hit.rerank_score = score
            hits.sort(key=lambda h: h.rerank_score, reverse=True)
        return hits[:k]

    def confidence(self, hits: list[ScoredChunk]) -> tuple[float, bool]:
        """Return (score of the best passage, whether it clears the threshold)."""
        if not hits:
            return 0.0, False
        if self.reranker:
            score, threshold = hits[0].rerank_score, self.s.min_rerank_score
        else:
            score, threshold = hits[0].vector_score, self.s.min_vector_score
        return min(max(score, 0.0), 1.0), score >= threshold


def build_retriever(s: Settings) -> Retriever:
    reranker = CrossEncoderReranker(s.reranker_model) if s.reranker == "local" else None
    return Retriever(s, get_embedder(s), get_vector_store(s), reranker)
