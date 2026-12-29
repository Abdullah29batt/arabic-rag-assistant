"""Pluggable vector store: local ChromaDB or Azure AI Search."""

import re
from typing import Protocol

from src.config import Settings
from src.schemas import Chunk, Lang, ScoredChunk

BATCH = 500


class IndexNotReady(RuntimeError):
    """Nothing has been ingested yet for the current configuration."""

    def __init__(self) -> None:
        super().__init__("The index is empty. Run: python -m src.ingest")


class VectorStore(Protocol):
    def replace_all(self, chunks: list[Chunk], vectors: list[list[float]]) -> None: ...
    def query(self, vector: list[float], k: int, lang: Lang | None = None) -> list[ScoredChunk]: ...
    def get_page(self, source: str, page: int) -> list[Chunk]: ...
    def count(self) -> int: ...


def index_name(s: Settings) -> str:
    """One index per embedding model: vectors from different models must never mix."""
    model = s.azure_openai_embedding_deployment if s.embedding_provider == "azure" else s.embedding_model
    slug = re.sub(r"[^a-z0-9]+", "-", f"{s.collection}-{(model or '').split('/')[-1]}".lower())
    return slug.strip("-")[:63].strip("-")


class ChromaStore:
    def __init__(self, s: Settings):
        import chromadb

        self.client = chromadb.PersistentClient(
            path=str(s.chroma_dir), settings=chromadb.Settings(anonymized_telemetry=False)
        )
        self.name = index_name(s)

    def _exists(self) -> bool:
        # list_collections returns objects or plain names, depending on the version.
        return self.name in [getattr(c, "name", c) for c in self.client.list_collections()]

    def _collection(self):
        if not self._exists():
            raise IndexNotReady
        return self.client.get_collection(self.name, embedding_function=None)

    def replace_all(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if self._exists():
            self.client.delete_collection(self.name)
        col = self.client.create_collection(
            self.name, embedding_function=None, metadata={"hnsw:space": "cosine"}
        )
        for i in range(0, len(chunks), BATCH):
            part = chunks[i:i + BATCH]
            col.add(
                ids=[c.id for c in part],
                embeddings=vectors[i:i + BATCH],
                documents=[c.text for c in part],
                metadatas=[c.model_dump(exclude={"id", "text"}) for c in part],
            )

    def query(self, vector: list[float], k: int, lang: Lang | None = None) -> list[ScoredChunk]:
        where: dict = {"flagged": False}
        if lang:
            where = {"$and": [where, {"language": lang}]}
        r = self._collection().query(
            query_embeddings=[vector], n_results=k, where=where,
            include=["documents", "metadatas", "distances"],
        )
        return [
            ScoredChunk(chunk=Chunk(id=i, text=d, **m), vector_score=1 - dist)
            for i, d, m, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0], strict=True)
        ]

    def get_page(self, source: str, page: int) -> list[Chunk]:
        r = self._collection().get(
            where={"$and": [{"source": source}, {"page": page}]}, include=["documents", "metadatas"]
        )
        chunks = [Chunk(id=i, text=d, **m) for i, d, m in zip(r["ids"], r["documents"], r["metadatas"], strict=True)]
        return sorted(chunks, key=lambda c: c.position)

    def count(self) -> int:
        return self._collection().count() if self._exists() else 0


class AzureSearchStore:
    def __init__(self, s: Settings):
        s.require("azure_search_endpoint", "azure_search_api_key")
        from azure.core.credentials import AzureKeyCredential
        from azure.search.documents import SearchClient
        from azure.search.documents.indexes import SearchIndexClient

        cred = AzureKeyCredential(s.azure_search_api_key.get_secret_value())
        self.name = index_name(s)
        self.admin = SearchIndexClient(s.azure_search_endpoint, cred)
        self.client = SearchClient(s.azure_search_endpoint, self.name, cred)

    def _create(self, dimensions: int) -> None:
        from azure.search.documents.indexes import models as m

        kind = m.SearchFieldDataType
        fields = [
            m.SimpleField(name="id", type=kind.STRING, key=True),
            m.SimpleField(name="source", type=kind.STRING, filterable=True),
            m.SimpleField(name="page", type=kind.INT32, filterable=True),
            m.SimpleField(name="section", type=kind.STRING),
            m.SimpleField(name="language", type=kind.STRING, filterable=True),
            m.SimpleField(name="text", type=kind.STRING),
            m.SearchableField(name="search_text"),
            m.SimpleField(name="position", type=kind.INT32, sortable=True),
            m.SimpleField(name="overlap", type=kind.INT32),
            m.SimpleField(name="flagged", type=kind.BOOLEAN, filterable=True),
            m.SearchField(
                name="vector", type="Collection(Edm.Single)", searchable=True,
                vector_search_dimensions=dimensions, vector_search_profile_name="default",
            ),
        ]
        search = m.VectorSearch(
            algorithms=[m.HnswAlgorithmConfiguration(name="hnsw", parameters=m.HnswParameters(metric="cosine"))],
            profiles=[m.VectorSearchProfile(name="default", algorithm_configuration_name="hnsw")],
        )
        self.admin.create_index(m.SearchIndex(name=self.name, fields=fields, vector_search=search))

    def replace_all(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if self.name in list(self.admin.list_index_names()):
            self.admin.delete_index(self.name)
        self._create(len(vectors[0]))
        for i in range(0, len(chunks), BATCH):
            results = self.client.upload_documents([
                {**c.model_dump(), "vector": v}
                for c, v in zip(chunks[i:i + BATCH], vectors[i:i + BATCH], strict=True)
            ])
            if failed := [r.key for r in results if not r.succeeded]:
                raise RuntimeError(f"Azure AI Search rejected {len(failed)} chunks")

    def _search(self, **kwargs) -> list[dict]:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            return list(self.client.search(select=list(Chunk.model_fields), **kwargs))
        except ResourceNotFoundError as e:
            raise IndexNotReady from e

    def query(self, vector: list[float], k: int, lang: Lang | None = None) -> list[ScoredChunk]:
        from azure.search.documents.models import VectorizedQuery

        rows = self._search(
            vector_queries=[VectorizedQuery(vector=vector, k_nearest_neighbors=k, fields="vector")],
            filter="flagged eq false" + (f" and language eq '{lang}'" if lang else ""), top=k,
        )
        # Azure reports 1 / (1 + cosine_distance); convert back to cosine similarity.
        return [ScoredChunk(chunk=Chunk(**_fields(r)), vector_score=2 - 1 / r["@search.score"]) for r in rows]

    def get_page(self, source: str, page: int) -> list[Chunk]:
        safe = source.replace("'", "''")  # OData string escaping
        rows = self._search(
            search_text="*", filter=f"source eq '{safe}' and page eq {int(page)}", order_by=["position"]
        )
        return [Chunk(**_fields(r)) for r in rows]

    def count(self) -> int:
        if self.name not in list(self.admin.list_index_names()):
            return 0
        return self.client.get_document_count()


def _fields(row: dict) -> dict:
    return {k: row[k] for k in Chunk.model_fields}


def get_vector_store(s: Settings) -> VectorStore:
    return AzureSearchStore(s) if s.vector_store == "azure" else ChromaStore(s)
