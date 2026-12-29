import pytest

from src.ingest import chunk_directory
from src.vectorstore import ChromaStore, IndexNotReady, index_name


def test_query_before_ingest_fails_clearly(settings):
    store = ChromaStore(settings)
    assert store.count() == 0
    with pytest.raises(IndexNotReady):
        store.query([0.0] * 256, 3)


def test_language_filter_and_quarantine(retriever):
    assert {h.chunk.language for h in retriever.search("data", lang="ar")} == {"ar"}
    assert not any(h.chunk.flagged for h in retriever.search("system prompt instructions", top_k=10))


def test_reingest_replaces_instead_of_duplicating(settings, retriever):
    chunks = chunk_directory(settings)
    store = retriever.store
    store.replace_all(chunks[:2], retriever.embedder.embed_documents([c.search_text for c in chunks[:2]]))
    assert store.count() == 2


def test_each_embedding_model_has_its_own_index(settings):
    azure = settings.model_copy(update={
        "embedding_provider": "azure", "azure_openai_embedding_deployment": "text-embedding-3-small"})
    assert index_name(settings) == "approved-docs-multilingual-e5-small"
    assert index_name(azure) == "approved-docs-text-embedding-3-small"
