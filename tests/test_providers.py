"""Check each provider's request and response handling without calling it."""

import json
from types import SimpleNamespace

import httpx
import pytest

from src.config import Settings
from src.llm import AzureOpenAILLM, GeminiLLM, LLMError, OllamaLLM
from src.schemas import Chunk, LLMAnswer
from src.vectorstore import AzureSearchStore, IndexNotReady

SCHEMA = LLMAnswer.model_json_schema()
CHUNK = Chunk(id="a", source="it's.txt", page=1, language="en", text="t", search_text="t")


@pytest.fixture
def cfg():
    return Settings(
        _env_file=None, gemini_api_key="k-test", azure_openai_endpoint="https://x.openai.azure.com",
        azure_openai_api_key="k-test", azure_openai_chat_deployment="chat",
        azure_search_endpoint="https://x.search.windows.net", azure_search_api_key="k-test",
    )


def fake_post(monkeypatch, status, body):
    seen = {}

    def post(url, **kw):
        seen.update(url=url, **kw)
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    return seen


def test_ollama(monkeypatch, cfg):
    seen = fake_post(monkeypatch, 200, {"message": {"content": "{}"}, "prompt_eval_count": 7, "eval_count": 3})
    r = OllamaLLM(cfg).complete("s", "u", SCHEMA)
    assert (r.text, r.prompt_tokens, r.completion_tokens) == ("{}", 7, 3)
    assert seen["json"]["format"] == SCHEMA and seen["json"]["stream"] is False


def test_gemini_keeps_the_key_out_of_the_url(monkeypatch, cfg):
    seen = fake_post(monkeypatch, 200, {
        "candidates": [{"content": {"parts": [{"text": "{}"}]}}],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2}})
    r = GeminiLLM(cfg).complete("s", "u", SCHEMA)
    assert (r.text, r.prompt_tokens) == ("{}", 5)
    assert "k-test" not in seen["url"] and seen["headers"]["x-goog-api-key"] == "k-test"


def test_provider_errors_do_not_leak_details(monkeypatch, cfg):
    fake_post(monkeypatch, 401, {"error": "bad key k-test"})
    with pytest.raises(LLMError) as e:
        GeminiLLM(cfg).complete("s", "u", SCHEMA)
    assert "401" in str(e.value) and "k-test" not in str(e.value)


def test_azure_openai_sends_a_strict_schema(cfg):
    pytest.importorskip("openai")
    llm, seen = AzureOpenAILLM(cfg), {}

    def create(**kw):
        seen.update(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))],
                               usage=SimpleNamespace(prompt_tokens=4, completion_tokens=1))

    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert llm.complete("s", "u", SCHEMA).prompt_tokens == 4
    schema = seen["response_format"]["json_schema"]["schema"]
    assert schema["required"] == ["answer", "citations", "refused"] and schema["additionalProperties"] is False
    assert "default" not in json.dumps(schema)


def test_missing_azure_settings_are_named():
    with pytest.raises(RuntimeError, match="AZURE_OPENAI_ENDPOINT"):
        AzureOpenAILLM(Settings(_env_file=None, azure_openai_endpoint=None))


class FakeSearch:
    def __init__(self):
        self.calls, self.uploaded = [], []

    def search(self, **kw):
        self.calls.append(kw)
        return [{**CHUNK.model_dump(), "@search.score": 1 / 1.2}]

    def upload_documents(self, docs):
        self.uploaded += docs
        return [SimpleNamespace(key=d["id"], succeeded=True) for d in docs]


def test_azure_search_store(cfg):
    pytest.importorskip("azure.search.documents")
    store, created = AzureSearchStore(cfg), []
    store.client = FakeSearch()
    store.admin = SimpleNamespace(list_index_names=lambda: [], create_index=created.append)
    store.replace_all([CHUNK], [[0.1, 0.2]])
    fields = {f.name: f for f in created[0].fields}
    assert fields["vector"].vector_search_dimensions == 2
    assert set(store.client.uploaded[0]) == set(fields)  # the index accepts exactly what we send

    (hit,) = store.query([0.1, 0.2], 3, "en")
    assert hit.vector_score == pytest.approx(0.8)
    assert store.client.calls[0]["filter"] == "flagged eq false and language eq 'en'"
    store.get_page("it's.txt", 1)
    assert "source eq 'it''s.txt'" in store.client.calls[1]["filter"]


def test_azure_search_without_index(cfg):
    pytest.importorskip("azure.search.documents")
    from azure.core.exceptions import ResourceNotFoundError

    store = AzureSearchStore(cfg)

    def missing(**_):
        raise ResourceNotFoundError("no index")

    store.client = SimpleNamespace(search=missing)
    with pytest.raises(IndexNotReady):
        store.query([0.1], 1)
