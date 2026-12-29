import asyncio

import pytest
from fastapi.testclient import TestClient
from mcp import Client
from pydantic import SecretStr

from src import api, mcp_server
from src.llm import LLMError
from src.rag import get_pipeline

Q = {"question": "How long are patient records kept after the last visit?"}


@pytest.fixture
def client():
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def use(pipeline):
    api.app.dependency_overrides[get_pipeline] = lambda: pipeline


def test_ask(client, make_pipeline):
    use(make_pipeline({"answer": "Ten years [1].", "citations": [1], "refused": False}))
    body = client.post("/ask", json=Q).json()
    assert body["citations"][0]["source"] == "policy.txt" and body["refused"] is False


def test_ask_validates_input(client, make_pipeline):
    use(make_pipeline())
    assert client.post("/ask", json={"question": "x" * 2001}).status_code == 422


def test_ask_reports_llm_outage(client, make_pipeline):
    use(make_pipeline(LLMError("Ollama request failed")))
    assert client.post("/ask", json=Q).status_code == 503


def test_api_key_is_enforced_when_set(client, make_pipeline, settings, monkeypatch):
    use(make_pipeline({"answer": "Ten years [1].", "citations": [1], "refused": False}))
    locked = settings.model_copy(update={"api_key": SecretStr("s3")})
    monkeypatch.setattr(api, "get_settings", lambda: locked)
    assert client.post("/ask", json=Q).status_code == 401
    assert client.post("/ask", json=Q, headers={"X-API-Key": "s3"}).status_code == 200


@pytest.fixture
def mcp_call(retriever, settings, monkeypatch):
    monkeypatch.setattr(mcp_server, "get_retriever", lambda: retriever)
    monkeypatch.setattr(mcp_server, "get_settings", lambda: settings)

    def run(fn):
        async def go():
            async with Client(mcp_server.mcp) as c:
                return await fn(c)

        return asyncio.run(go())

    return run


def test_mcp_exposes_only_read_only_tools(mcp_call):
    tools = mcp_call(lambda c: c.list_tools()).tools
    assert {t.name for t in tools} == {"search_documents", "get_document"}
    assert all(t.annotations.read_only_hint for t in tools)


def test_mcp_search_and_audit(mcp_call, audit_records):
    r = mcp_call(lambda c: c.call_tool("search_documents", {"query": "consent health data 01012345678", "lang": "en"}))
    assert r.structured_content["results"][0]["section"] == "Consent"
    assert "[PHONE]" in audit_records()[0]["question"]


def test_mcp_get_document_withholds_quarantined_text(mcp_call):
    r = mcp_call(lambda c: c.call_tool("get_document", {"source": "policy.txt", "page": 1}))
    text = r.structured_content["text"]
    assert "ten years" in text and "withheld" in text and "reveal" not in text


def test_mcp_unknown_document_is_an_error(mcp_call):
    r = mcp_call(lambda c: c.call_tool("get_document", {"source": "../../.env", "page": 1}))
    assert r.is_error
