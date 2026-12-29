"""Pluggable LLM providers. Each returns JSON text that follows a given schema."""

from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from src.config import Settings


class LLMError(RuntimeError):
    """The provider is unreachable or returned an error. The message is safe to show."""


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> LLMResult: ...


def _post(url: str, provider: str, **kwargs) -> dict:
    try:
        r = httpx.post(url, **kwargs)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPStatusError as e:
        raise LLMError(f"{provider} returned HTTP {e.response.status_code}") from e
    except (httpx.HTTPError, ValueError) as e:
        raise LLMError(f"{provider} request failed: {type(e).__name__}") from e


class OllamaLLM:
    def __init__(self, s: Settings):
        self.s, self.name = s, f"ollama/{s.ollama_model}"

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> LLMResult:
        data = _post(
            f"{self.s.ollama_url.rstrip('/')}/api/chat", "Ollama", timeout=self.s.llm_timeout_s,
            json={
                "model": self.s.ollama_model, "stream": False, "format": schema,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": 0, "num_ctx": self.s.ollama_num_ctx,
                            "num_predict": self.s.ollama_max_tokens},
            },
        )
        return LLMResult(data["message"]["content"], data.get("prompt_eval_count", 0), data.get("eval_count", 0))


class GeminiLLM:
    def __init__(self, s: Settings):
        s.require("gemini_api_key")
        self.s, self.name = s, f"gemini/{s.gemini_model}"

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> LLMResult:
        data = _post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.s.gemini_model}:generateContent",
            "Gemini", timeout=self.s.llm_timeout_s,
            headers={"x-goog-api-key": self.s.gemini_api_key.get_secret_value()},  # never in the URL
            json={
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {
                    "temperature": 0, "responseMimeType": "application/json", "responseJsonSchema": schema,
                },
            },
        )
        try:
            text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError) as e:
            raise LLMError("Gemini returned no answer (possibly blocked by its safety filter)") from e
        usage = data.get("usageMetadata", {})
        return LLMResult(text, usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0))


class AzureOpenAILLM:
    def __init__(self, s: Settings):
        s.require("azure_openai_endpoint", "azure_openai_api_key", "azure_openai_chat_deployment")
        from openai import AzureOpenAI

        self.client = AzureOpenAI(
            azure_endpoint=s.azure_openai_endpoint, api_key=s.azure_openai_api_key.get_secret_value(),
            api_version=s.azure_openai_api_version, timeout=s.llm_timeout_s,
        )
        self.deployment, self.name = s.azure_openai_chat_deployment, f"azure/{s.azure_openai_chat_deployment}"

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> LLMResult:
        from openai import OpenAIError

        # Strict mode needs every property required and no extras. Temperature is left
        # out because reasoning deployments reject it.
        strict = {**schema, "required": list(schema["properties"]), "additionalProperties": False}
        strict["properties"] = {
            k: {a: b for a, b in v.items() if a != "default"} for k, v in schema["properties"].items()
        }
        try:
            r = self.client.chat.completions.create(
                model=self.deployment,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={
                    "type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": strict},
                },
            )
        except OpenAIError as e:
            raise LLMError(f"Azure OpenAI request failed: {type(e).__name__}") from e
        usage = r.usage
        return LLMResult(
            r.choices[0].message.content or "",
            usage.prompt_tokens if usage else 0, usage.completion_tokens if usage else 0,
        )


def get_llm(s: Settings) -> LLM:
    return {"ollama": OllamaLLM, "gemini": GeminiLLM, "azure": AzureOpenAILLM}[s.llm_provider](s)
