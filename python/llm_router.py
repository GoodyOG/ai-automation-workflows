"""Provider-agnostic LLM router with retry and cross-provider fallback.

A small, dependency-free (standard library only) router that sends a chat
request to one of several LLM providers — DeepSeek, OpenAI, Anthropic
(Claude) or Google Gemini — and transparently falls back to the next
configured provider when one fails (network error, HTTP 429/5xx, timeout).

Design notes
------------
* API keys are read from environment variables only, never hard-coded:
  ``DEEPSEEK_API_KEY``, ``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY``,
  ``GEMINI_API_KEY``. Providers without a key are skipped.
* Each provider is a small adapter that translates a common
  ``messages`` list (OpenAI-style ``{"role": ..., "content": ...}``)
  into that provider's HTTP API shape and normalises the reply back
  to plain text.
* The HTTP transport is injectable (``transport=callable``) so unit
  tests can mock the network completely.
* ``complete_json`` asks the model for JSON and parses/validates it,
  which is what automation pipelines usually need (classification,
  extraction, routing decisions).

Example
-------
>>> router = LLMRouter()                     # uses env-var keys
>>> text = router.complete("Summarise: ...") # tries providers in order
>>> data = router.complete_json(
...     "Classify this lead as hot/warm/cold. Reply with JSON "
...     '{"label": "...", "reason": "..."}: ' + lead_text)
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Sequence

# transport(url, headers, payload_dict, timeout) -> parsed JSON dict
Transport = Callable[[str, dict, dict, float], dict]


class LLMError(RuntimeError):
    """Raised when every configured provider fails."""


class ProviderError(RuntimeError):
    """Raised when a single provider call fails (triggers fallback)."""


def _urllib_transport(url: str, headers: dict, payload: dict, timeout: float) -> dict:
    """Default transport: POST JSON with urllib, return parsed JSON."""
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # 4xx / 5xx from the provider
        body = exc.read().decode("utf-8", "replace")[:500]
        raise ProviderError(f"HTTP {exc.code}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ProviderError(f"network error: {exc}") from exc


@dataclass
class Provider:
    """One LLM provider adapter."""

    name: str
    env_key: str
    default_model: str
    model: Optional[str] = None
    api_key: Optional[str] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.model = self.model or self.default_model
        if self.api_key is None:
            self.api_key = os.environ.get(self.env_key)

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    # -- request/response translation, overridden per provider family --
    def build_request(self, messages: Sequence[dict], temperature: float) -> tuple[str, dict, dict]:
        raise NotImplementedError

    def parse_response(self, data: dict) -> str:
        raise NotImplementedError


class _OpenAICompatible(Provider):
    """DeepSeek and OpenAI share the /chat/completions shape."""

    base_url = ""

    def build_request(self, messages, temperature):
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {
            "model": self.model,
            "messages": list(messages),
            "temperature": temperature,
        }
        return url, headers, payload

    def parse_response(self, data):
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"unexpected {self.name} response: {data!r:.300}") from exc


class DeepSeekProvider(_OpenAICompatible):
    base_url = "https://api.deepseek.com/v1"

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        super().__init__("deepseek", "DEEPSEEK_API_KEY", "deepseek-chat", model, api_key)


class OpenAIProvider(_OpenAICompatible):
    base_url = "https://api.openai.com/v1"

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        super().__init__("openai", "OPENAI_API_KEY", "gpt-4o-mini", model, api_key)


class AnthropicProvider(Provider):
    """Claude via the Messages API (system prompt is a separate field)."""

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        super().__init__("anthropic", "ANTHROPIC_API_KEY", "claude-sonnet-4-5", model, api_key)

    def build_request(self, messages, temperature):
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        payload = {
            "model": self.model,
            "max_tokens": 1024,
            "temperature": temperature,
            "messages": turns,
        }
        if system:
            payload["system"] = system
        headers = {
            "x-api-key": self.api_key or "",
            "anthropic-version": "2023-06-01",
        }
        return "https://api.anthropic.com/v1/messages", headers, payload

    def parse_response(self, data):
        try:
            return "".join(
                block["text"] for block in data["content"] if block.get("type") == "text"
            )
        except (KeyError, TypeError) as exc:
            raise ProviderError(f"unexpected anthropic response: {data!r:.300}") from exc


class GeminiProvider(Provider):
    """Google Gemini via generateContent (roles: user/model)."""

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        super().__init__("gemini", "GEMINI_API_KEY", "gemini-2.0-flash", model, api_key)

    def build_request(self, messages, temperature):
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in messages
            if m["role"] != "system"
        ]
        payload: dict = {
            "contents": contents,
            "generationConfig": {"temperature": temperature},
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        return url, {"x-goog-api-key": self.api_key or ""}, payload

    def parse_response(self, data):
        try:
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(part.get("text", "") for part in parts)
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"unexpected gemini response: {data!r:.300}") from exc


def default_providers() -> list[Provider]:
    """Default fallback order: DeepSeek -> OpenAI -> Anthropic -> Gemini."""
    return [DeepSeekProvider(), OpenAIProvider(), AnthropicProvider(), GeminiProvider()]


class LLMRouter:
    """Try providers in order, with per-provider retries, until one answers.

    Parameters
    ----------
    providers: adapters to try, in order. Defaults to all four providers;
        unconfigured ones (no API key in the environment) are skipped.
    max_retries: attempts per provider before falling back.
    backoff: base seconds for exponential backoff between retries.
    timeout: per-request timeout in seconds.
    transport: injectable HTTP transport (used by the tests).
    sleep: injectable sleep function (used by the tests).
    """

    def __init__(
        self,
        providers: Optional[Iterable[Provider]] = None,
        *,
        max_retries: int = 2,
        backoff: float = 0.5,
        timeout: float = 30.0,
        transport: Optional[Transport] = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.providers = list(providers) if providers is not None else default_providers()
        self.max_retries = max(1, max_retries)
        self.backoff = backoff
        self.timeout = timeout
        self.transport = transport or _urllib_transport
        self.sleep = sleep
        self.last_provider: Optional[str] = None

    @property
    def configured_providers(self) -> list[Provider]:
        return [p for p in self.providers if p.configured]

    def complete(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        """Return the model's text reply, falling back across providers."""
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.complete_messages(messages, temperature=temperature)

    def complete_messages(
        self, messages: Sequence[dict], *, temperature: float = 0.2
    ) -> str:
        providers = self.configured_providers
        if not providers:
            raise LLMError(
                "no provider configured: set at least one of "
                "DEEPSEEK_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY"
            )
        errors: list[str] = []
        for provider in providers:
            url, headers, payload = provider.build_request(messages, temperature)
            for attempt in range(self.max_retries):
                try:
                    data = self.transport(url, headers, payload, self.timeout)
                    text = provider.parse_response(data)
                    self.last_provider = provider.name
                    return text
                except ProviderError as exc:
                    errors.append(f"{provider.name} attempt {attempt + 1}: {exc}")
                    if attempt + 1 < self.max_retries:
                        self.sleep(self.backoff * (2**attempt))
        raise LLMError("all providers failed -> " + " | ".join(errors))

    def complete_json(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        required_keys: Optional[Iterable[str]] = None,
        temperature: float = 0.0,
    ) -> dict:
        """Ask for JSON, parse it, and optionally check required keys.

        Tolerates models wrapping the JSON in a ```json code fence.
        Raises LLMError if the reply is not a JSON object.
        """
        instruction = (
            "Reply with a single valid JSON object only. "
            "No markdown fences, no commentary."
        )
        text = self.complete(
            f"{prompt}\n\n{instruction}", system=system, temperature=temperature
        )
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:]
            cleaned = cleaned.strip()
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise LLMError(f"model did not return valid JSON: {text!r:.300}") from exc
        if not isinstance(data, dict):
            raise LLMError(f"expected a JSON object, got: {text!r:.300}")
        if required_keys:
            missing = [key for key in required_keys if key not in data]
            if missing:
                raise LLMError(f"JSON reply missing required keys {missing}: {data!r:.300}")
        return data


if __name__ == "__main__":  # tiny manual smoke test: python llm_router.py "hello"
    import sys

    router = LLMRouter()
    print("configured:", [p.name for p in router.configured_providers])
    print(router.complete(" ".join(sys.argv[1:]) or "Say hello in one short sentence."))
    print("(answered by:", router.last_provider, ")")
