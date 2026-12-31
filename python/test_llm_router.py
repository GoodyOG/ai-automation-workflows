"""Unit tests for llm_router — fully mocked, no network, no real keys.

Run with either:
    python -m unittest test_llm_router -v
    python -m pytest test_llm_router.py -v
"""

import unittest

from llm_router import (
    AnthropicProvider,
    DeepSeekProvider,
    GeminiProvider,
    LLMError,
    LLMRouter,
    OpenAIProvider,
    ProviderError,
)


def openai_style_reply(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


class FakeTransport:
    """Records calls and replays a scripted list of replies/exceptions."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def __call__(self, url, headers, payload, timeout):
        self.calls.append({"url": url, "headers": headers, "payload": payload})
        outcome = self.script.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_router(transport, providers=None, **kwargs):
    kwargs.setdefault("sleep", lambda _seconds: None)  # no real waiting
    if providers is None:
        providers = [
            DeepSeekProvider(api_key="test-deepseek"),
            OpenAIProvider(api_key="test-openai"),
        ]
    return LLMRouter(providers, transport=transport, **kwargs)


class TestComplete(unittest.TestCase):
    def test_first_provider_answers(self):
        transport = FakeTransport([openai_style_reply("hello")])
        router = make_router(transport)
        self.assertEqual(router.complete("hi"), "hello")
        self.assertEqual(router.last_provider, "deepseek")
        self.assertEqual(len(transport.calls), 1)
        self.assertIn("api.deepseek.com", transport.calls[0]["url"])
        self.assertEqual(
            transport.calls[0]["headers"]["Authorization"], "Bearer test-deepseek"
        )

    def test_retries_then_falls_back_to_next_provider(self):
        transport = FakeTransport(
            [
                ProviderError("HTTP 429: rate limited"),
                ProviderError("HTTP 500: boom"),
                openai_style_reply("from openai"),
            ]
        )
        router = make_router(transport, max_retries=2)
        self.assertEqual(router.complete("hi"), "from openai")
        self.assertEqual(router.last_provider, "openai")
        self.assertEqual(len(transport.calls), 3)  # 2 deepseek + 1 openai

    def test_all_providers_fail_raises_with_details(self):
        transport = FakeTransport([ProviderError("down"), ProviderError("down too")])
        router = make_router(transport, max_retries=1)
        with self.assertRaises(LLMError) as ctx:
            router.complete("hi")
        self.assertIn("deepseek", str(ctx.exception))
        self.assertIn("openai", str(ctx.exception))

    def test_unconfigured_providers_are_skipped(self):
        transport = FakeTransport([openai_style_reply("ok")])
        providers = [
            DeepSeekProvider(api_key=""),  # no key -> skipped
            OpenAIProvider(api_key="test-openai"),
        ]
        router = make_router(transport, providers=providers)
        self.assertEqual(router.complete("hi"), "ok")
        self.assertIn("api.openai.com", transport.calls[0]["url"])

    def test_no_providers_configured_raises(self):
        router = make_router(
            FakeTransport([]), providers=[DeepSeekProvider(api_key="")]
        )
        with self.assertRaises(LLMError):
            router.complete("hi")

    def test_system_prompt_is_included(self):
        transport = FakeTransport([openai_style_reply("ok")])
        router = make_router(transport)
        router.complete("question", system="You are terse.")
        messages = transport.calls[0]["payload"]["messages"]
        self.assertEqual(messages[0], {"role": "system", "content": "You are terse."})
        self.assertEqual(messages[1]["role"], "user")


class TestProviderShapes(unittest.TestCase):
    def test_anthropic_request_and_response(self):
        reply = {"content": [{"type": "text", "text": "claude says hi"}]}
        transport = FakeTransport([reply])
        router = make_router(
            transport, providers=[AnthropicProvider(api_key="test-anthropic")]
        )
        self.assertEqual(router.complete("hi", system="Be brief."), "claude says hi")
        call = transport.calls[0]
        self.assertIn("api.anthropic.com", call["url"])
        self.assertEqual(call["headers"]["x-api-key"], "test-anthropic")
        self.assertEqual(call["payload"]["system"], "Be brief.")
        self.assertEqual(call["payload"]["messages"][0]["role"], "user")

    def test_gemini_request_and_response(self):
        reply = {"candidates": [{"content": {"parts": [{"text": "gemini hi"}]}}]}
        transport = FakeTransport([reply])
        router = make_router(
            transport, providers=[GeminiProvider(api_key="test-gemini")]
        )
        self.assertEqual(router.complete("hi"), "gemini hi")
        call = transport.calls[0]
        self.assertIn("generativelanguage.googleapis.com", call["url"])
        self.assertEqual(call["headers"]["x-goog-api-key"], "test-gemini")
        self.assertEqual(
            call["payload"]["contents"][0]["parts"][0]["text"], "hi"
        )

    def test_malformed_response_triggers_fallback(self):
        transport = FakeTransport(
            [{"unexpected": True}, openai_style_reply("recovered")]
        )
        router = make_router(transport, max_retries=1)
        self.assertEqual(router.complete("hi"), "recovered")


class TestCompleteJson(unittest.TestCase):
    def test_parses_plain_json(self):
        transport = FakeTransport(
            [openai_style_reply('{"label": "hot", "reason": "ready to buy"}')]
        )
        router = make_router(transport)
        data = router.complete_json(
            "Classify this lead", required_keys=["label", "reason"]
        )
        self.assertEqual(data["label"], "hot")

    def test_parses_fenced_json(self):
        transport = FakeTransport(
            [openai_style_reply('```json\n{"label": "cold"}\n```')]
        )
        router = make_router(transport)
        self.assertEqual(router.complete_json("Classify")["label"], "cold")

    def test_missing_required_key_raises(self):
        transport = FakeTransport([openai_style_reply('{"label": "warm"}')])
        router = make_router(transport)
        with self.assertRaises(LLMError):
            router.complete_json("Classify", required_keys=["label", "reason"])

    def test_non_json_reply_raises(self):
        transport = FakeTransport([openai_style_reply("I think it is hot!")])
        router = make_router(transport)
        with self.assertRaises(LLMError):
            router.complete_json("Classify")


if __name__ == "__main__":
    unittest.main()
