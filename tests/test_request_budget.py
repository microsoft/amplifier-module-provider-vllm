"""Tests for VLLMProvider.request_budget and lazy /tokenize provider_count."""

from __future__ import annotations

import inspect

import httpx
import openai
import pytest
from amplifier_core.message_models import ChatRequest, ImageBlock, Message, TextBlock

from amplifier_module_provider_vllm import VLLMProvider


@pytest.mark.asyncio
async def test_vllm_request_budget_uses_tokenize_provider_count() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"count": 512, "max_model_len": 65536})
        return httpx.Response(404)

    provider = VLLMProvider(
        base_url="http://127.0.0.1:8001/v1",
        config={"default_model": "qwen-test", "context_window": 65536},
    )
    provider._client = openai.AsyncOpenAI(
        base_url="http://127.0.0.1:8001/v1",
        api_key="EMPTY",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        req = ChatRequest(messages=[Message(role="user", content="hello vllm")])
        pending = provider.request_budget(req, context_estimate=40)
        assert inspect.isawaitable(pending)
        decision = await pending
        assert provider._tokenize_mode == "vllm_chat"
        assert decision["measurement"] == {
            "kind": "provider_count",
            "source": "vllm.tokenize",
            "input_tokens": 512,
        }
        assert decision["estimated_input_tokens"] >= 512 + 64
        assert decision["context_window_tokens"] == 65536
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_vllm_request_budget_caches_unsupported_tokenize_and_strips_images() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(404)

    provider = VLLMProvider(
        base_url="http://127.0.0.1:8002/v1",
        config={"default_model": "qwen-test", "context_window": 65536},
    )
    provider._client = openai.AsyncOpenAI(
        base_url="http://127.0.0.1:8002/v1",
        api_key="EMPTY",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        req = ChatRequest(messages=[Message(role="user", content="hi")])
        d1 = await provider.request_budget(req, context_estimate=20)
        assert provider._tokenize_mode == "unsupported"
        assert "measurement" not in d1
        assert calls == 1

        # Subsequent call stays synchronous with no extra HTTP probe
        d2 = provider.request_budget(req, context_estimate=20)
        assert not inspect.isawaitable(d2)
        assert calls == 1

        # Huge base64 PNG must not inflate estimated_input_tokens
        img_req = ChatRequest(
            messages=[
                Message(
                    role="user",
                    content=[
                        TextBlock(text="check image"),
                        ImageBlock(
                            source={
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "X" * 1_000_000,
                            }
                        ),
                    ],
                )
            ]
        )
        d_img = provider.request_budget(img_req, context_estimate=100)
        assert not inspect.isawaitable(d_img)
        assert d_img["estimated_input_tokens"] < 1000
    finally:
        await provider.close()
