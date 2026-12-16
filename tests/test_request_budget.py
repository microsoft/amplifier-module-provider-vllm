"""Tests for VLLMProvider.request_budget and lazy /tokenize provider_count."""

from __future__ import annotations

import inspect

import httpx
import openai
import pytest
from amplifier_core.message_models import ChatRequest, ImageBlock, Message, TextBlock

from amplifier_module_provider_vllm import VLLMProvider


@pytest.mark.asyncio
async def test_vllm_request_budget_uses_tokenize_estimate_and_strips_metadata() -> None:
    captured_payload: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/tokenize":
            import json as _json

            captured_payload.update(_json.loads(request.content.decode("utf-8")))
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
        # Responses-API provider does not mislabel chat /tokenize as exact provider_count
        assert "measurement" not in decision
        assert decision["estimated_input_tokens"] >= 512 + 128
        assert decision["context_window_tokens"] == 65536
        assert captured_payload["model"] == "qwen-test"
        assert captured_payload["messages"] == [{"role": "user", "content": "hello vllm"}]
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_vllm_request_budget_model_precedence_matches_complete() -> None:
    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/tokenize":
            import json as _json

            seen_models.append(_json.loads(request.content.decode("utf-8"))["model"])
            return httpx.Response(200, json={"count": 200})
        return httpx.Response(404)

    provider = VLLMProvider(
        base_url="http://127.0.0.1:8003/v1",
        config={"default_model": "qwen-default", "context_window": 65536},
    )
    provider._client = openai.AsyncOpenAI(
        base_url="http://127.0.0.1:8003/v1",
        api_key="EMPTY",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        req = ChatRequest(
            messages=[Message(role="user", content="hello")],
            model="ignored-request-model",
        )
        await provider.request_budget(req, context_estimate=20)
        await provider.request_budget(req, context_estimate=20, model="kwarg-model")
        assert seen_models == ["qwen-default", "kwarg-model"]
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_vllm_request_budget_includes_top_level_tool_calls_with_empty_content() -> None:
    captured_messages: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/tokenize":
            import json as _json

            payload = _json.loads(request.content.decode("utf-8"))
            captured_messages.extend(payload["messages"])
            # Approximate token count proportional to content length so omitted args would be obvious
            total_chars = sum(len(m.get("content", "")) for m in payload["messages"])
            return httpx.Response(200, json={"count": max(1, total_chars // 4)})
        return httpx.Response(404)

    provider = VLLMProvider(
        base_url="http://127.0.0.1:8004/v1",
        config={"default_model": "qwen-test", "context_window": 65536},
    )
    provider._client = openai.AsyncOpenAI(
        base_url="http://127.0.0.1:8004/v1",
        api_key="EMPTY",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        big_arg = "A" * 20_000
        req = ChatRequest(
            messages=[
                Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "tool": "write_file",
                            "arguments": {"path": "x.txt", "content": big_arg},
                        }
                    ],
                )
            ]
        )
        decision = await provider.request_budget(req, context_estimate=5000)
        assert captured_messages
        assert big_arg in captured_messages[0]["content"]
        assert decision["estimated_input_tokens"] >= 5000
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_vllm_request_budget_sends_chat_schema_tools_and_caches_400_rejection() -> None:
    from amplifier_core.message_models import ToolSpec

    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/tokenize":
            import json as _json

            body = _json.loads(request.content.decode("utf-8"))
            seen_payloads.append(body)
            # Simulate a backend rejecting tools on /tokenize with 400
            if "tools" in body:
                return httpx.Response(400, json={"error": "tools unsupported"})
            return httpx.Response(200, json={"count": 321})
        return httpx.Response(404)

    provider = VLLMProvider(
        base_url="http://127.0.0.1:8005/v1",
        config={"default_model": "qwen-test", "context_window": 65536},
    )
    provider._client = openai.AsyncOpenAI(
        base_url="http://127.0.0.1:8005/v1",
        api_key="EMPTY",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        req = ChatRequest(
            messages=[
                Message(role="user", content="run tool"),
                Message(role="tool", tool_call_id="call_42", content="ok"),
            ],
            tools=[
                ToolSpec(
                    name="read_file",
                    description="Read file",
                    parameters={"type": "object", "properties": {}},
                )
            ],
        )
        d1 = await provider.request_budget(req, context_estimate=50)
        # First call sent Chat-Completions tool schema (nested function key) + tool_call_id
        assert seen_payloads[0]["tools"][0]["function"]["name"] == "read_file"
        assert seen_payloads[0]["messages"][1]["tool_call_id"] == "call_42"
        # Tool rejection cached -> fell back cleanly to full serialized estimate (including tools)
        assert provider._tokenize_supports_tools is False
        assert len(seen_payloads) == 1
        assert d1["estimated_input_tokens"] >= 50

        # Subsequent tool-bearing budget call makes ZERO wasted /tokenize POSTs
        await provider.request_budget(req, context_estimate=50)
        assert len(seen_payloads) == 1

        # Tool-free requests still tokenize normally
        no_tools_req = ChatRequest(messages=[Message(role="user", content="plain prompt")])
        d_plain = await provider.request_budget(no_tools_req, context_estimate=50)
        assert len(seen_payloads) == 2
        assert d_plain["estimated_input_tokens"] >= 321 + 128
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
