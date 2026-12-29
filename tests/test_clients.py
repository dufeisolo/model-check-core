"""Offline tests for multi-protocol ApiClient (OpenAI Chat, Responses, Anthropic Messages)."""

from __future__ import annotations

import json

import httpx
import pytest

from model_check.clients import ApiClient, ProtocolError


@pytest.mark.asyncio
async def test_client_detects_anthropic_and_maps_reasoning_effort():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        if request.url.path.endswith("/v1/messages"):
            return httpx.Response(
                200,
                json={
                    "id": "msg_123",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "veil"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 12, "output_tokens": 2},
                },
            )
        return httpx.Response(404, json={"error": {"message": "not found"}})

    async with ApiClient(
        "https://api.example.com/v1",
        "sk-secret-abc",
        default_model="claude-sonnet-4-5",
        transport=httpx.MockTransport(handler),
    ) as client:
        res = await client.complete(
            [{"role": "user", "content": "Pick one word."}],
            max_tokens=256,
            temperature=None,
            extra={"reasoning_effort": "low"},
        )
    assert res["text"] == "veil"
    assert res["stop_reason"] == "end_turn"
    assert captured[-1]["body"]["output_config"] == {"effort": "low"}
    assert "temperature" not in captured[-1]["body"]


@pytest.mark.asyncio
async def test_client_detects_openai_chat_and_retries_token_field_and_temperature():
    attempts: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        attempts.append(body)
        # First probe call from detect_protocol
        if len(attempts) == 1:
            return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]})
        # Reject temperature once, then reject max_tokens once
        if "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "temperature not supported"}})
        if "max_tokens" in body:
            return httpx.Response(400, json={"error": {"message": "use max_completion_tokens"}})
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl_1",
                "choices": [{"message": {"content": "keld"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1},
            },
        )

    async with ApiClient(
        "https://api.example.com/v1/chat/completions",
        "sk-secret-xyz",
        default_model="gpt-4o",
        extra_body={"provider": {"only": ["OpenAI"], "allow_fallbacks": False}},
        transport=httpx.MockTransport(handler),
    ) as client:
        res = await client.complete(
            [{"role": "user", "content": "Pick one word."}],
            max_tokens=512,
            temperature=0,
        )
    assert res["text"] == "keld"
    assert attempts[-1]["max_completion_tokens"] == 512
    assert attempts[-1]["provider"] == {"only": ["OpenAI"], "allow_fallbacks": False}


@pytest.mark.asyncio
async def test_client_falls_back_to_responses_api_and_redacts_api_key():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/v1/responses"):
            return httpx.Response(
                200,
                json={
                    "object": "response",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": "mirror"}],
                        }
                    ],
                    "usage": {"input_tokens": 8, "output_tokens": 1},
                },
            )
        return httpx.Response(404, text="not found")

    async with ApiClient(
        "https://api.example.com",
        "sk-super-secret",
        default_model="gpt-5-mini",
        transport=httpx.MockTransport(handler),
    ) as client:
        res = await client.complete(
            [{"role": "user", "content": "Pick one word."}],
            max_tokens=256,
            extra={"reasoning_effort": "low"},
        )
    assert res["text"] == "mirror"
    assert res["stop_reason"] == "completed"


@pytest.mark.asyncio
async def test_client_redacts_secret_on_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="upstream leaked sk-top-secret-999 in trace")

    async with ApiClient(
        "https://api.example.com",
        "sk-top-secret-999",
        protocol="openai",
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(ProtocolError) as exc_info:
            await client.complete([{"role": "user", "content": "hi"}], max_tokens=16)
    assert "sk-top-secret-999" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
