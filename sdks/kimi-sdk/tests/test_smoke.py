from __future__ import annotations

import httpx
import pytest

from kimi_sdk import (
    Callback,
    Kimi,
    Message,
    StreamedMessagePart,
    TextPart,
    callback,
    generate,
)


def _chat_completion_response() -> dict[str, object]:
    return {
        "id": "chatcmpl-test123",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "kimi-k2-turbo-preview",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }




@pytest.mark.asyncio
async def test_generate_smoke() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json=_chat_completion_response())

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        kimi = Kimi(
            model="kimi-k2-turbo-preview",
            api_key="test-key",
            stream=False,
            http_client=http_client,
        )
        result = await generate(
            chat_provider=kimi,
            system_prompt="You are helpful.",
            tools=[],
            history=[Message(role="user", content="Hi")],
        )

    assert result.message.role == "assistant"
    assert result.message.extract_text() == "Hello"
    assert result.usage is not None
    assert result.usage.input_other == 10
    assert result.usage.output == 5


@pytest.mark.asyncio
async def test_generate_with_message_callback() -> None:
    """Test that on_message_part callback works with generate().

    This test uses non-streaming mode (stream=False) to verify the callback
    mechanism works correctly. The callback receives message parts even in
    non-streaming mode.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json=_chat_completion_response())

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        kimi = Kimi(
            model="kimi-k2-turbo-preview",
            api_key="test-key",
            stream=False,
            http_client=http_client,
        )

        received_parts: list[StreamedMessagePart] = []

        def on_message_part(part: StreamedMessagePart) -> None:
            received_parts.append(part)

        result = await generate(
            chat_provider=kimi,
            system_prompt="You are helpful.",
            tools=[],
            history=[Message(role="user", content="Hi")],
            on_message_part=on_message_part,
        )

    assert result.message.role == "assistant"
    assert result.message.extract_text() == "Hello"
    # In non-streaming mode, we receive a single TextPart
    assert len(received_parts) == 1
    assert isinstance(received_parts[0], TextPart)
    assert received_parts[0].text == "Hello"


@pytest.mark.asyncio
async def test_callback_helper() -> None:
    """Test the callback helper function for both sync and async callbacks."""
    from kimi_sdk import Callback, callback

    # Test sync callback
    def sync_callback(text: str) -> str:
        return f"sync: {text}"

    result = await callback(sync_callback, "hello")
    assert result == "sync: hello"

    # Test async callback
    async def async_callback(text: str) -> str:
        return f"async: {text}"

    result = await callback(async_callback, "hello")
    assert result == "async: hello"


@pytest.mark.asyncio
async def test_callback_type_annotation() -> None:
    """Test that Callback type works for type annotations."""

    def handler(part: StreamedMessagePart) -> None:
        pass

    # Should be able to use Callback as a type
    cb: Callback[[StreamedMessagePart], None] = handler
    assert cb is handler
