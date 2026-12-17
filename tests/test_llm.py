import asyncio

import httpx

from app.llm import LLMClient
from app.settings import ProviderConfig

PROVIDERS = [
    ProviderConfig(name="bad", base_url="https://bad.example/v1", api_key="k1", model="m1"),
    ProviderConfig(name="good", base_url="https://good.example/v1", api_key="k2", model="m2"),
]


def make_handler(stream: bool = False):
    def handler(request: httpx.Request) -> httpx.Response:
        if "bad.example" in str(request.url):
            return httpx.Response(500, json={"error": {"message": "boom"}})
        if stream:
            lines = [
                'data: {"choices":[{"delta":{"content":"你好"}}]}',
                'data: {"choices":[{"delta":{"content":"，希瑞哥哥"}}]}',
                "data: [DONE]",
            ]
            return httpx.Response(
                200, text="\n".join(lines), headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(
            200,
            json={
                "model": "m2",
                "choices": [{"message": {"content": "你好，希瑞哥哥"}}],
                "usage": {"total_tokens": 42},
            },
        )

    return handler


def test_chat_falls_back_to_second_provider():
    transport = httpx.MockTransport(make_handler())
    client = LLMClient(providers=PROVIDERS, transport=transport)
    result = asyncio.run(client.chat([{"role": "user", "content": "hi"}]))
    assert result.content == "你好，希瑞哥哥"
    assert result.provider == "good"
    assert result.tokens_used == 42


def test_stream_chat_parses_sse():
    transport = httpx.MockTransport(make_handler(stream=True))
    client = LLMClient(providers=PROVIDERS, transport=transport)

    async def collect() -> str:
        parts = [delta async for delta in client.stream_chat([{"role": "user", "content": "hi"}])]
        return "".join(parts)

    assert asyncio.run(collect()) == "你好，希瑞哥哥"


def test_all_providers_down_raises():
    def always_500(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "down"}})

    client = LLMClient(providers=PROVIDERS, transport=httpx.MockTransport(always_500))
    try:
        asyncio.run(client.chat([{"role": "user", "content": "hi"}]))
        raise AssertionError("应当抛出 LLMError")
    except Exception as exc:
        assert "不可用" in str(exc)
