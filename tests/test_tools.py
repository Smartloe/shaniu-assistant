import asyncio
import json

import httpx
import pytest

from app.llm import LLMClient
from app.settings import ProviderConfig
from app.tools import default_registry, safe_eval


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------- 计算器


def test_calculator_basic_and_functions():
    assert safe_eval("2+3*4") == 14
    assert safe_eval("(2+3)*4") == 20
    assert safe_eval("sqrt(16)+abs(-1)") == 5
    assert safe_eval("2**10") == 1024


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('ls')",
        "open('/etc/passwd')",
        "1; 2",
        "[1,2][0]",
        "x + 1",
        "'a'*3",
    ],
)
def test_calculator_rejects_dangerous(expr):
    with pytest.raises((ValueError, SyntaxError)):
        safe_eval(expr)


def test_calculator_tool_friendly_errors():
    registry = default_registry()
    assert run(registry.execute("calculator", '{"expression": "1/0"}')).startswith("表达式无法计算")
    assert run(registry.execute("calculator", '{"expression": "2+3"}')) == "2+3 = 5"
    assert "不存在" in run(registry.execute("nope", "{}"))
    assert "合法 JSON" in run(registry.execute("calculator", "not-json"))


def test_current_time_tool():
    registry = default_registry()
    text = run(registry.execute("get_current_time", "{}"))
    assert "Asia/Shanghai" in text and "年" in text


# ---------------------------------------------------------------- 天气 / 搜索（MockTransport）


def test_weather_tool():
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"name": "重庆", "admin1": "重庆市", "latitude": 29.56, "longitude": 106.55}
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "current": {
                    "temperature_2m": 25.0,
                    "relative_humidity_2m": 60,
                    "weather_code": 0,
                    "wind_speed_10m": 5.0,
                }
            },
        )

    registry = default_registry(transport=httpx.MockTransport(handler))
    text = run(registry.execute("get_weather", '{"city": "重庆"}'))
    assert "晴" in text and "25" in text


def test_weather_unknown_city():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": []})

    registry = default_registry(transport=httpx.MockTransport(handler))
    assert "没有找到" in run(registry.execute("get_weather", '{"city": "不存在的城市"}'))


def test_web_search_tool():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "AbstractText": "傻妞是《魔幻手机》中的角色。",
                "RelatedTopics": [{"Text": "魔幻手机 - 2008年电视剧"}],
            },
        )

    registry = default_registry(transport=httpx.MockTransport(handler))
    text = run(registry.execute("web_search", '{"query": "傻妞"}'))
    assert "魔幻手机" in text


def test_web_search_failure_is_friendly():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom", request=request)

    registry = default_registry(transport=httpx.MockTransport(handler))
    assert "暂时不可用" in run(registry.execute("web_search", '{"query": "x"}'))


# ---------------------------------------------------------------- LLM 工具调用循环


def test_llm_tool_loop():
    seen_tool_results: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        tool_msgs = [m for m in body["messages"] if m.get("role") == "tool"]
        if tool_msgs:
            seen_tool_results.append(tool_msgs[0]["content"])
            return httpx.Response(
                200,
                json={
                    "model": "m1",
                    "choices": [{"message": {"role": "assistant", "content": "算好了：2+3=5。"}}],
                    "usage": {"total_tokens": 20},
                },
            )
        assert "tools" in body  # 首轮请求应携带工具定义
        return httpx.Response(
            200,
            json={
                "model": "m1",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "calculator",
                                        "arguments": '{"expression": "2+3"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"total_tokens": 10},
            },
        )

    client = LLMClient(
        providers=[
            ProviderConfig(name="p", base_url="https://p.example/v1", api_key="k", model="m1")
        ],
        transport=httpx.MockTransport(handler),
    )
    result = run(
        client.chat([{"role": "user", "content": "2+3 等于几？"}], tools=default_registry())
    )
    assert result.content == "算好了：2+3=5。"
    assert result.tools_used == ["calculator"]
    assert result.tokens_used == 30
    assert seen_tool_results == ["2+3 = 5"]


def test_llm_without_tools_unchanged():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert "tools" not in body
        return httpx.Response(
            200,
            json={
                "model": "m1",
                "choices": [{"message": {"role": "assistant", "content": "你好"}}],
                "usage": {"total_tokens": 5},
            },
        )

    client = LLMClient(
        providers=[
            ProviderConfig(name="p", base_url="https://p.example/v1", api_key="k", model="m1")
        ],
        transport=httpx.MockTransport(handler),
    )
    result = run(client.chat([{"role": "user", "content": "hi"}]))
    assert result.content == "你好" and result.tools_used == []
