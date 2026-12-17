"""工具调用（function calling）：注册表 + 内置工具（时间 / 计算器 / 天气 / 搜索）。

工具执行永不抛异常：失败时返回友好的中文提示字符串，交给大模型转述。
天气与搜索均使用免密钥的公开接口（Open-Meteo、DuckDuckGo）。
"""

from __future__ import annotations

import ast
import json
import logging
import math
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx

logger = logging.getLogger(__name__)

ToolFunc = Callable[[dict], Awaitable[str]]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: ToolFunc

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolRegistry:
    tools: dict[str, Tool] = field(default_factory=dict)

    def register(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    async def execute(self, name: str, arguments: str | dict, context: dict | None = None) -> str:
        """执行工具。context（如 conversation_id、scheduler）会以 _context 键注入参数，
        供提醒/技能等需要会话上下文的工具使用；模型本身看不到它。"""
        tool = self.tools.get(name)
        if tool is None:
            return f"工具 {name} 不存在。"
        try:
            args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
        except (json.JSONDecodeError, TypeError, ValueError):
            return f"工具 {name} 的参数不是合法 JSON。"
        if context is not None:
            args["_context"] = context
        try:
            return await tool.func(args)
        except Exception as exc:
            logger.warning("工具 %s 执行失败: %s", name, exc)
            return f"工具 {name} 执行失败：{exc}"


# ---------------------------------------------------------------- 计算器（安全 AST 求值）

_ALLOWED_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a**b,
}
_ALLOWED_UNARY = {ast.UAdd: lambda a: +a, ast.USub: lambda a: -a}
_ALLOWED_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max}
_ALLOWED_NAMES = {"pi": math.pi, "e": math.e}
_MAX_EXPONENT = 1000


def safe_eval(expression: str) -> float:
    """仅允许数字、四则运算、括号与白名单函数的表达式求值，禁止 eval。"""
    tree = ast.parse(expression, mode="eval")
    return _eval_node(tree.body)


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise ValueError("只允许数字常量")
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError("指数过大")
        return _ALLOWED_BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
        return _ALLOWED_UNARY[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Name) and node.id in _ALLOWED_NAMES:
        return _ALLOWED_NAMES[node.id]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _ALLOWED_FUNCS
    ):
        if node.keywords:
            raise ValueError("不允许关键字参数")
        return float(_ALLOWED_FUNCS[node.func.id](*[_eval_node(a) for a in node.args]))
    raise ValueError(f"不允许的表达式元素: {type(node).__name__}")


async def _calculator(args: dict) -> str:
    expression = str(args.get("expression", "")).strip()
    if not expression:
        return "请提供要计算的表达式。"
    try:
        result = safe_eval(expression)
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as exc:
        return f"表达式无法计算：{exc}"
    text = (
        str(int(result)) if float(result).is_integer() and abs(result) < 1e15 else f"{result:.10g}"
    )
    return f"{expression} = {text}"


# ---------------------------------------------------------------- 时间

_WEEKDAYS = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")


async def _get_current_time(args: dict) -> str:
    tz_name = str(args.get("timezone") or "Asia/Shanghai")
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz, tz_name = ZoneInfo("Asia/Shanghai"), "Asia/Shanghai"
    now = datetime.now(tz)
    return f"当前时间（{tz_name}）：{now:%Y年%m月%d日 %H:%M:%S}，{_WEEKDAYS[now.weekday()]}。"


# ---------------------------------------------------------------- 天气（Open-Meteo，免密钥）

_WEATHER_CODES = {
    0: "晴",
    1: "多云",
    2: "多云",
    3: "阴",
    45: "雾",
    48: "雾凇",
    51: "毛毛雨",
    53: "毛毛雨",
    55: "毛毛雨",
    56: "冻雨",
    57: "冻雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻雨",
    67: "冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "雪粒",
    80: "阵雨",
    81: "阵雨",
    82: "暴雨",
    85: "阵雪",
    86: "阵雪",
    95: "雷阵雨",
    96: "雷阵雨伴冰雹",
    99: "雷阵雨伴冰雹",
}


def make_weather_tool(
    transport: httpx.AsyncBaseTransport | None = None, timeout: float = 15.0
) -> Tool:
    async def _get_weather(args: dict) -> str:
        city = str(args.get("city", "")).strip()
        if not city:
            return "请提供要查询天气的城市名称。"
        try:
            async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
                geo = await client.get(
                    "https://geocoding-api.open-meteo.com/v1/search",
                    params={"name": city, "count": 1, "language": "zh", "format": "json"},
                )
                geo.raise_for_status()
                results = geo.json().get("results") or []
                if not results:
                    return f"没有找到城市「{city}」，请确认名称。"
                place = results[0]
                forecast = await client.get(
                    "https://api.open-meteo.com/v1/forecast",
                    params={
                        "latitude": place["latitude"],
                        "longitude": place["longitude"],
                        "current": (
                            "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m"
                        ),
                        "timezone": "Asia/Shanghai",
                    },
                )
                forecast.raise_for_status()
                current = forecast.json().get("current", {})
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            return f"天气查询暂时不可用（{type(exc).__name__}），请稍后再试。"
        desc = _WEATHER_CODES.get(current.get("weather_code"), "未知")
        name = place.get("name", city)
        admin = place.get("admin1", "")
        return (
            f"{admin}{name}当前天气：{desc}，气温 {current.get('temperature_2m')}°C，"
            f"相对湿度 {current.get('relative_humidity_2m')}%，"
            f"风速 {current.get('wind_speed_10m')} km/h。"
        )

    return Tool(
        name="get_weather",
        description="查询指定城市的当前天气（温度、湿度、风速与天气状况）。",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string", "description": "城市名称，如：重庆、北京"}},
            "required": ["city"],
        },
        func=_get_weather,
    )


# ---------------------------------------------------------------- 网络搜索（DuckDuckGo，免密钥）


def make_web_search_tool(
    transport: httpx.AsyncBaseTransport | None = None, timeout: float = 15.0
) -> Tool:
    async def _web_search(args: dict) -> str:
        query = str(args.get("query", "")).strip()
        if not query:
            return "请提供搜索关键词。"
        try:
            async with httpx.AsyncClient(
                timeout=timeout,
                transport=transport,
                headers={"User-Agent": "Mozilla/5.0 (shaniu-assistant)"},
                follow_redirects=True,
            ) as client:
                resp = await client.get(
                    "https://api.duckduckgo.com/",
                    params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
                )
                resp.raise_for_status()
                data = resp.json()
                snippets: list[str] = []
                if data.get("AbstractText"):
                    snippets.append(data["AbstractText"])
                for topic in data.get("RelatedTopics", [])[:5]:
                    text = topic.get("Text")
                    if text:
                        snippets.append(text)
                if snippets:
                    return "搜索结果：\n" + "\n".join(f"- {s}" for s in snippets[:5])
                # Instant Answer 无结果时退回 HTML 搜索
                html = await client.get("https://html.duckduckgo.com/html/", params={"q": query})
                html.raise_for_status()
                titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', html.text, re.DOTALL)
                descs = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', html.text, re.DOTALL)
                lines = []
                for i, title in enumerate(titles[:5]):
                    clean_title = re.sub(r"<[^>]+>", "", title).strip()
                    clean_desc = re.sub(r"<[^>]+>", "", descs[i]).strip() if i < len(descs) else ""
                    lines.append(f"- {clean_title}：{clean_desc}")
                if lines:
                    return "搜索结果：\n" + "\n".join(lines)
        except (httpx.HTTPError, ValueError) as exc:
            return f"网络搜索暂时不可用（{type(exc).__name__}），请稍后再试或换个说法。"
        return f"没有找到与「{query}」相关的结果。"

    return Tool(
        name="web_search",
        description="在互联网上搜索实时信息（新闻、事实、百科等），返回摘要。",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string", "description": "搜索关键词"}},
            "required": ["query"],
        },
        func=_web_search,
    )


def default_registry(transport: httpx.AsyncBaseTransport | None = None) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="get_current_time",
            description="获取当前日期与时间（默认 Asia/Shanghai 时区）。",
            parameters={
                "type": "object",
                "properties": {
                    "timezone": {"type": "string", "description": "IANA 时区名，默认 Asia/Shanghai"}
                },
            },
            func=_get_current_time,
        )
    )
    registry.register(
        Tool(
            name="calculator",
            description="计算数学表达式，支持四则运算、幂、括号及 sqrt/abs/round/min/max 函数。",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，如：(3+5)*2、sqrt(16)",
                    }
                },
                "required": ["expression"],
            },
            func=_calculator,
        )
    )
    registry.register(make_weather_tool(transport))
    registry.register(make_web_search_tool(transport))
    return registry
