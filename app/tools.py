"""工具调用（function calling）：注册表 + 内置工具（时间 / 计算器 / 天气 / 搜索）。

工具执行永不抛异常：失败时返回友好的中文提示字符串，交给大模型转述。
天气与搜索均使用免密钥的公开接口（Open-Meteo、DuckDuckGo）。
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import math
import re
import time
import uuid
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


# ---------------------------------------------------------------- 异步全双工工具（v3）


@dataclass
class AsyncTask:
    task_id: str
    tool_name: str
    status: str = "running"  # running / done / stopped / failed
    result: str = ""
    conversation_id: str = ""  # 归属会话，stop/result 校验用
    principal: str = ""
    is_group: bool = False  # 来源是否群聊：群聊结果只落库不主动推送
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None


class AsyncToolRunner:
    """耗时工具的 start/stop 异步执行：start 立即返回 Started，
    完成后把结果以事件回投（context 里的 event_bus，若有），可中途 stop。"""

    # 已完成任务的保留上限：结果需留一段时间供查询，但不能无限增长
    # （Codex PR #3 P2）。超龄或超量时按完成时间从旧到新清理。
    MAX_FINISHED_TASKS = 100
    FINISHED_TTL_SECONDS = 3600.0

    def __init__(
        self,
        max_finished_tasks: int = MAX_FINISHED_TASKS,
        finished_ttl_seconds: float = FINISHED_TTL_SECONDS,
    ) -> None:
        self.tasks: dict[str, AsyncTask] = {}
        self._handles: dict[str, asyncio.Task] = {}
        self.max_finished_tasks = max(0, max_finished_tasks)
        self.finished_ttl_seconds = max(0.0, finished_ttl_seconds)

    def _prune_finished(self, now: float | None = None) -> None:
        """清理已完成任务记录与句柄，保留最近完成的一批供查询。"""
        now = time.time() if now is None else now
        finished = [
            record
            for record in self.tasks.values()
            if record.status != "running" and record.finished_at is not None
        ]
        finished.sort(key=lambda r: r.finished_at or 0.0)
        expired = [
            r for r in finished if now - (r.finished_at or now) > self.finished_ttl_seconds
        ]
        expired_ids = {r.task_id for r in expired}
        remaining = [r for r in finished if r.task_id not in expired_ids]
        overflow = remaining[: max(0, len(remaining) - self.max_finished_tasks)]
        for record in expired + overflow:
            self.tasks.pop(record.task_id, None)
            self._handles.pop(record.task_id, None)
        # 已结束任务的句柄不再需要保留（stop 靠记录状态判断）
        for task_id, handle in list(self._handles.items()):
            if handle.done():
                self._handles.pop(task_id, None)

    async def start(
        self,
        registry: ToolRegistry,
        tool_name: str,
        arguments: str | dict,
        context: dict | None = None,
    ) -> str:
        task_id = f"task-{uuid.uuid4().hex}"
        ctx = context or {}
        record = AsyncTask(
            task_id=task_id,
            tool_name=tool_name,
            conversation_id=str(ctx.get("conversation_id", "") or ""),
            principal=str(ctx.get("principal", "") or ""),
            is_group=bool(ctx.get("is_group", False)),
        )
        self._prune_finished()
        self.tasks[task_id] = record

        async def _run() -> None:
            try:
                record.result = await registry.execute(tool_name, arguments, context)
                record.status = "done"
            except asyncio.CancelledError:
                record.status = "stopped"
                raise
            except Exception as exc:  # execute 本身不抛，这里兜底
                record.status = "failed"
                record.result = f"工具 {tool_name} 执行失败：{exc}"
            finally:
                record.finished_at = time.time()
                self._handles.pop(task_id, None)
                self._prune_finished()
            bus = (context or {}).get("event_bus")
            if bus is not None:
                from app.events import Trigger

                await bus.publish(
                    Trigger(
                        source="tool",
                        kind="tool_result",
                        text=record.result,
                        thread_id=record.conversation_id,
                        meta={
                            "task_id": task_id,
                            "tool_name": tool_name,
                            "status": record.status,
                            # 归属随事件携带，供结果路由处理器校验后送回请求方
                            "conversation_id": record.conversation_id,
                            "principal": record.principal,
                            "is_group": record.is_group,
                        },
                    )
                )

        self._handles[task_id] = asyncio.create_task(_run())
        return f"Started: task_id={task_id}（{tool_name} 已在后台执行，用 async_result 查询结果）"

    def _owned(self, task_id: str, context: dict | None) -> AsyncTask | None:
        """归属校验：任务绑定会话/主体时，调用方必须一致，否则视为不存在。"""
        record = self.tasks.get(task_id)
        if record is None:
            return None
        ctx = context or {}
        caller_conv = str(ctx.get("conversation_id", "") or "")
        if record.conversation_id and caller_conv != record.conversation_id:
            return None
        if record.principal and str(ctx.get("principal", "") or "") != record.principal:
            return None
        return record

    def stop(self, task_id: str, context: dict | None = None) -> str:
        self._prune_finished()
        handle = self._handles.get(task_id)
        record = self._owned(task_id, context)
        if record is None:
            return f"任务 {task_id} 不存在。"
        if record.status != "running" or handle is None or handle.done():
            return f"任务 {task_id} 已结束（状态：{record.status}）。"
        handle.cancel()
        record.status = "stopped"
        return f"已停止任务 {task_id}。"

    def result(self, task_id: str, context: dict | None = None) -> str:
        self._prune_finished()
        record = self._owned(task_id, context)
        if record is None:
            return f"任务 {task_id} 不存在。"
        if record.status == "running":
            return f"任务 {task_id} 仍在执行中，请稍后再查。"
        return record.result or f"任务 {task_id} 状态：{record.status}"


def register_async_tools(registry: ToolRegistry, runner: AsyncToolRunner) -> None:
    """为耗时工具注册异步版入口（保留同步版兼容）：web_search_start/stop/result。"""

    async def _search_start(args: dict) -> str:
        return await runner.start(
            registry, "web_search", {"query": args.get("query", "")}, args.get("_context")
        )

    async def _search_stop(args: dict) -> str:
        return runner.stop(str(args.get("task_id", "")), args.get("_context"))

    async def _search_result(args: dict) -> str:
        return runner.result(str(args.get("task_id", "")), args.get("_context"))

    registry.register(
        Tool(
            name="web_search_start",
            description="异步启动网络搜索，立即返回 Started 与 task_id，不阻塞对话；"
            "适合预计耗时较长的搜索，完成后用 web_search_result 取结果。",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string", "description": "搜索关键词"}},
                "required": ["query"],
            },
            func=_search_start,
        )
    )
    registry.register(
        Tool(
            name="web_search_stop",
            description="停止一个正在后台执行的异步搜索任务。",
            parameters={
                "type": "object",
                "properties": {"task_id": {"type": "string", "description": "任务 ID"}},
                "required": ["task_id"],
            },
            func=_search_stop,
        )
    )
    registry.register(
        Tool(
            name="web_search_result",
            description="查询异步搜索任务的结果（未完成时提示仍在执行）。",
            parameters={
                "type": "object",
                "properties": {"task_id": {"type": "string", "description": "任务 ID"}},
                "required": ["task_id"],
            },
            func=_search_result,
        )
    )


class TurnGate:
    """同一会话回合落库的串行化闸门（Codex PR #3 P2）。

    异步任务可能在发起它的 _run_chat 回合落库之前完成；若结果直接追加，
    历史按插入 ID 排序，后续请求会先看到结果、后看到它回答的问题
    （模型调用失败时甚至只有结果没有问题）。回合进行中到达的异步结果
    先排队，回合落库结束（end）后按到达顺序依次追加。

    排空期间闸门保持关闭（Codex PR #3 P2）：逐条送达要 await 渠道网络
    I/O，若此时放行新回合，新回合组装 prompt 时看不到尚未送达的后续
    结果，落库顺序也会与结果交错。故排空全程 defer 仍排队，新回合须
    先 await wait_idle 等排空完成再 begin。
    """

    def __init__(self) -> None:
        self._active: dict[str, int] = {}
        self._pending: dict[str, list] = {}
        self._draining: set[str] = set()
        self._drain_done: dict[str, asyncio.Event] = {}

    def begin(self, conversation_id: str) -> None:
        self._active[conversation_id] = self._active.get(conversation_id, 0) + 1

    async def wait_idle(self, conversation_id: str) -> None:
        """等该会话排空完成（无排空则立即返回），新回合 begin 前调用。"""
        while conversation_id in self._draining:
            event = self._drain_done.get(conversation_id)
            if event is None:
                break
            await event.wait()

    async def end(self, conversation_id: str) -> None:
        remaining = self._active.get(conversation_id, 0) - 1
        if remaining > 0:
            self._active[conversation_id] = remaining
            return
        self._active.pop(conversation_id, None)
        if conversation_id in self._draining:
            # 已有排空在进行（其间开始的回合先结束）：排队结果由
            # 正在排空的循环按到达顺序一并刷出，不并发排空。
            return
        self._draining.add(conversation_id)
        done = asyncio.Event()
        self._drain_done[conversation_id] = done
        try:
            # 依次刷出排队的结果；排空期间新到达的一并按序处理，
            # 闸门全程保持关闭，defer 不会放行插队。
            while self._pending.get(conversation_id):
                pending = self._pending.pop(conversation_id)
                for fn in pending:
                    try:
                        await fn()
                    except Exception as exc:
                        logger.warning(
                            "排队异步结果追加失败 %s: %s", conversation_id, exc
                        )
        finally:
            self._draining.discard(conversation_id)
            self._drain_done.pop(conversation_id, None)
            done.set()

    def defer(self, conversation_id: str, fn) -> bool:
        """回合进行中或排空期间则排队并返回 True；否则返回 False。"""
        if self._active.get(conversation_id, 0) > 0 or conversation_id in self._draining:
            self._pending.setdefault(conversation_id, []).append(fn)
            return True
        return False


def make_tool_result_handler(store, workers=None, deliver=None, gate: TurnGate | None = None):
    """异步工具结果路由处理器：把 tool_result 事件送回请求会话（Codex PR #3 P2）。

    归属校验：事件 meta 的 conversation_id 必须与 thread_id 一致且非空，
    否则只作遥测丢弃，绝不串话。送达分三层（互不阻塞、失败降级）：
    1. 落库到请求会话历史（assistant 角色），下次该会话发言时模型能看到结果；
    2. 通知订阅该 Thread 的 Worker（更新 last_result 并刷新进展时间）；
    3. deliver(conv_id, text) 可达时经原渠道主动发一条结果通知。
    """

    async def _handle(trigger) -> None:
        if trigger.kind != "tool_result":
            return
        meta = trigger.meta or {}
        conv_id = str(meta.get("conversation_id", "") or "")
        if not conv_id or conv_id != trigger.thread_id:
            logger.debug("tool_result 归属不完整/不一致，跳过路由: %s", meta.get("task_id"))
            return
        tool_name = str(meta.get("tool_name", "工具") or "工具")
        status = str(meta.get("status", "done") or "done")
        body = (trigger.text or "").strip()
        if status == "stopped":
            text = f"【异步任务已停止】{tool_name} 的后台任务已按请求停止。"
        elif status == "failed":
            text = f"【异步任务失败】{body or f'{tool_name} 执行失败。'}"
        else:
            text = (
                f"【后台{tool_name}结果】{body}"
                if body
                else f"【后台{tool_name}完成】（无结果内容）"
            )
        async def _deliver_result() -> None:
            # 会话已删除（运行中或排队期间被删）则整条丢弃：不重建会话、
            # 不通知 Worker、不经渠道送达（Codex PR #3 P2）。
            append_if_exists = getattr(store, "append_if_exists", None)
            try:
                if append_if_exists is not None:
                    if not append_if_exists(conv_id, "assistant", text):
                        logger.debug(
                            "异步结果目标会话已删除，丢弃 %s: %s",
                            conv_id,
                            meta.get("task_id"),
                        )
                        return
                else:
                    store.append(conv_id, "assistant", text)
            except Exception as exc:
                logger.warning("异步结果落库失败 %s: %s", conv_id, exc)
            if workers is not None:
                try:
                    worker = workers.worker_for_thread(conv_id)
                    if worker is not None:
                        worker.last_result = text[:500]
                        worker.touch()
                except Exception as exc:
                    logger.warning("异步结果通知 Worker 失败 %s: %s", conv_id, exc)
            # 群聊来源只落库不主动推送：群会话 ID 与私聊同为 channel:<id>，
            # 靠 meta.is_group 区分，避免把群 ID 当私聊 open_id/user_id 误发
            # （Codex PR #3 P2）；私聊才经原渠道送达。
            if deliver is not None and not meta.get("is_group"):
                try:
                    await deliver(conv_id, text)
                except Exception as exc:
                    logger.warning("异步结果渠道送达失败 %s: %s", conv_id, exc)

        # 发起回合尚未落库时排队，保证历史顺序为 问题→回复→异步结果
        # （Codex PR #3 P2）；无回合进行中则立即追加。
        if gate is not None and gate.defer(conv_id, _deliver_result):
            logger.debug("异步结果排队等待回合落库 %s: %s", conv_id, meta.get("task_id"))
            return
        await _deliver_result()

    return _handle


def make_read_spill_tool(spills) -> Tool:
    """链式召回展开工具：按 spill_id 读取溢出的全文（v3 Inline & Spill）。"""

    async def _read_spill(args: dict) -> str:
        spill_id = str(args.get("spill_id", "")).strip()
        record = spills.read(spill_id)
        if record is None:
            return f"找不到溢出内容 {spill_id}。"
        # 归属校验：存档绑了会话/主体时，调用方必须一致，防跨会话读他人
        # 长消息存档（Codex PR #3 P2）；无归属的旧存档保持兼容可读。
        ctx = args.get("_context") or {}
        owner_conv = record.get("conversation_id") or ""
        owner_principal = record.get("principal") or ""
        if owner_conv and str(ctx.get("conversation_id", "") or "") != owner_conv:
            return f"找不到溢出内容 {spill_id}。"
        if owner_principal and str(ctx.get("principal", "") or "") != owner_principal:
            return f"找不到溢出内容 {spill_id}。"
        related = record.get("related_ids") or []
        suffix = f"\n（关联对象：{', '.join(related)}）" if related else ""
        return record["content"] + suffix

    return Tool(
        name="read_spill",
        description="展开一段溢出到存储的长内容全文（上下文里只给了摘要与 spill 引用时使用）。",
        parameters={
            "type": "object",
            "properties": {"spill_id": {"type": "string", "description": "溢出内容 ID"}},
            "required": ["spill_id"],
        },
        func=_read_spill,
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
    register_async_tools(registry, AsyncToolRunner())
    return registry
