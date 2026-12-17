"""异步大模型客户端：多服务商容错、指数退避重试、熔断冷却、真流式输出。"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx

from app.settings import ProviderConfig

logger = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
MAX_RETRIES_PER_PROVIDER = 2
CIRCUIT_FAIL_THRESHOLD = 3
CIRCUIT_COOLDOWN_SECONDS = 60.0


class LLMError(Exception):
    """所有服务商均不可用时抛出。"""


MAX_TOOL_ROUNDS = 5


@dataclass
class ChatResult:
    content: str
    model: str
    provider: str
    tokens_used: int = 0
    response_time: float = 0.0
    tools_used: list[str] = field(default_factory=list)


@dataclass
class _ProviderHealth:
    failures: int = 0
    cooldown_until: float = 0.0

    def available(self) -> bool:
        return time.monotonic() >= self.cooldown_until


@dataclass
class LLMClient:
    providers: list[ProviderConfig]
    timeout: float = 60.0
    transport: httpx.AsyncBaseTransport | None = None
    _health: dict[str, _ProviderHealth] = field(default_factory=dict)
    _client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout, transport=self.transport)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _health_of(self, name: str) -> _ProviderHealth:
        return self._health.setdefault(name, _ProviderHealth())

    def _mark_failure(self, name: str) -> None:
        health = self._health_of(name)
        health.failures += 1
        if health.failures >= CIRCUIT_FAIL_THRESHOLD:
            health.cooldown_until = time.monotonic() + CIRCUIT_COOLDOWN_SECONDS
            logger.warning(
                "服务商 %s 连续失败 %d 次，熔断冷却 %.0fs",
                name,
                health.failures,
                CIRCUIT_COOLDOWN_SECONDS,
            )

    def _mark_success(self, name: str) -> None:
        self._health[name] = _ProviderHealth()

    def _ordered_providers(self) -> list[ProviderConfig]:
        ready = [p for p in self.providers if self._health_of(p.name).available()]
        cooling = [p for p in self.providers if not self._health_of(p.name).available()]
        return ready + cooling  # 冷却中的排最后兜底

    async def _completion(
        self,
        messages: list[dict],
        *,
        temperature: float,
        max_tokens: int,
        model: str | None,
        tools: object | None = None,
    ) -> tuple[dict, ProviderConfig, float]:
        """向服务商发起一次补全请求（带重试/熔断/容错），返回 (响应JSON, 服务商, 耗时)。"""
        errors: list[str] = []
        for provider in self._ordered_providers():
            payload: dict = {
                "model": model or provider.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if tools is not None:
                payload["tools"] = tools.schemas()  # type: ignore[attr-defined]
                payload["tool_choice"] = "auto"
            for attempt in range(MAX_RETRIES_PER_PROVIDER + 1):
                try:
                    started = time.monotonic()
                    resp = await self._get_client().post(
                        f"{provider.base_url.rstrip('/')}/chat/completions",
                        headers={"Authorization": f"Bearer {provider.api_key}"},
                        json=payload,
                    )
                    if resp.status_code == 200:
                        self._mark_success(provider.name)
                        return resp.json(), provider, time.monotonic() - started
                    if resp.status_code in RETRYABLE_STATUS and attempt < MAX_RETRIES_PER_PROVIDER:
                        await asyncio.sleep(0.5 * (2**attempt))
                        continue
                    errors.append(f"{provider.name}: HTTP {resp.status_code}")
                    break
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    errors.append(f"{provider.name}: {type(exc).__name__}")
                    if attempt < MAX_RETRIES_PER_PROVIDER:
                        await asyncio.sleep(0.5 * (2**attempt))
                        continue
                    break
            self._mark_failure(provider.name)
        raise LLMError("所有模型服务商均不可用：" + "; ".join(errors))

    async def chat(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        model: str | None = None,
        tools: object | None = None,
        max_tool_rounds: int = MAX_TOOL_ROUNDS,
        tool_context: dict | None = None,
    ) -> ChatResult:
        """普通聊天；传入 ToolRegistry 时支持 function calling 工具循环（最多 max_tool_rounds 轮）。

        tool_context 会透传给工具执行（如 conversation_id），模型不可见。
        """
        working = list(messages)
        tools_used: list[str] = []
        total_tokens = 0
        total_time = 0.0
        last_model = model or ""

        for _round in range(max_tool_rounds + 1):
            data, provider, elapsed = await self._completion(
                working, temperature=temperature, max_tokens=max_tokens, model=model, tools=tools
            )
            last_model = data.get("model", provider.model)
            total_time += elapsed
            total_tokens += data.get("usage", {}).get("total_tokens", 0)
            message = data["choices"][0]["message"]
            tool_calls = message.get("tool_calls") or []
            if not tool_calls or tools is None:
                return ChatResult(
                    content=message.get("content") or "",
                    model=last_model,
                    provider=provider.name,
                    tokens_used=total_tokens,
                    response_time=round(total_time, 3),
                    tools_used=tools_used,
                )
            # 回填 assistant 的 tool_calls 消息，再逐个执行工具并回填 tool 结果
            working.append(
                {
                    "role": "assistant",
                    "content": message.get("content"),
                    "tool_calls": tool_calls,
                }
            )
            for call in tool_calls:
                fn = call.get("function", {})
                name = fn.get("name", "")
                result = await tools.execute(  # type: ignore[attr-defined]
                    name, fn.get("arguments", "{}"), context=tool_context
                )
                tools_used.append(name)
                working.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", ""),
                        "content": result,
                    }
                )

        # 工具轮次耗尽：让模型基于已有工具结果直接作答
        data, provider, elapsed = await self._completion(
            [*working, {"role": "user", "content": "请基于以上工具结果直接回答，不要再调用工具。"}],
            temperature=temperature,
            max_tokens=max_tokens,
            model=model,
            tools=None,
        )
        total_tokens += data.get("usage", {}).get("total_tokens", 0)
        total_time += elapsed
        return ChatResult(
            content=data["choices"][0]["message"].get("content") or "",
            model=data.get("model", provider.model),
            provider=provider.name,
            tokens_used=total_tokens,
            response_time=round(total_time, 3),
            tools_used=tools_used,
        )

    async def stream_chat(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        model: str | None = None,
    ) -> AsyncIterator[str]:
        """逐段产出回复文本；首个服务商在产出前失败则自动切换到下一个。

        注意：流式路径暂不支持工具调用（tool_calls 在流式增量中的拼装较复杂），
        需要工具时请走非流式的 chat()。
        """
        errors: list[str] = []
        for provider in self._ordered_providers():
            produced = False
            try:
                async with self._get_client().stream(
                    "POST",
                    f"{provider.base_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {provider.api_key}"},
                    json={
                        "model": model or provider.model,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "stream": True,
                    },
                ) as resp:
                    if resp.status_code != 200:
                        errors.append(f"{provider.name}: HTTP {resp.status_code}")
                        self._mark_failure(provider.name)
                        continue
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            break
                        try:
                            delta = json.loads(payload)["choices"][0]["delta"].get("content")
                        except (json.JSONDecodeError, KeyError, IndexError):
                            continue
                        if delta:
                            produced = True
                            yield delta
                self._mark_success(provider.name)
                return
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if produced:
                    raise LLMError(f"流式输出中断（{provider.name}）") from exc
                errors.append(f"{provider.name}: {type(exc).__name__}")
                self._mark_failure(provider.name)
        raise LLMError("所有模型服务商均不可用：" + "; ".join(errors))

    def provider_status(self) -> list[dict]:
        return [
            {
                "name": p.name,
                "model": p.model,
                "available": self._health_of(p.name).available(),
                "failures": self._health_of(p.name).failures,
            }
            for p in self.providers
        ]
