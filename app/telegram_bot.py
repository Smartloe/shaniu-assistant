"""Telegram 渠道适配器：长轮询 getUpdates → 转发到傻妞 /chat → sendMessage 回复。

独立入口：python -m app.telegram_bot
环境变量：TELEGRAM_BOT_TOKEN（必填）、SHANIU_API_BASE（默认 http://localhost:8000）、
SERVICE_API_KEY（服务启用了访问密钥时需要）。
"""

from __future__ import annotations

import asyncio
import logging
import os

import httpx

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

TELEGRAM_API = "https://api.telegram.org"


# ---------------------------------------------------------------- 纯函数（可单测）


def parse_update(update: dict) -> dict | None:
    """从 Telegram update 中提取文本消息；非文本消息返回 None。"""
    message = update.get("message") or update.get("edited_message")
    if not isinstance(message, dict):
        return None
    text = message.get("text")
    chat = message.get("chat") or {}
    chat_id = chat.get("id")
    if not text or chat_id is None:
        return None
    sender = message.get("from") or {}
    return {
        "chat_id": chat_id,
        "user_id": sender.get("id"),
        "text": text,
        "conversation_id": f"telegram:{chat_id}",
    }


def build_reply_payload(chat_id: int, text: str) -> dict:
    """构造 sendMessage 请求体（Telegram 单条上限 4096 字符，超长截断）。"""
    return {"chat_id": chat_id, "text": text[:4096]}


# ---------------------------------------------------------------- 运行时


class TelegramBot:
    def __init__(
        self,
        token: str,
        api_base: str = "http://localhost:8000",
        service_api_key: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.token = token
        self.api_base = api_base.rstrip("/")
        self.service_api_key = service_api_key
        self.transport = transport
        self._offset = 0

    def _headers(self) -> dict:
        return {"X-API-Key": self.service_api_key} if self.service_api_key else {}

    async def ask_shaniu(self, client: httpx.AsyncClient, parsed: dict) -> str:
        resp = await client.post(
            f"{self.api_base}/chat",
            headers=self._headers(),
            json={"message": parsed["text"], "conversation_id": parsed["conversation_id"]},
        )
        resp.raise_for_status()
        return resp.json().get("response", "")

    async def send_reply(self, client: httpx.AsyncClient, chat_id: int, text: str) -> None:
        resp = await client.post(
            f"{TELEGRAM_API}/bot{self.token}/sendMessage",
            json=build_reply_payload(chat_id, text),
        )
        resp.raise_for_status()

    async def handle_update(self, client: httpx.AsyncClient, update: dict) -> bool:
        parsed = parse_update(update)
        if parsed is None:
            return False
        try:
            reply = await self.ask_shaniu(client, parsed)
        except httpx.HTTPError as exc:
            logger.warning("傻妞服务调用失败: %s", exc)
            reply = "傻妞暂时联系不上主机，请稍后再试。"
        await self.send_reply(client, parsed["chat_id"], reply)
        return True

    async def poll_once(self, client: httpx.AsyncClient) -> int:
        resp = await client.get(
            f"{TELEGRAM_API}/bot{self.token}/getUpdates",
            params={"offset": self._offset, "timeout": 30},
        )
        resp.raise_for_status()
        handled = 0
        for update in resp.json().get("result", []):
            self._offset = max(self._offset, int(update.get("update_id", 0)) + 1)
            if await self.handle_update(client, update):
                handled += 1
        return handled

    async def run(self) -> None:
        async with httpx.AsyncClient(timeout=40.0, transport=self.transport) as client:
            logger.info("Telegram 机器人启动，长轮询中…")
            while True:
                try:
                    await self.poll_once(client)
                except httpx.HTTPError as exc:
                    logger.warning("Telegram 轮询异常，5 秒后重试: %s", exc)
                    await asyncio.sleep(5)


def main() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        logger.error("未配置 TELEGRAM_BOT_TOKEN，Telegram 机器人不启动。")
        return
    bot = TelegramBot(
        token=token,
        api_base=os.environ.get("SHANIU_API_BASE", "http://localhost:8000"),
        service_api_key=os.environ.get("SERVICE_API_KEY", ""),
    )
    asyncio.run(bot.run())


if __name__ == "__main__":
    main()
