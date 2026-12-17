"""Telegram 渠道适配器：长轮询 getUpdates → 转发到傻妞 /webhook/telegram → sendMessage 回复。

走通用 Webhook 而非 /chat：带上发送者 user_id 与群聊标记，
让服务端按发送者隔离长期事实（陌生人不会拿到主人的记忆）。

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


def utf16_slice(text: str, offset: int, length: int) -> str:
    """按 Telegram entity 的 UTF-16 code unit 偏移切文本。

    Telegram 的 offset/length 以 UTF-16 code units 计，Python 切片以
    Unicode code points 计；艾特前有 emoji 等非 BMP 字符时直接切片会错位。
    """
    if offset < 0 or length <= 0:
        return ""
    encoded = text.encode("utf-16-le", errors="surrogatepass")
    chunk = encoded[offset * 2 : (offset + length) * 2]
    return chunk.decode("utf-16-le", errors="replace")


def bot_id_from_token(token: str) -> int | None:
    """Telegram bot token 形如 ``<bot_user_id>:<secret>``，前缀即 bot 的 user id。"""
    head, sep, _ = (token or "").partition(":")
    if sep and head.isdigit():
        return int(head)
    return None


def parse_update(
    update: dict, bot_username: str = "", bot_user_id: int | None = None
) -> dict | None:
    """从 Telegram update 中提取文本消息；非文本消息返回 None。

    群聊额外提取 group_id / 是否 @ 机器人 / 是否回复机器人，
    供服务端群聊策略（艾特/静默/冷却/上限）判断。
    """
    message = update.get("message") or update.get("edited_message")
    if not isinstance(message, dict):
        return None
    text = message.get("text")
    chat = message.get("chat") or {}
    chat_id = chat.get("id")
    if not text or chat_id is None:
        return None
    sender = message.get("from") or {}
    is_group = chat.get("type") in ("group", "supergroup")
    mentions: list[str] = []
    for entity in message.get("entities") or []:
        if not isinstance(entity, dict):
            continue
        if entity.get("type") == "mention" and bot_username:
            start = int(entity.get("offset", 0))
            length = int(entity.get("length", 0))
            if utf16_slice(text, start, length).lower() == f"@{bot_username.lower()}":
                mentions.append("telegram-bot")
        elif entity.get("type") == "text_mention" and bot_user_id is not None:
            # 只认艾特本 bot 的 text_mention；艾特其他 bot 不算。
            # 拿不到本 bot id 时不标记（宁可漏判走 username 艾特，也不误判）。
            user = entity.get("user") or {}
            if user.get("id") == bot_user_id:
                mentions.append("telegram-bot")
    reply_to = message.get("reply_to_message") or {}
    reply_from = reply_to.get("from") or {}
    return {
        "chat_id": chat_id,
        "user_id": sender.get("id"),
        "text": text,
        "conversation_id": f"telegram:{chat_id}",
        "is_group": is_group,
        "group_id": str(chat_id) if is_group else "",
        "mentions": mentions,
        # 只认回复本 bot 消息；回复其他 bot 不算，本 bot id 未知时不标记
        "is_reply_to_bot": bot_user_id is not None and reply_from.get("id") == bot_user_id,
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
        bot_username: str = "",
        bot_user_id: int | None = None,
    ) -> None:
        self.token = token
        self.api_base = api_base.rstrip("/")
        self.service_api_key = service_api_key
        self.bot_username = bot_username
        # 未显式配置时从 token 前缀推导本 bot 的 user id
        self.bot_user_id = bot_user_id if bot_user_id is not None else bot_id_from_token(token)
        self.transport = transport
        self._offset = 0
        self._failures: dict[int, int] = {}

    def _headers(self) -> dict:
        return {"X-API-Key": self.service_api_key} if self.service_api_key else {}

    async def ask_shaniu(self, client: httpx.AsyncClient, parsed: dict) -> str:
        # 走渠道 Webhook：服务端按 user_id 隔离长期事实，群聊不注入/不查询
        resp = await client.post(
            f"{self.api_base}/webhook/telegram",
            headers=self._headers(),
            json={
                "message": parsed["text"],
                "user_id": str(parsed["user_id"] or ""),
                "conversation_id": parsed["conversation_id"],
                "is_group": bool(parsed.get("is_group")),
                "group_id": parsed.get("group_id") or None,
                "mentions": parsed.get("mentions") or [],
                "is_reply_to_bot": bool(parsed.get("is_reply_to_bot")),
                # 群回复计数推迟到 sendMessage 成功后回执，发送失败不消耗上限
                "defer_reply_record": bool(parsed.get("is_group")),
            },
        )
        resp.raise_for_status()
        return resp.json().get("response", "")

    async def report_delivered(self, client: httpx.AsyncClient, parsed: dict) -> None:
        """群回复发送成功后回执服务端计数；回执失败只记日志，不触发重发。"""
        if not parsed.get("is_group"):
            return
        try:
            resp = await client.post(
                f"{self.api_base}/webhook/telegram/delivered",
                headers=self._headers(),
                json={"group_id": parsed.get("group_id") or ""},
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("群回复送达回执失败（不影响已发送回复）: %s", exc)

    async def send_reply(self, client: httpx.AsyncClient, chat_id: int, text: str) -> None:
        resp = await client.post(
            f"{TELEGRAM_API}/bot{self.token}/sendMessage",
            json=build_reply_payload(chat_id, text),
        )
        resp.raise_for_status()

    async def handle_update(self, client: httpx.AsyncClient, update: dict) -> bool:
        parsed = parse_update(update, self.bot_username, self.bot_user_id)
        if parsed is None:
            return False
        try:
            reply = await self.ask_shaniu(client, parsed)
        except httpx.HTTPError as exc:
            logger.warning("傻妞服务调用失败: %s", exc)
            reply = "傻妞暂时联系不上主机，请稍后再试。"
        if not reply:
            return True  # 群聊策略决定不回应（未被 @ / 静默 / 冷却中）
        await self.send_reply(client, parsed["chat_id"], reply)
        await self.report_delivered(client, parsed)
        return True

    async def poll_once(self, client: httpx.AsyncClient) -> int:
        resp = await client.get(
            f"{TELEGRAM_API}/bot{self.token}/getUpdates",
            params={"offset": self._offset, "timeout": 30},
        )
        resp.raise_for_status()
        handled = 0
        for update in resp.json().get("result", []):
            update_id = int(update.get("update_id", 0))
            try:
                ok = await self.handle_update(client, update)
            except Exception as exc:
                # 处理失败不推进 offset，下一轮重试，避免回复丢失；
                # 同一 update 连续失败 3 次则丢弃，防止毒消息卡死轮询。
                self._failures[update_id] = self._failures.get(update_id, 0) + 1
                if self._failures[update_id] >= 3:
                    logger.warning("Telegram update %s 处理失败 3 次，丢弃: %s", update_id, exc)
                    self._offset = max(self._offset, update_id + 1)
                    self._failures.pop(update_id, None)
                    continue
                logger.warning("Telegram update %s 处理失败，下轮重试: %s", update_id, exc)
                break
            self._offset = max(self._offset, update_id + 1)
            self._failures.pop(update_id, None)
            if ok:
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
        bot_username=os.environ.get("TELEGRAM_BOT_USERNAME", "").lstrip("@"),
        bot_user_id=int(os.environ["TELEGRAM_BOT_ID"])
        if os.environ.get("TELEGRAM_BOT_ID", "").isdigit()
        else None,
    )
    asyncio.run(bot.run())


if __name__ == "__main__":
    main()
