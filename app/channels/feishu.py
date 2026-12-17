"""飞书（Feishu）渠道：事件订阅回调 + tenant_access_token 发送消息。

回调地址：POST /channels/feishu/events
开放平台：https://open.feishu.cn/app 创建企业自建应用，开启机器人与事件订阅，
订阅 im.message.receive_v1 事件。
"""

from __future__ import annotations

import json
import logging
import re
import time

import httpx

from app.channels import InboundMessage
from app.channels.crypto import feishu_decrypt

logger = logging.getLogger(__name__)
FEISHU_API = "https://open.feishu.cn/open-apis"


# ---------------------------------------------------------------- 纯函数


def extract_token(body: dict) -> str:
    """飞书 v1 事件 token 在顶层，v2 在 header.token。"""
    header = body.get("header") or {}
    return str(header.get("token") or body.get("token") or "")


def is_url_verification(body: dict) -> bool:
    return body.get("type") == "url_verification"


def verify_token(body: dict, verification_token: str) -> bool:
    if not verification_token:
        return False
    return extract_token(body) == verification_token


def decrypt_body(body: dict, encrypt_key: str) -> dict:
    """若事件被加密（{"encrypt": "..."}），解密为明文事件 dict。"""
    if "encrypt" not in body:
        return body
    if not encrypt_key:
        raise ValueError("收到加密事件但未配置 FEISHU_ENCRYPT_KEY")
    return json.loads(feishu_decrypt(str(body["encrypt"]), encrypt_key))


def _parent_sender_id(message: dict, event: dict) -> str:
    """从事件里尽力提取被回复消息的作者 ID（飞书标准事件通常不含此字段）。"""
    for source in (message, event):
        for key in ("parent_sender_id", "parent_sender"):
            value = source.get(key)
            if isinstance(value, dict):
                nested = value.get("sender_id") or value
                if isinstance(nested, dict):
                    found = nested.get("open_id") or nested.get("user_id") or ""
                    if found:
                        return str(found)
            elif value:
                return str(value)
    return ""


def parse_event(
    body: dict,
    *,
    bot_open_id: str = "",
    bot_message_ids: set[str] | frozenset[str] | None = None,
) -> InboundMessage | None:
    """解析 im.message.receive_v1 文本消息；其他事件返回 None。

    is_reply_to_bot 只在能确认父消息是 bot 发的时才为 True：父消息 ID 在
    bot 已发送消息集合里，或事件携带的父消息作者 ID 与 bot_open_id 一致。
    仅有 parent_id（回复群里任何人）不算回复 bot，避免 mention 模式误触发。
    """
    header = body.get("header") or {}
    if header.get("event_type") != "im.message.receive_v1":
        return None
    event = body.get("event") or {}
    message = event.get("message") or {}
    if message.get("message_type") != "text":
        return None
    try:
        content = json.loads(message.get("content") or "{}")
    except json.JSONDecodeError:
        return None
    text = re.sub(r"@_user_\d+\s*", "", str(content.get("text", ""))).strip()
    sender = (event.get("sender") or {}).get("sender_id") or {}
    open_id = sender.get("open_id") or sender.get("user_id") or ""
    if not text or not open_id:
        return None
    mentions = [
        str((m.get("id") or {}).get("open_id") or (m.get("id") or {}).get("user_id") or "")
        for m in (message.get("mentions") or [])
    ]
    is_group = message.get("chat_type") == "group"
    parent_id = str(message.get("parent_id", "") or "")
    parent_sender = _parent_sender_id(message, event)
    is_reply_to_bot = bool(parent_id) and (
        parent_id in (bot_message_ids or set())
        or (bool(bot_open_id) and parent_sender == bot_open_id)
    )
    return InboundMessage(
        channel="feishu",
        user_id=str(open_id),
        text=text,
        target={
            # 群聊回复到群（chat_id），私聊回复到用户（open_id）
            "receive_id": str(message.get("chat_id", "")) if is_group else str(open_id),
            "receive_id_type": "chat_id" if is_group else "open_id",
            "chat_id": message.get("chat_id", ""),
            "message_id": message.get("message_id", ""),
            "parent_id": parent_id,
        },
        raw=body,
        group_id=str(message.get("chat_id", "")) if is_group else "",
        mentions=[m for m in mentions if m],
        is_reply_to_bot=is_reply_to_bot,
        sender_id=str(open_id),
    )


def build_text_content(text: str) -> str:
    return json.dumps({"text": text}, ensure_ascii=False)


# ---------------------------------------------------------------- 客户端


class FeishuClient:
    def __init__(
        self,
        app_id: str = "",
        app_secret: str = "",
        verification_token: str = "",
        encrypt_key: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.app_id = app_id
        self.app_secret = app_secret
        self.verification_token = verification_token
        self.encrypt_key = encrypt_key
        self.transport = transport
        self.timeout = timeout
        self._token = ""
        self._token_expires = 0.0
        # bot 自己发出过的消息 ID（有界）：用于确认群里回复的是 bot 的消息，
        # 而不是把回复任何人的消息都当作回复 bot。进程重启后清空（宁可漏判不误判）。
        self.sent_message_ids: dict[str, None] = {}

    @property
    def configured(self) -> bool:
        return bool(self.app_id and self.app_secret and self.verification_token)

    async def tenant_access_token(self, client: httpx.AsyncClient) -> str:
        if self._token and time.monotonic() < self._token_expires:
            return self._token
        resp = await client.post(
            f"{FEISHU_API}/auth/v3/tenant_access_token/internal",
            json={"app_id": self.app_id, "app_secret": self.app_secret},
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") != 0:
            raise RuntimeError(f"飞书 tenant_access_token 获取失败: {data.get('msg')}")
        self._token = data["tenant_access_token"]
        self._token_expires = time.monotonic() + int(data.get("expire", 7200)) - 120
        return self._token

    async def send_text(self, receive_id: str, text: str, receive_id_type: str = "open_id") -> None:
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            token = await self.tenant_access_token(client)
            resp = await client.post(
                f"{FEISHU_API}/im/v1/messages",
                params={"receive_id_type": receive_id_type},
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "receive_id": receive_id,
                    "msg_type": "text",
                    "content": build_text_content(text),
                },
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("code") != 0:
                raise RuntimeError(f"飞书消息发送失败: {data.get('msg')}")
            message_id = str((data.get("data") or {}).get("message_id", "") or "")
            if message_id:
                self.sent_message_ids[message_id] = None
                while len(self.sent_message_ids) > 500:
                    self.sent_message_ids.pop(next(iter(self.sent_message_ids)))
