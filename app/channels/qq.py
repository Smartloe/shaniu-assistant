"""QQ 渠道：官方 QQ 机器人开放平台 Webhook + OneBot v11 适配。

- 官方机器人：POST /channels/qq/webhook。需在 QQ 开放平台（https://q.qq.com）
  创建机器人应用，回调使用 Ed25519 签名（种子由 BotSecret 派生）。
- OneBot v11：POST /channels/qq/onebot。个人 QQ 无官方接口，需经 NapCat 等
  OneBot 实现桥接，回复走 OneBot HTTP API /send_msg。
"""

from __future__ import annotations

import logging
import re
import time

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from app.channels import InboundMessage

logger = logging.getLogger(__name__)
QQ_TOKEN_API = "https://bots.qq.com/app/getAppAccessToken"
QQ_API = "https://api.sgroup.qq.com"


# ---------------------------------------------------------------- Ed25519 签名（纯函数）


def _seed_from_secret(secret: str) -> bytes:
    """QQ 官方规则：BotSecret 重复拼接至至少 32 字节，取前 32 字节作 Ed25519 种子。"""
    seed = secret.encode("utf-8")
    while len(seed) < 32:
        seed += seed
    return seed[:32]


def sign_validation(secret: str, event_ts: str, plain_token: str) -> str:
    """op=13 回调验证：对 event_ts + plain_token 做 Ed25519 签名，返回 hex。"""
    key = Ed25519PrivateKey.from_private_bytes(_seed_from_secret(secret))
    return key.sign((event_ts + plain_token).encode("utf-8")).hex()


def verify_event_signature(secret: str, timestamp: str, body: bytes, signature_hex: str) -> bool:
    """校验事件推送签名：Ed25519(timestamp + body)。"""
    try:
        private = Ed25519PrivateKey.from_private_bytes(_seed_from_secret(secret))
        public: Ed25519PublicKey = private.public_key()
        public.verify(bytes.fromhex(signature_hex), timestamp.encode("utf-8") + body)
        return True
    except (InvalidSignature, ValueError):
        return False


# ---------------------------------------------------------------- 官方机器人事件解析

_MESSAGE_EVENTS = {
    "AT_MESSAGE_CREATE",
    "C2C_MESSAGE_CREATE",
    "GROUP_AT_MESSAGE_CREATE",
    "DIRECT_MESSAGE_CREATE",
}


def _clean_content(content: str) -> str:
    return re.sub(r"<@!?\d+>\s*", "", content or "").strip()


def parse_qq_event(body: dict) -> InboundMessage | None:
    """解析官方机器人消息事件（op=0）。"""
    event_type = body.get("t") or ""
    if event_type not in _MESSAGE_EVENTS:
        return None
    data = body.get("d") or {}
    text = _clean_content(str(data.get("content", "")))
    author = data.get("author") or {}
    msg_id = str(data.get("id", ""))
    # AT 类事件本身即表示 @了机器人，用别名 "qq-bot" 标记 mentions
    mentions = ["qq-bot"] if event_type in ("AT_MESSAGE_CREATE", "GROUP_AT_MESSAGE_CREATE") else []
    sender_id = str(
        author.get("member_openid") or author.get("user_openid") or author.get("id") or ""
    )
    if event_type == "C2C_MESSAGE_CREATE":
        user_id = str(author.get("user_openid") or author.get("id") or "")
        target = {"kind": "c2c", "id": user_id, "msg_id": msg_id}
        group_id = ""
    elif event_type == "GROUP_AT_MESSAGE_CREATE":
        group_id = str(data.get("group_openid", ""))
        user_id = group_id  # 群会话以群为单位
        target = {"kind": "group", "id": group_id, "msg_id": msg_id}
    else:  # 频道 @消息 / 私信
        user_id = str(author.get("id", ""))
        group_id = str(data.get("channel_id", "")) if event_type == "AT_MESSAGE_CREATE" else ""
        target = {"kind": "channel", "id": str(data.get("channel_id", "")), "msg_id": msg_id}
    if not text or not user_id:
        return None
    return InboundMessage(
        channel="qq",
        user_id=user_id,
        text=text,
        target=target,
        raw=body,
        group_id=group_id,
        mentions=mentions,
        sender_id=sender_id,
    )


def build_qq_reply_payload(text: str, msg_id: str = "") -> dict:
    payload: dict = {"content": text, "msg_type": 0}
    if msg_id:
        payload["msg_id"] = msg_id
    return payload


class QQBotClient:
    def __init__(
        self,
        app_id: str = "",
        secret: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.app_id = app_id
        self.secret = secret
        self.transport = transport
        self.timeout = timeout
        self._token = ""
        self._token_expires = 0.0

    @property
    def configured(self) -> bool:
        return bool(self.app_id and self.secret)

    async def access_token(self, client: httpx.AsyncClient) -> str:
        if self._token and time.monotonic() < self._token_expires:
            return self._token
        resp = await client.post(
            QQ_TOKEN_API, json={"appId": self.app_id, "clientSecret": self.secret}
        )
        resp.raise_for_status()
        data = resp.json()
        self._token = data["access_token"]
        self._token_expires = time.monotonic() + int(data.get("expires_in", 7200)) - 120
        return self._token

    async def send_reply(self, target: dict, text: str) -> None:
        kind = target.get("kind")
        target_id = target.get("id", "")
        if kind == "c2c":
            url = f"{QQ_API}/v2/users/{target_id}/messages"
        elif kind == "group":
            url = f"{QQ_API}/v2/groups/{target_id}/messages"
        elif kind == "channel":
            url = f"{QQ_API}/channels/{target_id}/messages"
        else:
            raise ValueError(f"未知 QQ 回复目标: {kind}")
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            token = await self.access_token(client)
            resp = await client.post(
                url,
                headers={"Authorization": f"QQBot {token}"},
                json=build_qq_reply_payload(text, str(target.get("msg_id", ""))),
            )
            resp.raise_for_status()


# ---------------------------------------------------------------- OneBot v11


def _onebot_text(message: object) -> str:
    if isinstance(message, str):
        return re.sub(r"\[CQ:[^\]]+\]", "", message).strip()
    if isinstance(message, list):
        parts = [
            str(seg.get("data", {}).get("text", ""))
            for seg in message
            if isinstance(seg, dict) and seg.get("type") == "text"
        ]
        return "".join(parts).strip()
    return ""


def _onebot_mentions(message: object, self_id: str) -> list[str]:
    ids: list[str] = []
    if isinstance(message, str):
        ids = re.findall(r"\[CQ:at,qq=(\d+)\]", message)
    elif isinstance(message, list):
        ids = [
            str(seg.get("data", {}).get("qq", ""))
            for seg in message
            if isinstance(seg, dict) and seg.get("type") == "at"
        ]
    mentions = [i for i in ids if i]
    if self_id and self_id in mentions:
        mentions.append("qq-bot")  # 与官方机器人统一的 @bot 别名
    return mentions


def parse_onebot_event(body: dict) -> InboundMessage | None:
    """解析 OneBot v11 message 事件。"""
    if body.get("post_type") != "message":
        return None
    text = _onebot_text(body.get("message"))
    message_type = body.get("message_type", "")
    user_id = str(body.get("user_id", ""))
    if not text or not user_id:
        return None
    mentions = _onebot_mentions(body.get("message"), str(body.get("self_id", "")))
    sender_name = str((body.get("sender") or {}).get("nickname", ""))
    if message_type == "group":
        group_id = str(body.get("group_id", ""))
        return InboundMessage(
            channel="qq",
            user_id=f"group:{group_id}",
            text=text,
            target={"kind": "onebot_group", "id": group_id, "user_id": user_id},
            raw=body,
            group_id=group_id,
            mentions=mentions,
            sender_id=user_id,
            sender_name=sender_name,
        )
    return InboundMessage(
        channel="qq",
        user_id=user_id,
        text=text,
        target={"kind": "onebot_private", "id": user_id},
        raw=body,
        mentions=mentions,
        sender_id=user_id,
        sender_name=sender_name,
    )


def build_onebot_send_payload(target: dict, text: str) -> dict:
    if target.get("kind") == "onebot_group":
        return {"message_type": "group", "group_id": int(target["id"]), "message": text}
    return {"message_type": "private", "user_id": int(target["id"]), "message": text}


class OneBotClient:
    def __init__(
        self,
        api_base: str = "",
        access_token: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.access_token = access_token
        self.transport = transport
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        return bool(self.api_base)

    async def send_reply(self, target: dict, text: str) -> None:
        headers = {"Authorization": f"Bearer {self.access_token}"} if self.access_token else {}
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            resp = await client.post(
                f"{self.api_base}/send_msg",
                headers=headers,
                json=build_onebot_send_payload(target, text),
            )
            resp.raise_for_status()
