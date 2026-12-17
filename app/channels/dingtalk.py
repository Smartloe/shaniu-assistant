"""钉钉渠道：企业内部机器人 Outgoing 回调 + 群机器人 Webhook（加签）发送。

回调地址：POST /channels/dingtalk/outgoing
群机器人推送：POST /channels/dingtalk/robot（内部推送，需服务访问密钥）。
在钉钉开放平台（https://open.dingtalk.com）创建企业内部机器人并配置 Outgoing。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import time
from urllib.parse import quote_plus, urlparse

import httpx

from app.channels import InboundMessage

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------- 纯函数


def compute_sign(secret: str, timestamp: str) -> str:
    """钉钉加签：HMAC-SHA256(key=secret, msg="{timestamp}\\n{secret}") 后 Base64。"""
    string_to_sign = f"{timestamp}\n{secret}"
    digest = hmac.new(
        secret.encode("utf-8"), string_to_sign.encode("utf-8"), hashlib.sha256
    ).digest()
    return base64.b64encode(digest).decode("utf-8")


def verify_signature(
    secret: str,
    timestamp: str,
    sign: str,
    *,
    now_ms: int | None = None,
    max_age_ms: int = 3_600_000,
) -> bool:
    """校验 Outgoing 回调签名，并拒绝过期时间戳防重放。

    钉钉的签名只绑定 timestamp 本身、不绑定请求体，若不校验时间窗，
    一对泄露的 timestamp/sign 可被无限期重放伪造事件。按钉钉文档
    要求，timestamp 与服务器当前时间相差超过 1 小时即视为无效。
    """
    if not secret or not timestamp or not sign:
        return False
    try:
        ts_ms = int(timestamp)
    except (TypeError, ValueError):
        return False
    current_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    if abs(current_ms - ts_ms) > max_age_ms:
        return False
    return hmac.compare_digest(compute_sign(secret, timestamp), sign)


def build_signed_url(webhook: str, secret: str, timestamp_ms: int | None = None) -> str:
    """群机器人加签模式：给 Webhook URL 追加 timestamp 与 sign 参数。"""
    if not secret:
        return webhook
    ts = str(timestamp_ms if timestamp_ms is not None else int(time.time() * 1000))
    sign = quote_plus(compute_sign(secret, ts))
    sep = "&" if "?" in webhook else "?"
    return f"{webhook}{sep}timestamp={ts}&sign={sign}"


def parse_outgoing(body: dict) -> InboundMessage | None:
    """解析钉钉机器人 Outgoing 回调（text 类型）。"""
    if body.get("msgtype") != "text":
        return None
    text = str((body.get("text") or {}).get("content", "")).strip()
    user_id = str(body.get("senderStaffId") or body.get("senderId") or "")
    if not text or not user_id:
        return None
    is_group = str(body.get("conversationType", "")) == "2"
    return InboundMessage(
        channel="dingtalk",
        user_id=user_id,
        text=text,
        target={
            "session_webhook": str(body.get("sessionWebhook", "")),
            "conversation_id": str(body.get("conversationId", "")),
            "sender_nick": str(body.get("senderNick", "")),
        },
        raw=body,
        group_id=str(body.get("conversationId", "")) if is_group else "",
        # 钉钉 Outgoing 仅在群内 @机器人时触发，天然带 @bot 标记
        mentions=["dingtalk-bot"] if is_group else [],
        sender_id=user_id,
        sender_name=str(body.get("senderNick", "")),
    )


def build_text_payload(text: str) -> dict:
    return {"msgtype": "text", "text": {"content": text}}


def is_valid_session_webhook(url: str) -> bool:
    """sessionWebhook 只允许钉钉官方域名，防止伪造回调把服务器当跳板
    向任意地址发请求（签名不绑定请求体，窗口内重放时尤其重要）。"""
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    return parsed.scheme == "https" and (host == "dingtalk.com" or host.endswith(".dingtalk.com"))


# ---------------------------------------------------------------- 客户端


class DingTalkClient:
    def __init__(
        self,
        robot_secret: str = "",
        webhook: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.robot_secret = robot_secret
        self.webhook = webhook
        self.transport = transport
        self.timeout = timeout

    @property
    def outgoing_configured(self) -> bool:
        return bool(self.robot_secret)

    @property
    def robot_configured(self) -> bool:
        return bool(self.webhook)

    async def reply_via_session_webhook(self, session_webhook: str, text: str) -> None:
        if not session_webhook:
            raise ValueError("sessionWebhook 为空")
        if not is_valid_session_webhook(session_webhook):
            raise ValueError("sessionWebhook 不是钉钉官方域名，已拒绝")
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            resp = await client.post(session_webhook, json=build_text_payload(text))
            resp.raise_for_status()

    async def send_robot_text(self, text: str) -> None:
        url = build_signed_url(self.webhook, self.robot_secret)
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            resp = await client.post(url, json=build_text_payload(text))
            resp.raise_for_status()
            data = resp.json()
            if data.get("errcode") != 0:
                raise RuntimeError(f"钉钉群机器人发送失败: {data.get('errmsg')}")
