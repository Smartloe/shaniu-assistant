"""企业微信渠道：群机器人 Webhook 发送 + 自建应用回调（签名校验 + AES 加解密）。

回调地址：/channels/wecom/callback（GET 校验 + POST 消息）。
群机器人：POST /channels/wecom/robot（内部推送，需服务访问密钥）。
"""

from __future__ import annotations

import logging
import secrets
import time
import xml.etree.ElementTree as ET

import httpx

from app.channels import InboundMessage
from app.channels.crypto import wecom_decrypt, wecom_encrypt, wecom_signature

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------- 纯函数


def parse_xml_message(xml_text: str) -> InboundMessage | None:
    """解析解密后的企业微信应用消息 XML。"""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None

    def field(name: str) -> str:
        el = root.find(name)
        return (el.text or "").strip() if el is not None else ""

    if field("MsgType") != "text":
        return None
    text = field("Content")
    user_id = field("FromUserName")
    if not text or not user_id:
        return None
    return InboundMessage(
        channel="wecom",
        user_id=user_id,
        text=text,
        target={"to_user": field("ToUserName"), "agent_id": field("AgentID")},
        raw={"xml": xml_text},
    )


def build_reply_xml(
    to_user: str, from_user: str, content: str, create_time: int | None = None
) -> str:
    ts = int(create_time if create_time is not None else time.time())
    return (
        "<xml>"
        f"<ToUserName><![CDATA[{to_user}]]></ToUserName>"
        f"<FromUserName><![CDATA[{from_user}]]></FromUserName>"
        f"<CreateTime>{ts}</CreateTime>"
        "<MsgType><![CDATA[text]]></MsgType>"
        f"<Content><![CDATA[{content}]]></Content>"
        "</xml>"
    )


def build_encrypted_reply(
    reply_xml: str,
    token: str,
    encoding_aes_key: str,
    corp_id: str,
    timestamp: str | None = None,
    nonce: str | None = None,
) -> str:
    """构造企业微信被动回复的加密信封 XML。"""
    encrypt = wecom_encrypt(reply_xml, encoding_aes_key, corp_id)
    ts = timestamp or str(int(time.time()))
    nc = nonce or secrets.token_hex(8)
    signature = wecom_signature(token, ts, nc, encrypt)
    return (
        "<xml>"
        f"<Encrypt><![CDATA[{encrypt}]]></Encrypt>"
        f"<MsgSignature><![CDATA[{signature}]]></MsgSignature>"
        f"<TimeStamp>{ts}</TimeStamp>"
        f"<Nonce><![CDATA[{nc}]]></Nonce>"
        "</xml>"
    )


def extract_encrypt(xml_text: str) -> str:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return ""
    el = root.find("Encrypt")
    return (el.text or "").strip() if el is not None else ""


def build_robot_payload(text: str) -> dict:
    return {"msgtype": "text", "text": {"content": text}}


# ---------------------------------------------------------------- 客户端


class WeComClient:
    def __init__(
        self,
        corp_id: str = "",
        secret: str = "",
        token: str = "",
        encoding_aes_key: str = "",
        robot_webhook: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.corp_id = corp_id
        self.secret = secret
        self.token = token
        self.encoding_aes_key = encoding_aes_key
        self.robot_webhook = robot_webhook
        self.transport = transport
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        """应用回调是否已配置。"""
        return bool(self.corp_id and self.token and self.encoding_aes_key)

    @property
    def robot_configured(self) -> bool:
        return bool(self.robot_webhook)

    def verify_and_decrypt(
        self, msg_signature: str, timestamp: str, nonce: str, encrypt: str
    ) -> str:
        expected = wecom_signature(self.token, timestamp, nonce, encrypt)
        if expected != msg_signature:
            raise ValueError("企业微信 msg_signature 校验失败")
        return wecom_decrypt(encrypt, self.encoding_aes_key, self.corp_id)

    async def send_robot_text(self, text: str) -> None:
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            resp = await client.post(self.robot_webhook, json=build_robot_payload(text))
            resp.raise_for_status()
            data = resp.json()
            if data.get("errcode") != 0:
                raise RuntimeError(f"企业微信群机器人发送失败: {data.get('errmsg')}")
