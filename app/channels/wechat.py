"""微信渠道：微信公众号服务器回调（签名校验 + XML 被动回复 + 客服消息）。

说明：个人微信没有官方机器人接口，本项目不实现个人微信号自动化；
合规路径是微信公众号（服务号/订阅号）或企业微信。
回调地址：/channels/wechat/callback（GET 校验 + POST 消息）。
"""

from __future__ import annotations

import hashlib
import logging
import time
import xml.etree.ElementTree as ET

import httpx

from app.channels import InboundMessage

logger = logging.getLogger(__name__)
WECHAT_API = "https://api.weixin.qq.com/cgi-bin"


# ---------------------------------------------------------------- 纯函数


def check_signature(token: str, timestamp: str, nonce: str, signature: str) -> bool:
    """公众号签名：token/timestamp/nonce 排序拼接后 SHA1。"""
    if not token:
        return False
    joined = "".join(sorted([token, timestamp, nonce]))
    return hashlib.sha1(joined.encode("utf-8")).hexdigest() == signature


def parse_xml_message(xml_text: str) -> InboundMessage | None:
    """解析公众号推送的文本消息 XML。"""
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
        channel="wechat",
        user_id=user_id,
        text=text,
        target={"to_user": field("ToUserName"), "msg_id": field("MsgId")},
        raw={"xml": xml_text},
    )


def build_reply_xml(
    to_user: str, from_user: str, content: str, create_time: int | None = None
) -> str:
    """构造被动回复文本消息 XML（to_user 为粉丝 OpenID，from_user 为公众号原始 ID）。"""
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


def build_customer_payload(openid: str, text: str) -> dict:
    return {"touser": openid, "msgtype": "text", "text": {"content": text}}


# ---------------------------------------------------------------- 客户端


class WeChatClient:
    def __init__(
        self,
        token: str = "",
        app_id: str = "",
        app_secret: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.token = token
        self.app_id = app_id
        self.app_secret = app_secret
        self.transport = transport
        self.timeout = timeout
        self._access_token = ""
        self._token_expires = 0.0

    @property
    def configured(self) -> bool:
        return bool(self.token)

    @property
    def api_configured(self) -> bool:
        return bool(self.app_id and self.app_secret)

    async def access_token(self, client: httpx.AsyncClient) -> str:
        if self._access_token and time.monotonic() < self._token_expires:
            return self._access_token
        resp = await client.get(
            f"{WECHAT_API}/token",
            params={
                "grant_type": "client_credential",
                "appid": self.app_id,
                "secret": self.app_secret,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        if "access_token" not in data:
            raise RuntimeError(f"微信 access_token 获取失败: {data.get('errmsg')}")
        self._access_token = data["access_token"]
        self._token_expires = time.monotonic() + int(data.get("expires_in", 7200)) - 120
        return self._access_token

    async def send_customer_text(self, openid: str, text: str) -> None:
        """客服消息（需粉丝 48 小时内互动过；被动回复超时场景的补充通道）。"""
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            token = await self.access_token(client)
            resp = await client.post(
                f"{WECHAT_API}/message/custom/send",
                params={"access_token": token},
                json=build_customer_payload(openid, text),
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("errcode") != 0:
                raise RuntimeError(f"微信客服消息发送失败: {data.get('errmsg')}")
