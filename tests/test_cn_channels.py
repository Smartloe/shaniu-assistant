import base64
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from typing import ClassVar

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from app.channels import dingtalk as dingtalk_ch
from app.channels import feishu as feishu_ch
from app.channels import qq as qq_ch
from app.channels import wechat as wechat_ch
from app.channels import wecom as wecom_ch
from app.channels.crypto import feishu_encrypt, wecom_encrypt, wecom_signature
from app.llm import ChatResult
from app.main import create_app
from app.memory import ConversationStore
from app.settings import Settings


class StubLLM:
    providers: ClassVar[list] = []

    async def chat(self, messages, **_kwargs):
        return ChatResult(content="希瑞哥哥，我在。", model="stub", provider="stub")

    async def stream_chat(self, messages, **_kwargs):
        yield "好"

    def provider_status(self):
        return []

    async def aclose(self):
        return None


def make_client(tmp_path, handler=None, **settings_kwargs) -> TestClient:
    settings = Settings(
        openai_api_key="test-key", db_path=str(tmp_path / "a.db"), _env_file=None, **settings_kwargs
    )
    transport = httpx.MockTransport(handler) if handler else None
    app = create_app(
        settings, StubLLM(), ConversationStore(settings.db_path), channel_transport=transport
    )
    return TestClient(app)


# ---------------------------------------------------------------- 飞书


def test_feishu_parse_event():
    body = {
        "schema": "2.0",
        "header": {"event_type": "im.message.receive_v1", "token": "vt"},
        "event": {
            "sender": {"sender_id": {"open_id": "ou_123"}},
            "message": {
                "message_type": "text",
                "chat_id": "oc_1",
                "message_id": "om_1",
                "content": json.dumps({"text": "@_user_1 现在几点"}),
            },
        },
    }
    inbound = feishu_ch.parse_event(body)
    assert inbound is not None
    assert inbound.text == "现在几点"
    assert inbound.conversation_id == "feishu:ou_123"
    assert feishu_ch.parse_event({"header": {"event_type": "other"}}) is None


def test_feishu_challenge_and_message_flow(tmp_path):
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "tenant_access_token" in url:
            return httpx.Response(200, json={"code": 0, "tenant_access_token": "t", "expire": 7200})
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"code": 0})

    client = make_client(
        tmp_path,
        handler,
        feishu_app_id="cli_x",
        feishu_app_secret="s",
        feishu_verification_token="vt",
    )
    r = client.post(
        "/channels/feishu/events",
        json={
            "type": "url_verification",
            "challenge": "abc123",
            "token": "vt",
        },
    )
    assert r.status_code == 200 and r.json()["challenge"] == "abc123"
    bad = client.post(
        "/channels/feishu/events",
        json={
            "type": "url_verification",
            "challenge": "abc123",
            "token": "wrong",
        },
    )
    assert bad.status_code == 403

    event = {
        "schema": "2.0",
        "header": {"event_type": "im.message.receive_v1", "token": "vt"},
        "event": {
            "sender": {"sender_id": {"open_id": "ou_9"}},
            "message": {"message_type": "text", "content": json.dumps({"text": "你好"})},
        },
    }
    r2 = client.post("/channels/feishu/events", json=event)
    assert r2.status_code == 200
    assert sent and json.loads(sent[0]["content"])["text"] == "希瑞哥哥，我在。"


def test_feishu_encrypted_challenge(tmp_path):
    client = make_client(
        tmp_path,
        None,
        feishu_app_id="cli_x",
        feishu_app_secret="s",
        feishu_verification_token="vt",
        feishu_encrypt_key="ekey",
    )
    plain = json.dumps({"type": "url_verification", "challenge": "enc1", "token": "vt"})
    r = client.post("/channels/feishu/events", json={"encrypt": feishu_encrypt(plain, "ekey")})
    assert r.status_code == 200 and r.json()["challenge"] == "enc1"


# ---------------------------------------------------------------- QQ


def test_qq_validation_signature_verifies():
    signature = qq_ch.sign_validation("botsecret", "1700000000", "plain-token")
    seed = qq_ch._seed_from_secret("botsecret")
    public = Ed25519PrivateKey.from_private_bytes(seed).public_key()
    public.verify(bytes.fromhex(signature), b"1700000000plain-token")  # 不抛异常即通过
    assert qq_ch.verify_event_signature("botsecret", "1700000000", b"{}", signature) is False


def test_qq_parse_events():
    c2c = {
        "op": 0,
        "t": "C2C_MESSAGE_CREATE",
        "d": {"id": "m1", "content": "你好", "author": {"user_openid": "u_open"}},
    }
    inbound = qq_ch.parse_qq_event(c2c)
    assert inbound.conversation_id == "qq:u_open"
    assert inbound.target["kind"] == "c2c"

    group = {
        "op": 0,
        "t": "GROUP_AT_MESSAGE_CREATE",
        "d": {
            "id": "m2",
            "content": "<@!123> 现在几点",
            "group_openid": "g_open",
            "author": {"member_openid": "mem1"},
        },
    }
    inbound2 = qq_ch.parse_qq_event(group)
    assert inbound2.text == "现在几点"
    assert inbound2.target == {"kind": "group", "id": "g_open", "msg_id": "m2"}


def test_qq_webhook_op13(tmp_path):
    client = make_client(tmp_path, None, qq_bot_app_id="123", qq_bot_secret="botsecret")
    r = client.post(
        "/channels/qq/webhook",
        json={
            "op": 13,
            "d": {"plain_token": "pt", "event_ts": "1700000000"},
        },
    )
    assert r.status_code == 200
    assert r.json()["plain_token"] == "pt"
    assert r.json()["signature"] == qq_ch.sign_validation("botsecret", "1700000000", "pt")


def test_qq_webhook_requires_valid_signature(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"access_token": "t", "expires_in": 7200})

    client = make_client(tmp_path, handler, qq_bot_app_id="123", qq_bot_secret="botsecret")
    raw = json.dumps(
        {
            "op": 0,
            "t": "C2C_MESSAGE_CREATE",
            "d": {"id": "m1", "content": "你好", "author": {"user_openid": "u_open"}},
        }
    ).encode()
    # 无签名头 → 拒绝（不能再跳过验签）
    r = client.post("/channels/qq/webhook", content=raw)
    assert r.status_code == 403
    # 签名错误 → 拒绝
    r = client.post(
        "/channels/qq/webhook",
        content=raw,
        headers={"x-signature-ed25519": "00" * 64, "x-signature-timestamp": "1700000000"},
    )
    assert r.status_code == 403
    # 有效签名 → 正常处理
    key = Ed25519PrivateKey.from_private_bytes(qq_ch._seed_from_secret("botsecret"))
    signature = key.sign(b"1700000000" + raw).hex()
    r = client.post(
        "/channels/qq/webhook",
        content=raw,
        headers={"x-signature-ed25519": signature, "x-signature-timestamp": "1700000000"},
    )
    assert r.status_code == 200
    assert r.json() == {"op": 12}


def test_onebot_requires_token_when_configured(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "ok"})

    client = make_client(
        tmp_path,
        handler,
        onebot_api_base="http://127.0.0.1:3000",
        onebot_access_token="tok123",
    )
    event = {
        "post_type": "message",
        "message_type": "private",
        "user_id": 777,
        "message": "你好",
    }
    assert client.post("/channels/qq/onebot", json=event).status_code == 403
    assert (
        client.post(
            "/channels/qq/onebot", json=event, headers={"Authorization": "Bearer wrong"}
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/channels/qq/onebot", json=event, headers={"Authorization": "Bearer tok123"}
        ).status_code
        == 200
    )
    assert (
        client.post("/channels/qq/onebot?access_token=tok123", json=event).status_code == 200
    )


def test_onebot_parse_and_flow(tmp_path):
    event = {
        "post_type": "message",
        "message_type": "group",
        "group_id": 555,
        "user_id": 777,
        "message": [
            {"type": "at", "data": {"qq": "1"}},
            {"type": "text", "data": {"text": "现在几点"}},
        ],
    }
    inbound = qq_ch.parse_onebot_event(event)
    assert inbound.text == "现在几点"
    assert inbound.conversation_id == "qq:555"  # 群会话以 group_id 为单位
    assert qq_ch.build_onebot_send_payload(inbound.target, "好") == {
        "message_type": "group",
        "group_id": 555,
        "message": "好",
    }

    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "ok"})

    client = make_client(tmp_path, handler, onebot_api_base="http://127.0.0.1:3000")
    r = client.post(
        "/channels/qq/onebot",
        json={
            "post_type": "message",
            "message_type": "private",
            "user_id": 777,
            "message": "[CQ:face,id=1]你好",
        },
    )
    assert r.status_code == 200
    assert sent[0]["message"] == "希瑞哥哥，我在。" and sent[0]["user_id"] == 777


# ---------------------------------------------------------------- 微信公众号


def _wechat_sig(token: str, ts: str, nonce: str) -> str:
    return hashlib.sha1("".join(sorted([token, ts, nonce])).encode()).hexdigest()


def test_wechat_signature_and_xml():
    assert wechat_ch.check_signature("tok", "1", "n", _wechat_sig("tok", "1", "n")) is True
    assert wechat_ch.check_signature("tok", "1", "n", "bad") is False
    xml = (
        "<xml><ToUserName><![CDATA[gh_1]]></ToUserName>"
        "<FromUserName><![CDATA[oUser]]></FromUserName><CreateTime>1</CreateTime>"
        "<MsgType><![CDATA[text]]></MsgType><Content><![CDATA[你好]]></Content>"
        "<MsgId>42</MsgId></xml>"
    )
    inbound = wechat_ch.parse_xml_message(xml)
    assert inbound.conversation_id == "wechat:oUser" and inbound.text == "你好"
    reply = wechat_ch.build_reply_xml("oUser", "gh_1", "我在", create_time=99)
    assert "<ToUserName><![CDATA[oUser]]></ToUserName>" in reply
    assert "<Content><![CDATA[我在]]></Content>" in reply


def test_reply_xml_cdata_terminator_roundtrips():
    # 回复内容含字面量 ]]> 时不能产生畸形 XML，解析读回须与原文一致
    tricky = "引用分隔符 ]]> 和 ]]>]]> 结尾"
    for builder in (wechat_ch.build_reply_xml, wecom_ch.build_reply_xml):
        xml_text = builder("oUser", "gh_1", tricky, create_time=99)
        root = ET.fromstring(xml_text)
        assert root.findtext("Content") == tricky


def test_wechat_callback_flow(tmp_path):
    client = make_client(tmp_path, None, wechat_token="tok")
    sig = _wechat_sig("tok", "123", "nonce1")
    r = client.get(
        "/channels/wechat/callback",
        params={
            "signature": sig,
            "timestamp": "123",
            "nonce": "nonce1",
            "echostr": "echo-me",
        },
    )
    assert r.status_code == 200 and r.text == "echo-me"

    xml = (
        "<xml><ToUserName><![CDATA[gh_1]]></ToUserName>"
        "<FromUserName><![CDATA[oUser]]></FromUserName>"
        "<MsgType><![CDATA[text]]></MsgType><Content><![CDATA[你好]]></Content></xml>"
    )
    r2 = client.post(
        "/channels/wechat/callback",
        params={"signature": sig, "timestamp": "123", "nonce": "nonce1"},
        content=xml.encode(),
    )
    assert r2.status_code == 200
    assert "希瑞哥哥，我在。" in r2.text


# ---------------------------------------------------------------- 企业微信

WECOM_AES_KEY = base64.b64encode(b"0123456789abcdef0123456789abcdef").decode().rstrip("=")


def test_wecom_signature_and_crypto_roundtrip():
    encrypt = wecom_encrypt("<xml>hi</xml>", WECOM_AES_KEY, "corp1")
    sig = wecom_signature("tok", "1", "n", encrypt)
    expected = hashlib.sha1("".join(sorted(["tok", "1", "n", encrypt])).encode()).hexdigest()
    assert sig == expected
    from app.channels.crypto import wecom_decrypt

    assert wecom_decrypt(encrypt, WECOM_AES_KEY, "corp1") == "<xml>hi</xml>"


def test_wecom_callback_flow(tmp_path):
    client = make_client(
        tmp_path,
        None,
        wecom_corp_id="corp1",
        wecom_token="tok",
        wecom_encoding_aes_key=WECOM_AES_KEY,
    )
    echostr_enc = wecom_encrypt("hello-echo", WECOM_AES_KEY, "corp1")
    sig = wecom_signature("tok", "123", "n1", echostr_enc)
    r = client.get(
        "/channels/wecom/callback",
        params={
            "msg_signature": sig,
            "timestamp": "123",
            "nonce": "n1",
            "echostr": echostr_enc,
        },
    )
    assert r.status_code == 200 and r.text == "hello-echo"

    inner = (
        "<xml><ToUserName><![CDATA[corp1]]></ToUserName>"
        "<FromUserName><![CDATA[zhangsan]]></FromUserName>"
        "<MsgType><![CDATA[text]]></MsgType><Content><![CDATA[你好]]></Content>"
        "<AgentID>1000002</AgentID></xml>"
    )
    enc = wecom_encrypt(inner, WECOM_AES_KEY, "corp1")
    sig2 = wecom_signature("tok", "124", "n2", enc)
    body = f"<xml><Encrypt><![CDATA[{enc}]]></Encrypt></xml>"
    r2 = client.post(
        "/channels/wecom/callback",
        params={"msg_signature": sig2, "timestamp": "124", "nonce": "n2"},
        content=body.encode(),
    )
    assert r2.status_code == 200
    reply_encrypt = wecom_ch.extract_encrypt(r2.text)
    from app.channels.crypto import wecom_decrypt

    plain = wecom_decrypt(reply_encrypt, WECOM_AES_KEY, "corp1")
    assert "希瑞哥哥，我在。" in plain


def test_wecom_robot_payload():
    assert wecom_ch.build_robot_payload("hi") == {"msgtype": "text", "text": {"content": "hi"}}


# ---------------------------------------------------------------- 钉钉


def test_dingtalk_signature_and_parse():
    sign = dingtalk_ch.compute_sign("sec", "1700000000000")
    now_ms = 1700000000000
    assert dingtalk_ch.verify_signature("sec", "1700000000000", sign, now_ms=now_ms) is True
    assert dingtalk_ch.verify_signature("sec", "1700000000000", "bad", now_ms=now_ms) is False
    # 过期时间戳即使签名正确也必须拒绝，防 timestamp/sign 重放伪造事件
    stale_ms = now_ms + 3_600_001
    assert dingtalk_ch.verify_signature("sec", "1700000000000", sign, now_ms=stale_ms) is False
    assert dingtalk_ch.verify_signature("sec", "not-a-ts", sign, now_ms=now_ms) is False
    # sessionWebhook 域名白名单：只允许钉钉官方域名
    assert dingtalk_ch.is_valid_session_webhook(
        "https://oapi.dingtalk.com/robot/sendBySession?session=x"
    )
    assert not dingtalk_ch.is_valid_session_webhook("https://example.com/hook")
    assert not dingtalk_ch.is_valid_session_webhook("https://dingtalk.com.evil.com/hook")
    assert not dingtalk_ch.is_valid_session_webhook("http://oapi.dingtalk.com/hook")
    url = dingtalk_ch.build_signed_url(
        "https://oapi.dingtalk.com/robot/send?access_token=x", "sec", 1700000000000
    )
    assert "timestamp=1700000000000" in url and "sign=" in url

    inbound = dingtalk_ch.parse_outgoing(
        {
            "msgtype": "text",
            "text": {"content": " 现在几点 "},
            "senderStaffId": "staff1",
            "sessionWebhook": "https://oapi.dingtalk.com/robot/sendBySession?session=test",
            "conversationId": "cid1",
        }
    )
    assert inbound.conversation_id == "dingtalk:staff1"
    assert inbound.text == "现在几点"


def test_dingtalk_outgoing_flow(tmp_path):
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"errcode": 0})

    client = make_client(tmp_path, handler, dingtalk_robot_secret="sec")
    ts = str(int(time.time() * 1000))
    sign = dingtalk_ch.compute_sign("sec", ts)
    r = client.post(
        "/channels/dingtalk/outgoing",
        headers={"timestamp": ts, "sign": sign},
        json={
            "msgtype": "text",
            "text": {"content": "你好"},
            "senderStaffId": "staff1",
            "sessionWebhook": "https://oapi.dingtalk.com/robot/sendBySession?session=test",
        },
    )
    assert r.status_code == 200
    assert sent[0]["text"]["content"] == "希瑞哥哥，我在。"
    bad = client.post(
        "/channels/dingtalk/outgoing",
        headers={"timestamp": ts, "sign": "bad"},
        json={"msgtype": "text", "text": {"content": "x"}},
    )
    assert bad.status_code == 403
    # 签名正确但时间戳已过期（重放）同样拒绝
    stale_ts = str(int(time.time() * 1000) - 3_600_001)
    stale = client.post(
        "/channels/dingtalk/outgoing",
        headers={"timestamp": stale_ts, "sign": dingtalk_ch.compute_sign("sec", stale_ts)},
        json={"msgtype": "text", "text": {"content": "x"}},
    )
    assert stale.status_code == 403


# ---------------------------------------------------------------- 未配置 → 503


def test_unconfigured_channels_return_503(tmp_path):
    client = make_client(tmp_path)
    assert client.post("/channels/feishu/events", json={}).status_code == 503
    assert client.post("/channels/qq/webhook", json={}).status_code == 503
    assert client.post("/channels/qq/onebot", json={}).status_code == 503
    assert client.get("/channels/wechat/callback").status_code == 503
    assert client.get("/channels/wecom/callback").status_code == 503
    assert client.post("/channels/dingtalk/outgoing", json={}).status_code == 503
    health = client.get("/health").json()
    assert health["channels"]["feishu"] is False


def test_feishu_reply_to_bot_requires_known_bot_parent():
    """parent_id 只说明回复了某条消息；确认父消息是 bot 发的才算回复 bot。"""

    def body(parent_id="om_parent", **message_extra):
        return {
            "schema": "2.0",
            "header": {"event_type": "im.message.receive_v1", "token": "vt"},
            "event": {
                "sender": {"sender_id": {"open_id": "ou_123"}},
                "message": {
                    "message_type": "text",
                    "chat_type": "group",
                    "chat_id": "oc_1",
                    "message_id": "om_1",
                    "parent_id": parent_id,
                    "content": json.dumps({"text": "好的"}),
                    **message_extra,
                },
            },
        }

    # 回复群里任何人（父消息未知）→ 不算回复 bot
    assert feishu_ch.parse_event(body()).is_reply_to_bot is False
    # 父消息是 bot 发出过的 → 算回复 bot
    known = feishu_ch.parse_event(body(), bot_message_ids={"om_parent"})
    assert known.is_reply_to_bot is True
    # 事件携带父消息作者且与 bot 一致 → 算；是别人 → 不算
    by_sender = feishu_ch.parse_event(
        body(parent_sender_id={"open_id": "ou_bot"}), bot_open_id="ou_bot"
    )
    assert by_sender.is_reply_to_bot is True
    by_other = feishu_ch.parse_event(
        body(parent_sender_id={"open_id": "ou_other"}), bot_open_id="ou_bot"
    )
    assert by_other.is_reply_to_bot is False
