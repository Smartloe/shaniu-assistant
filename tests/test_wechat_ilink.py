import asyncio
import base64
import json
import stat
from typing import ClassVar

import httpx
from fastapi.testclient import TestClient

from app.channels.wechat_ilink import (
    CredentialStore,
    ILinkClient,
    ILinkService,
    client_version_header,
    generate_uin,
    is_session_paused,
    parse_message,
    parse_updates,
)
from app.llm import ChatResult
from app.main import create_app
from app.memory import ConversationStore
from app.settings import Settings


def run(coro):
    return asyncio.run(coro)


class FakeILinkServer:
    """MockTransport 后端：模拟 iLink 登录状态机与 Bot API。"""

    def __init__(self, statuses=None, updates=None):
        self.statuses = list(statuses or ["confirmed"])
        self.updates = list(updates or [])
        self.requests: list[httpx.Request] = []
        self.sent_messages: list[dict] = []
        self.typing_calls: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path.endswith("/get_bot_qrcode"):
            return httpx.Response(
                200,
                json={
                    "qrcode": "qr-value-1",
                    "qrcode_img_content": "https://example.com/qr.png",
                },
            )
        if path.endswith("/get_qrcode_status"):
            status = self.statuses.pop(0) if self.statuses else "wait"
            if "need_verifycode" in status and "verify_code" not in str(request.url):
                return httpx.Response(200, json={"status": status})
            if status == "confirmed":
                return httpx.Response(
                    200,
                    json={
                        "status": "confirmed",
                        "bot_token": "bot-token-xyz",
                        "ilink_bot_id": "bot@im.bot",
                        "ilink_user_id": "user-1",
                        "baseurl": "https://ilinkai.weixin.qq.com",
                    },
                )
            return httpx.Response(200, json={"status": status})
        if path.endswith("/getupdates"):
            resp = (
                self.updates.pop(0)
                if self.updates
                else {"ret": 0, "msgs": [], "get_updates_buf": "buf1"}
            )
            return httpx.Response(200, json=resp)
        if path.endswith("/sendmessage"):
            self.sent_messages.append(json.loads(request.content))
            return httpx.Response(200, json={"ret": 0})
        if path.endswith("/getconfig"):
            return httpx.Response(200, json={"ret": 0, "typing_ticket": "ticket-1"})
        if path.endswith("/sendtyping"):
            self.typing_calls.append(json.loads(request.content))
            return httpx.Response(200, json={"ret": 0})
        if path.endswith("/notifystart") or path.endswith("/notifystop"):
            return httpx.Response(200, json={"ret": 0})
        return httpx.Response(404, json={})


def make_service(tmp_path, server: FakeILinkServer, chat_fn=None, **service_kwargs):
    store = CredentialStore(str(tmp_path / "ilink.json"))
    client = ILinkClient(store, transport=httpx.MockTransport(server.handler))

    async def default_chat(inbound):
        return f"回复：{inbound.text}"

    return ILinkService(client, chat_fn or default_chat, **service_kwargs), store


def test_uin_and_client_version():
    uin = generate_uin()
    assert base64.b64decode(uin).decode().isdigit()
    assert client_version_header("3.0.1/shaniu-assistant-2.0.0") == str((3 << 16) | 1)


def test_login_state_machine_and_persistence(tmp_path):
    server = FakeILinkServer(statuses=["wait", "scaned", "confirmed"])
    service, _store = make_service(tmp_path, server)

    async def go():
        state = await service.start_login()
        assert state.qrcode_img_content == "https://example.com/qr.png"
        assert (await service.check_login()).status == "wait"
        assert (await service.check_login()).status == "scaned"
        assert (await service.check_login()).status == "confirmed"
        await service.stop_monitor()

    run(go())
    assert service.logged_in
    path = tmp_path / "ilink.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    saved = json.loads(path.read_text())
    assert saved["bot_token"] == "bot-token-xyz"
    assert saved["ilink_user_id"] == "user-1"
    assert saved["x_wechat_uin"]

    # 凭证恢复：新实例直接已登录
    store2 = CredentialStore(str(path))
    assert store2.credentials.logged_in
    assert store2.credentials.bot_token == "bot-token-xyz"


def test_login_need_verifycode(tmp_path):
    server = FakeILinkServer(statuses=["need_verifycode", "confirmed"])
    service, _store = make_service(tmp_path, server)

    async def go():
        await service.start_login()
        state = await service.check_login()
        assert state.need_verifycode is True
        state2 = await service.check_login(verify_code="123456")
        assert state2.status == "confirmed"
        await service.stop_monitor()

    run(go())
    status_reqs = [r for r in server.requests if "get_qrcode_status" in str(r.url)]
    assert "verify_code=123456" in str(status_reqs[-1].url)


def test_parse_updates_text_and_media_placeholders():
    resp = {
        "ret": 0,
        "msgs": [
            {
                "message_type": 1,
                "from_user_id": "u1",
                "context_token": "ctx1",
                "item_list": [{"type": 1, "text_item": {"text": "你好"}}],
            },
            {
                "message_type": 1,
                "from_user_id": "u1",
                "context_token": "ctx2",
                "item_list": [{"type": 2, "image_item": {}}],
            },
            {
                "message_type": 1,
                "from_user_id": "u2",
                "context_token": "ctx3",
                "item_list": [{"type": 3, "voice_item": {"text": "语音转写内容"}}],
            },
            {
                "message_type": 2,
                "from_user_id": "bot",
                "item_list": [{"type": 1, "text_item": {"text": "自己的"}}],
            },
        ],
    }
    msgs = parse_updates(resp)
    assert [m.text for m in msgs] == ["你好", "[图片消息]", "语音转写内容"]
    assert msgs[0].conversation_id == "wechat:u1"
    assert parse_message({"message_type": 1, "from_user_id": "", "item_list": []}) is None
    assert is_session_paused({"ret": -14}) is True
    assert is_session_paused({"errcode": -14}) is True
    assert is_session_paused({"ret": 0}) is False


def test_poll_once_sends_reply_with_context_token(tmp_path):
    server = FakeILinkServer(
        updates=[
            {
                "ret": 0,
                "get_updates_buf": "buf-next",
                "msgs": [
                    {
                        "message_type": 1,
                        "from_user_id": "u1",
                        "context_token": "ctx-abc",
                        "item_list": [{"type": 1, "text_item": {"text": "现在几点"}}],
                    }
                ],
            }
        ]
    )
    service, store = make_service(tmp_path, server)
    store.credentials.bot_token = "bot-token-xyz"
    store.save()

    result, handled = run(service.poll_once())
    assert (result, handled) == ("ok", 1)
    assert server.sent_messages, "应发送回复"
    body = server.sent_messages[0]
    msg = body["msg"]
    assert msg["to_user_id"] == "u1"
    assert msg["message_type"] == 2 and msg["message_state"] == 2
    assert msg["context_token"] == "ctx-abc"
    assert msg["item_list"][0] == {"type": 1, "text_item": {"text": "回复：现在几点"}}
    assert body["base_info"]["channel_version"].startswith("3.")
    # 请求头
    send_req = next(r for r in server.requests if "sendmessage" in str(r.url))
    assert send_req.headers["authorization"] == "Bearer bot-token-xyz"
    assert send_req.headers["authorizationtype"] == "ilink_bot_token"
    assert send_req.headers["x-wechat-uin"]
    assert send_req.headers["ilink-app-id"] == "bot"
    # typing 已发送（status 1 与 2）
    assert [t["status"] for t in server.typing_calls] == [1, 2]
    # context_token 与游标已持久化
    assert store.credentials.context_tokens["u1"] == "ctx-abc"
    assert store.credentials.get_updates_buf == "buf-next"


def test_session_pause_minus14(tmp_path):
    server = FakeILinkServer(updates=[{"ret": -14, "msgs": []}])
    service, store = make_service(tmp_path, server, pause_seconds=3600)
    store.credentials.bot_token = "t"
    result, handled = run(service.poll_once())
    assert result == "paused" and handled == 0
    assert service.status()["paused"] is True


def test_monitor_loop_recovers_after_pause(tmp_path):
    server = FakeILinkServer(
        updates=[
            {"ret": -14, "msgs": []},
            {
                "ret": 0,
                "get_updates_buf": "b2",
                "msgs": [
                    {
                        "message_type": 1,
                        "from_user_id": "u1",
                        "context_token": "c1",
                        "item_list": [{"type": 1, "text_item": {"text": "hi"}}],
                    }
                ],
            },
        ]
    )
    service, store = make_service(tmp_path, server, pause_seconds=0.1, backoff_base=0.05)
    store.credentials.bot_token = "t"

    async def go():
        service.start_monitor()
        for _ in range(50):
            if server.sent_messages:
                break
            await asyncio.sleep(0.05)
        await service.stop_monitor()

    run(go())
    assert server.sent_messages and server.sent_messages[0]["msg"]["to_user_id"] == "u1"


# ---------------------------------------------------------------- 端点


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


def test_ilink_endpoints(tmp_path):
    server = FakeILinkServer(statuses=["scaned", "confirmed"])
    settings = Settings(
        openai_api_key="test-key",
        db_path=str(tmp_path / "a.db"),
        wechat_ilink_credentials_path=str(tmp_path / "ilink.json"),
        _env_file=None,
    )
    app = create_app(
        settings,
        StubLLM(),
        ConversationStore(settings.db_path),
        channel_transport=httpx.MockTransport(server.handler),
    )
    client = TestClient(app)

    r = client.get("/channels/wechat/login/qrcode")
    assert r.status_code == 200
    assert r.json()["qrcode_img_content"] == "https://example.com/qr.png"

    r2 = client.get("/channels/wechat/login/status")
    assert r2.json()["status"] == "scaned"
    r3 = client.get("/channels/wechat/login/status")
    assert r3.json()["status"] == "confirmed" and r3.json()["logged_in"] is True

    status = client.get("/channels/wechat/status").json()
    assert status["logged_in"] is True
    assert "bot-token-xyz" not in json.dumps(status)  # 不泄露 token

    r4 = client.post("/channels/wechat/logout")
    assert r4.json()["status"] == "logged_out"
    assert client.get("/channels/wechat/status").json()["logged_in"] is False
    assert not (tmp_path / "ilink.json").exists()


def test_poll_once_cursor_not_advanced_on_send_failure(tmp_path):
    batch = {
        "ret": 0,
        "get_updates_buf": "buf-next",
        "msgs": [
            {
                "message_type": 1,
                "from_user_id": "u1",
                "context_token": "ctx-abc",
                "item_list": [{"type": 1, "text_item": {"text": "现在几点"}}],
            }
        ],
    }
    server = FakeILinkServer(updates=[dict(batch), dict(batch)])
    orig_handler = server.handler
    state = {"send_failures": 1}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/sendmessage") and state["send_failures"] > 0:
            state["send_failures"] -= 1
            return httpx.Response(500, json={"ret": -1})
        return orig_handler(request)

    store = CredentialStore(str(tmp_path / "ilink.json"))
    client = ILinkClient(store, transport=httpx.MockTransport(handler))

    async def chat(inbound):
        return f"回复：{inbound.text}"

    service = ILinkService(client, chat)
    store.credentials.bot_token = "bot-token-xyz"
    store.credentials.get_updates_buf = "buf-old"
    store.save()

    result, handled = run(service.poll_once())
    assert result == "ok" and handled == 0
    assert store.credentials.get_updates_buf == "buf-old"  # 发送失败不推进游标

    result, handled = run(service.poll_once())
    assert (result, handled) == ("ok", 1)
    assert store.credentials.get_updates_buf == "buf-next"  # 重试成功后才推进


def test_poll_once_retry_is_idempotent_after_send_failure(tmp_path):
    """发送失败重试整批时不重跑聊天管线（副作用只执行一次），已送达的不重发。"""
    batch = {
        "ret": 0,
        "get_updates_buf": "buf-next",
        "msgs": [
            {
                "message_type": 1,
                "message_id": "m1",
                "from_user_id": "u1",
                "context_token": "ctx-1",
                "item_list": [{"type": 1, "text_item": {"text": "提醒我喝水"}}],
            },
            {
                "message_type": 1,
                "message_id": "m2",
                "from_user_id": "u1",
                "context_token": "ctx-2",
                "item_list": [{"type": 1, "text_item": {"text": "你好"}}],
            },
        ],
    }
    server = FakeILinkServer(updates=[dict(batch), dict(batch)])
    orig_handler = server.handler
    state = {"send_failures": 1, "sends": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/sendmessage"):
            state["sends"] += 1
            # 第一条发送成功，第二条第一次发送失败
            if state["sends"] == 2 and state["send_failures"] > 0:
                state["send_failures"] -= 1
                return httpx.Response(500, json={"ret": -1})
        return orig_handler(request)

    store = CredentialStore(str(tmp_path / "ilink.json"))
    client = ILinkClient(store, transport=httpx.MockTransport(handler))
    chat_calls: list[str] = []

    async def chat(inbound):
        chat_calls.append(inbound.text)
        return f"回复：{inbound.text}"

    service = ILinkService(client, chat)
    store.credentials.bot_token = "bot-token-xyz"
    store.credentials.get_updates_buf = "buf-old"
    store.save()

    result, handled = run(service.poll_once())
    assert result == "ok" and handled == 1
    assert store.credentials.get_updates_buf == "buf-old"
    assert chat_calls == ["提醒我喝水", "你好"]

    result, handled = run(service.poll_once())
    assert (result, handled) == ("ok", 2)
    assert store.credentials.get_updates_buf == "buf-next"
    # 重试没有重跑管线（提醒类副作用不会重复），也没有重发第一条回复
    assert chat_calls == ["提醒我喝水", "你好"]
    sent_texts = [
        m["msg"]["item_list"][0]["text_item"]["text"] for m in server.sent_messages
    ]
    assert sent_texts == ["回复：提醒我喝水", "回复：你好"]
