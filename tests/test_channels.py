import asyncio
import json
from typing import ClassVar

import httpx
from fastapi.testclient import TestClient

from app.llm import ChatResult
from app.main import create_app
from app.memory import ConversationStore
from app.settings import Settings
from app.telegram_bot import TelegramBot, build_reply_payload, parse_update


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


def make_client(tmp_path) -> TestClient:
    settings = Settings(openai_api_key="test-key", db_path=str(tmp_path / "a.db"), _env_file=None)
    app = create_app(settings, StubLLM(), ConversationStore(settings.db_path))
    return TestClient(app)


def test_webhook_channel(tmp_path):
    client = make_client(tmp_path)
    r = client.post("/webhook/wechat", json={"message": "你好", "user_id": "u1"})
    assert r.status_code == 200
    body = r.json()
    assert body["channel"] == "wechat"
    assert body["conversation_id"] == "wechat:u1"
    assert body["response"] == "希瑞哥哥，我在。"

    r2 = client.post("/webhook/slack", json={"text": "开机", "conversation_id": "c9"})
    assert "请输入开机密码" in r2.json()["response"] or "认证成功" in r2.json()["response"]

    assert client.post("/webhook/x", json={}).status_code == 422


def test_web_ui_served(tmp_path):
    client = make_client(tmp_path)
    r = client.get("/")
    assert r.status_code == 200
    assert "傻妞" in r.text
    assert client.get("/static/index.html").status_code == 200


def test_skills_endpoint(tmp_path):
    client = make_client(tmp_path)
    r = client.get("/skills")
    assert r.status_code == 200
    names = [s["name"] for s in r.json()["skills"]]
    assert any("每日简报" in n for n in names)


# ---------------------------------------------------------------- Telegram 纯函数


def test_parse_update():
    update = {
        "update_id": 42,
        "message": {
            "message_id": 1,
            "from": {"id": 7, "first_name": "希瑞"},
            "chat": {"id": 99, "type": "private"},
            "text": "现在几点",
        },
    }
    parsed = parse_update(update)
    assert parsed["chat_id"] == 99
    assert parsed["text"] == "现在几点"
    assert parsed["conversation_id"] == "telegram:99"
    assert parse_update({"update_id": 1}) is None
    assert parse_update({"message": {"chat": {"id": 1}, "photo": []}}) is None


def test_build_reply_payload_truncates():
    payload = build_reply_payload(99, "x" * 5000)
    assert payload["chat_id"] == 99
    assert len(payload["text"]) == 4096


def test_telegram_handle_update_flow():
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.telegram.org" in url:
            sent.append(json.loads(request.content))
            return httpx.Response(200, json={"ok": True})
        # 傻妞服务渠道 Webhook：必须带发送者 user_id 做事实隔离
        assert "/webhook/telegram" in url
        body = json.loads(request.content)
        assert body["conversation_id"] == "telegram:99"
        assert body["user_id"] == "7"
        assert body["is_group"] is False
        return httpx.Response(200, json={"response": "希瑞哥哥，现在是上午。"})

    bot = TelegramBot(token="test-token", transport=httpx.MockTransport(handler))
    update = {
        "update_id": 1,
        "message": {"from": {"id": 7}, "chat": {"id": 99}, "text": "现在几点"},
    }

    async def go() -> bool:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await bot.handle_update(client, update)

    assert asyncio.run(go()) is True
    assert sent and sent[0]["text"] == "希瑞哥哥，现在是上午。"


def test_telegram_offset_advances_only_after_success():
    state = {"send_failures": 1}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "getUpdates" in url:
            offset = int(request.url.params.get("offset", "0"))
            if offset > 5:
                return httpx.Response(200, json={"ok": True, "result": []})
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "result": [
                        {
                            "update_id": 5,
                            "message": {
                                "from": {"id": 7},
                                "chat": {"id": 99, "type": "private"},
                                "text": "你好",
                            },
                        }
                    ],
                },
            )
        if "sendMessage" in url:
            if state["send_failures"] > 0:
                state["send_failures"] -= 1
                return httpx.Response(500, json={"ok": False})
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(200, json={"response": "你好呀"})

    bot = TelegramBot(token="t", transport=httpx.MockTransport(handler))

    async def go() -> tuple[int, int]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            first = await bot.poll_once(client)
            offset_after_fail = bot._offset
            second = await bot.poll_once(client)
            return (first, offset_after_fail) if second == 1 else (first, -1)

    first, offset_after_fail = asyncio.run(go())
    assert first == 0
    assert offset_after_fail == 0  # 失败时不推进 offset，下一轮重试成功
    assert bot._offset == 6


def test_telegram_parse_update_group_mention():
    update = {
        "update_id": 9,
        "message": {
            "from": {"id": 7},
            "chat": {"id": -100, "type": "supergroup"},
            "text": "@shaniu_bot 现在几点",
            "entities": [{"type": "mention", "offset": 0, "length": 11}],
        },
    }
    parsed = parse_update(update, bot_username="shaniu_bot")
    assert parsed["is_group"] is True
    assert parsed["group_id"] == "-100"
    assert parsed["mentions"] == ["telegram-bot"]
    assert parsed["is_reply_to_bot"] is False


def test_telegram_mention_after_emoji_utf16_offset():
    """艾特前有 emoji（非 BMP）时 entity offset 是 UTF-16 单位，必须转换后再切片。"""
    update = {
        "update_id": 10,
        "message": {
            "from": {"id": 7},
            "chat": {"id": -100, "type": "supergroup"},
            # 😀 占 2 个 UTF-16 单位 + 空格 1 个，艾特从 offset=3 开始
            "text": "😀 @shaniu_bot 现在几点",
            "entities": [{"type": "mention", "offset": 3, "length": 11}],
        },
    }
    parsed = parse_update(update, bot_username="shaniu_bot")
    assert parsed["mentions"] == ["telegram-bot"]


def test_telegram_mentions_match_own_bot_identity():
    """text_mention / 回复只认本 bot，艾特或回复其他 bot 不触发。"""
    base = {"from": {"id": 7}, "chat": {"id": -100, "type": "supergroup"}, "text": "hi"}

    def with_text_mention(user_id):
        return {
            "message": {
                **base,
                "entities": [
                    {
                        "type": "text_mention",
                        "offset": 0,
                        "length": 2,
                        "user": {"id": user_id, "is_bot": True},
                    }
                ],
            }
        }

    assert parse_update(with_text_mention(111), bot_user_id=111)["mentions"] == [
        "telegram-bot"
    ]
    assert parse_update(with_text_mention(222), bot_user_id=111)["mentions"] == []
    # 本 bot id 未知时不误判
    assert parse_update(with_text_mention(111))["mentions"] == []

    def with_reply(user_id):
        return {
            "message": {
                **base,
                "reply_to_message": {"from": {"id": user_id, "is_bot": True}},
            }
        }

    assert parse_update(with_reply(111), bot_user_id=111)["is_reply_to_bot"] is True
    assert parse_update(with_reply(222), bot_user_id=111)["is_reply_to_bot"] is False
    assert parse_update(with_reply(111))["is_reply_to_bot"] is False


def test_telegram_group_reply_recorded_only_after_delivery():
    """群回复发送成功后才回执计数；发送失败不回执。"""
    calls: list[str] = []
    state = {"send_failures": 1}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "sendMessage" in url:
            calls.append("send")
            if state["send_failures"] > 0:
                state["send_failures"] -= 1
                return httpx.Response(500, json={"ok": False})
            return httpx.Response(200, json={"ok": True})
        if "/webhook/telegram/delivered" in url:
            calls.append("delivered")
            assert json.loads(request.content) == {"group_id": "-100"}
            return httpx.Response(200, json={"recorded": True})
        body = json.loads(request.content)
        assert body["defer_reply_record"] is True
        return httpx.Response(200, json={"response": "群回复"})

    bot = TelegramBot(
        token="111:secret", bot_username="shaniu_bot", transport=httpx.MockTransport(handler)
    )
    assert bot.bot_user_id == 111  # 从 token 前缀推导
    update = {
        "update_id": 1,
        "message": {
            "from": {"id": 7},
            "chat": {"id": -100, "type": "supergroup"},
            "text": "@shaniu_bot 你好",
            "entities": [{"type": "mention", "offset": 0, "length": 11}],
        },
    }

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            try:
                await bot.handle_update(client, update)
            except httpx.HTTPError:
                pass
            assert calls == ["send"]  # 发送失败：没有回执
            assert await bot.handle_update(client, update) is True

    asyncio.run(go())
    assert calls == ["send", "send", "delivered"]


def test_webhook_group_reply_deferred_until_delivered_receipt(tmp_path):
    """通用 Webhook defer 时生成回复不计数，回执后才计数。"""
    import time

    client = make_client(tmp_path)
    store = client.app.state.policy_engine.store
    r = client.post(
        "/webhook/telegram",
        json={
            "message": "你好",
            "user_id": "7",
            "is_group": True,
            "group_id": "-100",
            "mentions": ["telegram-bot"],
            "defer_reply_record": True,
        },
    )
    assert r.status_code == 200 and r.json()["reply_record_pending"] is True
    assert store.replies_last_hour("telegram", "-100", time.time()) == 0

    r2 = client.post("/webhook/telegram/delivered", json={"group_id": "-100"})
    assert r2.status_code == 200 and r2.json()["recorded"] is True
    assert store.replies_last_hour("telegram", "-100", time.time()) == 1
