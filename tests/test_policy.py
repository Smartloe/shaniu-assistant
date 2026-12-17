import asyncio
import json
from typing import ClassVar

import httpx
from fastapi.testclient import TestClient

from app.channels.policy import (
    GroupEvent,
    GroupPolicy,
    PolicyEngine,
    PolicyStore,
    parse_group_command,
    parse_owner_ids,
    score_proactive,
    should_respond,
)
from app.llm import ChatResult
from app.main import create_app
from app.memory import ConversationStore
from app.settings import Settings

NOW = 1_700_000_000.0


def ev(text="你好", **kwargs) -> GroupEvent:
    base = {
        "channel": "feishu",
        "group_id": "g1",
        "text": text,
        "sender_id": "u1",
        "timestamp": NOW,
    }
    base.update(kwargs)
    return GroupEvent(**base)


def policy(mode="mention", **kwargs) -> GroupPolicy:
    return GroupPolicy(channel="feishu", group_id="g1", mode=mode, **kwargs)


# ---------------------------------------------------------------- 五种模式


def test_private_always_responds():
    ok, reason = should_respond(policy("silent"), ev(group_id=""))
    assert ok and reason == "private"


def test_mention_mode():
    assert should_respond(policy(), ev(mentions=["bot1"]), bot_id="bot1")[0] is True
    assert should_respond(policy(), ev(is_reply_to_bot=True), bot_id="bot1")[0] is True
    ok, reason = should_respond(policy(), ev(mentions=["other"]), bot_id="bot1")
    assert ok is False and reason == "not_mentioned"


def test_keyword_mode():
    assert should_respond(policy("keyword"), ev(text="傻妞在吗"))[0] is True
    assert should_respond(policy("keyword"), ev(text="今天天气不错"))[0] is False
    p = policy("keyword", keywords=["早安"])
    assert should_respond(p, ev(text="大家早安"))[0] is True


def test_always_and_silent():
    assert should_respond(policy("always"), ev())[0] is True
    ok, reason = should_respond(policy("silent"), ev(mentions=["bot1"]), bot_id="bot1")
    assert ok is False and reason == "silent"


def test_proactive_scoring():
    assert score_proactive(ev(text="傻妞")) == 1.0
    assert score_proactive(ev(text="这是什么情况？")) == 0.7  # 疑问 0.4 + 明确问题 0.3
    assert score_proactive(ev(text="好的没问题", is_reply_to_bot=True)) == 0.5
    assert score_proactive(ev(text="😀😀")) == 0.0
    assert score_proactive(ev(text="看看这个 https://example.com")) == 0.3
    p = policy("proactive", proactive_threshold=0.6)
    assert should_respond(p, ev(text="这是什么情况？"))[0] is True
    assert should_respond(p, ev(text="好的没问题", is_reply_to_bot=True))[0] is False
    # 边界：分数恰等于阈值时回应
    p2 = policy("proactive", proactive_threshold=0.5)
    assert should_respond(p2, ev(text="好的没问题", is_reply_to_bot=True))[0] is True


def test_rate_limits():
    p = policy("always", cooldown_seconds=60, max_replies_per_hour=20)
    ok, reason = should_respond(p, ev(), now=NOW, last_reply_at=NOW - 10)
    assert ok is False and reason == "rate_limited"
    assert should_respond(p, ev(), now=NOW, last_reply_at=NOW - 61)[0] is True
    ok, reason = should_respond(p, ev(), now=NOW, replies_last_hour=20)
    assert ok is False and reason == "rate_limited"
    # mention 不受冷却限制，但受每小时上限限制
    pm = policy("mention", cooldown_seconds=600)
    assert should_respond(pm, ev(mentions=["b"]), bot_id="b", now=NOW, last_reply_at=NOW)[0] is True
    assert (
        should_respond(pm, ev(mentions=["b"]), bot_id="b", now=NOW, replies_last_hour=20)[0]
        is False
    )


# ---------------------------------------------------------------- 指令与主人权限


def test_parse_group_command():
    assert parse_group_command("傻妞 设置群模式 主动")["mode"] == "proactive"
    assert parse_group_command("傻妞设置群模式 艾特")["mode"] == "mention"
    assert parse_group_command("傻妞 添加触发词 早安") == {"action": "add_keyword", "value": "早安"}
    assert parse_group_command("傻妞 群模式")["action"] == "query"
    assert parse_group_command("傻妞 设置群模式 乱写")["mode"] is None
    assert parse_group_command("今天天气怎么样") is None


def test_owner_commands(tmp_path):
    store = PolicyStore(str(tmp_path / "p.db"))
    engine = PolicyEngine(store, owner_ids=parse_owner_ids("feishu:owner1"))
    owner_ev = ev(text="傻妞 设置群模式 静默", sender_id="owner1")
    reply = engine.handle_command(owner_ev)
    assert reply and "静默" in reply
    assert engine.policy_for("feishu", "g1").mode == "silent"
    # 非主人发指令 → None（按普通消息走策略）
    assert engine.handle_command(ev(text="傻妞 设置群模式 全回", sender_id="u2")) is None
    assert engine.policy_for("feishu", "g1").mode == "silent"
    # 添加触发词与查询
    assert "已添加触发词" in engine.handle_command(
        ev(text="傻妞 添加触发词 早安", sender_id="owner1")
    )
    assert "静默" in engine.handle_command(ev(text="傻妞 群模式", sender_id="owner1"))
    store.close()


def test_policy_store_crud(tmp_path):
    store = PolicyStore(str(tmp_path / "p.db"))
    default = store.get("qq", "g9", "mention")
    assert default.is_default and default.mode == "mention"
    store.upsert(
        GroupPolicy(channel="qq", group_id="g9", mode="proactive", keywords=["傻妞", "hi"])
    )
    loaded = store.get("qq", "g9")
    assert (
        loaded.mode == "proactive" and loaded.keywords == ["傻妞", "hi"] and not loaded.is_default
    )
    assert len(store.list()) == 1
    store.record_reply("qq", "g9", NOW)
    assert store.last_reply_at("qq", "g9") == NOW
    assert store.replies_last_hour("qq", "g9", NOW + 10) == 1
    assert store.delete("qq", "g9") is True
    assert store.get("qq", "g9").is_default
    store.close()


def test_llm_judge_override_and_fallback(tmp_path):
    store = PolicyStore(str(tmp_path / "p.db"))
    store.upsert(GroupPolicy(channel="feishu", group_id="g1", mode="proactive"))

    async def judge_yes(_event):
        return True

    engine = PolicyEngine(store, llm_judge=judge_yes)
    ok, reason = asyncio.run(engine.decide(ev(text="闲聊一句")))
    assert ok is True and reason.startswith("llm_judge")

    async def judge_boom(_event):
        raise RuntimeError("model down")

    engine2 = PolicyEngine(store, llm_judge=judge_boom)
    ok2, reason2 = asyncio.run(engine2.decide(ev(text="闲聊一句")))
    assert ok2 is False and reason2.startswith("proactive_score")
    store.close()


# ---------------------------------------------------------------- 端点与管线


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


def make_client(tmp_path, handler=None, **settings_kwargs):
    settings = Settings(
        openai_api_key="test-key", db_path=str(tmp_path / "a.db"), _env_file=None, **settings_kwargs
    )
    store = ConversationStore(settings.db_path)
    transport = httpx.MockTransport(handler) if handler else None
    app = create_app(settings, StubLLM(), store, channel_transport=transport)
    return TestClient(app), store


def test_policy_endpoints(tmp_path):
    client, _store = make_client(tmp_path)
    r = client.get("/channels/feishu/groups/g1/policy")
    assert r.status_code == 200
    assert r.json()["mode"] == "mention" and r.json()["is_default"] is True

    r2 = client.put(
        "/channels/feishu/groups/g1/policy",
        json={
            "mode": "proactive",
            "cooldown_seconds": 30,
            "proactive_threshold": 0.5,
        },
    )
    assert r2.json()["mode"] == "proactive" and r2.json()["is_default"] is False
    assert client.get("/channels/groups").json()["total"] == 1
    assert client.put("/channels/feishu/groups/g1/policy", json={"mode": "bad"}).status_code == 422
    assert client.delete("/channels/feishu/groups/g1/policy").status_code == 200
    assert client.get("/channels/feishu/groups/g1/policy").json()["is_default"] is True


def test_onebot_group_policy_pipeline(tmp_path):
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "ok"})

    client, store = make_client(
        tmp_path, handler, onebot_api_base="http://127.0.0.1:3000", owner_ids="qq:777"
    )

    def group_msg(text, user_id=888):
        return {
            "post_type": "message",
            "message_type": "group",
            "group_id": 555,
            "user_id": user_id,
            "self_id": 10001,
            "message": text,
            "sender": {"nickname": "小明"},
        }

    # 默认 mention：未 @ 不回应，但写入历史
    r = client.post("/channels/qq/onebot", json=group_msg("大家好"))
    assert r.status_code == 200 and sent == []
    history = store.history("qq:555")
    assert any("[小明] 大家好" in m["content"] for m in history)

    # @机器人 → 回应
    client.post("/channels/qq/onebot", json=group_msg("[CQ:at,qq=10001] 你好"))
    assert len(sent) == 1 and sent[0]["message"] == "希瑞哥哥，我在。"

    # 主人指令切换静默
    client.post("/channels/qq/onebot", json=group_msg("傻妞 设置群模式 静默", user_id=777))
    assert len(sent) == 2 and "静默" in sent[1]["message"]
    # 静默后 @ 也不回应
    client.post("/channels/qq/onebot", json=group_msg("[CQ:at,qq=10001] 还在吗"))
    assert len(sent) == 2
    # 非主人指令不生效（静默下不回应）
    client.post("/channels/qq/onebot", json=group_msg("傻妞 设置群模式 全回", user_id=888))
    assert len(sent) == 2
    policy = client.get("/channels/qq/groups/555/policy").json()
    assert policy["mode"] == "silent"


def test_group_reply_counted_only_after_successful_delivery(tmp_path):
    """渠道发送失败不消耗每小时上限；发送成功后才计数。"""
    import time

    state = {"failures": 1}

    def handler(request: httpx.Request) -> httpx.Response:
        if state["failures"] > 0:
            state["failures"] -= 1
            return httpx.Response(500, json={"status": "failed"})
        return httpx.Response(200, json={"status": "ok"})

    client, _store = make_client(tmp_path, handler, onebot_api_base="http://127.0.0.1:3000")
    policy_store = client.app.state.policy_engine.store

    def group_msg():
        return {
            "post_type": "message",
            "message_type": "group",
            "group_id": 555,
            "user_id": 888,
            "self_id": 10001,
            "message": "[CQ:at,qq=10001] 你好",
            "sender": {"nickname": "小明"},
        }

    client.post("/channels/qq/onebot", json=group_msg())
    assert policy_store.replies_last_hour("qq", "555", time.time()) == 0

    client.post("/channels/qq/onebot", json=group_msg())
    assert policy_store.replies_last_hour("qq", "555", time.time()) == 1
