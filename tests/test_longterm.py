import asyncio
from typing import ClassVar

from fastapi.testclient import TestClient

from app.llm import ChatResult
from app.longterm import FactStore, make_longterm_tools
from app.main import create_app
from app.memory import ConversationStore
from app.settings import Settings
from app.tools import ToolRegistry


def run(coro):
    return asyncio.run(coro)


def test_fact_store_roundtrip(tmp_path):
    store = FactStore(str(tmp_path / "f.db"))
    store.set("称呼", "希瑞哥哥")
    store.set("喜欢的食物", "火锅")
    store.set("称呼", "希瑞哥哥")  # upsert
    assert store.get("称呼") == "希瑞哥哥"
    assert len(store.all()) == 2
    assert [f["key"] for f in store.search("火锅")] == ["喜欢的食物"]
    assert "希瑞哥哥" in store.prompt_block()
    assert store.delete("喜欢的食物") is True
    assert store.delete("喜欢的食物") is False
    store.close()


def test_longterm_tools(tmp_path):
    store = FactStore(str(tmp_path / "f.db"))
    registry = ToolRegistry()
    for tool in make_longterm_tools(store):
        registry.register(tool)
    assert "已记住" in run(registry.execute("remember_fact", '{"key": "生日", "value": "3月5日"}'))
    assert "3月5日" in run(registry.execute("recall_facts", '{"query": "生日"}'))
    assert "没有相关" in run(registry.execute("recall_facts", '{"query": "不存在"}'))
    store.close()


class StubLLM:
    providers: ClassVar[list] = []
    last_messages: ClassVar[list] = []

    async def chat(self, messages, **_kwargs):
        StubLLM.last_messages = messages
        return ChatResult(content="记住了。", model="stub", provider="stub")

    async def stream_chat(self, messages, **_kwargs):
        yield "好"

    def provider_status(self):
        return []

    async def aclose(self):
        return None


def make_client(tmp_path):
    settings = Settings(openai_api_key="test-key", db_path=str(tmp_path / "a.db"), _env_file=None)
    facts = FactStore(settings.db_path)
    app = create_app(settings, StubLLM(), ConversationStore(settings.db_path), facts=facts)
    return TestClient(app), facts


def test_facts_injected_into_system_prompt(tmp_path):
    client, facts = make_client(tmp_path)
    facts.set("称呼", "希瑞哥哥")
    r = client.post("/chat", json={"message": "你好"})
    assert r.status_code == 200
    system = StubLLM.last_messages[0]["content"]
    assert "长期记住" in system and "希瑞哥哥" in system


def test_memory_facts_endpoints(tmp_path):
    client, facts = make_client(tmp_path)
    facts.set("城市", "重庆")
    r = client.get("/memory/facts")
    assert r.status_code == 200
    assert r.json()["total"] == 1
    assert client.delete("/memory/facts/城市").status_code == 200
    assert client.get("/memory/facts").json()["total"] == 0
    assert client.delete("/memory/facts/城市").status_code == 404


def test_facts_isolated_by_principal(tmp_path):
    store = FactStore(str(tmp_path / "f.db"))
    store.set("称呼", "希瑞哥哥")  # owner
    store.set("称呼", "小明", principal="qq:999")
    store.set("秘密", "主人的私事")
    assert store.get("称呼") == "希瑞哥哥"
    assert store.get("称呼", principal="qq:999") == "小明"
    assert store.get("秘密", principal="qq:999") is None
    assert [f["key"] for f in store.all("qq:999")] == ["称呼"]
    assert store.search("私事", principal="qq:999") == []
    assert "主人的私事" in store.prompt_block()
    assert "主人的私事" not in store.prompt_block("qq:999")
    assert store.delete("称呼", principal="qq:999") is True
    assert store.get("称呼") == "希瑞哥哥"  # 不影响 owner
    store.close()


def test_legacy_global_facts_migrate_to_owner(tmp_path):
    import sqlite3

    db = str(tmp_path / "legacy.db")
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE facts (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO facts VALUES ('称呼', '希瑞哥哥', '2026-01-01T00:00:00+00:00')"
    )
    conn.commit()
    conn.close()
    store = FactStore(db)
    assert store.get("称呼") == "希瑞哥哥"
    assert store.get("称呼", principal="qq:999") is None
    store.set("称呼", "小明", principal="qq:999")  # 迁移后可同名隔离
    assert store.get("称呼") == "希瑞哥哥"
    store.close()


def test_longterm_tools_scoped_by_context_principal(tmp_path):
    store = FactStore(str(tmp_path / "f.db"))
    registry = ToolRegistry()
    for tool in make_longterm_tools(store):
        registry.register(tool)
    alice = {"principal": "qq:111"}
    bob = {"principal": "qq:222"}
    run(
        registry.execute(
            "remember_fact", '{"key": "生日", "value": "3月5日"}', context=alice
        )
    )
    assert "3月5日" in run(registry.execute("recall_facts", "{}", context=alice))
    assert "没有相关" in run(registry.execute("recall_facts", "{}", context=bob))
    store.close()


def test_channel_sender_does_not_get_owner_facts(tmp_path):
    settings = Settings(
        openai_api_key="test-key",
        db_path=str(tmp_path / "a.db"),
        _env_file=None,
        owner_ids="qq:777",
    )
    facts = FactStore(settings.db_path)
    facts.set("秘密", "主人的私事")
    app = create_app(settings, StubLLM(), ConversationStore(settings.db_path), facts=facts)
    client = TestClient(app)
    # 陌生发送者：系统提示里不能出现主人的事实
    r = client.post("/webhook/qq", json={"message": "你好", "user_id": "999"})
    assert r.status_code == 200
    assert "主人的私事" not in StubLLM.last_messages[0]["content"]
    # 主人本人（OWNER_IDS 命中）：正常注入
    r = client.post("/webhook/qq", json={"message": "你好", "user_id": "777"})
    assert r.status_code == 200
    assert "主人的私事" in StubLLM.last_messages[0]["content"]


def test_group_recall_suppressed(tmp_path):
    store = FactStore(str(tmp_path / "f.db"))
    store.set("生日", "3月5日")
    registry = ToolRegistry()
    for tool in make_longterm_tools(store):
        registry.register(tool)
    group_ctx = {"principal": "owner", "facts_recall_allowed": False}
    out = run(registry.execute("recall_facts", "{}", context=group_ctx))
    assert "群聊中不查询" in out and "3月5日" not in out
    store.close()


def test_boot_password_not_stored_in_history(tmp_path):
    settings = Settings(
        openai_api_key="test-key",
        db_path=str(tmp_path / "a.db"),
        _env_file=None,
        boot_password="pw123",
    )
    store = ConversationStore(settings.db_path)
    app = create_app(settings, StubLLM(), store, facts=FactStore(settings.db_path))
    client = TestClient(app)
    r = client.post("/chat", json={"message": "开机"})
    conv_id = r.json()["conversation_id"]
    r = client.post("/chat", json={"message": "pw123", "conversation_id": conv_id})
    assert "认证成功" in r.json()["response"]
    history = store.history(conv_id)
    assert all("pw123" not in m["content"] for m in history)
    assert any("开机密码已隐藏" in m["content"] for m in history)
    # 下一轮发给模型的提示里也不能出现密码
    client.post("/chat", json={"message": "你好", "conversation_id": conv_id})
    assert all("pw123" not in m["content"] for m in StubLLM.last_messages)


def test_daily_briefing_formats_reminder_in_local_time(tmp_path):
    from datetime import UTC, datetime

    from app.scheduler import JobStore, Scheduler
    from skills.daily_briefing.tools import TOOLS

    store = JobStore(str(tmp_path / "j.db"))
    store.add("c1", "喝水", datetime(2026, 12, 17, 2, 0, tzinfo=UTC))  # = 10:00+08
    scheduler = Scheduler(store)
    registry = ToolRegistry()
    for tool in TOOLS:
        registry.register(tool)
    out = run(
        registry.execute(
            "daily_briefing", "{}", context={"scheduler": scheduler, "conversation_id": "c1"}
        )
    )
    assert "10:00「喝水」" in out


def test_telegram_group_webhook_applies_group_policy(tmp_path):
    settings = Settings(
        openai_api_key="test-key",
        db_path=str(tmp_path / "a.db"),
        _env_file=None,
        owner_ids="telegram:777",
    )
    app = create_app(
        settings,
        StubLLM(),
        ConversationStore(settings.db_path),
        facts=FactStore(settings.db_path),
    )
    client = TestClient(app)
    base = {
        "message": "大家好",
        "user_id": "999",
        "conversation_id": "telegram:-100",
        "is_group": True,
        "group_id": "-100",
    }
    # 默认艾特模式：没 @ 机器人 → 不回应
    r = client.post("/webhook/telegram", json=base)
    assert r.status_code == 200
    assert r.json()["skipped"] is True and r.json()["response"] == ""
    # @ 机器人 → 回应
    r = client.post("/webhook/telegram", json={**base, "mentions": ["telegram-bot"]})
    assert r.status_code == 200
    assert r.json()["skipped"] is False and r.json()["response"]
