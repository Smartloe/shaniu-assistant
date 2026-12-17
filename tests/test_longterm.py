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
