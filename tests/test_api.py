from typing import ClassVar

from fastapi.testclient import TestClient

from app.llm import ChatResult
from app.main import create_app
from app.memory import ConversationStore
from app.settings import Settings


class StubLLM:
    providers: ClassVar[list] = []

    def __init__(self):
        self.chat_kwargs: list[dict] = []
        self.stream_calls = 0

    async def chat(self, messages, **kwargs):
        self.chat_kwargs.append(kwargs)
        return ChatResult(
            content="希瑞哥哥，我在。",
            model="stub",
            provider="stub",
            tokens_used=7,
            tools_used=["set_reminder"] if kwargs.get("tools") is not None else [],
        )

    async def stream_chat(self, messages, **_kwargs):
        self.stream_calls += 1
        yield "希瑞"
        yield "哥哥，我在。"

    def provider_status(self):
        return [{"name": "stub", "model": "stub", "available": True, "failures": 0}]

    async def aclose(self):
        return None


def make_client(tmp_path) -> TestClient:
    settings = Settings(
        openai_api_key="test-key",
        boot_password="pw123",
        db_path=str(tmp_path / "api.db"),
        _env_file=None,
    )
    store = ConversationStore(settings.db_path)
    app = create_app(settings, StubLLM(), store)
    return TestClient(app)


def test_health_and_boot_then_chat(tmp_path):
    client = make_client(tmp_path)
    assert client.get("/health").status_code == 200

    r1 = client.post("/chat", json={"message": "开机"})
    assert "请输入开机密码" in r1.json()["response"]
    conv_id = r1.json()["conversation_id"]

    r2 = client.post("/chat", json={"message": "pw123", "conversation_id": conv_id})
    assert "认证成功" in r2.json()["response"]

    r3 = client.post("/chat", json={"message": "你好", "conversation_id": conv_id})
    body = r3.json()
    assert body["response"] == "希瑞哥哥，我在。"
    assert body["tokens_used"] == 7
    assert body["energy"] == 98


def test_stream_endpoint(tmp_path):
    client = make_client(tmp_path)
    r = client.post("/chat/stream", json={"message": "开机"})
    assert r.status_code == 200
    assert "请输入开机密码" in r.text

    conv_id = None
    for line in r.text.splitlines():
        if '"conversation_id"' in line:
            conv_id = line.split('"conversation_id": "')[1].split('"')[0]
            break
    client.post("/chat", json={"message": "pw123", "conversation_id": conv_id})
    r2 = client.post("/chat/stream", json={"message": "你好", "conversation_id": conv_id})
    assert "希瑞" in r2.text and '"done"' in r2.text


def test_stream_with_tools_runs_tool_loop(tmp_path):
    # use_tools=true（默认）时流式端点必须走工具循环，而不是纯文本流式
    settings = Settings(
        openai_api_key="test-key",
        boot_password="pw123",
        db_path=str(tmp_path / "api.db"),
        _env_file=None,
    )
    stub = StubLLM()
    app = create_app(settings, stub, ConversationStore(settings.db_path))
    client = TestClient(app)
    r1 = client.post("/chat", json={"message": "开机"})
    conv_id = r1.json()["conversation_id"]
    client.post("/chat", json={"message": "pw123", "conversation_id": conv_id})
    stub.chat_kwargs.clear()
    r = client.post(
        "/chat/stream",
        json={"message": "10分钟后提醒我喝水", "conversation_id": conv_id},
    )
    assert r.status_code == 200
    assert stub.stream_calls == 0
    assert stub.chat_kwargs and stub.chat_kwargs[-1].get("tools") is not None
    assert "set_reminder" in r.text
    # use_tools=false 时仍走纯文本流式
    r2 = client.post(
        "/chat/stream",
        json={"message": "你好", "conversation_id": conv_id, "use_tools": False},
    )
    assert r2.status_code == 200
    assert stub.stream_calls == 1


def test_web_ui_sends_service_api_key():
    # Web UI 必须能携带 SERVICE_API_KEY，否则设置服务密钥后界面全部 401
    from pathlib import Path

    html = (Path(__file__).parent.parent / "app" / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "apiKeyInput" in html
    assert "X-API-Key" in html
    assert "apiHeaders({ 'Content-Type': 'application/json' })" in html
