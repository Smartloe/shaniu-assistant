import asyncio
import base64
from typing import ClassVar

import httpx
import pytest
from fastapi.testclient import TestClient

from app.llm import ChatResult
from app.main import create_app
from app.memory import ConversationStore
from app.settings import ProviderConfig, Settings
from app.voice import VoiceClient, VoiceError

PROVIDERS = [
    ProviderConfig(name="noaudio", base_url="https://noaudio.example/v1", api_key="k1", model="m1"),
    ProviderConfig(name="audio", base_url="https://audio.example/v1", api_key="k2", model="m2"),
]


def make_handler(request: httpx.Request) -> httpx.Response:
    if "noaudio.example" in str(request.url):
        return httpx.Response(404, json={"error": {"message": "not supported"}})
    if request.url.path.endswith("/audio/transcriptions"):
        return httpx.Response(200, json={"text": "现在几点"})
    if request.url.path.endswith("/audio/speech"):
        return httpx.Response(
            200, content=b"FAKE-MP3-BYTES", headers={"content-type": "audio/mpeg"}
        )
    return httpx.Response(404)


def test_transcribe_falls_back_to_second_provider():
    client = VoiceClient(providers=PROVIDERS, transport=httpx.MockTransport(make_handler))
    text = asyncio.run(client.transcribe(b"fake-audio"))
    assert text == "现在几点"


def test_synthesize_returns_audio_bytes():
    client = VoiceClient(providers=PROVIDERS, transport=httpx.MockTransport(make_handler))
    audio = asyncio.run(client.synthesize("希瑞哥哥好"))
    assert audio == b"FAKE-MP3-BYTES"


def test_voice_all_providers_down():
    def always_500(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    client = VoiceClient(providers=PROVIDERS, transport=httpx.MockTransport(always_500))
    with pytest.raises(VoiceError):
        asyncio.run(client.transcribe(b"x"))


# ---------------------------------------------------------------- API 端点


class StubLLM:
    providers: ClassVar[list] = []
    last_tools = "unset"

    async def chat(self, messages, **kwargs):
        StubLLM.last_tools = kwargs.get("tools")
        return ChatResult(
            content="希瑞哥哥，现在是上午。",
            model="stub",
            provider="stub",
            tokens_used=9,
            tools_used=["get_current_time"],
        )

    async def stream_chat(self, messages, **_kwargs):
        yield "好"

    def provider_status(self):
        return [{"name": "stub", "model": "stub", "available": True, "failures": 0}]

    async def aclose(self):
        return None


class StubVoice:
    async def transcribe(self, audio, **_kwargs):
        assert audio == b"fake-audio"
        return "现在几点"

    async def synthesize(self, text, **_kwargs):
        assert "希瑞哥哥" in text
        return b"FAKE-MP3-BYTES"


def make_client(tmp_path) -> TestClient:
    settings = Settings(openai_api_key="test-key", db_path=str(tmp_path / "v.db"), _env_file=None)
    store = ConversationStore(settings.db_path)
    app = create_app(settings, StubLLM(), store, voice=StubVoice())
    return TestClient(app)


def test_voice_transcribe_endpoint(tmp_path):
    client = make_client(tmp_path)
    r = client.post("/voice/transcribe", files={"file": ("a.mp3", b"fake-audio", "audio/mpeg")})
    assert r.status_code == 200
    assert r.json()["text"] == "现在几点"


def test_voice_speak_endpoint(tmp_path):
    client = make_client(tmp_path)
    r = client.post("/voice/speak", json={"text": "希瑞哥哥好"})
    assert r.status_code == 200
    assert r.content == b"FAKE-MP3-BYTES"
    assert r.headers["content-type"].startswith("audio/mpeg")
    bad = client.post("/voice/speak", json={"text": "x", "response_format": "exe"})
    assert bad.status_code == 422


def test_voice_chat_endpoint(tmp_path):
    client = make_client(tmp_path)
    r = client.post("/voice/chat", files={"file": ("a.mp3", b"fake-audio", "audio/mpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["transcript"] == "现在几点"
    assert body["response"] == "希瑞哥哥，现在是上午。"
    assert body["tools_used"] == ["get_current_time"]
    assert base64.b64decode(body["audio_base64"]) == b"FAKE-MP3-BYTES"
    assert body["conversation_id"]


def test_chat_passes_tools_and_reports_tools_used(tmp_path):
    client = make_client(tmp_path)
    r = client.post("/chat", json={"message": "现在几点"})
    body = r.json()
    assert body["tools_used"] == ["get_current_time"]
    assert StubLLM.last_tools is not None  # /chat 应启用工具注册表

    r2 = client.post("/chat", json={"message": "现在几点", "use_tools": False})
    assert r2.status_code == 200
    assert StubLLM.last_tools is None
