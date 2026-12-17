"""语音接口：基于 OpenAI 兼容接口的 ASR（语音转文字）与 TTS（文字转语音）。

复用 ProviderConfig 的 base_url / api_key，多服务商依次尝试；
注意并非所有服务商都提供音频端点（如 DeepSeek 不支持），失败时自动切换下一个。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

from app.settings import ProviderConfig

logger = logging.getLogger(__name__)

# TTS 输出格式 -> Content-Type
AUDIO_CONTENT_TYPES = {
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "audio/pcm",
}


class VoiceError(Exception):
    """所有服务商的语音接口均不可用时抛出。"""


@dataclass
class VoiceClient:
    providers: list[ProviderConfig]
    asr_model: str = "whisper-1"
    tts_model: str = "tts-1"
    tts_voice: str = "alloy"
    timeout: float = 60.0
    transport: httpx.AsyncBaseTransport | None = None

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=self.timeout, transport=self.transport)

    async def transcribe(
        self,
        audio: bytes,
        *,
        filename: str = "audio.mp3",
        content_type: str = "audio/mpeg",
        language: str | None = "zh",
    ) -> str:
        """语音转文字：POST {base}/audio/transcriptions（multipart）。"""
        errors: list[str] = []
        async with self._client() as client:
            for provider in self.providers:
                data: dict[str, str] = {"model": self.asr_model}
                if language:
                    data["language"] = language
                try:
                    resp = await client.post(
                        f"{provider.base_url.rstrip('/')}/audio/transcriptions",
                        headers={"Authorization": f"Bearer {provider.api_key}"},
                        files={"file": (filename, audio, content_type)},
                        data=data,
                    )
                    if resp.status_code == 200:
                        text = resp.json().get("text", "").strip()
                        if text:
                            return text
                        errors.append(f"{provider.name}: 转写结果为空")
                        continue
                    errors.append(f"{provider.name}: HTTP {resp.status_code}")
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    errors.append(f"{provider.name}: {type(exc).__name__}")
        raise VoiceError("语音转写不可用：" + "; ".join(errors))

    async def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        response_format: str = "mp3",
    ) -> bytes:
        """文字转语音：POST {base}/audio/speech，返回音频字节。"""
        errors: list[str] = []
        async with self._client() as client:
            for provider in self.providers:
                try:
                    resp = await client.post(
                        f"{provider.base_url.rstrip('/')}/audio/speech",
                        headers={"Authorization": f"Bearer {provider.api_key}"},
                        json={
                            "model": self.tts_model,
                            "input": text,
                            "voice": voice or self.tts_voice,
                            "response_format": response_format,
                        },
                    )
                    if resp.status_code == 200 and resp.content:
                        return resp.content
                    errors.append(f"{provider.name}: HTTP {resp.status_code}")
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    errors.append(f"{provider.name}: {type(exc).__name__}")
        raise VoiceError("语音合成不可用：" + "; ".join(errors))
