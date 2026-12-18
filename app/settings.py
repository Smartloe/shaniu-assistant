"""配置：全部来自环境变量，代码中不保存任何密钥。"""

from __future__ import annotations

import json
import logging

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class ProviderConfig(BaseModel):
    """一个 OpenAI 兼容的模型服务商。"""

    name: str
    base_url: str
    api_key: str
    model: str


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # 单服务商配置
    openai_api_base: str = "https://api.deepseek.com/v1"
    openai_api_key: str = ""
    model: str = "deepseek-chat"

    # 多服务商容错配置（JSON 数组字符串，优先级从高到低）
    providers_json: str = ""

    # 傻妞开机密码（留空 = 开发模式，跳过开机认证）
    boot_password: str = ""

    # 服务访问密钥（留空 = 不校验，仅限本地开发）
    service_api_key: str = ""

    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    db_path: str = "data/shaniu.db"

    request_timeout: float = 60.0
    max_history_chars: int = 12000
    temperature: float = 0.7
    max_tokens: int = 2000

    # 工具调用（function calling）
    tools_enabled: bool = True

    # 语音接口（OpenAI 兼容 ASR/TTS；模型名随服务商而异，如 whisper-1 / tts-1）
    asr_model: str = "whisper-1"
    tts_model: str = "tts-1"
    tts_voice: str = "alloy"

    # 技能插件目录（每个子目录含 SKILL.md + tools.py）
    skills_dir: str = "skills"

    # 定时提醒后台轮询间隔（秒）
    scheduler_poll_seconds: float = 20.0

    # Telegram 渠道（留空则不启动机器人；见 python -m app.telegram_bot）
    telegram_bot_token: str = ""
    shaniu_api_base: str = "http://localhost:8000"

    # 飞书渠道（企业自建应用 + 事件订阅）
    feishu_app_id: str = ""
    feishu_app_secret: str = ""
    feishu_verification_token: str = ""
    feishu_encrypt_key: str = ""

    # QQ 渠道（官方机器人开放平台 / OneBot v11 桥接）
    qq_bot_app_id: str = ""
    qq_bot_secret: str = ""
    onebot_api_base: str = ""
    onebot_access_token: str = ""

    # 微信公众号渠道
    wechat_token: str = ""
    wechat_app_id: str = ""
    wechat_app_secret: str = ""

    # 微信官方 iLink（ClawBot）渠道：扫码登录，凭证落盘（0600，切勿提交仓库）
    wechat_ilink_base_url: str = "https://ilinkai.weixin.qq.com"
    wechat_ilink_credentials_path: str = "data/wechat_ilink.json"
    wechat_ilink_channel_version: str = "3.0.1/shaniu-assistant-2.0.0"

    # 企业微信渠道（自建应用回调 + 群机器人）
    wecom_corp_id: str = ""
    wecom_secret: str = ""
    wecom_token: str = ""
    wecom_encoding_aes_key: str = ""
    wecom_robot_webhook: str = ""

    # 钉钉渠道（企业内部机器人 Outgoing + 群机器人）
    dingtalk_robot_secret: str = ""
    dingtalk_webhook: str = ""

    # 群聊触发策略：未配置群的默认模式 / 主动模式 LLM 二次判断 / 主人 ID（群内指令权限）
    group_default_mode: str = "mention"
    proactive_llm_judge: bool = False
    # 格式：feishu:ou_1|ou_2,qq:12345,wechat:u1,dingtalk:staff1（留空则禁用群内指令）
    owner_ids: str = ""
    feishu_bot_open_id: str = ""

    # Super-agent v3：双层 Router/Worker + 事件驱动 + 投机执行 + Watchdog
    superagent_enabled: bool = True
    router_simple_max_chars: int = 40  # 不超过此长度且无复杂标记的消息由 Router 直接回复
    spill_inline_budget_chars: int = 500  # 超过此长度的内容 Spill 到存储，上下文只留摘要+引用
    im_group_reply_max_chars: int = 300  # IM 群聊回复上限（约 100 词），0 = 不限制
    speculative_enabled: bool = True  # 群聊主动模式下先后台生成草稿，达价值门槛才交付
    speculative_min_score: float = 0.6  # 投机交付的触发分数门槛
    watchdog_interval_seconds: float = 60.0  # Watchdog 巡检间隔
    watchdog_stale_seconds: float = 600.0  # Worker 无进展超过此秒数判卡死
    watchdog_max_failures: int = 3  # Worker 失败达到此次数告警

    @property
    def providers(self) -> list[ProviderConfig]:
        if self.providers_json.strip():
            try:
                raw = json.loads(self.providers_json)
                providers = [ProviderConfig(**item) for item in raw]
                providers = [p for p in providers if p.api_key.strip()]
                if providers:
                    return providers
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                logger.warning("PROVIDERS_JSON 解析失败，回退到单服务商配置: %s", exc)
        if self.openai_api_key.strip():
            return [
                ProviderConfig(
                    name="default",
                    base_url=self.openai_api_base,
                    api_key=self.openai_api_key,
                    model=self.model,
                )
            ]
        return []

    def validate(self) -> None:
        if not self.providers:
            raise ValueError(
                "未配置任何模型服务商：请设置 OPENAI_API_KEY 或 PROVIDERS_JSON（见 .env.example）"
            )
        if not self.boot_password:
            logger.warning("BOOT_PASSWORD 未设置，开发模式下跳过开机认证")
        if not self.service_api_key:
            logger.warning("SERVICE_API_KEY 未设置，接口不校验访问密钥（仅限本地开发）")


def load_settings() -> Settings:
    settings = Settings()
    settings.validate()
    return settings
