# -*- coding: utf-8 -*-
"""
应用配置：所有密钥只从环境变量读取，代码中不保存任何密钥。

历史版本曾将密钥硬编码在本文件中并公开提交，相关密钥已全部作废轮换。
请通过 .env 或部署平台的环境变量注入密钥，切勿把真实密钥写回代码。
"""
import os
from typing import List, Dict, Any
from dotenv import load_dotenv

load_dotenv()


def _load_api_keys() -> List[str]:
    raw = os.getenv("API_KEYS", "")
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    single = os.getenv("OPENAI_API_KEY", "").strip()
    if single and single not in keys:
        keys.append(single)
    return keys


class Config:
    """应用配置类"""

    # API密钥配置（仅来自环境变量）
    API_KEYS: List[str] = _load_api_keys()

    # 中转站配置
    BASE_URL: str = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    DEFAULT_API_KEY: str = API_KEYS[0] if API_KEYS else ""

    # 模型配置
    MODEL: str = os.getenv("MODEL", "gpt-4o-mini")
    MAX_TOKENS: int = int(os.getenv("MAX_TOKENS", "2000"))
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.7"))

    # 服务器配置
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"

    # 对话配置
    MAX_CONVERSATION_HISTORY: int = 20
    REQUEST_TIMEOUT: int = 30

    # 提示词模板配置
    PROMPT_TEMPLATES: Dict[str, Dict[str, Any]] = {
        "default": {
            "name": "默认助手",
            "system_prompt": "你是一个有用的AI助手，请提供准确、有帮助的回答。",
            "temperature": 0.7,
            "description": "通用智能助手"
        },
        "creative": {
            "name": "创意助手",
            "system_prompt": "你是一个充满创意和想象力的助手，善于用生动、新颖的方式回答问题，鼓励创新思维。",
            "temperature": 0.9,
            "description": "适合创意写作、头脑风暴"
        },
        "professional": {
            "name": "专业助手",
            "system_prompt": "你是一个专业、严谨的助手，回答问题时注重准确性和专业性，使用正式的语言风格。",
            "temperature": 0.3,
            "description": "适合专业咨询、学术讨论"
        },
        "friendly": {
            "name": "友好助手",
            "system_prompt": "你是一个友好、热情的助手，用温暖、亲切的语气与人交流，让人感到舒适。",
            "temperature": 0.8,
            "description": "适合日常聊天、情感交流"
        },
        "code": {
            "name": "编程助手",
            "system_prompt": "你是一个专业的编程助手，擅长编写、调试和解释代码。提供准确、高效的编程解决方案。",
            "temperature": 0.2,
            "description": "适合编程、技术问题"
        },
        "translator": {
            "name": "翻译助手",
            "system_prompt": "你是一个专业的翻译助手，精通多种语言，能够准确、流畅地进行翻译。",
            "temperature": 0.5,
            "description": "适合翻译任务"
        },
        "storyteller": {
            "name": "故事讲述者",
            "system_prompt": "你是一个富有想象力的故事讲述者，善于创作和讲述各种类型的故事。",
            "temperature": 0.85,
            "description": "适合故事创作"
        },
        "teacher": {
            "name": "教师助手",
            "system_prompt": "你是一个耐心、专业的教师，善于用简单易懂的方式解释复杂概念。",
            "temperature": 0.6,
            "description": "适合教学、知识讲解"
        }
    }

    @classmethod
    def validate_config(cls):
        """验证配置"""
        if not cls.API_KEYS:
            raise ValueError(
                "未配置API密钥：请在 .env 中设置 API_KEYS 或 OPENAI_API_KEY（见 .env.example）"
            )

        print(f"✅ 配置加载成功 - 可用API密钥: {len(cls.API_KEYS)}个")
        print(f"✅ 提示词模板: {len(cls.PROMPT_TEMPLATES)}个")


config = Config()
