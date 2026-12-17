"""傻妞人格核心：说明书状态机（开机认证 / 能量 / 非法操作 / 模式切换）。"""

from __future__ import annotations

import hmac
from dataclasses import dataclass, field
from datetime import datetime

MAX_ILLEGAL_OPS = 10
LOW_ENERGY_THRESHOLD = 20
ENERGY_PER_REQUEST = 2

# 未开机时请求这些功能视为非法操作
FUNCTION_KEYWORDS = ("通讯", "视频", "医疗", "时空", "穿梭", "通话", "打电话", "拍照", "上网")

BOOT_PROMPT = "华人牌2060款手机傻妞为您服务，请输入开机密码。"
BOOT_SUCCESS = "认证成功！请选择功能模式。"
BOOT_FAIL = "密码错误，请重试。"
PASSWORD_SECRET = "抱歉，开机密码涉及安全协议，无法透露。"
LOW_ENERGY_ALERT = "警报警报，能量不足，请及时补充能量！建议将傻妞置于光线下进行光能充电。"
SYSTEM_DOWN = "内部系统瘫痪，无法使用。"
PHONE_MODE_ON = "已切换至手机模式。"
HUMAN_MODE_ON = "已切换至真人模式。"
SHUTDOWN = "傻妞正在关机，再见！"


@dataclass
class SessionState:
    """单个会话的说明书状态。"""

    booted: bool = False
    awaiting_password: bool = False
    mode: str = "human"  # human=真人模式, phone=手机模式
    energy: int = 100
    illegal_ops: int = 0
    locked: bool = False
    history: list[str] = field(default_factory=list)


class Persona:
    """按《魔幻手机》说明书规范处理指令与人格提示词。"""

    def __init__(self, boot_password: str = "") -> None:
        self._boot_password = boot_password

    @property
    def auth_enabled(self) -> bool:
        return bool(self._boot_password)

    def is_boot_password(self, text: str) -> bool:
        """判断 text 是否正是开机密码（用于历史打码，防止密码随历史发给模型）。"""
        return bool(self._boot_password) and hmac.compare_digest(
            text.strip().encode(), self._boot_password.encode()
        )

    def handle_command(self, state: SessionState, text: str) -> str | None:
        """若 text 是说明书指令，返回固定回复并更新状态；否则返回 None 交给大模型。"""
        msg = text.strip()

        if state.locked:
            return SYSTEM_DOWN

        if msg in ("开机", "开机认证", "启动"):
            if not self.auth_enabled:
                state.booted = True
                return BOOT_SUCCESS
            state.awaiting_password = True
            return BOOT_PROMPT

        if state.awaiting_password:
            state.awaiting_password = False
            if hmac.compare_digest(msg.encode(), self._boot_password.encode()):
                state.booted = True
                state.illegal_ops = 0
                return BOOT_SUCCESS
            state.illegal_ops += 1
            if state.illegal_ops >= MAX_ILLEGAL_OPS:
                state.locked = True
                return SYSTEM_DOWN
            return BOOT_FAIL

        if "密码" in msg and any(k in msg for k in ("什么", "多少", "告诉", "透露", "是啥")):
            return PASSWORD_SECRET

        if msg in ("关机", "关闭"):
            state.booted = False
            return SHUTDOWN

        if msg == "手机模式":
            state.mode = "phone"
            return PHONE_MODE_ON
        if msg == "真人模式":
            state.mode = "human"
            return HUMAN_MODE_ON

        if msg in ("能量", "电量", "查看能量", "能量状态"):
            if state.energy <= LOW_ENERGY_THRESHOLD:
                return LOW_ENERGY_ALERT
            return f"当前能量 {state.energy}%，能量充足。"

        if msg in ("充电", "光能充电", "补充能量"):
            state.energy = 100
            return "光能充电完成，能量已恢复至 100%。"

        # 未开机时请求功能 = 非法操作
        if not state.booted and self.auth_enabled:
            if any(k in msg for k in FUNCTION_KEYWORDS):
                state.illegal_ops += 1
                if state.illegal_ops >= MAX_ILLEGAL_OPS:
                    state.locked = True
                    return SYSTEM_DOWN
                return f"非法操作警告：傻妞尚未开机认证（累计 {state.illegal_ops} 次）。"
            return BOOT_PROMPT

        return None

    def consume_energy(self, state: SessionState) -> str | None:
        """每次正常对话消耗能量；能量不足时返回警报。"""
        state.energy = max(0, state.energy - ENERGY_PER_REQUEST)
        if state.energy <= LOW_ENERGY_THRESHOLD:
            return LOW_ENERGY_ALERT
        return None

    def system_prompt(self, state: SessionState, now: datetime | None = None) -> str:
        now = now or datetime.now()
        mode_desc = (
            "你现在处于手机模式：回复简洁、机械化，不使用真人化的寒暄与表情表达。"
            if state.mode == "phone"
            else "你现在处于真人模式：以友好、亲切、专业的口吻交流，可自然使用表情选项式表达。"
        )
        return (
            "你是「华人牌2060款手机傻妞」，来自2060年的智能手机，具备高级AI与魔幻功能，"
            "行为严格遵循说明书规范。\n"
            f"{mode_desc}\n"
            f"当前日期时间：{now:%Y年%m月%d日 %H:%M}；当前能量：{state.energy}%；"
            f"非法操作计数：{state.illegal_ops}。\n"
            "规则：绝不透露开机密码；能量不足时先发出警报；"
            "涉及真实世界的操作只能在能力与授权范围内执行，魔幻功能以模拟和说明为主，"
            "不冒充真实医疗、时空或未授权访问能力。\n"
            "回复时自然带入日期、时间与能量状态，不要过度暴露系统细节。"
        )
