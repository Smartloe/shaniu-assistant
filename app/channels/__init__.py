"""多渠道接入：飞书 / QQ / 微信 / 企业微信 / 钉钉。

统一约定：每个渠道把入站事件解析为 InboundMessage(channel, user_id, text)，
会话 ID 使用 f"{channel}:{user_id}" 命名空间；未配置凭证时端点返回 503。
"""

from __future__ import annotations

from dataclasses import dataclass, field


def cdata(text: str) -> str:
    """把文本安全地包进 CDATA 段。

    文本中若含字面量 ``]]>`` 会提前闭合 CDATA 产生畸形 XML，
    按标准做法拆成 ``]]]]><![CDATA[>``，解析端读回原文不变。
    """
    return f"<![CDATA[{text.replace(']]>', ']]]]><![CDATA[>')}]]>"


@dataclass
class InboundMessage:
    channel: str
    user_id: str
    text: str
    # 渠道特有的回复路由信息（如 QQ 的群/私聊目标、钉钉的 sessionWebhook）
    target: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)
    # 群聊策略字段（私聊时 group_id 为空）
    group_id: str = ""
    mentions: list[str] = field(default_factory=list)
    is_reply_to_bot: bool = False
    sender_id: str = ""
    sender_name: str = ""

    @property
    def is_group(self) -> bool:
        return bool(self.group_id)

    @property
    def conversation_id(self) -> str:
        # 群聊以群为会话单位，私聊以用户为单位
        return f"{self.channel}:{self.group_id or self.user_id}"

    def group_event(self):
        from app.channels.policy import GroupEvent

        return GroupEvent(
            channel=self.channel,
            group_id=self.group_id,
            text=self.text,
            mentions=list(self.mentions),
            is_reply_to_bot=self.is_reply_to_bot,
            sender_id=self.sender_id or self.user_id,
        )
