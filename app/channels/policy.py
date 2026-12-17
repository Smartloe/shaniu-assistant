"""群聊多重触发模式：统一策略引擎（飞书/QQ/微信/钉钉群聊共用）。

五种模式：
- mention：仅被 @ 或回复 bot 消息时回应；
- keyword：包含触发词（默认「傻妞」）或被 @ 时回应；
- always：每条都回应（受冷却与每小时上限约束）；
- proactive：启发式打分 ≥ 阈值且冷却已过时主动插话（可选 LLM 二次判断）；
- silent：只记录上下文不回应。

私聊不受策略限制。群内指令仅主人可执行（OWNER_IDS 配置）。
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

MODES = ("mention", "keyword", "always", "proactive", "silent")
MODE_ALIASES = {
    "主动": "proactive",
    "proactive": "proactive",
    "艾特": "mention",
    "@": "mention",
    "mention": "mention",
    "关键词": "keyword",
    "keyword": "keyword",
    "全回": "always",
    "always": "always",
    "静默": "silent",
    "silent": "silent",
}
MODE_LABELS = {
    "mention": "艾特模式（仅被 @ 时回应）",
    "keyword": "关键词模式（触发词或 @ 时回应）",
    "always": "全回模式（每条都回应）",
    "proactive": "主动模式（智能插话）",
    "silent": "静默模式（只记录不回应）",
}
DEFAULT_KEYWORDS = ["傻妞"]


@dataclass
class GroupPolicy:
    channel: str
    group_id: str
    mode: str = "mention"
    keywords: list[str] = field(default_factory=lambda: list(DEFAULT_KEYWORDS))
    cooldown_seconds: float = 60.0
    max_replies_per_hour: int = 20
    proactive_threshold: float = 0.6
    updated_at: str = ""
    is_default: bool = False


@dataclass
class GroupEvent:
    channel: str
    group_id: str  # 空字符串表示私聊
    text: str
    mentions: list[str] = field(default_factory=list)
    is_reply_to_bot: bool = False
    sender_id: str = ""
    timestamp: float = 0.0

    @property
    def is_group(self) -> bool:
        return bool(self.group_id)


# ---------------------------------------------------------------- 启发式打分

_QUESTION_WORDS = ("怎么", "为什么", "请问", "求助", "帮忙", "谁知道", "有没有", "怎么办")
_EXPLICIT_QUESTION_WORDS = ("是什么", "如何", "多少", "哪里", "什么时候", "几点", "哪个")
_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F\s，。！？、~.…·]+$")


def score_proactive(
    event: GroupEvent, bot_id: str = "", keywords: list[str] | None = None
) -> float:
    """主动插话启发式打分（0~1）。"""
    text = event.text.strip()
    mentioned = bool(bot_id) and bot_id in event.mentions
    trigger_words = keywords or DEFAULT_KEYWORDS
    if mentioned or any(k and k in text for k in trigger_words):
        return 1.0
    score = 0.0
    if event.is_reply_to_bot:
        score += 0.5
    if any(w in text for w in _QUESTION_WORDS) or "?" in text or "？" in text:
        score += 0.4
    if "http://" in text or "https://" in text or any(w in text for w in _EXPLICIT_QUESTION_WORDS):
        score += 0.3
    if len(text) <= 2 or _EMOJI_RE.fullmatch(text):
        score -= 0.3
    return max(0.0, min(1.0, score))


# ---------------------------------------------------------------- 纯决策函数


def should_respond(
    policy: GroupPolicy,
    event: GroupEvent,
    *,
    bot_id: str = "",
    now: float | None = None,
    last_reply_at: float | None = None,
    replies_last_hour: int = 0,
) -> tuple[bool, str]:
    """纯函数：根据策略与频率状态决定是否回应，返回 (是否回应, 原因)。

    频率规则：每小时上限对所有模式生效；冷却对 proactive/always 生效
    （mention/keyword 是明确触发，不受冷却限制）。
    """
    if not event.is_group:
        return True, "private"
    if policy.mode == "silent":
        return False, "silent"
    now = now if now is not None else (event.timestamp or time.time())
    if replies_last_hour >= policy.max_replies_per_hour:
        return False, "rate_limited"
    if policy.mode in ("proactive", "always") and last_reply_at is not None:
        if now - last_reply_at < policy.cooldown_seconds:
            return False, "rate_limited"

    mentioned = bool(bot_id) and bot_id in event.mentions
    if policy.mode == "mention":
        if mentioned:
            return True, "mentioned"
        if event.is_reply_to_bot:
            return True, "reply_to_bot"
        return False, "not_mentioned"
    if policy.mode == "keyword":
        if mentioned or event.is_reply_to_bot:
            return True, "mentioned"
        if any(k and k in event.text for k in policy.keywords):
            return True, "keyword"
        return False, "no_keyword"
    if policy.mode == "always":
        return True, "always"
    if policy.mode == "proactive":
        score = score_proactive(event, bot_id, policy.keywords)
        if score >= policy.proactive_threshold:
            return True, f"proactive_score={score:.2f}"
        return False, f"proactive_score={score:.2f}"
    return False, "unknown_mode"


# ---------------------------------------------------------------- 群内指令

_COMMAND_RE = re.compile(r"^傻妞\s*(设置群模式|添加触发词|群模式)\s*(.*)$")


def parse_group_command(text: str) -> dict | None:
    """解析群内指令；非指令返回 None。"""
    match = _COMMAND_RE.match(text.strip())
    if not match:
        return None
    action, value = match.group(1), match.group(2).strip()
    if action == "设置群模式":
        mode = MODE_ALIASES.get(value)
        if mode is None:
            return {"action": "set_mode", "value": value, "mode": None}
        return {"action": "set_mode", "value": value, "mode": mode}
    if action == "添加触发词":
        return {"action": "add_keyword", "value": value}
    return {"action": "query", "value": ""}


def parse_owner_ids(raw: str) -> dict[str, set[str]]:
    """OWNER_IDS 格式：feishu:ou_1,qq:12345,wechat:u1,dingtalk:staff1（同渠道多个用 | 分隔）。"""
    result: dict[str, set[str]] = {}
    for part in (raw or "").split(","):
        part = part.strip()
        if ":" not in part:
            continue
        channel, ids = part.split(":", 1)
        result.setdefault(channel.strip(), set()).update(
            i.strip() for i in ids.split("|") if i.strip()
        )
    return result


# ---------------------------------------------------------------- 持久化与引擎


class PolicyStore:
    def __init__(self, db_path: str) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS group_policies (
                    channel TEXT NOT NULL,
                    group_id TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'mention',
                    keywords TEXT NOT NULL DEFAULT '[]',
                    cooldown_seconds REAL NOT NULL DEFAULT 60,
                    max_replies_per_hour INTEGER NOT NULL DEFAULT 20,
                    proactive_threshold REAL NOT NULL DEFAULT 0.6,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (channel, group_id)
                );
                CREATE TABLE IF NOT EXISTS group_reply_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    channel TEXT NOT NULL,
                    group_id TEXT NOT NULL,
                    replied_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_reply_log
                    ON group_reply_log(channel, group_id, replied_at);
                """
            )
            self._conn.commit()

    def get(self, channel: str, group_id: str, default_mode: str = "mention") -> GroupPolicy:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM group_policies WHERE channel = ? AND group_id = ?",
                (channel, group_id),
            ).fetchone()
        if row is None:
            return GroupPolicy(
                channel=channel, group_id=group_id, mode=default_mode, is_default=True
            )
        return GroupPolicy(
            channel=row["channel"],
            group_id=row["group_id"],
            mode=row["mode"],
            keywords=json.loads(row["keywords"] or "[]"),
            cooldown_seconds=row["cooldown_seconds"],
            max_replies_per_hour=row["max_replies_per_hour"],
            proactive_threshold=row["proactive_threshold"],
            updated_at=row["updated_at"],
        )

    def upsert(self, policy: GroupPolicy) -> GroupPolicy:
        if policy.mode not in MODES:
            raise ValueError(f"未知群模式: {policy.mode}")
        policy.updated_at = datetime.now(UTC).isoformat()
        policy.is_default = False
        with self._lock:
            self._conn.execute(
                "INSERT INTO group_policies (channel, group_id, mode, keywords, cooldown_seconds,"
                " max_replies_per_hour, proactive_threshold, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(channel, group_id) DO UPDATE SET mode=excluded.mode,"
                " keywords=excluded.keywords, cooldown_seconds=excluded.cooldown_seconds,"
                " max_replies_per_hour=excluded.max_replies_per_hour,"
                " proactive_threshold=excluded.proactive_threshold, updated_at=excluded.updated_at",
                (
                    policy.channel,
                    policy.group_id,
                    policy.mode,
                    json.dumps(policy.keywords, ensure_ascii=False),
                    policy.cooldown_seconds,
                    policy.max_replies_per_hour,
                    policy.proactive_threshold,
                    policy.updated_at,
                ),
            )
            self._conn.commit()
        return policy

    def delete(self, channel: str, group_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM group_policies WHERE channel = ? AND group_id = ?", (channel, group_id)
            )
            self._conn.commit()
            return cur.rowcount > 0

    def list(self) -> list[GroupPolicy]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM group_policies ORDER BY channel, group_id"
            ).fetchall()
        return [
            GroupPolicy(
                channel=r["channel"],
                group_id=r["group_id"],
                mode=r["mode"],
                keywords=json.loads(r["keywords"] or "[]"),
                cooldown_seconds=r["cooldown_seconds"],
                max_replies_per_hour=r["max_replies_per_hour"],
                proactive_threshold=r["proactive_threshold"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def last_reply_at(self, channel: str, group_id: str) -> float | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT MAX(replied_at) AS ts FROM group_reply_log "
                "WHERE channel = ? AND group_id = ?",
                (channel, group_id),
            ).fetchone()
        return row["ts"] if row and row["ts"] is not None else None

    def replies_last_hour(self, channel: str, group_id: str, now: float) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM group_reply_log"
                " WHERE channel = ? AND group_id = ? AND replied_at > ?",
                (channel, group_id, now - 3600),
            ).fetchone()
        return int(row["n"]) if row else 0

    def record_reply(self, channel: str, group_id: str, now: float) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO group_reply_log (channel, group_id, replied_at) VALUES (?, ?, ?)",
                (channel, group_id, now),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


LLMJudge = Callable[[GroupEvent], Awaitable[bool]]


class PolicyEngine:
    """策略引擎：加载策略 + 频率控制 + 可选 LLM 二次判断 + 主人指令。"""

    def __init__(
        self,
        store: PolicyStore,
        *,
        default_mode: str = "mention",
        owner_ids: dict[str, set[str]] | None = None,
        bot_ids: dict[str, str] | None = None,
        llm_judge: LLMJudge | None = None,
    ) -> None:
        self.store = store
        self.default_mode = default_mode if default_mode in MODES else "mention"
        self.owner_ids = owner_ids or {}
        self.bot_ids = bot_ids or {}
        self.llm_judge = llm_judge

    def policy_for(self, channel: str, group_id: str) -> GroupPolicy:
        return self.store.get(channel, group_id, self.default_mode)

    def is_owner(self, channel: str, sender_id: str) -> bool:
        return bool(sender_id) and sender_id in self.owner_ids.get(channel, set())

    async def decide(self, event: GroupEvent) -> tuple[bool, str]:
        if not event.is_group:
            return True, "private"
        policy = self.policy_for(event.channel, event.group_id)
        now = event.timestamp or time.time()
        bot_id = self.bot_ids.get(event.channel, "")
        last = self.store.last_reply_at(event.channel, event.group_id)
        count = self.store.replies_last_hour(event.channel, event.group_id, now)
        respond, reason = should_respond(
            policy,
            event,
            bot_id=bot_id,
            now=now,
            last_reply_at=last,
            replies_last_hour=count,
        )
        if policy.mode == "proactive" and reason != "rate_limited" and self.llm_judge is not None:
            try:
                judged = await self.llm_judge(event)
                respond, reason = judged, f"llm_judge={judged}"
            except Exception as exc:
                logger.warning("proactive LLM 判断失败，回退启发式: %s", exc)
        return respond, reason

    def mark_replied(self, event: GroupEvent) -> None:
        if event.is_group:
            self.store.record_reply(event.channel, event.group_id, event.timestamp or time.time())

    def handle_command(self, event: GroupEvent) -> str | None:
        """主人群内指令：返回确认文案；非主人或非指令返回 None（按普通消息处理）。"""
        if not event.is_group or not self.is_owner(event.channel, event.sender_id):
            return None
        command = parse_group_command(event.text)
        if command is None:
            return None
        policy = self.policy_for(event.channel, event.group_id)
        if command["action"] == "query":
            keywords_text = "、".join(policy.keywords) or "无"
            return (
                f"当前群模式：{MODE_LABELS[policy.mode]}；触发词：{keywords_text}；"
                f"冷却 {policy.cooldown_seconds:.0f} 秒，"
                f"每小时上限 {policy.max_replies_per_hour} 条。"
            )
        if command["action"] == "set_mode":
            if command["mode"] is None:
                return "模式名称不对哦，可选：主动 / 艾特 / 关键词 / 全回 / 静默。"
            policy.mode = command["mode"]
            self.store.upsert(policy)
            return f"已切换为{MODE_LABELS[policy.mode]}。"
        if command["action"] == "add_keyword":
            keyword = command["value"]
            if not keyword:
                return "请告诉我要添加的触发词，例如：傻妞 添加触发词 早安。"
            if keyword not in policy.keywords:
                policy.keywords.append(keyword)
                self.store.upsert(policy)
            return f"已添加触发词「{keyword}」，当前触发词：{'、'.join(policy.keywords)}。"
        return None
