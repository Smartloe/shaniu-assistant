"""事件驱动 Trigger 与上下文 Inline & Spill（Super-agent v3）。

把渠道消息、提醒到期、外部 webhook 等环境事件统一成 Trigger：
- 两级过滤：Fast Path 用确定性规则（来源/群组/白名单/明确请求）快速准入，
  Slow Path 交给注入的语义判断函数（LLM judge）决定是否行动；
- 上下文管理：长内容 Spill 到 SQLite，只把 ID + 摘要 Inline 进上下文，
  摘要里携带关联 ID，支持链式召回（Chain of Recall）逐跳展开。
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Fast Path 判定结果
ACCEPT = "accept"  # 明确请求，直接行动
CANDIDATE = "candidate"  # 候选事件，交 Slow Path 语义判断
IGNORE = "ignore"  # 直接忽略

JudgeFn = Callable[["Trigger"], Awaitable[bool]]


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def summarize(text: str, limit: int = 80) -> str:
    """取文本前 limit 字作摘要（本地规则，不调用模型）。"""
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[:limit] + "…"


@dataclass
class Trigger:
    """一条环境事件。thread_id 标识同一会话/PR/邮件串等连续事件链。"""

    source: str  # 来源：feishu/qq/wechat/dingtalk/telegram/web/scheduler/webhook…
    kind: str  # 事件类型：message/reminder/ci/webhook/tool_result…
    text: str = ""
    thread_id: str = ""
    sender_id: str = ""
    group_id: str = ""
    id: str = field(default_factory=lambda: new_id("trg"))
    timestamp: float = field(default_factory=time.time)
    related_ids: list[str] = field(default_factory=list)  # 链式召回：关联对象 ID
    meta: dict = field(default_factory=dict)

    @property
    def summary(self) -> str:
        return summarize(self.text)

    def inline(self) -> str:
        """内联进 Router 上下文的紧凑表示：ID + 摘要 + 关联 ID。"""
        related = f" related={','.join(self.related_ids)}" if self.related_ids else ""
        return (
            f"[{self.id}] src={self.source} kind={self.kind} "
            f"thread={self.thread_id or '-'} :: {self.summary}{related}"
        )


# ---------------------------------------------------------------- 两级过滤


@dataclass
class FastPathRules:
    """Fast Path 确定性规则：命中明确请求直接 ACCEPT，命中忽略规则直接 IGNORE。"""

    accept_sources: set[str] = field(default_factory=set)  # 这些来源一律准入（如 web 私聊）
    ignore_senders: set[str] = field(default_factory=set)  # 黑名单发送者
    explicit_markers: tuple[str, ...] = ("傻妞",)  # 明确请求标记词
    candidate_kinds: set[str] = field(default_factory=lambda: {"message"})


def fast_path(trigger: Trigger, rules: FastPathRules) -> str:
    if trigger.sender_id and trigger.sender_id in rules.ignore_senders:
        return IGNORE
    if trigger.source in rules.accept_sources:
        return ACCEPT
    if trigger.meta.get("explicit_request"):
        return ACCEPT
    if any(m and m in trigger.text for m in rules.explicit_markers):
        return ACCEPT
    if trigger.kind in rules.candidate_kinds:
        return CANDIDATE
    return ACCEPT if trigger.kind != "message" else CANDIDATE


class EventBus:
    """轻量事件总线：发布 Trigger、两级过滤、保留最近事件环形缓冲供观测。"""

    def __init__(
        self,
        rules: FastPathRules | None = None,
        judge: JudgeFn | None = None,
        recent_limit: int = 100,
    ) -> None:
        self.rules = rules or FastPathRules()
        self.judge = judge
        self.recent_limit = recent_limit
        self._recent: list[Trigger] = []
        self._handlers: list[Callable[[Trigger], Awaitable[None]]] = []
        self.stats = {"published": 0, "accepted": 0, "candidates": 0, "ignored": 0, "judged": 0}

    def subscribe(self, handler: Callable[[Trigger], Awaitable[None]]) -> None:
        self._handlers.append(handler)

    async def publish(self, trigger: Trigger) -> str:
        """发布事件并返回最终判定（ACCEPT/CANDIDATE→judge 结果/IGNORE）。"""
        self.stats["published"] += 1
        self._recent.append(trigger)
        if len(self._recent) > self.recent_limit:
            self._recent = self._recent[-self.recent_limit :]
        verdict = fast_path(trigger, self.rules)
        if verdict == IGNORE:
            self.stats["ignored"] += 1
            return IGNORE
        if verdict == CANDIDATE:
            self.stats["candidates"] += 1
            if self.judge is not None:
                self.stats["judged"] += 1
                try:
                    verdict = ACCEPT if await self.judge(trigger) else IGNORE
                except Exception as exc:  # judge 失败时保守放行给上层策略决定
                    logger.warning("Slow Path judge 失败，按候选放行: %s", exc)
                    verdict = CANDIDATE
                if verdict == IGNORE:
                    self.stats["ignored"] += 1
                    return IGNORE
        self.stats["accepted"] += 1
        for handler in self._handlers:
            try:
                await handler(trigger)
            except Exception as exc:
                logger.warning("事件处理器失败: %s", exc)
        return verdict

    def recent(self, limit: int = 20) -> list[Trigger]:
        return list(reversed(self._recent[-limit:]))


# ---------------------------------------------------------------- Inline & Spill


class SpillStore:
    """长内容溢出存储：全文落 SQLite，上下文只保留 ID + 摘要，按需展开。"""

    def __init__(self, db_path: str) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS spills (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    related_ids TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    conversation_id TEXT NOT NULL DEFAULT '',
                    principal TEXT NOT NULL DEFAULT ''
                )
                """
            )
            # 旧库迁移：补归属列（Codex PR #3 P2：Spill 须绑会话以便删除清理）
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(spills)")}
            if "conversation_id" not in cols:
                self._conn.execute(
                    "ALTER TABLE spills ADD COLUMN conversation_id TEXT NOT NULL DEFAULT ''"
                )
            if "principal" not in cols:
                self._conn.execute(
                    "ALTER TABLE spills ADD COLUMN principal TEXT NOT NULL DEFAULT ''"
                )

    def spill(
        self,
        content: str,
        related_ids: list[str] | None = None,
        *,
        conversation_id: str = "",
        principal: str = "",
    ) -> str:
        spill_id = new_id("spill")
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO spills"
                " (id, content, summary, related_ids, created_at, conversation_id, principal)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    spill_id,
                    content,
                    summarize(content),
                    json.dumps(related_ids or []),
                    time.time(),
                    conversation_id,
                    principal,
                ),
            )
        return spill_id

    def read(self, spill_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, content, summary, related_ids, conversation_id, principal"
                " FROM spills WHERE id = ?",
                (spill_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row[0],
            "content": row[1],
            "summary": row[2],
            "related_ids": json.loads(row[3] or "[]"),
            "conversation_id": row[4] or "",
            "principal": row[5] or "",
        }

    def delete_for_conversation(self, conversation_id: str) -> int:
        """删除某会话的全部 Spill 存档，返回删除条数（删会话时同步清理）。"""
        if not conversation_id:
            return 0
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM spills WHERE conversation_id = ?", (conversation_id,)
            )
            return cur.rowcount

    def inline_or_spill(
        self,
        text: str,
        budget_chars: int,
        related_ids: list[str] | None = None,
        *,
        conversation_id: str = "",
        principal: str = "",
    ) -> tuple[str, str | None]:
        """文本在预算内直接内联；超预算则 Spill，返回 (摘要+引用, spill_id)。"""
        if len(text) <= budget_chars:
            return text, None
        spill_id = self.spill(
            text, related_ids, conversation_id=conversation_id, principal=principal
        )
        related = f" related={','.join(related_ids)}" if related_ids else ""
        inline = (
            f"{summarize(text, budget_chars)} [全文已溢出，用 read_spill({spill_id}) 展开{related}]"
        )
        return inline, spill_id

    def close(self) -> None:
        with self._lock:
            self._conn.close()
