"""Router 层（Super-agent v3）：全局路由、任务分派与统一回复。

Router 常驻承接所有入站事件，维护跨任务的全局记忆摘要，只做交互与分派、
不直接执行工具：简单闲聊直接回复，复杂任务派给 Worker 执行；
已订阅 Thread 的后续事件直通 Worker（跳过 Router 决策，省 token 与延迟）。
同时负责多信道输出规范（IM 群聊短回复、Web/API 完整结构化）
与投机执行的价值门槛判定。
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from app.events import EventBus, SpillStore, Trigger, summarize
from app.worker import WorkerManager, WorkerSession

logger = logging.getLogger(__name__)

IM_CHANNELS = {"feishu", "qq", "wechat", "wecom", "dingtalk", "telegram"}

_COMPLEX_MARKERS = (
    "搜索",
    "查一下",
    "天气",
    "提醒",
    "计算",
    "帮我写",
    "分析",
    "总结",
    "翻译",
    "代码",
    "报错",
    "为什么",
    "怎么",
    "如何",
    "search",
    "http",
)

ChatFn = Callable[[str, str], Awaitable[str]]
WorkerChatFn = Callable[[WorkerSession, str], Awaitable[str]]


def is_complex(text: str, simple_max_chars: int = 40) -> bool:
    """简单闲聊 vs 复杂任务的启发式分派判断。"""
    text = (text or "").strip()
    if len(text) > simple_max_chars:
        return True
    return any(m in text for m in _COMPLEX_MARKERS)


def format_reply(text: str, *, channel: str, is_group: bool, im_group_max_chars: int = 300) -> str:
    """多信道输出规范：IM 群聊回复截断到上限，私聊与 Web/API 保持完整。"""
    if not is_group or channel not in IM_CHANNELS or im_group_max_chars <= 0:
        return text
    if len(text) <= im_group_max_chars:
        return text
    cut = text[:im_group_max_chars]
    for sep in ("。", "！", "？", "\n", "；"):
        idx = cut.rfind(sep)
        if idx >= im_group_max_chars // 2:
            return cut[: idx + 1]
    return cut.rstrip() + "…"


def speculative_worth_delivering(
    draft: str, *, score: float, min_score: float = 0.6, min_chars: int = 4
) -> bool:
    """投机执行价值门槛：草稿非空且有实质内容、触发分数达标才交付，否则静默丢弃。"""
    draft = (draft or "").strip()
    if len(draft) < min_chars:
        return False
    if score < min_score:
        return False
    if draft.startswith(("我不知道", "抱歉，我无法", "暂时无法")):
        return False
    return True


@dataclass
class Router:
    bus: EventBus
    workers: WorkerManager
    spills: SpillStore | None = None
    simple_max_chars: int = 40
    spill_budget_chars: int = 500
    global_digest: list[str] = field(default_factory=list)
    digest_limit: int = 50
    stats: dict = field(
        default_factory=lambda: {
            "routed": 0,
            "direct_replies": 0,
            "worker_dispatches": 0,
            "thread_direct_pass": 0,
            "ignored": 0,
        }
    )

    def _remember(self, line: str) -> None:
        self.global_digest.append(line)
        if len(self.global_digest) > self.digest_limit:
            self.global_digest = self.global_digest[-self.digest_limit :]

    def global_context(self) -> str:
        """Router 全局上下文：只注入 ID + 摘要（Inline），长内容经 Spill 引用展开。"""
        if not self.global_digest:
            return ""
        return "【全局任务摘要】\n" + "\n".join(self.global_digest[-20:])

    async def dispatch(
        self,
        trigger: Trigger,
        *,
        conversation_id: str,
        principal: str = "owner",
        direct_fn: ChatFn,
        worker_fn: WorkerChatFn,
    ) -> str | None:
        """统一入站分派：事件入总线 → Thread 直通或 Router 决策 → 统一回复。"""
        verdict = await self.bus.publish(trigger)
        if verdict == "ignore":
            self.stats["ignored"] += 1
            return None
        self.stats["routed"] += 1

        text = trigger.text
        if self.spills is not None and len(text) > self.spill_budget_chars:
            inline, spill_id = self.spills.inline_or_spill(
                text, self.spill_budget_chars, related_ids=[trigger.id]
            )
            trigger.meta["inline_text"] = inline
            trigger.meta["spill_id"] = spill_id
            # 超预算只把摘要 + spill 引用交给模型，原文经 read_spill 按需展开，
            # 避免长消息吃满上下文（Codex PR #3 P2）。
            text = inline

        worker = self.workers.worker_for_thread(trigger.thread_id) if trigger.thread_id else None
        if worker is not None:
            self.stats["thread_direct_pass"] += 1
            reply = await self.workers.run(worker, text, worker_fn)
            self._remember(f"{trigger.inline()} -> worker {worker.id} :: {summarize(reply)}")
            return reply

        if not is_complex(text, self.simple_max_chars):
            self.stats["direct_replies"] += 1
            reply = await direct_fn(conversation_id, text)
            self._remember(f"{trigger.inline()} -> direct :: {summarize(reply)}")
            return reply

        self.stats["worker_dispatches"] += 1
        worker = self.workers.create(trigger.thread_id, conversation_id, principal)
        reply = await self.workers.run(worker, text, worker_fn)
        self._remember(f"{trigger.inline()} -> worker {worker.id} :: {summarize(reply)}")
        return reply

    def status(self) -> dict:
        return {
            "stats": dict(self.stats),
            "event_bus": dict(self.bus.stats),
            "global_digest_size": len(self.global_digest),
            "workers": self.workers.status(),
            "recent_triggers": [t.inline() for t in self.bus.recent(10)],
        }
