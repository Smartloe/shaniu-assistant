"""Worker 层（Super-agent v3）：上下文隔离的任务执行会话 + Thread 订阅直通。

Worker 只专注单一任务、挂载完整工具、只向 Router 汇报状态与结论，
不直接与人交互。Thread 订阅关系持久化到 SQLite（多对多）：
Worker 订阅某 Thread 后，该 Thread 的后续事件由程序直通 Worker，
不再经过 Router 决策；Worker 可退订或把 Thread 交回 Router。
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from app.events import new_id

logger = logging.getLogger(__name__)

# Worker 状态
IDLE = "idle"
RUNNING = "running"
DONE = "done"
FAILED = "failed"


@dataclass
class WorkerSession:
    id: str
    thread_id: str
    conversation_id: str
    principal: str = "owner"
    status: str = IDLE
    created_at: float = field(default_factory=time.time)
    last_progress_at: float = field(default_factory=time.time)
    failures: int = 0
    tasks_done: int = 0
    last_result: str = ""
    last_error: str = ""

    def touch(self) -> None:
        self.last_progress_at = time.time()

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "thread_id": self.thread_id,
            "conversation_id": self.conversation_id,
            "principal": self.principal,
            "status": self.status,
            "created_at": self.created_at,
            "last_progress_at": self.last_progress_at,
            "failures": self.failures,
            "tasks_done": self.tasks_done,
            "last_result": self.last_result[:200],
            "last_error": self.last_error[:200],
        }


class SubscriptionStore:
    """Thread 订阅关系（多对多）持久化。"""

    def __init__(self, db_path: str) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS thread_subscriptions (
                    worker_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (worker_id, thread_id)
                )
                """
            )

    def subscribe(self, worker_id: str, thread_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO thread_subscriptions (worker_id, thread_id, created_at)"
                " VALUES (?, ?, ?)",
                (worker_id, thread_id, time.time()),
            )

    def unsubscribe(self, worker_id: str, thread_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM thread_subscriptions WHERE worker_id = ? AND thread_id = ?",
                (worker_id, thread_id),
            )
            return cur.rowcount > 0

    def subscribers_of(self, thread_id: str) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT worker_id FROM thread_subscriptions WHERE thread_id = ?"
                " ORDER BY created_at",
                (thread_id,),
            ).fetchall()
        return [r[0] for r in rows]

    def threads_of(self, worker_id: str) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT thread_id FROM thread_subscriptions WHERE worker_id = ?"
                " ORDER BY created_at",
                (worker_id,),
            ).fetchall()
        return [r[0] for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


WorkerFn = Callable[[WorkerSession, str], Awaitable[str]]


class WorkerManager:
    """管理 Worker 会话生命周期与任务执行（进度/失败计数供 Watchdog 巡检）。"""

    def __init__(self, db_path: str) -> None:
        self.subscriptions = SubscriptionStore(db_path)
        self.workers: dict[str, WorkerSession] = {}

    def create(
        self, thread_id: str, conversation_id: str, principal: str = "owner"
    ) -> WorkerSession:
        worker = WorkerSession(
            id=new_id("worker"),
            thread_id=thread_id,
            conversation_id=conversation_id,
            principal=principal,
        )
        self.workers[worker.id] = worker
        if thread_id:
            self.subscriptions.subscribe(worker.id, thread_id)
        return worker

    def get(self, worker_id: str) -> WorkerSession | None:
        return self.workers.get(worker_id)

    def worker_for_thread(self, thread_id: str) -> WorkerSession | None:
        """Thread 直通：返回订阅该 Thread 的存活 Worker（无则 None，交 Router 决策）。"""
        for worker_id in self.subscriptions.subscribers_of(thread_id):
            worker = self.workers.get(worker_id)
            if worker is not None and worker.status != FAILED:
                return worker
        return None

    def handback(self, worker_id: str, thread_id: str) -> bool:
        """Worker 把 Thread 交回 Router（退订），后续事件重新经 Router 决策。"""
        return self.subscriptions.unsubscribe(worker_id, thread_id)

    async def run(self, worker: WorkerSession, text: str, fn: WorkerFn) -> str:
        """在 Worker 上下文内执行任务，维护状态/进度/失败计数。"""
        worker.status = RUNNING
        worker.touch()
        try:
            result = await fn(worker, text)
        except Exception as exc:
            worker.status = FAILED
            worker.failures += 1
            worker.last_error = str(exc)
            worker.touch()
            logger.warning("Worker %s 执行失败: %s", worker.id, exc)
            raise
        worker.status = DONE
        worker.tasks_done += 1
        worker.last_result = result
        worker.touch()
        return result

    def status(self) -> dict:
        return {
            "workers": [w.to_dict() for w in self.workers.values()],
            "subscriptions": {
                w.id: self.subscriptions.threads_of(w.id) for w in self.workers.values()
            },
        }

    def close(self) -> None:
        self.subscriptions.close()
