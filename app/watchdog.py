"""Watchdog（Super-agent v3）：独立巡检，监控「进展」而非仅存活。

与 scheduler 解耦的外部控制回路：定时检查 Worker 是否长时间无状态变化
（卡死/无效循环）、是否重复失败，并做基础设施健康检查（数据库可达、
模型服务商可用）。巡检发现写入 SQLite，可经 /watchdog/status 查询。
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.worker import RUNNING, WorkerManager

logger = logging.getLogger(__name__)


@dataclass
class Finding:
    kind: str  # stale_worker / repeated_failure / infra
    target: str
    detail: str
    created_at: float

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "target": self.target,
            "detail": self.detail,
            "created_at": self.created_at,
        }


class WatchdogStore:
    """findings 落库：同类持续问题去重刷新，历史总量有界（Codex PR #3 P2）。

    周期巡检对同一持续问题（如 Worker 长时间卡死）每轮都会产生 finding；
    若每轮都插入新行，SQLite 会无界增长。故同一 (kind, target) 在去重
    窗口内只刷新已有行的 detail/created_at，不新增行；窗口外再次出现
    视为新事件插入。同时保留行数封顶，超限修剪最旧记录。
    """

    def __init__(
        self,
        db_path: str,
        *,
        max_findings: int = 500,
        dedupe_window_seconds: float = 3600.0,
    ) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.max_findings = max(1, max_findings)
        self.dedupe_window_seconds = max(0.0, dedupe_window_seconds)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS watchdog_findings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    target TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    def add(self, finding: Finding) -> bool:
        """写入 finding；同 (kind, target) 在去重窗口内则刷新已有行。

        返回 True 表示新增行，False 表示去重刷新（未新增）。
        """
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT id, created_at FROM watchdog_findings"
                " WHERE kind = ? AND target = ? ORDER BY id DESC LIMIT 1",
                (finding.kind, finding.target),
            ).fetchone()
            if (
                row is not None
                and finding.created_at - row[1] <= self.dedupe_window_seconds
            ):
                self._conn.execute(
                    "UPDATE watchdog_findings SET detail = ?, created_at = ?"
                    " WHERE id = ?",
                    (finding.detail, finding.created_at, row[0]),
                )
                return False
            self._conn.execute(
                "INSERT INTO watchdog_findings (kind, target, detail, created_at)"
                " VALUES (?, ?, ?, ?)",
                (finding.kind, finding.target, finding.detail, finding.created_at),
            )
            # 历史封顶：只保留最近 max_findings 条，修剪最旧记录
            self._conn.execute(
                "DELETE FROM watchdog_findings WHERE id NOT IN"
                " (SELECT id FROM watchdog_findings ORDER BY id DESC LIMIT ?)",
                (self.max_findings,),
            )
            return True

    def recent(self, limit: int = 20) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT kind, target, detail, created_at FROM watchdog_findings"
                " ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [{"kind": r[0], "target": r[1], "detail": r[2], "created_at": r[3]} for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class Watchdog:
    def __init__(
        self,
        db_path: str,
        workers: WorkerManager,
        *,
        stale_seconds: float = 600.0,
        max_failures: int = 3,
        interval_seconds: float = 60.0,
        infra_check: Callable[[], list[str]] | None = None,
        max_findings: int = 500,
        dedupe_window_seconds: float = 3600.0,
    ) -> None:
        self.store = WatchdogStore(
            db_path,
            max_findings=max_findings,
            dedupe_window_seconds=dedupe_window_seconds,
        )
        self.workers = workers
        self.stale_seconds = stale_seconds
        self.max_failures = max_failures
        self.interval_seconds = interval_seconds
        self.infra_check = infra_check
        self.last_check_at: float | None = None
        self._task: asyncio.Task | None = None
        self._running = False

    def check_once(self, now: float | None = None) -> list[Finding]:
        """单次巡检：卡死 Worker、重复失败、基础设施异常。发现即落库。"""
        now = now if now is not None else time.time()
        self.last_check_at = now
        findings: list[Finding] = []
        for worker in self.workers.workers.values():
            idle = now - worker.last_progress_at
            if worker.status == RUNNING and idle > self.stale_seconds:
                findings.append(
                    Finding(
                        kind="stale_worker",
                        target=worker.id,
                        detail=f"Worker 运行中但 {idle:.0f}s 无进展"
                        f"（阈值 {self.stale_seconds:.0f}s），"
                        f"thread={worker.thread_id}",
                        created_at=now,
                    )
                )
            # 只按配置阈值告警：未达 max_failures 的单次失败不报
            # repeated_failure，否则阈值形同虚设（Codex PR #3 P2）。
            # max_failures<=1 时首次失败即达阈值，仍会告警。
            if worker.failures >= max(1, self.max_failures):
                findings.append(
                    Finding(
                        kind="repeated_failure",
                        target=worker.id,
                        detail=f"Worker 已失败 {worker.failures} 次"
                        f"（阈值 {self.max_failures}），最近错误：{worker.last_error}",
                        created_at=now,
                    )
                )
        if self.infra_check is not None:
            try:
                for problem in self.infra_check():
                    findings.append(
                        Finding(kind="infra", target="system", detail=problem, created_at=now)
                    )
            except Exception as exc:
                findings.append(
                    Finding(
                        kind="infra",
                        target="system",
                        detail=f"基础设施检查异常：{exc}",
                        created_at=now,
                    )
                )
        for finding in findings:
            # 去重刷新（持续问题）不重复刷警告日志，只报新事件
            if self.store.add(finding):
                logger.warning(
                    "Watchdog 发现 %s %s: %s", finding.kind, finding.target, finding.detail
                )
        return findings

    async def _loop(self) -> None:
        while self._running:
            try:
                self.check_once()
            except Exception as exc:
                logger.warning("Watchdog 巡检失败: %s", exc)
            await asyncio.sleep(self.interval_seconds)

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._running = True
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def status(self, *, include_sensitive: bool = True) -> dict:
        """状态快照。未认证（include_sensitive=False）时 findings 只给计数，
        不返回含会话/任务细节的发现记录（Codex PR #3 P2）。"""
        findings = self.store.recent(20)
        base = {
            "last_check_at": self.last_check_at,
            "stale_seconds": self.stale_seconds,
            "max_failures": self.max_failures,
            "findings_count": len(findings),
        }
        if include_sensitive:
            base["findings"] = findings
        return base

    def close(self) -> None:
        self.store.close()
