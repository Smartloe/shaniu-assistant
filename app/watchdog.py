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
    # 去重判别键：同一 (kind, target) 下区分相互独立的问题（如多个
    # infra 问题同为 kind=infra/target=system）。为空时只按
    # (kind, target) 去重（stale_worker/repeated_failure 的既有口径）。
    dedupe_key: str = ""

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
    若每轮都插入新行，SQLite 会无界增长。故同一 (kind, target, dedupe_key)
    在去重窗口内只刷新已有行的 detail/created_at，不新增行；窗口外再次
    出现视为新事件插入。dedupe_key 区分同 (kind, target) 下相互独立的
    问题（如多个 infra 问题），避免互相覆盖（Codex PR #4 P2）。同时保留
    行数封顶，超限按刷新时间（created_at）修剪最旧记录，持续刷新的
    活跃 finding 不会被当作最旧行误删（Codex PR #4 P2）。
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
                    created_at REAL NOT NULL,
                    dedupe_key TEXT NOT NULL DEFAULT ''
                )
                """
            )
            # 旧库迁移：补 dedupe_key 列（存量行默认 ''，口径不变）
            columns = {
                row[1]
                for row in self._conn.execute("PRAGMA table_info(watchdog_findings)")
            }
            if "dedupe_key" not in columns:
                self._conn.execute(
                    "ALTER TABLE watchdog_findings"
                    " ADD COLUMN dedupe_key TEXT NOT NULL DEFAULT ''"
                )
            # 升级遗留的超上限存量（如封顶前旧库）初始化即修剪，
            # 不能等新行插入才收敛（Codex PR #4 P2）
            self._prune_locked()

    def _prune_locked(self) -> None:
        """按刷新时间只保留最近 max_findings 条（调用方须持锁）。

        持续去重刷新的活跃行 created_at 最新，不会被误删。
        """
        self._conn.execute(
            "DELETE FROM watchdog_findings WHERE id NOT IN"
            " (SELECT id FROM watchdog_findings"
            "  ORDER BY created_at DESC, id DESC LIMIT ?)",
            (self.max_findings,),
        )

    def add(self, finding: Finding) -> bool:
        """写入 finding；同 (kind, target, dedupe_key) 在去重窗口内则刷新已有行。

        返回 True 表示新增行，False 表示去重刷新（未新增）。
        """
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT id, created_at FROM watchdog_findings"
                " WHERE kind = ? AND target = ? AND dedupe_key = ?"
                " ORDER BY created_at DESC, id DESC LIMIT 1",
                (finding.kind, finding.target, finding.dedupe_key),
            ).fetchone()
            if (
                row is not None
                and finding.created_at - row[1] <= self.dedupe_window_seconds
            ):
                # 刷新时间只前进不后退，避免乱序到达把活跃行打回旧位置
                self._conn.execute(
                    "UPDATE watchdog_findings SET detail = ?,"
                    " created_at = MAX(created_at, ?) WHERE id = ?",
                    (finding.detail, finding.created_at, row[0]),
                )
                # 去重路径同样修剪：旧库超上限时若只刷新不修剪，
                # 持续刷新会让总量永远停在上限之上（Codex PR #4 P2）
                self._prune_locked()
                return False
            self._conn.execute(
                "INSERT INTO watchdog_findings"
                " (kind, target, detail, created_at, dedupe_key)"
                " VALUES (?, ?, ?, ?, ?)",
                (
                    finding.kind,
                    finding.target,
                    finding.detail,
                    finding.created_at,
                    finding.dedupe_key,
                ),
            )
            # 历史封顶：修剪最旧记录
            self._prune_locked()
            return True

    def recent(self, limit: int = 20) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT kind, target, detail, created_at FROM watchdog_findings"
                " ORDER BY created_at DESC, id DESC LIMIT ?",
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
                    # 多个 infra 问题同为 kind=infra/target=system，须以问题
                    # 本身作 dedupe_key 区分，否则互相覆盖只剩最后一个
                    findings.append(
                        Finding(
                            kind="infra",
                            target="system",
                            detail=problem,
                            created_at=now,
                            dedupe_key=problem,
                        )
                    )
            except Exception as exc:
                findings.append(
                    Finding(
                        kind="infra",
                        target="system",
                        detail=f"基础设施检查异常：{exc}",
                        created_at=now,
                        dedupe_key=f"infra_check_error:{type(exc).__name__}",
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
