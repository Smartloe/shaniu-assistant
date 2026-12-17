"""定时任务与提醒：SQLite jobs 表 + asyncio 后台轮询。

支持一次性提醒与每日重复；到期时通过回调把提醒写入会话，并记录到 events 表供 /reminders/due 查询。
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from app.tools import Tool

logger = logging.getLogger(__name__)
TZ = ZoneInfo("Asia/Shanghai")


def now_local() -> datetime:
    return datetime.now(TZ)


class JobStore:
    def __init__(self, db_path: str) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    next_run TEXT NOT NULL,
                    repeat TEXT NOT NULL DEFAULT 'none',
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reminder_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id INTEGER NOT NULL,
                    conversation_id TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    fired_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def add(self, conversation_id: str, text: str, next_run: datetime, repeat: str = "none") -> int:
        if repeat not in ("none", "daily"):
            raise ValueError("repeat 只能是 none 或 daily")
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO jobs (conversation_id, text, next_run, repeat, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (conversation_id, text, next_run.isoformat(), repeat, now_local().isoformat()),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list(self, conversation_id: str | None = None, active_only: bool = True) -> list[dict]:
        sql = "SELECT * FROM jobs"
        conds, params = [], []
        if active_only:
            conds.append("active = 1")
        if conversation_id is not None:
            conds.append("conversation_id = ?")
            params.append(conversation_id)
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        sql += " ORDER BY next_run"
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def cancel(self, job_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE jobs SET active = 0 WHERE id = ? AND active = 1", (job_id,)
            )
            self._conn.commit()
            return cur.rowcount > 0

    def due_jobs(self, now: datetime) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs WHERE active = 1 AND next_run <= ? ORDER BY next_run",
                (now.isoformat(),),
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_fired(self, job: dict, now: datetime) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO reminder_events (job_id, conversation_id, text, fired_at) "
                "VALUES (?, ?, ?, ?)",
                (job["id"], job["conversation_id"], job["text"], now.isoformat()),
            )
            if job["repeat"] == "daily":
                nxt = datetime.fromisoformat(job["next_run"])
                while nxt <= now:
                    nxt += timedelta(days=1)
                self._conn.execute(
                    "UPDATE jobs SET next_run = ? WHERE id = ?", (nxt.isoformat(), job["id"])
                )
            else:
                self._conn.execute("UPDATE jobs SET active = 0 WHERE id = ?", (job["id"],))
            self._conn.commit()

    def events(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM reminder_events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class Scheduler:
    """后台轮询调度器。on_fire(job) 回调负责把提醒投递到会话。"""

    def __init__(
        self,
        store: JobStore,
        on_fire: Callable[[dict], None] | None = None,
        poll_seconds: float = 20.0,
    ) -> None:
        self.store = store
        self.on_fire = on_fire
        self.poll_seconds = poll_seconds
        self._task: asyncio.Task | None = None

    async def tick(self, now: datetime | None = None) -> list[dict]:
        """执行一轮到期检查（测试可直接调用）。"""
        now = now or now_local()
        fired = []
        for job in self.store.due_jobs(now):
            try:
                if self.on_fire is not None:
                    self.on_fire(job)
            except Exception as exc:
                logger.warning("提醒投递失败 job=%s: %s", job["id"], exc)
            self.store.mark_fired(job, now)
            fired.append(job)
        return fired

    async def _loop(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception as exc:
                logger.warning("调度轮询异常: %s", exc)
            await asyncio.sleep(self.poll_seconds)

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None


def compute_next_run(
    *,
    delay_minutes: float | None = None,
    at_time: str | None = None,
    run_at: str | None = None,
    now: datetime | None = None,
) -> datetime:
    """根据 delay_minutes / at_time(HH:MM) / run_at(ISO) 计算下一次触发时间。"""
    now = now or now_local()
    if run_at:
        dt = datetime.fromisoformat(run_at)
        return dt if dt.tzinfo else dt.replace(tzinfo=TZ)
    if at_time:
        hh, mm = (int(x) for x in at_time.split(":")[:2])
        dt = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        return dt if dt > now else dt + timedelta(days=1)
    minutes = float(delay_minutes) if delay_minutes is not None else 10.0
    return now + timedelta(minutes=minutes)


def make_scheduler_tools(scheduler: Scheduler) -> list[Tool]:
    async def _set_reminder(args: dict) -> str:
        text = str(args.get("text", "")).strip()
        if not text:
            return "请提供提醒内容。"
        ctx = args.get("_context") or {}
        conv_id = str(ctx.get("conversation_id") or "default")
        try:
            next_run = compute_next_run(
                delay_minutes=args.get("delay_minutes"),
                at_time=args.get("at_time"),
                run_at=args.get("run_at"),
            )
        except (ValueError, TypeError) as exc:
            return f"提醒时间无法解析：{exc}"
        repeat = "daily" if str(args.get("repeat", "none")) == "daily" else "none"
        job_id = scheduler.store.add(conv_id, text, next_run, repeat)
        repeat_text = "（每日重复）" if repeat == "daily" else ""
        when = f"{next_run:%Y年%m月%d日 %H:%M}"
        return f"提醒已设置（#{job_id}）：{when} 提醒你「{text}」{repeat_text}。"

    async def _list_reminders(args: dict) -> str:
        ctx = args.get("_context") or {}
        conv_id = str(ctx.get("conversation_id") or "") or None
        jobs = scheduler.store.list(conversation_id=conv_id)
        if not jobs:
            return "当前没有待办提醒。"
        lines = []
        for j in jobs:
            nxt = datetime.fromisoformat(j["next_run"])
            repeat_text = "，每日重复" if j["repeat"] == "daily" else ""
            lines.append(f"- #{j['id']} {nxt:%m月%d日 %H:%M}「{j['text']}」{repeat_text}")
        return "待办提醒：\n" + "\n".join(lines)

    return [
        Tool(
            name="set_reminder",
            description=(
                "设置提醒：可用 delay_minutes（几分钟后）或 at_time（HH:MM）"
                "指定时间，可选每日重复。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "提醒内容"},
                    "delay_minutes": {"type": "number", "description": "多少分钟后提醒"},
                    "at_time": {"type": "string", "description": "提醒时刻 HH:MM（24 小时制）"},
                    "repeat": {
                        "type": "string",
                        "enum": ["none", "daily"],
                        "description": "是否每日重复",
                    },
                },
                "required": ["text"],
            },
            func=_set_reminder,
        ),
        Tool(
            name="list_reminders",
            description="列出当前会话的待办提醒。",
            parameters={"type": "object", "properties": {}},
            func=_list_reminders,
        ),
    ]
