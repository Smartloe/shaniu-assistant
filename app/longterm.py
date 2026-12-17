"""长期记忆：SQLite facts 表存储用户事实（key/value），聊天时注入系统提示。"""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from app.tools import Tool


def _now() -> str:
    return datetime.now(UTC).isoformat()


class FactStore:
    """长期事实存储：记住用户偏好、称呼、重要事项等跨会话信息。"""

    def __init__(self, db_path: str) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def set(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO facts (key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                "updated_at = excluded.updated_at",
                (key.strip(), value.strip(), _now()),
            )
            self._conn.commit()

    def get(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM facts WHERE key = ?", (key.strip(),)
            ).fetchone()
        return row["value"] if row else None

    def all(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT key, value, updated_at FROM facts ORDER BY updated_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def search(self, query: str) -> list[dict]:
        like = f"%{query.strip()}%"
        with self._lock:
            rows = self._conn.execute(
                "SELECT key, value, updated_at FROM facts WHERE key LIKE ? OR value LIKE ? "
                "ORDER BY updated_at DESC",
                (like, like),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete(self, key: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM facts WHERE key = ?", (key.strip(),))
            self._conn.commit()
            return cur.rowcount > 0

    def prompt_block(self, limit: int = 30) -> str:
        """生成注入系统提示的事实段落；无事实时返回空字符串。"""
        facts = self.all()[:limit]
        if not facts:
            return ""
        lines = "\n".join(f"- {f['key']}：{f['value']}" for f in facts)
        return f"\n你长期记住的用户事实（自然运用，不要逐条复述）：\n{lines}\n"

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def make_longterm_tools(store: FactStore) -> list[Tool]:
    async def _remember_fact(args: dict) -> str:
        key = str(args.get("key", "")).strip()
        value = str(args.get("value", "")).strip()
        if not key or not value:
            return "请提供要记住的键和内容。"
        store.set(key, value)
        return f"已记住：{key} = {value}。"

    async def _recall_facts(args: dict) -> str:
        query = str(args.get("query", "")).strip()
        facts = store.search(query) if query else store.all()
        if not facts:
            return "长期记忆中没有相关事实。"
        return "已记住的事实：\n" + "\n".join(f"- {f['key']}：{f['value']}" for f in facts)

    return [
        Tool(
            name="remember_fact",
            description="把用户的重要事实（偏好、称呼、生日、习惯等）存入长期记忆，跨会话保留。",
            parameters={
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "事实的键，如：称呼、喜欢的食物、生日",
                    },
                    "value": {"type": "string", "description": "事实内容"},
                },
                "required": ["key", "value"],
            },
            func=_remember_fact,
        ),
        Tool(
            name="recall_facts",
            description="从长期记忆中查询已记住的用户事实，可按关键词过滤。",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string", "description": "可选的过滤关键词"}},
            },
            func=_recall_facts,
        ),
    ]
