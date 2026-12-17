"""长期记忆：SQLite facts 表存储用户事实（key/value），聊天时注入系统提示。

事实按主体（principal）隔离：每条事实归属一个已认证主体，注入与查询
只作用于该主体自己的事实，避免多渠道多发送者之间串扰泄露。
主体约定：
- ``owner``：主人本人（Web/API/语音等已认证入口，以及 OWNER_IDS 命中的渠道发送者）；
- ``{channel}:{sender_id}``：渠道里的其他发送者，各记各的。
旧版全局 facts 表会自动迁移，历史事实归到 ``owner``。
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from app.tools import Tool

OWNER_PRINCIPAL = "owner"


def _now() -> str:
    return datetime.now(UTC).isoformat()


class FactStore:
    """长期事实存储：记住用户偏好、称呼、重要事项等跨会话信息（按主体隔离）。"""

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
                    principal TEXT NOT NULL DEFAULT 'owner',
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (principal, key)
                )
                """
            )
            self._migrate_legacy_schema()
            self._conn.commit()

    def _migrate_legacy_schema(self) -> None:
        """旧版 facts 表没有 principal 列（全局共享）：重建表，历史事实归 owner。"""
        columns = {row[1] for row in self._conn.execute("PRAGMA table_info(facts)")}
        if "principal" in columns:
            return
        self._conn.executescript(
            """
            CREATE TABLE facts_scoped (
                principal TEXT NOT NULL DEFAULT 'owner',
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (principal, key)
            );
            INSERT INTO facts_scoped (principal, key, value, updated_at)
                SELECT 'owner', key, value, updated_at FROM facts;
            DROP TABLE facts;
            ALTER TABLE facts_scoped RENAME TO facts;
            """
        )

    def set(self, key: str, value: str, principal: str = OWNER_PRINCIPAL) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO facts (principal, key, value, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(principal, key) DO UPDATE SET value = excluded.value, "
                "updated_at = excluded.updated_at",
                (principal, key.strip(), value.strip(), _now()),
            )
            self._conn.commit()

    def get(self, key: str, principal: str = OWNER_PRINCIPAL) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM facts WHERE principal = ? AND key = ?",
                (principal, key.strip()),
            ).fetchone()
        return row["value"] if row else None

    def all(self, principal: str = OWNER_PRINCIPAL) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT key, value, updated_at FROM facts WHERE principal = ? "
                "ORDER BY updated_at DESC",
                (principal,),
            ).fetchall()
        return [dict(r) for r in rows]

    def search(self, query: str, principal: str = OWNER_PRINCIPAL) -> list[dict]:
        like = f"%{query.strip()}%"
        with self._lock:
            rows = self._conn.execute(
                "SELECT key, value, updated_at FROM facts WHERE principal = ? "
                "AND (key LIKE ? OR value LIKE ?) ORDER BY updated_at DESC",
                (principal, like, like),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete(self, key: str, principal: str = OWNER_PRINCIPAL) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM facts WHERE principal = ? AND key = ?",
                (principal, key.strip()),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def prompt_block(self, principal: str = OWNER_PRINCIPAL, limit: int = 30) -> str:
        """生成注入系统提示的事实段落（仅该主体自己的事实）；无事实时返回空字符串。"""
        facts = self.all(principal)[:limit]
        if not facts:
            return ""
        lines = "\n".join(f"- {f['key']}：{f['value']}" for f in facts)
        return f"\n你长期记住的用户事实（自然运用，不要逐条复述）：\n{lines}\n"

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _principal_of(args: dict) -> str:
    ctx = args.get("_context") or {}
    return str(ctx.get("principal") or OWNER_PRINCIPAL)


def make_longterm_tools(store: FactStore) -> list[Tool]:
    async def _remember_fact(args: dict) -> str:
        key = str(args.get("key", "")).strip()
        value = str(args.get("value", "")).strip()
        if not key or not value:
            return "请提供要记住的键和内容。"
        store.set(key, value, principal=_principal_of(args))
        return f"已记住：{key} = {value}。"

    async def _recall_facts(args: dict) -> str:
        ctx = args.get("_context") or {}
        if ctx.get("facts_recall_allowed") is False:
            # 群聊回复对全群可见：禁止查询长期事实，防止私聊里记的事实被说到群里
            return "群聊中不查询长期记忆，以免泄露个人信息；私聊里可以问我。"
        query = str(args.get("query", "")).strip()
        principal = _principal_of(args)
        facts = store.search(query, principal) if query else store.all(principal)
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
