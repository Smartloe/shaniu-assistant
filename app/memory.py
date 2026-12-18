"""对话记忆：SQLite 持久化，服务重启不丢失；按字符数截断上下文。"""

from __future__ import annotations

import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path


def _now() -> str:
    return datetime.now(UTC).isoformat()


class ConversationStore:
    def __init__(self, db_path: str) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id);
                """
            )
            self._conn.commit()

    def create_conversation(self, title: str = "") -> str:
        conv_id = uuid.uuid4().hex
        with self._lock:
            self._conn.execute(
                "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (conv_id, title, _now(), _now()),
            )
            self._conn.commit()
        return conv_id

    def ensure_conversation(self, conv_id: str) -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM conversations WHERE id = ?", (conv_id,)
            ).fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO conversations (id, title, created_at, updated_at) "
                    "VALUES (?, '', ?, ?)",
                    (conv_id, _now(), _now()),
                )
                self._conn.commit()
        return conv_id

    def append(self, conv_id: str, role: str, content: str) -> None:
        self.ensure_conversation(conv_id)
        with self._lock:
            self._conn.execute(
                "INSERT INTO messages (conversation_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?)",
                (conv_id, role, content, _now()),
            )
            self._conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?", (_now(), conv_id)
            )
            self._conn.commit()

    def append_if_exists(self, conv_id: str, role: str, content: str) -> bool:
        """仅当会话仍存在时追加；已删除则返回 False 且不重建会话。

        检查与写入在同一把锁内完成，避免与 delete_conversation 竞态时
        把已删会话复活（Codex PR #3 P2：异步结果晚到已删会话）。
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM conversations WHERE id = ?", (conv_id,)
            ).fetchone()
            if row is None:
                return False
            self._conn.execute(
                "INSERT INTO messages (conversation_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?)",
                (conv_id, role, content, _now()),
            )
            self._conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?", (_now(), conv_id)
            )
            self._conn.commit()
            return True

    def history(self, conv_id: str, max_chars: int = 12000) -> list[dict]:
        """取最近的对话历史，总字符数不超过 max_chars（从最新往前保留）。"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id DESC",
                (conv_id,),
            ).fetchall()
        kept: list[dict] = []
        total = 0
        for row in rows:
            total += len(row["content"])
            if total > max_chars and kept:
                break
            kept.append({"role": row["role"], "content": row["content"]})
        kept.reverse()
        return kept

    def list_conversations(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.id, c.title, c.created_at, c.updated_at, COUNT(m.id) AS message_count
                FROM conversations c LEFT JOIN messages m ON m.conversation_id = c.id
                GROUP BY c.id ORDER BY c.updated_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_conversation(self, conv_id: str) -> bool:
        with self._lock:
            self._conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conv_id,))
            cur = self._conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()
