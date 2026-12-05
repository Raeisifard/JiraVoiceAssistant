import sqlite3
from contextlib import contextmanager
import uuid
from datetime import datetime, timezone
from pathlib import Path


BASE = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE / "data" / "conversations.sqlite3"
SCHEMA_VERSION = 1
VALID_ROLES = {"user", "assistant"}


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class ConversationStore:
    """Small SQLite repository; each operation owns its connection."""

    def __init__(self, db_path=None):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(str(self.db_path), timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 10000")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self):
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"Database schema version {version} is newer than supported "
                    f"version {SCHEMA_VERSION}."
                )
            if version < 1:
                connection.executescript(
                    """
                    CREATE TABLE conversations (
                        id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        ended_at TEXT
                    );

                    CREATE TABLE messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        conversation_id TEXT NOT NULL,
                        role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                        content TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        audio_path TEXT,
                        FOREIGN KEY(conversation_id)
                            REFERENCES conversations(id) ON DELETE CASCADE
                    );

                    CREATE INDEX idx_messages_conversation_created
                        ON messages(conversation_id, created_at, id);

                    CREATE TABLE settings (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    """
                )
                connection.execute("PRAGMA user_version = 1")

    def create_conversation(self, title="گفتگوی جدید"):
        conversation_id = str(uuid.uuid4())
        now = _utc_now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO conversations(id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (conversation_id, title, now, now),
            )
        return conversation_id

    def add_message(self, conversation_id, role, content, audio_path=None):
        if role not in VALID_ROLES:
            raise ValueError(f"Unsupported message role: {role}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message content must not be empty.")

        now = _utc_now()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO messages(
                    conversation_id, role, content, created_at, audio_path
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (conversation_id, role, content, now, audio_path),
            )
            if role == "user":
                row = connection.execute(
                    "SELECT title FROM conversations WHERE id = ?",
                    (conversation_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(f"Conversation not found: {conversation_id}")
                title = row["title"]
                if title == "گفتگوی جدید":
                    compact = " ".join(content.split())
                    title = compact[:57] + ("…" if len(compact) > 57 else "")
                connection.execute(
                    """
                    UPDATE conversations
                    SET title = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (title, now, conversation_id),
                )
            else:
                connection.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (now, conversation_id),
                )
            return cursor.lastrowid

    def list_conversations(self, limit=200):
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT c.id, c.title, c.created_at, c.updated_at, c.ended_at,
                       COUNT(m.id) AS message_count
                FROM conversations AS c
                LEFT JOIN messages AS m ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(self, conversation_id):
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT c.id, c.title, c.created_at, c.updated_at, c.ended_at,
                       COUNT(m.id) AS message_count
                FROM conversations AS c
                LEFT JOIN messages AS m ON m.conversation_id = c.id
                WHERE c.id = ?
                GROUP BY c.id
                """,
                (conversation_id,),
            ).fetchone()
        return dict(row) if row else None

    def search_conversations(self, query, limit=200):
        query = str(query or "").strip()
        if not query:
            return self.list_conversations(limit=limit)
        escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{escaped}%"
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT c.id, c.title, c.created_at, c.updated_at, c.ended_at,
                       COUNT(m.id) AS message_count
                FROM conversations AS c
                LEFT JOIN messages AS m ON m.conversation_id = c.id
                WHERE c.title LIKE ? ESCAPE '\'
                   OR EXISTS (
                       SELECT 1 FROM messages AS matching
                       WHERE matching.conversation_id = c.id
                         AND matching.content LIKE ? ESCAPE '\'
                   )
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (pattern, pattern, max(1, int(limit))),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_conversation(self, conversation_id):
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM conversations WHERE id = ?", (conversation_id,)
            )
        return cursor.rowcount > 0

    def get_messages(self, conversation_id):
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, conversation_id, role, content, created_at, audio_path
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id ASC
                """,
                (conversation_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_recent_context(self, conversation_id, limit=20):
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT role, content
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (conversation_id, max(1, int(limit))),
            ).fetchall()
        return [
            {"role": row["role"], "content": row["content"]}
            for row in reversed(rows)
        ]

    def end_conversation(self, conversation_id):
        if not conversation_id:
            return
        now = _utc_now()
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE conversations
                SET ended_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (now, now, conversation_id),
            )

    def get_setting(self, key, default=None):
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value FROM settings WHERE key = ?", (key,)
            ).fetchone()
        return row["value"] if row else default

    def set_setting(self, key, value):
        now = _utc_now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO settings(key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (str(key), str(value), now),
            )
