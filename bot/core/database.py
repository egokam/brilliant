from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path


class NotificationStore:
    """Small SQLite store used to suppress duplicate report delivery."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = asyncio.Lock()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=15)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=15000")
        return connection

    async def initialize(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._initialize)

    def _initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS notifications (
                    report_key TEXT PRIMARY KEY,
                    state TEXT NOT NULL CHECK(state IN ('pending', 'sent')),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            connection.commit()

    async def reserve(self, report_key: str) -> bool:
        async with self._lock:
            return await asyncio.to_thread(self._reserve, report_key)

    def _reserve(self, report_key: str) -> bool:
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                "INSERT OR IGNORE INTO notifications(report_key, state) VALUES (?, 'pending')",
                (report_key,),
            )
            connection.commit()
            return cursor.rowcount == 1

    async def mark_sent(self, report_key: str) -> None:
        async with self._lock:
            await asyncio.to_thread(self._set_state, report_key, "sent")

    async def release(self, report_key: str) -> None:
        async with self._lock:
            await asyncio.to_thread(self._delete, report_key)

    def _set_state(self, report_key: str, state: str) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                "UPDATE notifications SET state = ? WHERE report_key = ?",
                (state, report_key),
            )
            connection.commit()

    def _delete(self, report_key: str) -> None:
        with closing(self._connect()) as connection:
            connection.execute("DELETE FROM notifications WHERE report_key = ?", (report_key,))
            connection.commit()
