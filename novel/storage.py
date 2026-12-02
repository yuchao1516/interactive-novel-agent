"""SQLite snapshots with compare-and-swap for overlapping browser requests."""

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from .agent import Session


class Conflict(Exception):
    pass


class Storage:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS sessions (
                    owner TEXT PRIMARY KEY, revision INTEGER NOT NULL, snapshot TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS saves (
                    owner TEXT NOT NULL, slot INTEGER NOT NULL, snapshot TEXT NOT NULL,
                    PRIMARY KEY (owner, slot)
                );
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()

    def current(self, owner: str) -> tuple[int, Session | None]:
        with self.connect() as db:
            row = db.execute("SELECT revision, snapshot FROM sessions WHERE owner = ?", (owner,)).fetchone()
        return (row[0], Session.restore(json.loads(row[1]))) if row else (0, None)

    def commit(self, owner: str, expected: int, session: Session) -> int:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT revision FROM sessions WHERE owner = ?", (owner,)).fetchone()
            if (row[0] if row else 0) != expected:
                raise Conflict("进度已更新，请查看最新章节后再操作。")
            db.execute("INSERT OR REPLACE INTO sessions VALUES (?, ?, ?)",
                       (owner, expected + 1, json.dumps(asdict(session), ensure_ascii=False)))
        return expected + 1

    def save(self, owner: str, slot: int, expected: int) -> bool:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT revision, snapshot FROM sessions WHERE owner = ?", (owner,)).fetchone()
            if not row:
                return False
            if row[0] != expected:
                raise Conflict("进度已更新，请查看最新章节后再保存。")
            db.execute("INSERT OR REPLACE INTO saves VALUES (?, ?, ?)", (owner, slot, row[1]))
        return True

    def saved(self, owner: str, slot: int) -> Session | None:
        with self.connect() as db:
            row = db.execute("SELECT snapshot FROM saves WHERE owner = ? AND slot = ?", (owner, slot)).fetchone()
        return Session.restore(json.loads(row[0])) if row else None

    def slots(self, owner: str) -> list[dict]:
        with self.connect() as db:
            rows = db.execute("SELECT slot, snapshot FROM saves WHERE owner = ? ORDER BY slot", (owner,)).fetchall()
        return [{"slot": slot, "turn": data["turn"], "world_id": data["world_id"]}
                for slot, snapshot in rows for data in [json.loads(snapshot)]]
