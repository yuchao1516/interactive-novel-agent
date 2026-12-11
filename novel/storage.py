"""SQLite snapshots with compare-and-swap for overlapping browser requests."""

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from .agent import Session
from .relationship import STAGE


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
                CREATE TABLE IF NOT EXISTS timelines (
                    owner TEXT NOT NULL, id TEXT NOT NULL, family TEXT NOT NULL,
                    parent TEXT, label TEXT NOT NULL, fork_turn INTEGER,
                    snapshot TEXT NOT NULL, checkpoint TEXT,
                    PRIMARY KEY (owner, id)
                );
                CREATE INDEX IF NOT EXISTS timelines_family ON timelines (owner, family);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def current(self, owner: str) -> tuple[int, Session | None]:
        with self.connect() as db:
            row = db.execute("SELECT revision, snapshot FROM sessions WHERE owner = ?", (owner,)).fetchone()
        return (row[0], Session.restore(json.loads(row[1]))) if row else (0, None)

    def _checked_snapshot(self, db, owner: str, expected: int) -> str | None:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT revision, snapshot FROM sessions WHERE owner = ?", (owner,)).fetchone()
        if (row["revision"] if row else 0) != expected:
            raise Conflict("进度已更新，请查看最新章节后再操作。")
        return row["snapshot"] if row else None

    def _timeline(self, db, owner: str, timeline_id: str | None):
        return db.execute("SELECT * FROM timelines WHERE owner = ? AND id = ?", (owner, timeline_id)).fetchone()

    def _write_current(self, db, owner: str, revision: int, snapshot: str):
        db.execute("INSERT OR REPLACE INTO sessions VALUES (?, ?, ?)", (owner, revision, snapshot))

    def _new_timeline(self, db, owner: str, session: Session, parent, label: str) -> str:
        session.timeline_id = uuid4().hex
        snapshot = json.dumps(asdict(session), ensure_ascii=False)
        db.execute("INSERT INTO timelines VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
            owner, session.timeline_id, parent["family"] if parent else session.timeline_id,
            parent["id"] if parent else None, label, session.turn if parent else None, snapshot,
            parent["checkpoint"] if parent and session.facts[STAGE] != "unmade" else None,
        ))
        return snapshot

    def commit(self, owner: str, expected: int, session: Session, *, restored_slot: int | None = None) -> int:
        with self.connect() as db:
            self._checked_snapshot(db, owner, expected)
            story = STAGE in session.facts
            line = self._timeline(db, owner, session.timeline_id) if story else None
            snapshot = json.dumps(asdict(session), ensure_ascii=False)
            if story and (line is None or restored_slot is not None):
                label = f"存档 {restored_slot} · 回放" if restored_slot else "起始时间线"
                snapshot = self._new_timeline(db, owner, session, line, label)
            elif line is not None:
                last = session.history[-1] if session.history else {}
                checkpoint = snapshot if last.get("action") == "pact_make" and last.get("accepted") else None
                db.execute("UPDATE timelines SET snapshot = ?, checkpoint = COALESCE(checkpoint, ?) "
                           "WHERE owner = ? AND id = ?", (snapshot, checkpoint, owner, session.timeline_id))
            self._write_current(db, owner, expected + 1, snapshot)
        return expected + 1

    def fork(self, owner: str, expected: int, label: str, point: str) -> tuple[int, Session] | None:
        with self.connect() as db:
            snapshot = self._checked_snapshot(db, owner, expected)
            current = Session.restore(json.loads(snapshot)) if snapshot else None
            line = self._timeline(db, owner, current.timeline_id) if current else None
            if line is None:
                return None
            source = line["checkpoint"] if point == "pact" else snapshot
            if source is None:
                return None
            child = Session.restore(json.loads(source))
            snapshot = self._new_timeline(db, owner, child, line, label)
            self._write_current(db, owner, expected + 1, snapshot)
        return expected + 1, child

    def switch(self, owner: str, expected: int, timeline_id: str) -> tuple[int, Session] | None:
        with self.connect() as db:
            snapshot = self._checked_snapshot(db, owner, expected)
            current = Session.restore(json.loads(snapshot)) if snapshot else None
            active = self._timeline(db, owner, current.timeline_id) if current else None
            target = self._timeline(db, owner, timeline_id)
            if active is None or target is None or active["family"] != target["family"]:
                return None
            self._write_current(db, owner, expected + 1, target["snapshot"])
        return expected + 1, Session.restore(json.loads(target["snapshot"]))

    def timelines(self, owner: str, timeline_id: str) -> tuple[list[dict], int | None]:
        with self.connect() as db:
            active = self._timeline(db, owner, timeline_id)
            rows = db.execute(
                """SELECT id, parent, label, fork_turn,
                          json_extract(snapshot, '$.turn') AS turn,
                          json_extract(snapshot, '$.facts."relationship:pact"') AS stage,
                          json_extract(snapshot, '$.facts."task:main"') AS main_task
                   FROM timelines WHERE owner = ? AND family = ? ORDER BY rowid""",
                (owner, active["family"]),
            ).fetchall()
        checkpoint_turn = json.loads(active["checkpoint"])["turn"] if active["checkpoint"] else None
        return [dict(row) for row in rows], checkpoint_turn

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
