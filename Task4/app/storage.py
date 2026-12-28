"""SQLite chỉ chứa kết quả và mã tham chiếu. Mỗi thao tác dùng một kết nối."""
import sqlite3
from hashlib import sha256
import json
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    message_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    spam INTEGER NOT NULL CHECK (spam IN (0,1)),
    offensive INTEGER NOT NULL CHECK (offensive IN (0,1)),
    spam_version TEXT NOT NULL,
    offensive_version TEXT NOT NULL,
    sample_id TEXT,
    source_ref TEXT,
    source_task TEXT CHECK (source_task IN ('spam','offensive')),
    source_digest TEXT
);
CREATE TABLE IF NOT EXISTS feedback (
    feedback_id TEXT PRIMARY KEY,
    message_id TEXT NOT NULL REFERENCES messages(message_id),
    task TEXT NOT NULL CHECK (task IN ('spam','offensive')),
    version TEXT NOT NULL,
    original INTEGER NOT NULL CHECK (original IN (0,1)),
    proposed INTEGER NOT NULL CHECK (proposed IN (0,1) AND proposed != original),
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','approved','rejected')),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    reviewed_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_suggestion
    ON feedback(message_id, task) WHERE status IN ('pending','approved');
"""
FEEDBACK = """SELECT f.*, m.sample_id FROM feedback f JOIN messages m USING(message_id)"""


def fingerprint(sample):
    # Chỉ đối chiếu nguồn đã duyệt, không băm tin nhập trực tiếp.
    fields = [sample[k] for k in ("sample_id", "source_ref", "task", "text")]
    return sha256(json.dumps(fields, ensure_ascii=False).encode()).hexdigest()


def as_record(row):
    result = dict(row)
    for key in ("spam", "offensive", "original", "proposed"):
        if key in result:
            result[key] = bool(result[key])
    return result


class Store:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "tv3.sqlite3"
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=8)
        db.row_factory = sqlite3.Row
        try:
            with db:
                db.execute("PRAGMA foreign_keys=ON")
                yield db
        finally:
            db.close()

    def save(self, result: dict, sample: dict | None = None):
        msg = {"message_id": str(uuid4()), **result}
        source = sample or {}
        with self.connection() as db:
            db.execute("""INSERT INTO messages
                (message_id,spam,offensive,spam_version,offensive_version,sample_id,source_ref,source_task,source_digest)
                VALUES (:message_id,:spam,:offensive,:spam_version,:offensive_version,
                        :sample_id,:source_ref,:source_task,:source_digest)""",
                dict(msg, sample_id=source.get("sample_id"), source_ref=source.get("source_ref"),
                     source_task=source.get("task"), source_digest=fingerprint(source) if sample else None))
        return msg

    def source_matches(self, message_id: str, sample: dict):
        with self.connection() as db:
            row = db.execute("SELECT source_digest FROM messages WHERE message_id=?", (message_id,)).fetchone()
        return row is not None and row["source_digest"] == fingerprint(sample)

    def stats(self):
        with self.connection() as db:
            return dict(db.execute("""SELECT count(*) AS total, coalesce(sum(spam),0) AS spam,
                coalesce(sum(offensive),0) AS offensive, coalesce(sum(spam*offensive),0) AS both
                FROM messages""").fetchone())

    def messages(self):
        with self.connection() as db:
            return [as_record(row) for row in db.execute("""SELECT message_id, created_at, spam,
                    offensive, spam_version, offensive_version, sample_id
                    FROM messages ORDER BY rowid DESC LIMIT 100""")]

    def suggest(self, message_id: str, task: str, proposed: bool):
        with self.connection() as db:
            row = db.execute("SELECT * FROM messages WHERE message_id=?", (message_id,)).fetchone()
            if row is None:
                raise KeyError
            if row[task] == proposed:
                raise ValueError
            fid = str(uuid4())
            db.execute("""INSERT INTO feedback
                    (feedback_id,message_id,task,version,original,proposed) VALUES (?,?,?,?,?,?)""",
                       (fid, message_id, task, row[task+"_version"], row[task], proposed))
            return as_record(db.execute(FEEDBACK+" WHERE feedback_id=?", (fid,)).fetchone())

    def feedback(self):
        with self.connection() as db:
            return [as_record(r) for r in db.execute(
                FEEDBACK + " ORDER BY (f.status='pending') DESC, f.rowid DESC")]

    def review(self, fid: str, decision: str):
        with self.connection() as db:
            changed = db.execute("""UPDATE feedback SET status=?,
                    reviewed_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')
                    WHERE feedback_id=? AND status='pending'""", (decision, fid)).rowcount
            row = db.execute(FEEDBACK+" WHERE feedback_id=?", (fid,)).fetchone()
            if row is None:
                raise KeyError
            if not changed:
                raise ValueError
            return as_record(row)

    def exportable(self, approved: dict):
        with self.connection() as db:
            rows = db.execute("""SELECT f.*,m.sample_id,m.source_ref,m.source_digest FROM feedback f
                JOIN messages m USING(message_id) WHERE f.status='approved'
                AND m.sample_id IS NOT NULL AND f.task=m.source_task ORDER BY f.rowid""")
            for row in rows:
                src = approved.get(row["sample_id"])
                if src and row["source_digest"] == fingerprint(src):
                    result = as_record(row)
                    del result["source_digest"]
                    yield result
