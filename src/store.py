"""
store.py — SQLite memory layer for the AI Production Manager.

Everything the user tells the agent is saved here:

  sessions      one row per conversation (auto-created from the client's session id)
  messages      every input + every agent reply, timestamped
  facts         durable profile the agent learns ("my name is …", "remember …")
  safety_state  tonight's safety gates — survive restarts
  meta          counters / key-value

Parameterised queries throughout; short-lived connections per call, which is
plenty for an on-set tool and keeps concurrent toggles safe.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from datetime import datetime, timezone

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "memory.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  id          TEXT PRIMARY KEY,
  created_at  TEXT NOT NULL,
  last_at     TEXT NOT NULL,
  title       TEXT
);
CREATE TABLE IF NOT EXISTS messages (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  role        TEXT NOT NULL CHECK (role IN ('user','assistant','note')),
  content     TEXT NOT NULL,
  tools       TEXT,                     -- JSON array of tool names
  created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS facts (
  key         TEXT PRIMARY KEY,
  value       TEXT NOT NULL,
  source      TEXT NOT NULL DEFAULT 'user',
  created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS safety_state (
  id          TEXT PRIMARY KEY,
  done        INTEGER NOT NULL,
  updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
  key         TEXT PRIMARY KEY,
  value       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS budget_entries (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  dept        TEXT NOT NULL,
  type        TEXT NOT NULL CHECK (type IN ('actual','adjustment')),
  amount      INTEGER NOT NULL,          -- INR, signed
  note        TEXT,
  created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS callsheet_notes (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  day         INTEGER NOT NULL,
  text        TEXT NOT NULL,
  created_at  TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _conn() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init() -> None:
    with _conn() as c:
        c.executescript(SCHEMA)


def new_session_id() -> str:
    return uuid.uuid4().hex[:16]


def ensure_session(session_id: str, title_hint: str | None = None) -> str:
    sid = session_id or new_session_id()
    now = _now()
    with _conn() as c:
        row = c.execute("SELECT id, title FROM sessions WHERE id = ?", (sid,)).fetchone()
        if row:
            c.execute("UPDATE sessions SET last_at = ? WHERE id = ?", (now, sid))
        else:
            title = (title_hint or "New conversation").strip()[:80]
            c.execute(
                "INSERT INTO sessions (id, created_at, last_at, title) VALUES (?,?,?,?)",
                (sid, now, now, title),
            )
    return sid


def add_message(session_id: str, role: str, content: str, tools: list[str] | None = None) -> None:
    now = _now()
    with _conn() as c:
        c.execute(
            "INSERT INTO messages (session_id, role, content, tools, created_at) VALUES (?,?,?,?,?)",
            (session_id, role, content, json.dumps(tools or []), now),
        )
        c.execute("UPDATE sessions SET last_at = ? WHERE id = ?", (now, session_id))
        # backfill session title from the first user message
        if role == "user":
            row = c.execute("SELECT title FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if row and (not row["title"] or row["title"] == "New conversation"):
                c.execute("UPDATE sessions SET title = ? WHERE id = ?", (content.strip()[:80], session_id))


def get_history(session_id: str, limit: int = 60) -> list[dict]:
    with _conn() as c:
        rows = c.execute(
            "SELECT role, content, tools, created_at FROM messages WHERE session_id = ? ORDER BY id ASC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [
        {
            "role": r["role"],
            "content": r["content"],
            "tools": json.loads(r["tools"] or "[]"),
            "createdAt": r["created_at"],
        }
        for r in rows
    ]


def list_sessions(limit: int = 50) -> list[dict]:
    with _conn() as c:
        rows = c.execute(
            """SELECT s.id, s.created_at, s.last_at, s.title,
                      (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id AND m.role='user') AS inputs,
                      (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS total
               FROM sessions s ORDER BY s.last_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [
        {
            "id": r["id"],
            "createdAt": r["created_at"],
            "lastAt": r["last_at"],
            "title": r["title"] or "Untitled",
            "inputs": r["inputs"],
            "messages": r["total"],
        }
        for r in rows
    ]


def delete_session(session_id: str) -> bool:
    with _conn() as c:
        cur = c.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        return cur.rowcount > 0


def clear_all_history() -> int:
    with _conn() as c:
        n = c.execute("SELECT COUNT(*) AS n FROM messages").fetchone()["n"]
        c.execute("DELETE FROM messages")
        c.execute("DELETE FROM sessions")
    return n


def total_inputs() -> int:
    with _conn() as c:
        return c.execute("SELECT COUNT(*) AS n FROM messages WHERE role = 'user'").fetchone()["n"]


# ── facts (durable profile) ──────────────────────────────────────────────

def set_fact(key: str, value: str, source: str = "user") -> None:
    with _conn() as c:
        c.execute(
            "INSERT INTO facts (key, value, source, created_at) VALUES (?,?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, source = excluded.source, created_at = excluded.created_at",
            (key.strip().lower(), value.strip(), source, _now()),
        )


def delete_fact(key: str) -> bool:
    with _conn() as c:
        cur = c.execute("DELETE FROM facts WHERE key = ?", (key.strip().lower(),))
        return cur.rowcount > 0


def clear_facts() -> int:
    with _conn() as c:
        n = c.execute("SELECT COUNT(*) AS n FROM facts").fetchone()["n"]
        c.execute("DELETE FROM facts")
    return n


def get_facts() -> dict[str, str]:
    with _conn() as c:
        rows = c.execute("SELECT key, value FROM facts ORDER BY key").fetchall()
    return {r["key"]: r["value"] for r in rows}


# ── budget entries (user inputs & edits) ─────────────────────────────────

def add_budget_entry(dept: str, type_: str, amount: int, note: str | None = None) -> int:
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO budget_entries (dept, type, amount, note, created_at) VALUES (?,?,?,?,?)",
            (dept, type_, int(amount), (note or "").strip(), _now()),
        )
        return int(cur.lastrowid)


def list_budget_entries(limit: int = 100) -> list[dict]:
    with _conn() as c:
        rows = c.execute(
            "SELECT id, dept, type, amount, note, created_at FROM budget_entries ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        {"id": r["id"], "dept": r["dept"], "type": r["type"], "amount": r["amount"], "note": r["note"], "createdAt": r["created_at"]}
        for r in rows
    ]


def budget_entry_totals() -> dict:
    with _conn() as c:
        row = c.execute(
            "SELECT COALESCE(SUM(CASE WHEN type='actual' THEN amount ELSE 0 END),0) AS actual, "
            "COALESCE(SUM(CASE WHEN type='adjustment' THEN amount ELSE 0 END),0) AS adjustment, "
            "COUNT(*) AS n FROM budget_entries"
        ).fetchone()
    return {"actual": row["actual"], "adjustment": row["adjustment"], "count": row["n"]}


def delete_budget_entry(entry_id: int) -> bool:
    with _conn() as c:
        cur = c.execute("DELETE FROM budget_entries WHERE id = ?", (int(entry_id),))
        return cur.rowcount > 0


def clear_budget_entries() -> int:
    with _conn() as c:
        n = c.execute("SELECT COUNT(*) AS n FROM budget_entries").fetchone()["n"]
        c.execute("DELETE FROM budget_entries")
    return n


# ── call sheet notes (user inputs per shoot day) ──────────────────────────

def add_callsheet_note(day: int, text: str) -> int:
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO callsheet_notes (day, text, created_at) VALUES (?,?,?)",
            (int(day), text.strip(), _now()),
        )
        return int(cur.lastrowid)


def list_callsheet_notes(day: int | None = None) -> list[dict]:
    with _conn() as c:
        if day is None:
            rows = c.execute("SELECT id, day, text, created_at FROM callsheet_notes ORDER BY day, id").fetchall()
        else:
            rows = c.execute(
                "SELECT id, day, text, created_at FROM callsheet_notes WHERE day = ? ORDER BY id", (int(day),)
            ).fetchall()
    return [{"id": r["id"], "day": r["day"], "text": r["text"], "createdAt": r["created_at"]} for r in rows]


def delete_callsheet_note(note_id: int) -> bool:
    with _conn() as c:
        cur = c.execute("DELETE FROM callsheet_notes WHERE id = ?", (int(note_id),))
        return cur.rowcount > 0


# ── safety gates persistence ─────────────────────────────────────────────

def safety_overrides() -> dict[str, bool]:
    with _conn() as c:
        rows = c.execute("SELECT id, done FROM safety_state").fetchall()
    return {r["id"]: bool(r["done"]) for r in rows}


def set_safety(item_id: str, done: bool) -> None:
    with _conn() as c:
        c.execute(
            "INSERT INTO safety_state (id, done, updated_at) VALUES (?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET done = excluded.done, updated_at = excluded.updated_at",
            (item_id, 1 if done else 0, _now()),
        )


def clear_safety() -> None:
    with _conn() as c:
        c.execute("DELETE FROM safety_state")


# ── meta ─────────────────────────────────────────────────────────────────

def meta_get(key: str, default: str | None = None) -> str | None:
    with _conn() as c:
        row = c.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def meta_set(key: str, value: str) -> None:
    with _conn() as c:
        c.execute(
            "INSERT INTO meta (key, value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
