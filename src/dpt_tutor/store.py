"""Layer 2: student state and logs, in one SQLite file (no server).

- sessions: the latest state of each student session (one JSON document per session)
- events:   append-only log of what each agent did (input, output, decisions), for the educator layer
"""
import datetime
import json
import sqlite3
import threading
from pathlib import Path
from typing import Optional

import pandas as pd

from dpt_tutor import config


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path = None):
        path = Path(path or config.OUTPUT_DIR / "student_state.db")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()      # the web app calls the store from several threads
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY, participant TEXT, created_at TEXT, updated_at TEXT,
                step TEXT, outcome TEXT, state_json TEXT);
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, ts TEXT,
                agent TEXT, event TEXT, data_json TEXT);
        """)

    def save_session(self, state: dict):
        with self.lock:
            self._save(state)

    def _save(self, state: dict):
        self.db.execute(
            "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(session_id) DO UPDATE SET "
            "updated_at=excluded.updated_at, step=excluded.step, outcome=excluded.outcome, state_json=excluded.state_json",
            (state["session_id"], state["participant"], state["created_at"], now(),
             state["step"], state.get("outcome"), json.dumps(state, ensure_ascii=False)))
        self.db.commit()

    def load_session(self, session_id: str) -> Optional[dict]:
        row = self.db.execute("SELECT state_json FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def latest_session(self, participant: str) -> Optional[dict]:
        row = self.db.execute("SELECT state_json FROM sessions WHERE participant = ? ORDER BY created_at DESC, rowid DESC "
                              "LIMIT 1", (participant,)).fetchone()
        return json.loads(row[0]) if row else None

    def log(self, session_id: str, agent: str, event: str, data: dict):
        with self.lock:
            self._log(session_id, agent, event, data)

    def _log(self, session_id: str, agent: str, event: str, data: dict):
        self.db.execute("INSERT INTO events (session_id, ts, agent, event, data_json) VALUES (?, ?, ?, ?, ?)",
                        (session_id, now(), agent, event, json.dumps(data, ensure_ascii=False, default=str)))
        self.db.commit()

    def sessions_with_time(self) -> list:
        """(state, updated_at) pairs, oldest first."""
        return [(json.loads(r[0]), r[1]) for r in
                self.db.execute("SELECT state_json, updated_at FROM sessions ORDER BY created_at")]

    def sessions(self) -> list:
        return [json.loads(r[0]) for r in self.db.execute("SELECT state_json FROM sessions ORDER BY created_at")]

    def events(self, session_id: str = None) -> pd.DataFrame:
        q, args = "SELECT * FROM events", ()
        if session_id:
            q, args = q + " WHERE session_id = ?", (session_id,)
        return pd.read_sql_query(q + " ORDER BY id", self.db, params=args)
