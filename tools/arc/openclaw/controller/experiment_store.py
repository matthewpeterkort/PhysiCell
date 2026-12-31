"""Transactional experiment records for a single allocation. Only the host controller writes them."""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import time


SCHEMA = """
CREATE TABLE IF NOT EXISTS controller(
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    generation INTEGER NOT NULL, session TEXT NOT NULL,
    transport TEXT NOT NULL, scheduler TEXT, updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS deliveries(
    run_id TEXT PRIMARY KEY, session TEXT NOT NULL, experiment TEXT,
    payload TEXT NOT NULL, brief TEXT, pending INTEGER NOT NULL, created REAL NOT NULL
);
"""
DELIVERY_FIELDS = {"payload", "brief", "needs_send"}


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


class ExperimentStore:
    """One host writer. Save the action and its outbox entry before invoking an external service."""

    def __init__(self, directory):
        self.path = Path(directory) / "experiments.sqlite3"

    def connect(self, *, readonly=False):
        if readonly:
            return sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=10)
        if self.path.is_symlink():
            raise ValueError("Unsafe experiment database location")
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA synchronous=FULL")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            db.executescript("BEGIN IMMEDIATE;\n" + SCHEMA + "\nPRAGMA user_version=1;\nCOMMIT;")
        elif version != 1:
            db.close()
            raise ValueError(f"Unsupported experiment database version {version}")
        return db

    def load(self):
        if not self.path.exists() or not self.path.stat().st_size:
            return None
        with closing(self.connect(readonly=True)) as db:
            db.execute("BEGIN")
            if db.execute("PRAGMA user_version").fetchone()[0] != 1:
                raise ValueError("Unsupported experiment database")
            row = db.execute("SELECT generation,session,transport,scheduler FROM controller").fetchone()
            if not row:
                return None
            generation, session, transport, scheduler = row
            state = dict(json.loads(transport), session_id=session, generation=generation)
            if scheduler is not None:
                raise ValueError("Legacy scheduler state is unsupported. Resume from a structured backup.")
            delivery = db.execute("SELECT payload,brief,pending FROM deliveries WHERE run_id=?",
                                  (state.get("run_id"),)).fetchone()
            if delivery:
                state.update(payload=json.loads(delivery[0]), needs_send=bool(delivery[2]))
                if delivery[1]:
                    state["brief"] = json.loads(delivery[1])
            return state

    def save(self, state):
        transport = {k: v for k, v in state.items()
                     if k not in DELIVERY_FIELDS | {"work_queue", "session_id", "generation"}}
        session = state["session_id"]
        generation = state.get("generation", 0) + 1
        now = time.time()
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT generation,session FROM controller").fetchone()
            if (current or (0, session)) != (generation - 1, session):
                raise ValueError("Refusing a stale controller generation or a different OpenClaw session")
            if state.get("payload"):
                db.execute("""INSERT INTO deliveries VALUES(?,?,?,?,?,?,?)
                              ON CONFLICT(run_id) DO UPDATE SET pending=excluded.pending""",
                           (state["run_id"], session, None,
                            encode(state["payload"]), encode(state["brief"]) if state.get("brief") else None,
                            int(state.get("needs_send", False)), state.get("sent_at", now)))
            db.execute("INSERT OR REPLACE INTO controller VALUES(1,?,?,?,?,?)",
                       (generation, session, encode(transport), None, now))
        state["generation"] = generation
