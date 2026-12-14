"""SQLite audit trail, run store and the action queue (the only thing the agent writes to)."""
import json
import os
import sqlite3
import threading
import time


class Store:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock:
            self.db.executescript(
                """
                CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, run_id TEXT, ts REAL, event TEXT, payload TEXT);
                CREATE TABLE IF NOT EXISTS runs(run_id TEXT PRIMARY KEY, ts REAL, result TEXT);
                CREATE TABLE IF NOT EXISTS actions(id INTEGER PRIMARY KEY, run_id TEXT, ts REAL, kind TEXT,
                                                   case_id TEXT, amount REAL, avoided REAL, payload TEXT, by TEXT);
                """
            )

    def log(self, run_id, event, payload=None):
        with self.lock:
            self.db.execute("INSERT INTO audit(run_id,ts,event,payload) VALUES(?,?,?,?)",
                            (run_id, time.time(), event, json.dumps(payload or {}, default=str)))
            self.db.commit()

    def save_run(self, run_id, result):
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO runs(run_id,ts,result) VALUES(?,?,?)",
                            (run_id, time.time(), json.dumps(result, default=str)))
            self.db.commit()

    def get_run(self, run_id):
        with self.lock:
            r = self.db.execute("SELECT result FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return json.loads(r[0]) if r else None

    def write_action(self, run_id, kind, case_id, amount, avoided, payload, by):
        with self.lock:
            self.db.execute(
                "INSERT INTO actions(run_id,ts,kind,case_id,amount,avoided,payload,by) VALUES(?,?,?,?,?,?,?,?)",
                (run_id, time.time(), kind, case_id, amount, avoided, json.dumps(payload, default=str), by))
            self.db.commit()

    def audit(self, run_id=None, limit=200):
        q, args = "SELECT run_id,ts,event,payload FROM audit", ()
        if run_id:
            q, args = q + " WHERE run_id=?", (run_id,)
        q += " ORDER BY id DESC LIMIT ?"
        with self.lock:
            rows = self.db.execute(q, args + (limit,)).fetchall()
        return [{"run_id": r[0], "ts": r[1], "event": r[2], "payload": json.loads(r[3])} for r in rows]

    def actions(self):
        with self.lock:
            rows = self.db.execute(
                "SELECT run_id,ts,kind,case_id,amount,avoided,by FROM actions ORDER BY id DESC").fetchall()
        return [dict(zip(["run_id", "ts", "kind", "case_id", "amount", "avoided", "by"], r)) for r in rows]
