"""Synthetic process-crash recovery checks for SQLite schema initialization."""
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from agent import Store


# Exit inside the SQLite statement, after DDL and backfill but before commit.
# No exception handler, finally block, or orderly connection close can run.
CRASH_CHILD = r"""
import os
import sys
import agent

connect = agent.sqlite3.connect
expected = int(sys.argv[2])

def crash(count):
    os._exit(73 if count == expected else 74)

def connect_with_crash(*args, **kwargs):
    db = connect(*args, **kwargs)
    db.create_function("crash_after_migration", 1, crash)
    return db

agent.sqlite3.connect = connect_with_crash
agent.SCHEMA += "\nSELECT crash_after_migration((SELECT COUNT(*) FROM rating_versions));"
agent.Store(sys.argv[1])
os._exit(75)
"""


class SchemaCrashTests(unittest.TestCase):
    def crash_during_migration(self, path, expected):
        result = subprocess.run(
            [sys.executable, "-c", CRASH_CHILD, str(path), str(expected)],
            cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 73, result.stderr)

    def test_abrupt_legacy_upgrade_preserves_committed_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.sqlite"
            store = Store(path)
            rating = ("candidate", "demo:one", "rev", "rec", 0, "other", 1700000000)
            outcome = ("candidate", "demo:one", "interview", 1700000001)
            with store.db() as db:
                db.execute("INSERT INTO ratings VALUES(?,?,?,?,?,?,?)", rating)
                db.execute("INSERT INTO outcomes VALUES(?,?,?,?)", outcome)
                for trigger in ("rating_version_insert", "rating_version_update", "rating_version_delete"):
                    db.execute("DROP TRIGGER " + trigger)
                db.execute("DROP TABLE rating_versions")
                original_schema = db.execute("SELECT name,sql FROM sqlite_master ORDER BY name").fetchall()
                original_schema = [tuple(row) for row in original_schema]

            self.crash_during_migration(path, 1)
            # Open directly: a normal Store startup would hide partial schema changes.
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone(), ("ok",))
                self.assertEqual(db.execute("SELECT name,sql FROM sqlite_master ORDER BY name").fetchall(),
                                 original_schema)
                self.assertEqual(db.execute("SELECT * FROM ratings").fetchall(), [rating])
                self.assertEqual(db.execute("SELECT * FROM outcomes").fetchall(), [outcome])

            recovered = Store(path)
            with recovered.db(readonly=True) as db:
                token = db.execute("SELECT token FROM rating_versions").fetchone()[0]
                self.assertRegex(token, r"^[0-9a-f]{64}$")
                self.assertEqual(tuple(db.execute("SELECT * FROM ratings").fetchone()), rating)
                self.assertEqual(tuple(db.execute("SELECT * FROM outcomes").fetchone()), outcome)
            with Store(path).db(readonly=True) as db:
                self.assertEqual(db.execute("SELECT token FROM rating_versions").fetchone()[0], token)

    def test_abrupt_first_initialization_leaves_no_partial_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "new.sqlite"
            self.crash_during_migration(path, 0)
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone(), ("ok",))
                self.assertEqual(db.execute("SELECT name FROM sqlite_master").fetchall(), [])
            with Store(path).db(readonly=True) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM rating_versions").fetchone()[0], 0)
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
