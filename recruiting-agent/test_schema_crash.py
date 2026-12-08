"""Synthetic process-crash recovery checks for SQLite schema initialization."""
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path

from agent import OutcomeDateConflict, Store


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
table = {"rating": "rating_versions", "outcome": "outcome_date_versions"}[sys.argv[3]]
agent.SCHEMA += "\nSELECT crash_after_migration((SELECT COUNT(*) FROM " + table + "));"
agent.Store(sys.argv[1])
os._exit(75)
"""


class SchemaCrashTests(unittest.TestCase):
    def crash_during_migration(self, path, expected, kind="rating"):
        result = subprocess.run(
            [sys.executable, "-c", CRASH_CHILD, str(path), str(expected), kind],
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

    def test_abrupt_outcome_version_upgrade_and_restart_preserve_dates_and_cas(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "outcomes.sqlite"
            rows = [("a", "demo:one", "interview", 1700000001),
                    ("b", "demo:one", "interview", 1700000002)]
            dated = (*rows[0][:3], 1700000000)
            with Store(path).db() as db:
                db.executemany("INSERT INTO outcomes VALUES(?,?,?,?)", rows)
                db.execute("INSERT INTO outcome_event_times VALUES(?,?,?,?)", dated)
                db.execute("INSERT INTO outcome_attribution VALUES(?,?,?,?)",
                           ("rec", "a", "demo:one", time.time()))
                for suffix in ("stage_insert", "stage_delete", "insert", "update", "delete"):
                    db.execute("DROP TRIGGER outcome_date_version_" + suffix)
                db.execute("DROP TABLE outcome_date_versions")
                original_schema = [tuple(row) for row in db.execute(
                    "SELECT name,sql FROM sqlite_master ORDER BY name")]

            self.crash_during_migration(path, 2, "outcome")
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone(), ("ok",))
                self.assertEqual(db.execute(
                    "SELECT name,sql FROM sqlite_master ORDER BY name").fetchall(), original_schema)
                self.assertEqual(db.execute("SELECT * FROM outcomes ORDER BY user").fetchall(), rows)
                self.assertEqual(db.execute("SELECT * FROM outcome_event_times").fetchall(), [dated])

            def versions(store):
                with store.db(readonly=True) as db:
                    return dict(db.execute("SELECT user,token FROM outcome_date_versions"))

            recovered = Store(path)
            original = versions(recovered)
            self.assertEqual(set(original), {"a", "b"})
            self.assertNotEqual(original["a"], original["b"])
            for token in original.values():
                self.assertRegex(token, r"^[0-9a-f]{64}$")

            self.crash_during_migration(path, 2, "outcome")
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(dict(db.execute(
                    "SELECT user,token FROM outcome_date_versions")), original)
            self.assertEqual(versions(Store(path)), original)

            request = {"recommendation_id": "rec", "outcome": "interview",
                       "expected_outcome_at": dated[-1], "expected_outcome_version": original["a"],
                       "outcome_at": None}
            self.assertEqual(recovered.feedback("a", request, conditional_date=True), {"accepted": True})
            cleared = versions(Store(path))
            self.assertNotEqual(cleared["a"], original["a"])
            self.assertEqual(cleared["b"], original["b"])
            restarted = Store(path)
            restarted.feedback("a", {**request, "expected_outcome_at": None,
                                      "expected_outcome_version": cleared["a"],
                                      "outcome_at": dated[-1]}, conditional_date=True)
            restored = Store(path)
            current = versions(restored)
            self.assertNotIn(current["a"], (original["a"], cleared["a"]))
            self.assertEqual(current["b"], original["b"])
            # The original date is visible again, but the old pre-crash token is stale.
            with self.assertRaises(OutcomeDateConflict):
                restored.feedback("a", request, conditional_date=True)
            self.assertEqual(versions(restored), current)
            with restored.db(readonly=True) as db:
                self.assertEqual([tuple(row) for row in db.execute(
                    "SELECT * FROM outcomes ORDER BY user")], rows)
                self.assertEqual([tuple(row) for row in db.execute(
                    "SELECT * FROM outcome_event_times")], [dated])
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
