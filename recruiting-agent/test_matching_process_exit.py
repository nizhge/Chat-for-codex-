"""Synthetic process-exit tests at the automatic matching transaction boundary."""
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from agent import Store, poll


START = 1800000000
PROFILE = {"roles": ["product manager"]}
FIRST = {"id": "one", "title": "Product Manager", "company": "Synthetic",
         "url": "https://example.org/one"}
SECOND = dict(FIRST, id="two", url="https://example.org/two")

CHILD = r"""
import os
import sys
from unittest.mock import patch
from agent import Store, poll

path, stamp, boundary = sys.argv[1:]
stamp = int(stamp)
original = Store._write_automatic_attempt

def write_attempt(db, attempt):
    original(db, attempt)
    if boundary == "before_commit" and attempt["state"] == "completed":
        # Verify that ranking and completion evidence have actually changed
        # inside the same transaction before bypassing all cleanup.
        count = db.execute("SELECT COUNT(*) FROM shortlist").fetchone()[0]
        cycle = db.execute("SELECT value FROM state WHERE key='last_cycle'").fetchone()[0]
        os._exit(73 if count == 4 and float(cycle) == stamp else 74)

Store._write_automatic_attempt = staticmethod(write_attempt)
with patch("agent.time.time", return_value=stamp):
    poll(Store(path), {})
    os._exit(73 if boundary == "after_commit" else 75)
"""


class MatchingProcessExitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "matching.sqlite"
        self.store = Store(self.path)
        with patch("agent.time.time", return_value=START):
            for user in ("a", "b"):
                self.store.save_profile(user, PROFILE)
            self.store.ingest("demo", [FIRST])
            poll(self.store, {})
            self.before = {user: self.store.recommendation_view(user) for user in ("a", "b")}
            for user in ("a", "b"):
                self.assertEqual(len(self.before[user]["recommendations"]), 1)
            # A committed new source job should survive independently of ranking.
            self.store.ingest("demo", [SECOND])

    def exit_at(self, boundary):
        result = subprocess.run(
            [sys.executable, "-c", CHILD, str(self.path), str(START + 10), boundary],
            cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 73, result.stderr)

    def assert_integrity(self, expected_shortlist):
        # Open SQLite directly before Store startup can run any migration.
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchone(), ("ok",))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0], 2)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM shortlist").fetchone()[0],
                             expected_shortlist)

    def test_exit_before_commit_retains_previous_matching_and_recovers(self):
        self.exit_at("before_commit")
        self.assert_integrity(2)
        with patch("agent.time.time", return_value=START + 1030):
            recovered = Store(self.path)
            for user in ("a", "b"):
                view = recovered.recommendation_view(user)
                self.assertEqual(view["recommendations"], self.before[user]["recommendations"])
                self.assertEqual(view["matching_cycle"]["evaluated_at"], START)
                self.assertEqual(view["automatic_matching_attempt"],
                                 {"started_at": START + 10, "state": "completion_unconfirmed"})
            poll(recovered, {})
            for user in ("a", "b"):
                view = recovered.recommendation_view(user)
                self.assertEqual(len(view["recommendations"]), 2)
                self.assertEqual(view["matching_cycle"]["evaluated_at"], START + 1030)
                self.assertEqual(view["automatic_matching_attempt"],
                                 {"started_at": START + 1030, "state": "completed"})
        self.assert_integrity(4)

    def test_exit_after_commit_retains_new_matching_and_completion(self):
        self.exit_at("after_commit")
        self.assert_integrity(4)
        with patch("agent.time.time", return_value=START + 10):
            recovered = Store(self.path)
            for user in ("a", "b"):
                view = recovered.recommendation_view(user)
                self.assertEqual(len(view["recommendations"]), 2)
                self.assertEqual(view["matching_cycle"]["evaluated_at"], START + 10)
                self.assertEqual(view["automatic_matching_attempt"],
                                 {"started_at": START + 10, "state": "completed"})
