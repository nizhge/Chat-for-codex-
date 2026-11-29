import json
import tempfile
import unittest
from pathlib import Path
from agent import Store, learn, holdout, features, profile, job, score


class RecruitingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.s = Store(Path(self.tmp.name) / "data.sqlite")
        self.p = {"roles": ["product manager"], "skills": ["python"], "mode": "remote"}
        self.j = {"id": "one", "title": "Product Manager", "company": "Example",
                  "url": "https://example.org/job", "skills": ["python", "sql"], "mode": "remote"}

    def tearDown(self):
        self.tmp.cleanup()

    def test_end_to_end_restart_isolation_and_dedup(self):
        self.s.save_profile("alice", self.p)
        self.s.save_profile("bob", self.p)
        self.s.ingest("demo", [self.j])
        self.s.refresh()
        rec = self.s.recommendations("alice")[0]
        self.assertEqual(rec["matched_skills"], ["python"])
        self.assertEqual(rec["missing_or_unlisted_skills"], ["sql"])
        self.assertTrue(rec["draft_requires_review"])
        with self.assertRaises(LookupError):
            self.s.feedback("bob", {"recommendation_id": rec["recommendation_id"], "rating": 1})
        for _ in range(2):
            self.s.feedback("alice", {"recommendation_id": rec["recommendation_id"],
                                      "rating": 1, "outcome": "interview"})
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        restarted.refresh()
        self.assertEqual(restarted.status("alice")["outcomes"], {"interview": 1})
        self.assertEqual(restarted.status("bob")["outcomes"], {})
        self.assertEqual(restarted.recommendations("alice")[0]["recommendation_id"],
                         rec["recommendation_id"])
        self.s.delete_profile("alice")
        self.assertEqual(self.s.recommendations("alice"), [])
        self.assertEqual(len(self.s.recommendations("bob")), 1)

    def test_filters_pause_and_closure(self):
        self.s.save_profile("alice", self.p)
        self.s.ingest("demo", [self.j, dict(self.j, id="two", mode="onsite")])
        self.s.refresh()
        self.assertEqual(len(self.s.recommendations("alice")), 1)
        self.s.ingest("demo", [dict(self.j, active=False)])
        self.assertEqual(self.s.recommendations("alice"), [])
        self.s.ingest("demo", [self.j])
        self.s.save_profile("alice", dict(self.p, paused=True))
        self.s.refresh()
        self.assertEqual(self.s.recommendations("alice"), [])
        self.s.save_profile("alice", self.p)
        self.s.refresh()
        self.assertEqual(len(self.s.recommendations("alice")), 1)

    def test_profile_retry_preserves_shortlist_without_refresh(self):
        self.s.save_profile("alice", self.p)
        self.s.save_profile("bob", self.p)
        self.s.ingest("demo", [self.j])
        self.s.refresh()
        before = self.s.recommendations("alice")
        self.assertEqual(len(before), 1)
        self.s.feedback("alice", {"recommendation_id": before[0]["recommendation_id"], "rating": 1})
        self.s.refresh()
        before = self.s.recommendations("alice")
        status = self.s.status("alice")
        other = self.s.recommendations("bob")
        equivalent = {"roles": [" Product Manager ", "PRODUCT MANAGER"],
                      "skills": [" PYTHON ", "python"], "mode": "remote",
                      "locations": [], "paused": False}
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        for raw in (self.p, equivalent, equivalent):
            self.assertEqual(restarted.save_profile("alice", raw), profile(self.p))
            # Deliberately do not refresh between the PUT and read.
            self.assertEqual(restarted.recommendations("alice"), before)
            self.assertEqual(restarted.status("alice"), status)
            self.assertEqual(restarted.recommendations("bob"), other)
        # Changed preferences and pause transitions still invalidate immediately.
        changed = dict(self.p, skills=["python", "sql"])
        restarted.save_profile("alice", changed)
        self.assertEqual(restarted.recommendations("alice"), [])
        restarted.refresh()
        current = restarted.recommendations("alice")
        self.assertEqual(len(current), 1)
        self.assertNotEqual(current[0]["recommendation_id"], before[0]["recommendation_id"])
        self.assertEqual(current[0]["missing_or_unlisted_skills"], [])
        restarted.save_profile("alice", dict(changed, paused=True))
        self.assertEqual(restarted.recommendations("alice"), [])
        restarted.save_profile("alice", dict(changed, paused=True))
        self.assertEqual(restarted.recommendations("alice"), [])
        restarted.save_profile("alice", changed)
        self.assertEqual(restarted.recommendations("alice"), [])
        restarted.refresh()
        self.assertEqual(restarted.recommendations("alice"), current)
        self.assertEqual(restarted.recommendations("bob"), other)

    def test_source_edit_invalidates_snapshot_until_refresh(self):
        self.s.save_profile("alice", self.p)
        self.s.ingest("demo", [self.j])
        self.s.refresh()
        old = self.s.recommendations("alice")[0]
        # An identical poll must not hide valid recommendations.
        self.s.ingest("demo", [self.j])
        self.assertEqual(self.s.recommendations("alice")[0]["recommendation_id"],
                         old["recommendation_id"])
        updated = dict(self.j, url="https://example.org/new-job", skills=["python"])
        self.s.ingest("demo", [updated])
        self.assertEqual(self.s.recommendations("alice"), [])
        # Old displayed recommendations remain attributable for feedback.
        self.s.feedback("alice", {"recommendation_id": old["recommendation_id"], "rating": 1})
        self.s.refresh()
        new = self.s.recommendations("alice")[0]
        self.assertNotEqual(new["recommendation_id"], old["recommendation_id"])
        self.assertEqual(new["job"]["url"], updated["url"])
        self.assertEqual(new["missing_or_unlisted_skills"], [])
        self.s.ingest("demo", [dict(updated, mode="onsite")])
        self.assertEqual(self.s.recommendations("alice"), [])
        self.s.refresh()
        self.assertEqual(self.s.recommendations("alice"), [])

    def test_negative_feedback_hides_and_refills_shortlist(self):
        self.s.save_profile("alice", self.p)
        self.s.save_profile("bob", self.p)
        self.s.ingest("demo", [dict(self.j, id=f"job-{i:02d}") for i in range(31)])
        self.s.refresh()
        original = self.s.recommendations("alice")
        self.assertEqual(len(original), 30)
        dismissed = original[0]
        feedback = {"recommendation_id": dismissed["recommendation_id"], "rating": 0}
        self.s.feedback("alice", feedback)
        self.assertEqual(len(self.s.recommendations("alice")), 29)
        self.assertEqual(len(self.s.recommendations("bob")), 30)
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        restarted.ingest("demo", [dict(self.j, id=f"job-{i:02d}") for i in range(31)])
        restarted.refresh()
        current = restarted.recommendations("alice")
        self.assertEqual(len(current), 30)
        self.assertNotIn(dismissed["job"]["id"], [r["job"]["id"] for r in current])
        self.assertEqual(sum(restarted.status("alice")["evaluation"][k]
                             for k in ("train", "holdout")), 1)
        # A candidate can undo the rating using the original recommendation ID.
        restarted.feedback("alice", dict(feedback, rating=1))
        restarted.refresh()
        self.assertIn(dismissed["job"]["id"],
                      [r["job"]["id"] for r in restarted.recommendations("alice")])

    def test_negative_feedback_is_scoped_to_snapshot_and_profile(self):
        self.s.save_profile("alice", self.p)
        self.s.ingest("demo", [self.j])
        self.s.refresh()
        old = self.s.recommendations("alice")[0]
        self.s.feedback("alice", {"recommendation_id": old["recommendation_id"], "rating": 0})
        self.s.refresh()
        self.assertEqual(self.s.recommendations("alice"), [])
        updated = dict(self.j, skills=["python"])
        self.s.ingest("demo", [updated])
        self.s.refresh()
        new = self.s.recommendations("alice")[0]
        self.assertNotEqual(new["recommendation_id"], old["recommendation_id"])
        # Same rating and reason, but different evidence: must bind to the new snapshot.
        self.s.feedback("alice", {"recommendation_id": new["recommendation_id"], "rating": 0})
        self.assertEqual(self.s.recommendations("alice"), [])
        self.s.refresh()
        self.assertEqual(self.s.recommendations("alice"), [])
        self.s.save_profile("alice", dict(self.p, skills=["python", "sql"]))
        self.s.refresh()
        self.assertEqual(len(self.s.recommendations("alice")), 1)

    def test_ingest_atomic_and_source_dedup(self):
        with self.assertRaises(ValueError):
            self.s.ingest("demo", [self.j, dict(self.j, id="bad", url="file:///secret")])
        self.s.save_profile("alice", self.p)
        self.s.refresh()
        self.assertEqual(self.s.recommendations("alice"), [])
        for _ in range(2):
            self.s.ingest("demo", [self.j])
        self.s.refresh()
        self.assertEqual(len(self.s.recommendations("alice")), 1)

    def test_learning_gate(self):
        rows = []
        for i in range(200):
            positive = i % 2 == 0
            rows.append({"job": "source:" + str(i), "base": .5, "rating": int(positive),
                         "features": json.dumps(["skill:python" if positive else "skill:sql"])})
        weights, report = learn(rows, {})
        self.assertTrue(report["promoted"])
        self.assertLess(report["challenger_brier"], report["baseline_brier"])
        self.assertGreater(score(.5, ["skill:python"], weights),
                           score(.5, ["skill:sql"], weights))
        self.assertEqual(learn(rows[:2], {})[0], {})
        self.assertFalse(learn(rows, weights)[1]["promoted"])
        # A challenger trained on inverted labels must not replace a good incumbent
        # if holdout labels stay the same.
        noisy = [dict(r, rating=1-r["rating"]) if not holdout(r["job"]) else r for r in rows]
        self.assertEqual(learn(noisy, weights)[0], weights)

    def test_revision_changes_do_not_reuse_old_ratings(self):
        self.s.save_profile("alice", self.p)
        self.s.ingest("demo", [self.j])
        self.s.refresh()
        rec = self.s.recommendations("alice")[0]
        self.s.feedback("alice", {"recommendation_id": rec["recommendation_id"], "rating": 1})
        self.s.save_profile("alice", dict(self.p, skills=["python", "sql"]))
        self.s.refresh()
        self.assertEqual(self.s.status("alice")["evaluation"]["train"], 0)
        self.assertEqual(self.s.status("alice")["evaluation"]["holdout"], 0)


if __name__ == "__main__":
    unittest.main()
