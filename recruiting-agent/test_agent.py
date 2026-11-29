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

    def test_satisfaction_is_release_scoped_and_deduplicated(self):
        store = Store(Path(self.tmp.name) / "sat.sqlite", "release-1")
        self.assertEqual(store.status("u0")["release"], "release-1")
        for i in range(10):
            user = "u" + str(i)
            store.save_profile(user, self.p)
            data = {"release": "release-1", "area": "overall", "rating": 1 if i < 3 else 5}
            for _ in range(2):
                store.satisfaction(user, data)
            if i == 8:
                self.assertEqual(store.satisfaction_report()["areas"]["overall"],
                                 {"state": "insufficient_evidence"})
        result = store.satisfaction_report()["areas"]["overall"]
        self.assertEqual(result["respondents"], 10)
        self.assertEqual(result["positive_share"], .7)
        self.assertEqual(result["state"], "needs_improvement")
        restarted = Store(Path(self.tmp.name) / "sat.sqlite", "release-1")
        restarted.satisfaction("u0", {"release": "release-1", "area": "overall", "rating": 5})
        self.assertEqual(restarted.satisfaction_report()["areas"]["overall"]["state"], "target_met")
        self.assertEqual(restarted.satisfaction_report()["areas"]["overall"]["respondents"], 10)
        newer = Store(Path(self.tmp.name) / "sat.sqlite", "release-2")
        self.assertEqual(newer.satisfaction_report()["areas"]["overall"]["state"],
                         "insufficient_evidence")
        with self.assertRaises(ValueError):
            newer.satisfaction("u0", {"release": "release-1", "area": "overall", "rating": 5})
        restarted.delete_profile("u0")
        self.assertEqual(restarted.satisfaction_report()["areas"]["overall"]["state"],
                         "insufficient_evidence")

    def test_satisfaction_rejects_non_structured_or_unscoped_feedback(self):
        self.s.save_profile("alice", self.p)
        valid = {"release": "development", "area": "usability", "rating": 3}
        for bad in [dict(valid, rating=True), dict(valid, rating=6), dict(valid, area="private text"),
                    dict(valid, message="raw text"), dict(valid, user="bob"), dict(valid, release="other")]:
            with self.assertRaises(ValueError):
                self.s.satisfaction("alice", bad)
        with self.assertRaises(LookupError):
            self.s.satisfaction("unknown", valid)
        self.assertTrue(self.s.satisfaction("alice", valid)["accepted"])
        self.assertEqual(self.s.status("alice")["outcomes"], {})
        self.assertNotIn("alice", json.dumps(self.s.satisfaction_report()))


if __name__ == "__main__":
    unittest.main()
