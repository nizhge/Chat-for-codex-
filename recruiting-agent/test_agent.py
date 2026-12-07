import json
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import unittest
from unittest.mock import patch
from pathlib import Path
from agent import SCHEMA, Store, learn, holdout, features, profile, job, score, matched_roles, digest


class RecruitingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.s = Store(Path(self.tmp.name) / "data.sqlite")
        self.p = {"roles": ["product manager"], "skills": ["python"], "mode": "remote"}
        self.j = {"id": "one", "title": "Product Manager", "company": "Example",
                  "url": "https://example.org/job", "skills": ["python", "sql"], "mode": "remote"}

    def tearDown(self):
        self.tmp.cleanup()

    def test_read_routes_do_not_reserve_writer_lock(self):
        self.s.save_profile("alice", self.p)
        self.s.ingest("demo", [self.j])
        self.s.refresh()
        rec = self.s.recommendations("alice")[0]["recommendation_id"]

        def read_snapshot():
            return (self.s.recommendations("alice"), self.s.status("alice"),
                    self.s.health(), self.s.recommendation_history("alice"),
                    self.s.dismissed_ratings("alice"), self.s.satisfaction_report(),
                    self.s.satisfaction_preferences("alice"))

        # In rollback-journal mode a reserved writer permits a reader of the
        # previous committed state, but not a second BEGIN IMMEDIATE.
        with ThreadPoolExecutor(max_workers=1) as pool:
            with self.s.db() as writer:
                writer.execute("UPDATE jobs SET payload=json_set(payload,'$.active',json('false'))")
                future = pool.submit(read_snapshot)
                recommendations, status, health, history, dismissed, report, preferences = future.result(timeout=5)
                self.assertEqual(recommendations[0]["recommendation_id"], rec)
                self.assertEqual(status["outcomes"], {})
                self.assertIsNotNone(health["last_cycle"])
                self.assertEqual(history["history"][0]["recommendation_id"], rec)
                self.assertEqual(dismissed["dismissed"], [])
                self.assertEqual(report["areas"]["overall"]["state"], "insufficient_evidence")
                self.assertEqual(preferences, {"enabled": False})
        # A new read sees the committed source closure immediately.
        self.assertEqual(self.s.recommendations("alice"), [])

    def test_readonly_transaction_rejects_accidental_writes(self):
        with self.s.db(readonly=True) as db:
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("INSERT INTO state VALUES('unexpected','1')")
        with self.s.db() as db:
            self.assertIsNone(db.execute("SELECT value FROM state WHERE key='unexpected'").fetchone())

    def test_concurrent_legacy_initialization_preserves_one_rating_token(self):
        self.s.save_profile("alice", self.p)
        self.s.ingest("demo", [self.j])
        self.s.refresh()
        rec = self.s.recommendations("alice")[0]["recommendation_id"]
        self.s.feedback("alice", {"recommendation_id": rec, "rating": 0})
        with self.s.db() as db:
            for trigger in ("rating_version_insert", "rating_version_update", "rating_version_delete"):
                db.execute("DROP TRIGGER " + trigger)
            db.execute("DROP TABLE rating_versions")
        path = Path(self.tmp.name) / "data.sqlite"
        ready = Barrier(2)

        def initialize():
            ready.wait(timeout=5)
            return Store(path).dismissed_ratings("alice")["dismissed"][0]

        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.submit(initialize), pool.submit(initialize)
            result = first.result(timeout=30)
            self.assertEqual(second.result(timeout=30), result)
        self.assertEqual(result["recommendation_id"], rec)
        self.assertRegex(result["rating_version"], r"^[0-9a-f]{64}$")
        self.assertEqual(Store(path).dismissed_ratings("alice")["dismissed"][0], result)

    def test_schema_upgrade_rolls_back_ddl_and_backfill_on_failure(self):
        self.s.save_profile("alice", self.p)
        self.s.ingest("demo", [self.j])
        self.s.refresh()
        rec = self.s.recommendations("alice")[0]["recommendation_id"]
        self.s.feedback("alice", {"recommendation_id": rec, "rating": 0})
        path = Path(self.tmp.name) / "data.sqlite"
        # Emulate a legacy database with persisted ratings but no version tokens.
        with self.s.db() as db:
            for trigger in ("rating_version_insert", "rating_version_update", "rating_version_delete"):
                db.execute("DROP TRIGGER " + trigger)
            db.execute("DROP TABLE rating_versions")
            original_rating = tuple(db.execute("SELECT * FROM ratings").fetchone())
        # Fail after the real schema's DDL and backfill, not before them.
        broken = SCHEMA + "\nINSERT INTO nonexistent_migration_table VALUES (1);"
        with patch("agent.SCHEMA", broken):
            with self.assertRaises(sqlite3.OperationalError):
                Store(path)
        with self.s.db() as db:
            names = {row[0] for row in db.execute("SELECT name FROM sqlite_master")}
            self.assertTrue({"rating_versions", "rating_version_insert",
                             "rating_version_update", "rating_version_delete"}.isdisjoint(names))
            self.assertEqual(tuple(db.execute("SELECT * FROM ratings").fetchone()), original_rating)
        recovered = Store(path)
        dismissed = recovered.dismissed_ratings("alice")["dismissed"][0]
        self.assertEqual(dismissed["recommendation_id"], rec)
        self.assertRegex(dismissed["rating_version"], r"^[0-9a-f]{64}$")
        self.assertEqual(Store(path).dismissed_ratings("alice")["dismissed"][0], dismissed)

    def test_initial_schema_failure_leaves_no_partial_schema(self):
        path = Path(self.tmp.name) / "new.sqlite"
        with patch("agent.SCHEMA", SCHEMA + "\nINSERT INTO nonexistent_migration_table VALUES (1);"):
            with self.assertRaises(sqlite3.OperationalError):
                Store(path)
        with sqlite3.connect(path) as db:
            self.assertEqual(db.execute("SELECT name FROM sqlite_master").fetchall(), [])
        recovered = Store(path)
        recovered.save_profile("alice", self.p)
        recovered.ingest("demo", [self.j])
        recovered.refresh()
        self.assertEqual(len(recovered.recommendations("alice")), 1)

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

    def test_deleted_profile_recreation_rejects_old_recommendation_callbacks(self):
        self.s.save_profile("alice", self.p)
        self.s.save_profile("bob", self.p)
        self.s.ingest("demo", [self.j])
        self.s.refresh()
        old = self.s.recommendations("alice")[0]["recommendation_id"]
        other = self.s.recommendations("bob")[0]["recommendation_id"]
        self.s.feedback("alice", {"recommendation_id": old, "rating": 1, "outcome": "interview"})
        self.s.save_profile("alice", self.p)
        reopened = Store(Path(self.tmp.name) / "data.sqlite")
        reopened.refresh()
        self.assertEqual(reopened.recommendations("alice")[0]["recommendation_id"], old)
        reopened.delete_profile("alice")
        with reopened.db() as db:
            tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            for table in tables:
                if any(r["name"] == "user" for r in db.execute("PRAGMA table_info(" + table + ")")):
                    self.assertEqual(db.execute("SELECT COUNT(*) FROM " + table + " WHERE user=?",
                                                ("alice",)).fetchone()[0], 0, table)
        reopened = Store(Path(self.tmp.name) / "data.sqlite")
        reopened.save_profile("alice", self.p)
        reopened.refresh()
        new = reopened.recommendations("alice")[0]["recommendation_id"]
        self.assertNotEqual(new, old)
        for data in ({"rating": 0}, {"outcome": "offer"}):
            with self.assertRaises(LookupError):
                reopened.feedback("alice", dict(data, recommendation_id=old))
        self.assertEqual(reopened.status("alice")["outcomes"], {})
        self.assertEqual(reopened.recommendations("bob")[0]["recommendation_id"], other)
        reopened.feedback("alice", {"recommendation_id": new, "outcome": "applied"})
        self.assertEqual(reopened.status("alice")["outcomes"], {"applied": 1})

    def test_legacy_profile_keeps_ids_until_deletion_and_backfills_rating_tokens(self):
        self.s.save_profile("alice", self.p)
        self.s.ingest("demo", [self.j])
        # Emulate the pre-generation schema before recommendations were created.
        with self.s.db() as db:
            db.execute("DELETE FROM profile_generations")
        self.s.refresh()
        old = self.s.recommendations("alice")[0]["recommendation_id"]
        self.s.feedback("alice", {"recommendation_id": old, "rating": 0})
        with self.s.db() as db:
            for trigger in ("rating_version_insert", "rating_version_update", "rating_version_delete"):
                db.execute("DROP TRIGGER " + trigger)
            db.execute("DROP TABLE rating_versions")
            db.execute("DROP TABLE profile_generations")
        reopened = Store(Path(self.tmp.name) / "data.sqlite")
        reopened.save_profile("alice", self.p)
        rating = reopened.dismissed_ratings("alice")["dismissed"][0]
        self.assertEqual(rating["recommendation_id"], old)
        self.assertRegex(rating["rating_version"], r"^[0-9a-f]{64}$")
        reopened = Store(Path(self.tmp.name) / "data.sqlite")
        self.assertEqual(reopened.dismissed_ratings("alice")["dismissed"][0], rating)
        reopened.retract_rating("alice", {"recommendation_id": old,
                                         "rating_version": rating["rating_version"]})
        reopened.refresh()
        self.assertEqual(reopened.recommendations("alice")[0]["recommendation_id"], old)
        reopened.delete_profile("alice")
        reopened.save_profile("alice", self.p)
        reopened.refresh()
        self.assertNotEqual(reopened.recommendations("alice")[0]["recommendation_id"], old)
        with self.assertRaises(LookupError):
            reopened.feedback("alice", {"recommendation_id": old, "outcome": "offer"})

    def test_delayed_outcomes_survive_snapshot_expiry_without_retaining_snapshot(self):
        day = 86400
        start = 1700000000
        with patch("agent.time.time", return_value=start):
            self.s.save_profile("alice", self.p)
            self.s.save_profile("bob", self.p)
            self.s.ingest("demo", [self.j])
            self.s.refresh()
            rid = self.s.recommendations("alice")[0]["recommendation_id"]
            other = self.s.recommendations("bob")[0]["recommendation_id"]
            self.s.feedback("alice", {"recommendation_id": rid, "outcome": "applied",
                                      "outcome_at": start})
        # The unchanged recommendation remains selected on day 80. Its full
        # snapshot keeps the original creation time, attribution is renewed.
        with patch("agent.time.time", return_value=start + 80 * day):
            self.s.ingest("demo", [self.j])
            self.s.refresh()
            self.assertEqual(self.s.recommendations("alice")[0]["recommendation_id"], rid)
        with patch("agent.time.time", return_value=start + 100 * day):
            self.s.refresh()
            with self.s.db() as db:
                self.assertIsNone(db.execute("SELECT id FROM recommendations WHERE id=?", (rid,)).fetchone())
                self.assertEqual(db.execute("SELECT selected FROM outcome_attribution WHERE id=?",
                                            (rid,)).fetchone()[0], start + 80 * day)
        # 400 days after creation but only 320 since last selection.
        with patch("agent.time.time", return_value=start + 400 * day):
            restarted = Store(Path(self.tmp.name) / "data.sqlite")
            for _ in range(2):
                restarted.feedback("alice", {"recommendation_id": rid, "outcome": "interview",
                                             "outcome_at": start + 300 * day})
            with self.assertRaises(LookupError):
                restarted.feedback("bob", {"recommendation_id": rid, "outcome": "offer"})
            with self.assertRaises(LookupError):
                restarted.feedback("alice", {"recommendation_id": rid, "rating": 1, "outcome": "offer"})
            self.assertEqual(restarted.status("alice")["outcomes"], {"applied": 1, "interview": 1})
            self.assertEqual(restarted.status("bob")["outcomes"], {})
            restarted.delete_profile("bob")
            with restarted.db() as db:
                self.assertIsNone(db.execute("SELECT id FROM outcome_attribution WHERE id=?", (other,)).fetchone())
                self.assertIsNotNone(db.execute("SELECT id FROM outcome_attribution WHERE id=?", (rid,)).fetchone())
        # Expiry is enforced even before a refresh cleans the old key.
        with patch("agent.time.time", return_value=start + 446 * day):
            with self.assertRaises(LookupError):
                restarted.feedback("alice", {"recommendation_id": rid, "outcome": "offer"})
            restarted.refresh()
            with restarted.db() as db:
                self.assertIsNone(db.execute("SELECT id FROM outcome_attribution WHERE id=?", (rid,)).fetchone())
            self.assertEqual(restarted.status("alice")["outcomes"], {"applied": 1, "interview": 1})

    def test_history_warns_about_distinct_labels_without_splitting_outcomes(self):
        self.s.save_profile("alice", self.p)
        self.s.ingest("demo", [self.j])
        self.s.refresh()
        old = self.s.recommendations("alice")[0]["recommendation_id"]
        self.s.feedback("alice", {"recommendation_id": old, "outcome": "applied"})
        self.assertFalse(self.s.recommendation_history("alice")["history"][0]["source_identity_ambiguous"])
        self.s.save_profile("bob", self.p)
        self.s.ingest("demo", [dict(self.j, company="Different synthetic company")])
        self.s.refresh()
        for store in (self.s, Store(Path(self.tmp.name) / "data.sqlite")):
            alice = store.recommendation_history("alice")["history"]
            self.assertEqual(len(alice), 1)
            self.assertTrue(alice[0]["source_identity_ambiguous"])
            self.assertEqual(alice[0]["reported_outcomes"], ["applied"])
            self.assertEqual(store.status("alice")["outcomes"], {"applied": 1})
            self.assertFalse(store.recommendation_history("bob")["history"][0]["source_identity_ambiguous"])
        with self.s.db() as db:
            db.execute("DELETE FROM recommendations WHERE id=?", (old,))
        self.assertTrue(self.s.recommendation_history("alice")["history"][0]["source_identity_ambiguous"])
        with self.s.db() as db:
            db.execute("DELETE FROM outcome_attribution WHERE id=?", (old,))
        self.assertFalse(self.s.recommendation_history("alice")["history"][0]["source_identity_ambiguous"])

    def test_damaged_history_labels_do_not_hide_other_outcomes(self):
        from agent import HistoryMetadataConflict

        self.s.save_profile("alice", self.p)
        self.s.save_profile("bob", self.p)
        self.s.ingest("demo", [self.j, dict(self.j, id="two")])
        self.s.refresh()
        def history(user="alice"):
            return {item["source_job_id"]: item
                    for item in self.s.recommendation_history(user)["history"]}

        original = history()["demo:one"]
        rid = original["recommendation_id"]
        self.s.feedback("alice", {"recommendation_id": rid, "outcome": "applied"})
        self.s.ingest("demo", [dict(self.j, company="New synthetic company")])
        with self.s.db() as db:
            db.execute("UPDATE recommendations SET snapshot=? WHERE id=?", ("{", rid))
        fallback = history()["demo:one"]
        self.assertEqual(fallback["metadata_basis"], "latest_source_record_not_historical")
        self.assertEqual(fallback["company"], "New synthetic company")
        self.assertEqual(fallback["reported_outcomes"], ["applied"])
        self.assertEqual(history()["demo:two"]["metadata_basis"], "recommendation_snapshot")
        self.assertEqual(history("bob")["demo:one"]["company"], self.j["company"])
        self.assertNotEqual(fallback["history_metadata_token"], original["history_metadata_token"])
        event = {"recommendation_id": rid, "outcome": "interview"}
        with self.assertRaises(HistoryMetadataConflict):
            self.s.feedback("alice", dict(event, expected_history_metadata=original["history_metadata_token"]),
                            new_outcome=True)
        self.s.feedback("alice", dict(event, expected_history_metadata=fallback["history_metadata_token"]),
                        new_outcome=True)
        with self.s.db() as db:
            db.execute("UPDATE jobs SET payload=? WHERE id='demo:one'", ("{",))
        missing = history()["demo:one"]
        self.assertEqual(missing["metadata_basis"], "unavailable")
        self.assertIsNone(missing["title"])
        self.assertIsNone(missing["company"])
        self.assertEqual(missing["reported_outcomes"], ["applied", "interview"])
        with self.s.db(readonly=True) as db:
            self.assertEqual(db.execute("SELECT snapshot FROM recommendations WHERE id=?", (rid,)).fetchone()[0], "{")
        # An independently retained historical pair is preferred to live labels.
        archived = {"title": self.j["title"], "company": self.j["company"]}
        recovered = Store.history_metadata(rid, "demo:one", "{", None, archived)
        self.assertEqual(recovered["history_metadata_token"], original["history_metadata_token"])

    def test_legacy_snapshot_gets_conservative_outcome_attribution_on_prune(self):
        start = 1700000000
        day = 86400
        with patch("agent.time.time", return_value=start):
            self.s.save_profile("alice", self.p)
            self.s.ingest("demo", [self.j])
            self.s.refresh()
            rid = self.s.recommendations("alice")[0]["recommendation_id"]
            # Simulate upgrading a database without the new additive table.
            with self.s.db() as db:
                db.execute("DROP TABLE outcome_attribution")
        with patch("agent.time.time", return_value=start + 100 * day):
            restarted = Store(Path(self.tmp.name) / "data.sqlite")
            before = restarted.recommendation_history("alice")["history"][0]
            self.assertEqual(before["selection_time_provenance"], "snapshot_creation")
            restarted.refresh()
            after = Store(Path(self.tmp.name) / "data.sqlite").recommendation_history("alice")["history"][0]
            self.assertEqual(after["selected_at"], start)
            self.assertEqual(after["selection_time_basis"], "snapshot_creation")
            self.assertEqual(after["selection_time_provenance"], "snapshot_creation")
            with restarted.db() as db:
                self.assertEqual(db.execute("SELECT selected FROM outcome_attribution WHERE id=?",
                                            (rid,)).fetchone()[0], start)
                self.assertIsNone(db.execute("SELECT id FROM recommendations WHERE id=?", (rid,)).fetchone())
            restarted.feedback("alice", {"recommendation_id": rid, "outcome": "offer"})
            self.assertEqual(restarted.status("alice")["outcomes"], {"offer": 1})
            restarted.delete_profile("alice")
            with restarted.db() as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM outcome_attribution").fetchone()[0], 0)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM outcome_attribution_provenance").fetchone()[0], 0)
            with self.assertRaises(LookupError):
                restarted.feedback("alice", {"recommendation_id": rid, "outcome": "interview"})

    def test_attribution_provenance_remains_conservative_after_legacy_write(self):
        start = 1700000000
        path = Path(self.tmp.name) / "data.sqlite"
        with patch("agent.time.time", return_value=start):
            self.s.save_profile("alice", self.p)
            self.s.ingest("demo", [self.j])
            self.s.refresh()
            row = self.s.recommendation_history("alice")["history"][0]
            rid = row["recommendation_id"]
            self.assertEqual(row["selection_time_provenance"], "ranking_selection")
            # A pre-provenance worker can still write the old four-column key.
            # Even a same-timestamp write invalidates the newer marker.
            with self.s.db() as db:
                db.execute("INSERT INTO outcome_attribution VALUES(?,?,?,?) "
                           "ON CONFLICT(id) DO UPDATE SET selected=excluded.selected",
                           (rid, "alice", row["source_job_id"], start))
            reopened = Store(path)
            unknown = reopened.recommendation_history("alice")["history"][0]
            self.assertEqual(unknown["selection_time_provenance"], "unknown")
            self.assertEqual(unknown["selection_time_basis"], "last_selection")
            self.assertEqual(unknown["selected_at"], start)
        with patch("agent.time.time", return_value=start + 1):
            reopened.refresh()
            current = Store(path).recommendation_history("alice")["history"][0]
            self.assertEqual(current["recommendation_id"], rid)
            self.assertEqual(current["selected_at"], start + 1)
            self.assertEqual(current["selection_time_provenance"], "ranking_selection")
            self.assertEqual(reopened.recommendation_history("bob")["history"], [])
            reopened.delete_profile("alice")
            with reopened.db(readonly=True) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM outcome_attribution_provenance").fetchone()[0], 0)

    def test_role_phrase_hyphen_equivalence_preserves_boundaries_and_filters(self):
        p = profile(dict(self.p, skills=[]))
        titles = ("Product Manager", "Product-Manager", "Product‐Manager",
                  "Product‑Manager", "Product - Manager", "Senior Product-Manager")
        for title in titles:
            with self.subTest(title=title):
                j = job(dict(self.j, title=title, skills=[]), "demo")
                self.assertEqual(features(p, j), (["role:product manager"], .65, []))
        for title in ("Product Managers", "Product/Manager", "Bioproduct-Manager",
                      "Product-Management", "Product—Manager"):
            with self.subTest(title=title):
                self.assertIsNone(features(p, job(dict(self.j, title=title, skills=[]), "demo")))
        hyphenated = profile(dict(self.p, roles=["product-manager"], skills=[]))
        self.assertEqual(features(hyphenated, job(dict(self.j, skills=[]), "demo"))[0],
                         ["role:product-manager"])
        for title in ("C++ Developer", "Node.js Developer"):
            precise = profile(dict(self.p, roles=[title.split()[0]], skills=[]))
            self.assertIsNotNone(features(precise, job(dict(self.j, title=title, skills=[]), "demo")))
            self.assertIsNone(features(precise, job(dict(self.j, title="C Developer", skills=[]), "demo")))
        self.assertIsNone(features(p, job(dict(self.j, title="Product-Manager", mode="onsite"), "demo")))
        onsite = profile(dict(self.p, mode="onsite", locations=["Moscow"], skills=[]))
        self.assertIsNone(features(onsite, job(dict(self.j, title="Product-Manager",
                                                  mode="onsite", location="Berlin"), "demo")))

    def test_role_phrase_upgrade_preserves_historical_evidence_and_stable_ids(self):
        self.s.save_profile("alice", self.p)
        self.s.ingest("demo", [self.j,
                               dict(self.j, id="hyphen-skills", title="Product-Manager", skills=["python"]),
                               dict(self.j, id="hyphen-only", title="Product‑Manager", skills=[]),
                               dict(self.j, id="not-role", title="Product/Manager", skills=[])])
        # Simulate the old matcher on the same persistent store.
        with patch("agent.matched_roles", side_effect=lambda p, j, **kw: matched_roles(p, j, normalize=False)):
            self.s.refresh()
        def by_job(store):
            return {r["job"]["id"]: r for r in store.recommendations("alice")}
        before = by_job(self.s)
        self.assertEqual(set(before), {"demo:one", "demo:hyphen-skills"})
        old = before["demo:hyphen-skills"]
        self.assertEqual(old["match_explanation"]["matched_role_phrases"], [])
        self.assertEqual(old["score"], .58)
        self.s.feedback("alice", {"recommendation_id": old["recommendation_id"], "rating": 1})
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        restarted.refresh()
        after = by_job(restarted)
        self.assertEqual(set(after), {"demo:one", "demo:hyphen-skills", "demo:hyphen-only"})
        improved = after["demo:hyphen-skills"]
        self.assertEqual(improved["match_explanation"]["matched_role_phrases"], ["product manager"])
        self.assertEqual(improved["score"], .98)
        self.assertNotEqual(improved["recommendation_id"], old["recommendation_id"])
        self.assertEqual(after["demo:one"], before["demo:one"])
        with restarted.db() as db:
            historical = db.execute("SELECT features,base FROM recommendations WHERE id=?",
                                    (old["recommendation_id"],)).fetchone()
            self.assertEqual(json.loads(historical["features"]), ["skill:python"])
            self.assertEqual(round(historical["base"], 2), .58)
            self.assertEqual(db.execute("SELECT rec FROM ratings WHERE user=?", ("alice",)).fetchone()[0],
                             old["recommendation_id"])
        restarted.refresh()
        self.assertEqual(by_job(restarted), after)

    def test_role_aliases_are_bidirectional_bounded_and_conservative(self):
        positive = (
            ("machine learning engineer", "Senior ML Engineer"),
            ("ml engineer", "Machine-Learning Engineer"),
            ("quality assurance engineer", "QA Engineer"),
            ("qa engineer", "Senior Quality Assurance Engineer"),
            ("business intelligence analyst", "BI Analyst"),
            ("bi analyst", "Business Intelligence Analyst"),
        )
        negative = (
            ("machine learning engineer", "ML Engineering Manager"),
            ("machine learning engineer", "HTML Engineer"),
            ("quality assurance engineer", "QA Engineering"),
            ("quality assurance engineer", "QA"),
            ("business intelligence analyst", "BI Analystics"),
            ("business intelligence analyst", "BI"),
            ("product manager", "PM"),
            ("business analyst", "BA"),
            ("senior ml engineer", "Machine Learning Engineer"),
            ("machine learning engineer", "AI Engineer"),
            ("bi analyst", "Business/Intelligence Analyst"),
        )
        for role, title in positive:
            with self.subTest(role=role, title=title):
                p = profile(dict(self.p, roles=[role], skills=[]))
                j = job(dict(self.j, title=title, skills=[]), "demo")
                self.assertEqual(matched_roles(p, j, aliases=False), [])
                self.assertEqual(features(p, j), (["role:" + role], .65, []))
                self.assertIsNone(features(p, dict(j, mode="onsite")))
        for role, title in negative:
            with self.subTest(role=role, title=title):
                p = profile(dict(self.p, roles=[role], skills=[]))
                j = job(dict(self.j, title=title, skills=[]), "demo")
                self.assertIsNone(features(p, j))
        p = profile(dict(self.p, roles=["ml engineer"], skills=[],
                         mode="onsite", locations=["Moscow"]))
        j = job(dict(self.j, title="Machine Learning Engineer", skills=[],
                     mode="onsite", location="Berlin"), "demo")
        self.assertIsNone(features(p, j))

    def test_role_alias_upgrade_preserves_historical_and_hyphen_only_ids(self):
        self.s.save_profile("alice", dict(self.p, roles=["machine learning engineer", "product manager"]))
        self.s.ingest("demo", [self.j,
                               dict(self.j, id="alias-skills", title="ML Engineer", skills=["python"]),
                               dict(self.j, id="alias-only", title="ML Engineer", skills=[]),
                               dict(self.j, id="hyphen-only", title="Product-Manager", skills=[]),
                               dict(self.j, id="mixed", title="Product-Manager / ML Engineer", skills=[]),
                               dict(self.j, id="negative", title="ML Engineering Manager", skills=[])])
        with patch("agent.matched_roles", side_effect=lambda p, j, **kw:
                   matched_roles(p, j, normalize=kw.get("normalize", True), aliases=False)):
            self.s.refresh()
        def by_job(store):
            return {r["job"]["id"]: r for r in store.recommendations("alice")}
        before = by_job(self.s)
        self.assertEqual(set(before), {"demo:one", "demo:alias-skills", "demo:hyphen-only", "demo:mixed"})
        old = before["demo:alias-skills"]
        self.assertEqual(old["score"], .58)
        self.assertEqual(old["match_explanation"]["matched_role_phrases"], [])
        self.s.feedback("alice", {"recommendation_id": old["recommendation_id"], "rating": 1})
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        restarted.refresh()
        after = by_job(restarted)
        self.assertEqual(set(after), set(before) | {"demo:alias-only"})
        improved = after["demo:alias-skills"]
        self.assertEqual(improved["score"], .98)
        self.assertEqual(improved["match_explanation"]["matched_role_phrases"], ["machine learning engineer"])
        self.assertNotEqual(improved["recommendation_id"], old["recommendation_id"])
        for jid in ("demo:one", "demo:hyphen-only"):
            self.assertEqual(after[jid], before[jid])
        self.assertNotEqual(after["demo:mixed"]["recommendation_id"], before["demo:mixed"]["recommendation_id"])
        self.assertEqual(after["demo:mixed"]["match_explanation"]["matched_role_phrases"],
                         ["machine learning engineer", "product manager"])
        with restarted.db() as db:
            historical = db.execute("SELECT features,base FROM recommendations WHERE id=?",
                                    (old["recommendation_id"],)).fetchone()
            self.assertEqual(json.loads(historical["features"]), ["skill:python"])
            self.assertEqual(round(historical["base"], 2), .58)
            self.assertEqual(db.execute("SELECT rec FROM ratings WHERE user=?", ("alice",)).fetchone()[0],
                             old["recommendation_id"])
        restarted.refresh()
        self.assertEqual(by_job(restarted), after)

    def test_extended_role_aliases_are_precise_bidirectional_and_keep_filters(self):
        pairs = (
            ("user experience designer", "UX Designer"),
            ("user interface designer", "UI Designer"),
            ("natural language processing engineer", "NLP Engineer"),
            ("search engine optimization specialist", "SEO Specialist"),
        )
        for long_role, short_title in pairs:
            for role, title in ((long_role, "Senior " + short_title),
                                (short_title.casefold(), long_role.title())):
                with self.subTest(role=role, title=title):
                    p = profile(dict(self.p, roles=[role], skills=[]))
                    j = job(dict(self.j, title=title, skills=[]), "demo")
                    self.assertEqual(matched_roles(p, j, extended_aliases=False), [])
                    self.assertEqual(features(p, j), (["role:" + role], .65, []))
                    self.assertIsNone(features(p, dict(j, mode="onsite")))
                    restricted = profile(dict(self.p, roles=[role], skills=[], locations=["Germany"]))
                    self.assertIsNone(features(restricted, dict(j, remote_locations=["Canada"])))
        for role, title in (("user experience designer", "UX Researcher"),
                            ("user interface designer", "UI Developer"),
                            ("natural language processing engineer", "NLP Engineering Manager"),
                            ("search engine optimization specialist", "SEO"),
                            ("user experience designer", "UI Designer"),
                            ("ux designer", "UX Designers"),
                            ("seo specialist", "XSEO Specialist")):
            with self.subTest(role=role, title=title):
                p = profile(dict(self.p, roles=[role], skills=[]))
                self.assertIsNone(features(p, job(dict(self.j, title=title, skills=[]), "demo")))

    def test_extended_role_alias_upgrade_keeps_unaffected_ids_and_old_evidence(self):
        self.s.save_profile("alice", dict(self.p, roles=["product manager", "user experience designer",
                                                      "machine learning engineer"]))
        self.s.ingest("demo", [self.j,
                               dict(self.j, id="old", title="ML Engineer", skills=[]),
                               dict(self.j, id="mixed", title="ML Engineer / UX Designer", skills=[]),
                               dict(self.j, id="skill", title="UX Designer", skills=["python"]),
                               dict(self.j, id="new", title="UX Designer", skills=[])])
        # Baseline: the original aliases remain active, extended aliases disabled.
        with patch("agent.matched_roles", side_effect=lambda p, j, **kw:
                   matched_roles(p, j, normalize=kw.get("normalize", True),
                                 aliases=kw.get("aliases", True), extended_aliases=False)):
            self.s.refresh()
        def by_job(store):
            return {r["job"]["id"]: r for r in store.recommendations("alice")}
        before = by_job(self.s)
        self.assertEqual(set(before), {"demo:one", "demo:old", "demo:mixed", "demo:skill"})
        self.assertEqual(before["demo:skill"]["score"], .58)
        old = before["demo:mixed"]["recommendation_id"]
        self.s.feedback("alice", {"recommendation_id": old, "rating": 1})
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        restarted.refresh()
        after = by_job(restarted)
        self.assertEqual(set(after), set(before) | {"demo:new"})
        for jid in ("demo:one", "demo:old"):
            self.assertEqual(after[jid], before[jid])
        self.assertNotEqual(after["demo:mixed"]["recommendation_id"], old)
        self.assertEqual(after["demo:mixed"]["match_explanation"]["matched_role_phrases"],
                         ["machine learning engineer", "user experience designer"])
        self.assertEqual(after["demo:skill"]["score"], .98)
        self.assertNotEqual(after["demo:skill"]["recommendation_id"], before["demo:skill"]["recommendation_id"])
        with restarted.db() as db:
            self.assertEqual(json.loads(db.execute("SELECT features FROM recommendations WHERE id=?",
                                                  (old,)).fetchone()[0]), ["role:machine learning engineer"])
            self.assertEqual(db.execute("SELECT rec FROM ratings WHERE user=?", ("alice",)).fetchone()[0], old)
        restarted.refresh()
        self.assertEqual(by_job(restarted), after)

    def test_canonical_role_equivalence_is_accent_sensitive_and_bounded(self):
        cases = (
            ("développeur logiciel", "De\u0301veloppeur logiciel senior", True),
            ("de\u0301veloppeur logiciel", "Développeur logiciel", True),
            ("engenheiro de automação", "Engenheiro de automac\u0327a\u0303o", True),
            ("développeur logiciel", "Développeur logiciel", True),
            ("développeur logiciel", "Developpeur logiciel", False),
            ("développeur logiciel", "xDe\u0301veloppeur logiciel", False),
            ("développeur logiciel", "De\u0301veloppeur logiciels", False),
            ("machine learning engineer", "ML Engineer", True),
            ("product manager", "Product-Manager", True),
            ("product manager", "Product Managers", False),
            ("développeur logiciel", "UX Designer", False),
        )
        for role, title, expected in cases:
            with self.subTest(role=role, title=title):
                p = profile(dict(self.p, roles=[role], skills=[]))
                j = job(dict(self.j, title=title, skills=[]), "demo")
                self.assertEqual(bool(features(p, j)), expected)
                self.assertEqual(matched_roles(p, j), [role] if expected else [])
                self.assertIsNone(features(p, dict(j, mode="onsite")))
                restricted = profile(dict(self.p, roles=[role], skills=[], locations=["Germany"]))
                self.assertIsNone(features(restricted, dict(j, remote_locations=["Canada"])))

    def test_role_combining_marks_are_not_word_boundaries(self):
        cases = (
            ("cafe", "Cafe\u0301 Manager", False),
            ("cafe", "Café Manager", False),
            ("analyst", "Cafe\u0301Analyst", False),
            ("analyst", "CaféAnalyst", False),
            ("analyst", "Analyst\u0338", False),
            ("analyst", "Analyst\u0338 / Analyst", True),
            ("café", "Cafe\u0301 Manager", True),
            ("cafe\u0301", "Café Manager", True),
            ("machine learning engineer", "ML Engineer\u0338", False),
            ("machine learning engineer", "ML Engineer", True),
            ("product manager", "Product-Manager", True),
            ("analyst", "Senior Analyst", True),
            ("analyst", "Analysts", False),
        )
        for role, title, expected in cases:
            with self.subTest(role=role, title=title):
                p = profile(dict(self.p, roles=[role], skills=[]))
                j = job(dict(self.j, title=title, skills=[]), "demo")
                self.assertEqual(bool(features(p, j)), expected)
                self.assertEqual(matched_roles(p, j), [role] if expected else [])
                self.assertIsNone(features(p, dict(j, mode="onsite")))
                restricted = profile(dict(self.p, roles=[role], skills=[], locations=["Paris"]))
                self.assertIsNone(features(restricted, dict(j, remote_locations=["London"])))

    def test_mark_boundary_upgrade_preserves_old_evidence_even_with_prior_identity_marker(self):
        self.s.save_profile("alice", dict(self.p, roles=[
            "product manager", "cafe", "analyst", "développeur logiciel"]))
        self.s.ingest("demo", [
            self.j,
            dict(self.j, id="false-only", title="Cafe\u0301 Manager", skills=[]),
            dict(self.j, id="fallback", title="Cafe\u0301 Manager", skills=["python"]),
            dict(self.j, id="mixed", title="De\u0301veloppeur logiciel / Analyst\u0338",
                 skills=["python"]),
        ])
        # Simulate the actual previous canonical matcher, including its
        # historical identity marker on the mixed-role recommendation.
        with patch("agent.matched_roles", side_effect=lambda p, j, **kw:
                   matched_roles(p, j, **dict(kw, mark_boundaries=False))):
            self.s.refresh()

        def by_job(store):
            return {r["job"]["id"]: r for r in store.recommendations("alice")}

        before = by_job(self.s)
        self.assertEqual(set(before), {"demo:one", "demo:false-only", "demo:fallback", "demo:mixed"})
        old = before["demo:mixed"]["recommendation_id"]
        self.assertEqual(before["demo:mixed"]["match_explanation"]["matched_role_phrases"],
                         ["analyst", "développeur logiciel"])
        self.s.feedback("alice", {"recommendation_id": old, "rating": 1})
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        restarted.refresh()
        after = by_job(restarted)
        self.assertEqual(set(after), set(before) - {"demo:false-only"})
        self.assertEqual(after["demo:one"], before["demo:one"])
        self.assertEqual(after["demo:fallback"]["score"], .58)
        self.assertEqual(after["demo:fallback"]["match_explanation"]["matched_role_phrases"], [])
        self.assertNotEqual(after["demo:fallback"]["recommendation_id"],
                            before["demo:fallback"]["recommendation_id"])
        self.assertNotEqual(after["demo:mixed"]["recommendation_id"], old)
        self.assertEqual(after["demo:mixed"]["match_explanation"]["matched_role_phrases"],
                         ["développeur logiciel"])
        with restarted.db(readonly=True) as db:
            self.assertEqual(json.loads(db.execute("SELECT features FROM recommendations WHERE id=?",
                                                  (old,)).fetchone()[0]),
                             ["role:analyst", "role:développeur logiciel", "skill:python"])
            self.assertEqual(db.execute("SELECT rec FROM ratings WHERE user=?", ("alice",)).fetchone()[0], old)
        restarted.refresh()
        self.assertEqual(by_job(restarted), after)

    def test_canonical_role_upgrade_preserves_old_rating_and_unaffected_identity(self):
        role = "développeur logiciel"
        self.s.save_profile("alice", dict(self.p, roles=["product manager", role]))
        self.s.ingest("demo", [
            self.j,
            dict(self.j, id="skill", title="De\u0301veloppeur logiciel", skills=["python"]),
            dict(self.j, id="new", title="De\u0301veloppeur logiciel", skills=[]),
        ])
        # Reproduce the pre-upgrade matcher, including its identity flags.
        with patch("agent.matched_roles", side_effect=lambda p, j, **kw:
                   matched_roles(p, j, normalize=kw.get("normalize", True),
                                 aliases=kw.get("aliases", True),
                                 extended_aliases=kw.get("extended_aliases", True), canonical=False)):
            self.s.refresh()
        def by_job(store):
            return {r["job"]["id"]: r for r in store.recommendations("alice")}
        before = by_job(self.s)
        self.assertEqual(set(before), {"demo:one", "demo:skill"})
        old = before["demo:skill"]["recommendation_id"]
        self.assertEqual(before["demo:skill"]["score"], .58)
        self.s.feedback("alice", {"recommendation_id": old, "rating": 1})
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        restarted.refresh()
        after = by_job(restarted)
        self.assertEqual(set(after), set(before) | {"demo:new"})
        self.assertEqual(after["demo:one"], before["demo:one"])
        self.assertNotEqual(after["demo:skill"]["recommendation_id"], old)
        self.assertEqual(after["demo:skill"]["score"], .98)
        self.assertEqual(after["demo:skill"]["match_explanation"]["matched_role_phrases"], [role])
        with restarted.db() as db:
            self.assertEqual(json.loads(db.execute("SELECT features FROM recommendations WHERE id=?",
                                                  (old,)).fetchone()[0]), ["skill:python"])
            self.assertEqual(db.execute("SELECT rec FROM ratings WHERE user=?", ("alice",)).fetchone()[0], old)
        restarted.refresh()
        self.assertEqual(by_job(restarted), after)

    def test_explicit_remote_locations_filter_without_inventing_eligibility(self):
        p = profile(dict(self.p, locations=[" Germany ", "FRANCE"]))
        for allowed, expected in ((["Germany"], True), (["France", "Spain"], True),
                                  (["Canada"], False), (["German"], False)):
            with self.subTest(allowed=allowed):
                j = job(dict(self.j, location="Canada", remote_locations=allowed), "demo")
                self.assertEqual(features(p, j) is not None, expected)
        normalized = job(dict(self.j, remote_locations=[" Germany ", "GERMANY", "France"]), "demo")
        self.assertEqual(normalized["remote_locations"], ["france", "germany"])
        legacy = job(dict(self.j, location="Canada"), "demo")
        self.assertNotIn("remote_locations", legacy)
        self.assertIsNotNone(features(p, legacy))
        self.assertIsNotNone(features(profile(self.p), normalized))
        self.assertIsNone(features(profile(dict(self.p, mode="onsite")), normalized))
        any_mode = profile(dict(self.p, mode="any", locations=["Germany"]))
        self.assertIsNone(features(any_mode, job(dict(self.j, mode="onsite", location="Canada"), "demo")))
        self.assertIsNotNone(features(any_mode, job(dict(self.j, mode="onsite", location="Germany"), "demo")))
        for invalid in ([], None, "Germany", [1], [" "], ["x"] * 51):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                job(dict(self.j, remote_locations=invalid), "demo")
        with self.assertRaises(ValueError):
            job(dict(self.j, mode="hybrid", remote_locations=["Germany"]), "demo")

    def test_canonical_locations_keep_explicit_eligibility_and_mode_filters(self):
        cases = (
            (["São Paulo"], "onsite", "Sa\u0303o Paulo", None, True),
            (["Sa\u0303o Paulo"], "hybrid", "São Paulo", None, True),
            (["Québec"], "remote", "Canada", ["Que\u0301bec"], True),
            (["Que\u0301bec"], "remote", "Canada", ["Québec"], True),
            (["Québec"], "remote", "Québec", ["France"], False),
            (["Québec"], "remote", "France", None, True),
            (["Québec"], "remote", "Canada", ["Quebec"], False),
            (["São Paulo"], "onsite", "Sao Paulo", None, False),
            (["São Paulo"], "onsite", "São Paulo State", None, False),
            (["Paris"], "onsite", "Ｐａｒｉｓ", None, False),
            (["France", "Québec"], "remote", "Canada", ["France", "Ontario"], True),
            ([], "remote", "Canada", ["France"], True),
            (["São Paulo"], "onsite", "São Paulo", None, True),
            (["Québec"], "remote", "Canada", ["Québec"], True),
        )
        for locations, mode, location, allowed, expected in cases:
            with self.subTest(locations=locations, mode=mode, location=location, allowed=allowed):
                p = profile(dict(self.p, mode="any", locations=locations))
                raw = dict(self.j, mode=mode, location=location)
                if allowed is not None:
                    raw["remote_locations"] = allowed
                j = job(raw, "demo")
                result = features(p, j)
                self.assertEqual(result is not None, expected)
                if expected:
                    self.assertEqual(result[0], ["role:product manager", "skill:python"])
                    self.assertAlmostEqual(result[1], .815)
                    self.assertEqual(result[2], ["python"])
                wrong_mode = "remote" if mode == "onsite" else "onsite"
                self.assertIsNone(features(dict(p, mode=wrong_mode), j))

    def test_canonical_location_upgrade_preserves_existing_identity_and_rating(self):
        self.s.save_profile("alice", dict(self.p, mode="any", locations=["Québec"]))
        self.s.save_profile("bob", dict(self.p, mode="any", locations=["France"]))
        self.s.ingest("demo", [
            dict(self.j, remote_locations=["Québec"]),
            dict(self.j, id="remote", remote_locations=["Que\u0301bec"]),
            dict(self.j, id="onsite", mode="onsite", location="Que\u0301bec"),
            dict(self.j, id="excluded", location="Québec", remote_locations=["France"]),
        ])
        def by_job(store, user):
            return {r["job"]["id"]: r["recommendation_id"] for r in store.recommendations(user)}
        # Exact pre-upgrade geography keys; all other ranking inputs unchanged.
        with patch("agent.location_keys", side_effect=set):
            self.s.refresh()
        before = by_job(self.s, "alice")
        self.assertEqual(set(before), {"demo:one"})
        self.s.feedback("alice", {"recommendation_id": before["demo:one"], "rating": 1})
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        restarted.refresh()
        after = by_job(restarted, "alice")
        self.assertEqual(set(after), {"demo:one", "demo:remote", "demo:onsite"})
        self.assertEqual(after["demo:one"], before["demo:one"])
        self.assertEqual(set(by_job(restarted, "bob")), {"demo:excluded"})
        with restarted.db() as db:
            self.assertEqual(db.execute("SELECT rec FROM ratings WHERE user=?",
                                        ("alice",)).fetchone()[0], before["demo:one"])
        restarted.refresh()
        self.assertEqual(by_job(restarted, "alice"), after)

    def test_canonical_skill_matching_preserves_source_partition(self):
        cases = (
            (["déploiement"], ["de\u0301ploiement"], ["de\u0301ploiement"]),
            (["de\u0301ploiement"], ["déploiement"], ["déploiement"]),
            (["réseaux"], ["re\u0301seaux", "sql"], ["re\u0301seaux"]),
            (["python"], ["python", "sql"], ["python"]),
            (["c++"], ["c"], []),
            (["déploiement"], ["deploiement"], []),
            (["python"], ["ｐｙｔｈｏｎ"], []),
            (["sql"], ["nosql"], []),
            ([], ["python"], []),
            (["déploiement", "de\u0301ploiement"], ["déploiement"], ["déploiement"]),
            (["déploiement"], ["déploiement", "de\u0301ploiement"],
             sorted(["déploiement", "de\u0301ploiement"])),
        )
        for skills, listed, expected in cases:
            with self.subTest(skills=skills, listed=listed):
                p = profile(dict(self.p, skills=skills))
                j = job(dict(self.j, skills=listed), "demo")
                f, base, matched = features(p, j)
                self.assertEqual(matched, expected)
                # The API partition retains raw source entries; scoring does not
                # reward duplicated canonical equivalents.
                from agent import scoring_skills, skill_scoring_counts
                self.assertEqual(f, ["role:product manager"] +
                                 ["skill:" + s for s in scoring_skills(expected)])
                numerator, denominator = skill_scoring_counts(expected, listed)
                self.assertAlmostEqual(base, min(.98, .65 + .33 * numerator / denominator))
                self.assertIsNone(features(dict(p, mode="onsite"), j))
                self.assertIsNone(features(dict(p, locations=["france"]),
                                           dict(j, remote_locations=["germany"])))
                skill_only = features(dict(p, roles=["unrelated"]), j)
                self.assertEqual(skill_only is not None, bool(expected))

    def test_duplicate_canonical_skills_do_not_distort_scoring(self):
        p = profile(dict(self.p, skills=["déploiement"]))
        for listed in (["déploiement", "sql"], ["déploiement", "de\u0301ploiement", "sql"],
                       ["déploiement", "réseaux"], ["déploiement", "réseaux", "re\u0301seaux"]):
            with self.subTest(listed=listed):
                j = job(dict(self.j, skills=listed), "demo")
                f, base, matched = features(p, j)
                self.assertEqual(f, ["role:product manager", "skill:déploiement"])
                self.assertAlmostEqual(base, .815)
                self.assertEqual(len(matched), 2 if "de\u0301ploiement" in listed else 1)
                self.assertAlmostEqual(score(base, f, {"skill:déploiement": .1}), .865)

    def test_distinct_skill_scoring_upgrade_preserves_history_and_client(self):
        from shortlist_client import match_labels, skill_detail_labels

        self.s.save_profile("alice", dict(self.p, skills=["déploiement"]))
        self.s.ingest("demo", [
            dict(self.j, skills=["déploiement", "de\u0301ploiement", "sql"]),
            dict(self.j, id="stable", skills=["déploiement", "sql"]),
        ])

        def by_job(store):
            return {r["job"]["id"]: r for r in store.recommendations("alice")}

        # Reproduce the previous scorer and its unversioned snapshot identity.
        with patch("agent.scoring_skills", side_effect=lambda matched: matched), patch(
                "agent.skill_scoring_counts", side_effect=lambda m, l: (len(m), len(l))):
            self.s.refresh()
        before = by_job(self.s)
        old = before["demo:one"]["recommendation_id"]
        self.assertAlmostEqual(before["demo:one"]["score"], .87)
        self.s.feedback("alice", {"recommendation_id": old, "rating": 1})
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        restarted.refresh()
        after = by_job(restarted)
        changed = after["demo:one"]
        self.assertNotEqual(changed["recommendation_id"], old)
        self.assertAlmostEqual(changed["score"], .815)
        self.assertEqual(after["demo:stable"], before["demo:stable"])
        self.assertEqual(changed["matched_skills"], before["demo:one"]["matched_skills"])
        self.assertEqual(changed["match_explanation"]["matched_skill_count"], 2)
        self.assertEqual(changed["match_explanation"]["distinct_skill_scoring"],
                         {"matched": 1, "listed": 2})
        for lang in ("en", "ru"):
            self.assertEqual(len(match_labels(changed, lang)), 3)
            self.assertEqual(len(skill_detail_labels(changed, lang)), 2)
        with restarted.db() as db:
            row = db.execute("SELECT features,base,snapshot FROM recommendations WHERE id=?",
                             (old,)).fetchone()
            self.assertAlmostEqual(row["base"], .87)
            self.assertNotIn("skill_scoring_counts", json.loads(row["snapshot"]))
            self.assertEqual(len(json.loads(row["features"])), 3)
            self.assertEqual(db.execute("SELECT rec FROM ratings WHERE user=?",
                                        ("alice",)).fetchone()[0], old)
        restarted.refresh()
        self.assertEqual(by_job(restarted), after)

    def test_canonical_skill_upgrade_preserves_old_evidence_and_client_partition(self):
        from shortlist_client import match_labels, skill_detail_labels

        self.s.save_profile("alice", dict(self.p, skills=["python", "déploiement"]))
        self.s.save_profile("bob", dict(self.p, roles=["unrelated"], skills=["deploiement"]))
        self.s.ingest("demo", [
            self.j,
            dict(self.j, id="changed", skills=["de\u0301ploiement", "sql"]),
            dict(self.j, id="new", title="Unrelated specialist", skills=["de\u0301ploiement"]),
        ])

        def by_job(store, user):
            return {r["job"]["id"]: r for r in store.recommendations(user)}

        # Reproduce the pre-upgrade skill matcher and its original IDs.
        with patch("agent.matched_skills", side_effect=lambda p, j:
                   sorted(set(p["skills"]) & set(j["skills"]))):
            self.s.refresh()
        before = by_job(self.s, "alice")
        self.assertEqual(set(before), {"demo:one", "demo:changed"})
        old = before["demo:changed"]["recommendation_id"]
        self.assertEqual(before["demo:changed"]["matched_skills"], [])
        self.s.feedback("alice", {"recommendation_id": old, "rating": 1})
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        restarted.refresh()
        after = by_job(restarted, "alice")
        self.assertEqual(set(after), set(before) | {"demo:new"})
        self.assertEqual(after["demo:one"], before["demo:one"])
        changed = after["demo:changed"]
        self.assertNotEqual(changed["recommendation_id"], old)
        self.assertEqual(changed["matched_skills"], ["de\u0301ploiement"])
        self.assertEqual(changed["missing_or_unlisted_skills"], ["sql"])
        self.assertEqual(changed["match_explanation"]["listed_skill_coverage"], .5)
        self.assertGreater(changed["score"], before["demo:changed"]["score"])
        for lang in ("en", "ru"):
            self.assertTrue(match_labels(changed, lang))
            self.assertEqual(len(skill_detail_labels(changed, lang)), 2)
        self.assertEqual(set(by_job(restarted, "bob")), {"demo:new"})
        self.assertEqual(by_job(restarted, "bob")["demo:new"]["matched_skills"], [])
        with restarted.db() as db:
            row = db.execute("SELECT features,snapshot FROM recommendations WHERE id=?", (old,)).fetchone()
            self.assertEqual(json.loads(row["features"]), ["role:product manager"])
            self.assertEqual(json.loads(row["snapshot"])["matched_skills"], [])
            self.assertEqual(db.execute("SELECT rec FROM ratings WHERE user=?", ("alice",)).fetchone()[0], old)
        restarted.refresh()
        self.assertEqual(by_job(restarted, "alice"), after)

    @patch("agent.time.time", return_value=1700000000)
    def test_remote_restriction_source_edit_invalidates_and_preserves_history(self, clock):
        self.s.save_profile("alice", dict(self.p, locations=["Germany"]))
        self.s.save_profile("bob", dict(self.p, locations=["Canada"]))
        self.s.save_profile("charlie", self.p)
        self.s.ingest("demo", [dict(self.j, location="Canada")])
        self.s.refresh()
        old = self.s.recommendations("alice")[0]
        self.s.feedback("alice", {"recommendation_id": old["recommendation_id"], "rating": 1})
        restricted = dict(self.j, location="Canada", remote_locations=["Canada"])
        self.s.ingest("demo", [restricted])
        for user in ("alice", "bob", "charlie"):
            self.assertEqual(self.s.recommendations(user), [])
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        restarted.refresh()
        self.assertEqual(restarted.recommendations("alice"), [])
        for user in ("bob", "charlie"):
            rec = restarted.recommendations(user)[0]
            self.assertEqual(rec["job"]["remote_locations"], ["canada"])
        before = restarted.recommendations("bob")
        # Keep the same controlled clock through subsequent rollback assertions.
        # Restoring wall time here would make the renewed receipt future-dated.
        clock.return_value += 1
        restarted.ingest("demo", [dict(restricted, remote_locations=[" CANADA ", "Canada"])])
        repeated = restarted.recommendations("bob")
        self.assertEqual(repeated[0]["source_freshness"]["timestamp"], before[0]["source_freshness"]["timestamp"] + 1)
        self.assertEqual([{k: v for k, v in rec.items() if k != "source_freshness"} for rec in repeated],
                         [{k: v for k, v in rec.items() if k != "source_freshness"} for rec in before])
        before = repeated
        with self.assertRaises(ValueError):
            restarted.ingest("demo", [dict(self.j, remote_locations=["Germany"]),
                                      dict(self.j, id="invalid", remote_locations=[])])
        self.assertEqual(restarted.recommendations("bob"), before)
        restarted.feedback("alice", {"recommendation_id": old["recommendation_id"], "outcome": "interview"})
        self.assertEqual(restarted.status("alice")["outcomes"], {"interview": 1})
        clock.return_value += 1
        restarted.ingest("demo", [dict(restricted, remote_locations=["Germany"])])
        self.assertEqual(restarted.recommendations("bob"), [])
        restarted.refresh()
        self.assertEqual(restarted.recommendations("bob"), [])
        new = restarted.recommendations("alice")[0]
        self.assertNotEqual(new["recommendation_id"], old["recommendation_id"])
        self.assertEqual(new["job"]["remote_locations"], ["germany"])
        clock.return_value += 1
        restarted.ingest("demo", [dict(self.j, location="Canada")])
        restarted.refresh()
        self.assertEqual(restarted.recommendations("alice")[0]["recommendation_id"], old["recommendation_id"])

    def test_match_explanation_distinguishes_role_and_skill_evidence(self):
        self.s.save_profile("alice", self.p)
        self.s.save_profile("bob", dict(self.p, roles=["data analyst"]))
        self.s.ingest("demo", [self.j,
                               dict(self.j, id="role-only", skills=[]),
                               dict(self.j, id="skill-only", title="Data Analyst", skills=["python"])])
        self.s.refresh()
        def by_job(store, user):
            return {r["job"]["id"]: r for r in store.recommendations(user)}
        before = by_job(self.s, "alice")
        both = before["demo:one"]["match_explanation"]
        self.assertEqual(both, {"matched_role_phrases": ["product manager"],
                                "matched_skill_count": 1, "listed_skill_count": 2,
                                "listed_skill_coverage": .5, "baseline_score": .815,
                                "personalization_adjustment": 0.0,
                                "score_kind": "heuristic_relevance_not_probability"})
        role = before["demo:role-only"]["match_explanation"]
        self.assertEqual(role["matched_role_phrases"], ["product manager"])
        self.assertEqual(role["listed_skill_count"], 0)
        self.assertIsNone(role["listed_skill_coverage"])
        skill = before["demo:skill-only"]["match_explanation"]
        self.assertEqual(skill["matched_role_phrases"], [])
        self.assertEqual(skill["listed_skill_coverage"], 1.0)
        self.assertEqual(skill["baseline_score"], .58)
        self.assertEqual(by_job(self.s, "bob")["demo:skill-only"]["match_explanation"]
                         ["matched_role_phrases"], ["data analyst"])
        # Existing persisted snapshots never need a schema migration.
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        self.assertEqual(by_job(restarted, "alice"), before)
        self.s.ingest("demo", [dict(self.j, skills=["sql"])])
        self.assertNotIn("demo:one", by_job(self.s, "alice"))
        self.s.refresh()
        revised = by_job(self.s, "alice")["demo:one"]["match_explanation"]
        self.assertEqual(revised["listed_skill_coverage"], 0.0)
        self.assertEqual(revised["matched_role_phrases"], ["product manager"])

    def test_match_explanation_reports_stored_clipped_personalization(self):
        self.s.save_profile("alice", self.p)
        self.s.save_profile("bob", self.p)
        self.s.ingest("demo", [dict(self.j, skills=["python"])])
        self.s.refresh()
        old = self.s.recommendations("alice")[0]
        # Synthetic incumbent, not measured learning evidence. Refresh uses this
        # unchanged-evidence model to exercise score clipping and attribution.
        with self.s.db() as db:
            db.execute("UPDATE models SET weights=?,version=? WHERE user=?",
                       (json.dumps({"bias": .25}), digest({"bias": .25}), "alice"))
        self.assertEqual(self.s.recommendations("alice")[0], old)
        self.s.refresh()
        rec = self.s.recommendations("alice")[0]
        explanation = rec["match_explanation"]
        self.assertEqual(rec["score"], .99)
        self.assertEqual(explanation["baseline_score"], .98)
        self.assertEqual(explanation["personalization_adjustment"], .01)
        self.assertEqual(self.s.recommendations("bob")[0]["match_explanation"]
                         ["personalization_adjustment"], 0.0)
        self.assertNotEqual(old["recommendation_id"], rec["recommendation_id"])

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

    def test_profile_normalized_unicode_terms_respect_candidate_contract(self):
        for field in ("roles", "skills", "locations"):
            for term, valid in (("ß" * 50, True), ("ß" * 51, False),
                                ("ﬃ" * 33, True), ("ﬃ" * 34, False),
                                ("a" * 100, True), ("a" * 101, False)):
                with self.subTest(field=field, size=len(term), prefix=term[0]):
                    raw = dict(self.p, **{field: [term]})
                    if not valid:
                        with self.assertRaises(ValueError):
                            profile(raw)
                        continue
                    normalized = profile(raw)
                    self.assertLessEqual(len(normalized[field][0]), 100)
                    self.assertEqual(profile(normalized), normalized)

    def test_expanding_unicode_profile_edit_preserves_current_shortlist(self):
        self.s.save_profile("alice", self.p)
        self.s.ingest("demo", [self.j])
        self.s.refresh()
        before = self.s.get_profile("alice")
        shortlist = self.s.recommendations("alice")
        self.assertTrue(shortlist)
        for field in ("roles", "skills", "locations"):
            with self.subTest(field=field):
                invalid = dict(before["profile"], **{field: ["ß" * 51]})
                with self.assertRaises(ValueError):
                    self.s.edit_profile("alice", {
                        "profile": invalid,
                        "expected_profile_version": before["profile_version"]})
                self.assertEqual(self.s.get_profile("alice"), before)
                self.assertEqual(self.s.recommendations("alice"), shortlist)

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

    def test_damaged_current_snapshot_or_source_does_not_hide_healthy_shortlist(self):
        from agent import CurrentRatingConflict

        self.s.save_profile("alice", self.p)
        self.s.save_profile("bob", self.p)
        self.s.ingest("demo", [self.j, dict(self.j, id="two")])
        self.s.refresh()

        def current(user="alice"):
            return {item["job"]["id"]: item for item in self.s.recommendations(user)}

        original = current()["demo:one"]
        rid = original["recommendation_id"]
        rating = {"recommendation_id": rid, "rating": 1,
                  "expected_rating_version": original["rating_version"]}
        with self.s.db() as db:
            row = db.execute("SELECT snapshot,features FROM recommendations WHERE id=?", (rid,)).fetchone()
            snapshot, evidence = row["snapshot"], row["features"]
            payload = db.execute("SELECT payload FROM jobs WHERE id='demo:one'").fetchone()[0]

        for column, broken in (("snapshot", "{"), ("snapshot", "[]"),
                               ("snapshot", "{}"), ("features", "[2]"),
                               ("features", "{")):
            with self.subTest(column=column, broken=broken):
                with self.s.db() as db:
                    db.execute("UPDATE recommendations SET " + column + "=? WHERE id=?", (broken, rid))
                self.assertEqual(set(current()), {"demo:two"})
                self.assertEqual(set(current("bob")), {"demo:one", "demo:two"})
                self.assertEqual(self.s.recommendation_view("alice")["matching_state"], "ready")
                self.assertEqual(self.s.recommendation_view("alice")["shortlist_invalid_records"], 1)
                self.assertNotIn("shortlist_invalid_records", self.s.recommendation_view("bob"))
                with self.assertRaises(CurrentRatingConflict):
                    self.s.feedback("alice", rating, current_rating=True)
                with self.s.db() as db:
                    self.assertEqual(db.execute("SELECT " + column + " FROM recommendations WHERE id=?",
                                                (rid,)).fetchone()[0], broken)
                    db.execute("UPDATE recommendations SET snapshot=?,features=? WHERE id=?",
                               (snapshot, evidence, rid))
                self.assertEqual(current()["demo:one"], original)

        with self.s.db() as db:
            db.execute("UPDATE jobs SET payload=? WHERE id='demo:one'", ("{",))
        self.assertEqual(set(current()), {"demo:two"})
        self.assertEqual(set(current("bob")), {"demo:two"})
        for user in ("alice", "bob"):
            self.assertEqual(self.s.recommendation_view(user)["shortlist_invalid_records"], 1)
        with self.assertRaises(CurrentRatingConflict):
            self.s.feedback("alice", rating, current_rating=True)
        with self.s.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM ratings").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT payload FROM jobs WHERE id='demo:one'").fetchone()[0], "{")
            db.execute("UPDATE jobs SET payload=? WHERE id='demo:one'", (payload,))
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        self.assertEqual(restarted.recommendations("alice"), self.s.recommendations("alice"))
        self.assertEqual(current()["demo:one"], original)
        self.assertEqual(restarted.feedback("alice", rating, current_rating=True), {"accepted": True})


    def test_refresh_isolates_damaged_candidate_preferences(self):
        from agent import CurrentRatingConflict

        for user in ("alice", "bob"):
            self.s.save_profile(user, self.p)
        self.s.ingest("demo", [self.j])
        self.s.refresh()
        alice = self.s.recommendations("alice")[0]
        bob = self.s.recommendations("bob")
        rid = alice["recommendation_id"]
        rating = {"recommendation_id": rid, "rating": 1,
                  "expected_rating_version": alice["rating_version"]}
        self.s.feedback("alice", {"recommendation_id": rid, "outcome": "interview"})
        with self.s.db() as db:
            raw, rev = db.execute("SELECT payload,rev FROM profiles WHERE user='alice'").fetchone()
        p = json.loads(raw)
        damaged = [(bad, rev) for bad in ("{", "[]", "{}")]
        damaged += [(json.dumps(dict(p, **change)), rev) for change in (
            {"roles": [4]}, {"roles": []}, {"mode": []}, {"paused": 1},
            {"skills": ["sql"]}, {"roles": [chr(0xd800)]}, {"locations": "x"})]
        damaged.append((raw, "bad"))
        for payload, version in damaged:
            with self.subTest(payload=payload, version=version):
                with self.s.db() as db:
                    db.execute("UPDATE profiles SET payload=?,rev=? WHERE user='alice'",
                               (payload, version))
                self.assertEqual(self.s.recommendations("alice"), [])
                with self.assertRaises(CurrentRatingConflict):
                    self.s.feedback("alice", rating, current_rating=True)
                token = self.s.begin_automatic_attempt()
                self.s.refresh(feed_results={}, attempt_token=token)
                restarted = Store(self.s.path)
                view = restarted.recommendation_view("alice")
                self.assertEqual(view["matching_state"], "awaiting_refresh")
                self.assertIs(view["profile_integrity_degraded"], True)
                self.assertIsNone(view["matching_cycle"])
                self.assertEqual(view["recommendations"], [])
                other = restarted.recommendation_view("bob")
                self.assertEqual(other["recommendations"], bob)
                self.assertEqual(other["automatic_matching_attempt"]["state"], "completed")
                self.assertNotIn("profile_integrity_degraded", other)
                self.assertEqual(restarted.status("alice")["outcomes"], {"interview": 1})
                with restarted.db() as db:
                    self.assertIsNone(db.execute(
                        "SELECT token FROM matching_refresh_versions WHERE user='alice'").fetchone())
                    self.assertEqual(tuple(db.execute(
                        "SELECT payload,rev FROM profiles WHERE user='alice'").fetchone()),
                        (payload, version))
                restarted.save_profile("alice", self.p)
                self.assertEqual(restarted.recommendation_view("alice")["matching_state"],
                                 "awaiting_refresh")
                restarted.refresh()
                self.assertEqual(restarted.recommendations("alice")[0]["recommendation_id"], rid)
                self.assertNotIn("profile_integrity_degraded", restarted.recommendation_view("alice"))

    def test_refresh_isolates_damaged_stored_source_jobs(self):
        self.s.save_profile("alice", self.p)
        self.s.save_profile("bob", self.p)
        self.s.save_profile("carol", dict(self.p, roles=["unrelated"], skills=[]))
        self.s.save_profile("paused", dict(self.p, paused=True))
        self.s.ingest("demo", [self.j, dict(self.j, id="two"), dict(self.j, id="closed", active=False)])
        self.s.refresh()
        original = self.s.recommendations("alice")
        with self.s.db() as db:
            payload = db.execute("SELECT payload FROM jobs WHERE id='demo:one'").fetchone()[0]
        j = json.loads(payload)
        broken = ["{", "[]", "{}"] + [json.dumps(dict(j, **change)) for change in (
            {"id": "demo:other"}, {"source": "wrong"}, {"mode": []}, {"active": 1},
            {"title": 5}, {"skills": [5]}, {"remote_locations": []},
            {"company": chr(0xd800)}, {"location": None})]
        for raw in broken:
            with self.subTest(raw=raw):
                with self.s.db() as db:
                    db.execute("UPDATE jobs SET payload=? WHERE id='demo:one'", (raw,))
                token = self.s.begin_automatic_attempt()
                self.s.refresh(feed_results={}, attempt_token=token)
                for user in ("alice", "bob"):
                    view = self.s.recommendation_view(user)
                    self.assertEqual([v["job"]["id"] for v in view["recommendations"]], ["demo:two"])
                    self.assertIs(view["source_integrity_degraded"], True)
                    self.assertEqual(view["automatic_matching_attempt"]["state"], "completed")
                empty = self.s.recommendation_view("carol")
                self.assertEqual(empty["matching_state"], "no_current_matches")
                self.assertIs(empty["source_integrity_degraded"], True)
                for user in ("paused", "missing"):
                    self.assertNotIn("source_integrity_degraded", self.s.recommendation_view(user))
                with self.s.db() as db:
                    self.assertEqual(db.execute("SELECT payload FROM jobs WHERE id='demo:one'").fetchone()[0], raw)
                    db.execute("UPDATE jobs SET payload=? WHERE id='demo:one'", (payload,))
                self.s.refresh()
                self.assertNotIn("source_integrity_degraded", self.s.recommendation_view("alice"))
                self.assertEqual([v["recommendation_id"] for v in self.s.recommendations("alice")],
                                 [v["recommendation_id"] for v in original])
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        self.assertNotIn("source_integrity_degraded", restarted.recommendation_view("alice"))

    def test_matching_and_current_rating_check_revision_bound_payload_evidence(self):
        from agent import CurrentRatingConflict

        self.s.save_profile("alice", self.p)
        self.s.save_profile("bob", self.p)
        original = dict(self.j, source_revision=2)
        self.s.ingest("demo", [original, dict(self.j, id="two")])
        self.s.refresh()
        first = next(r for r in self.s.recommendations("alice") if r["job"]["id"] == "demo:one")
        rating = {"recommendation_id": first["recommendation_id"], "rating": 1,
                  "expected_rating_version": first["rating_version"]}
        with self.s.db() as db:
            payload = db.execute("SELECT payload FROM jobs WHERE id='demo:one'").fetchone()[0]
            proof = db.execute("SELECT digest FROM job_source_payload_digests "
                               "WHERE id='demo:one'").fetchone()[0]
        for damaged in (dict(json.loads(payload), title="Product Manager II"),
                        dict(json.loads(payload), active=False)):
            with self.subTest(damaged=damaged):
                raw = json.dumps(damaged, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                with self.s.db() as db:
                    db.execute("UPDATE jobs SET payload=? WHERE id='demo:one'", (raw,))
                for user in ("alice", "bob"):
                    view = self.s.recommendation_view(user)
                    self.assertEqual([r["job"]["id"] for r in view["recommendations"]], ["demo:two"])
                    self.assertEqual(view["shortlist_invalid_records"], 1)
                with self.assertRaises(CurrentRatingConflict):
                    self.s.feedback("alice", rating, current_rating=True)
                self.s.refresh()
                for user in ("alice", "bob"):
                    view = self.s.recommendation_view(user)
                    self.assertEqual([r["job"]["id"] for r in view["recommendations"]], ["demo:two"])
                    self.assertIs(view["source_integrity_degraded"], True)
                with self.s.db() as db:
                    self.assertEqual(db.execute("SELECT payload FROM jobs WHERE id='demo:one'").fetchone()[0], raw)
                restarted = Store(self.s.path)
                self.assertEqual(restarted.ingest_report("demo", [original])["new_or_changed"], 1)
                restarted.refresh()
                restored = restarted.recommendation_view("alice")
                self.assertNotIn("source_integrity_degraded", restored)
                self.assertEqual(next(r for r in restored["recommendations"] if r["job"]["id"] == "demo:one")
                                 ["recommendation_id"], first["recommendation_id"])
        # A wrong digest with an otherwise unchanged payload must also block rating.
        with self.s.db() as db:
            db.execute("UPDATE job_source_payload_digests SET digest='bad' WHERE id='demo:one'")
        with self.assertRaises(CurrentRatingConflict):
            self.s.feedback("alice", rating, current_rating=True)
        self.assertEqual(self.s.recommendation_view("alice")["shortlist_invalid_records"], 1)
        with self.s.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM ratings").fetchone()[0], 0)
            db.execute("UPDATE job_source_payload_digests SET digest=? WHERE id='demo:one'", (proof,))
            # Old code can legitimately advance a revision without recording a new proof.
            db.execute("UPDATE job_source_revisions SET revision=3 WHERE id='demo:one'")
        self.s.refresh()
        self.assertNotIn("source_integrity_degraded", self.s.recommendation_view("alice"))
        self.assertEqual(self.s.feedback("alice", rating, current_rating=True), {"accepted": True})
        # A genuine source closure is an ordinary exclusion, not corruption.
        self.s.ingest("demo", [dict(original, source_revision=4, active=False)])
        view = self.s.recommendation_view("alice")
        self.assertEqual([r["job"]["id"] for r in view["recommendations"]], ["demo:two"])
        self.assertNotIn("shortlist_invalid_records", view)
        self.s.refresh()
        self.assertNotIn("source_integrity_degraded", self.s.recommendation_view("alice"))

    def test_damaged_numeric_shortlist_scores_are_hidden_and_cannot_be_rated(self):
        from agent import CurrentRatingConflict, unit_score
        import json

        self.s.save_profile("alice", self.p)
        self.s.save_profile("bob", self.p)
        self.s.ingest("demo", [self.j, dict(self.j, id="two")])
        self.s.refresh()

        def current(user="alice"):
            return {item["job"]["id"]: item for item in self.s.recommendations(user)}

        original = current()["demo:one"]
        rid = original["recommendation_id"]
        rating = {"recommendation_id": rid, "rating": 1,
                  "expected_rating_version": original["rating_version"]}
        with self.s.db() as db:
            row = db.execute("SELECT base,score FROM recommendations WHERE id=?", (rid,)).fetchone()
            baseline, final = row["base"], row["score"]

        for column in ("base", "score"):
            for broken in ("invalid", b"invalid", -0.1, 1.1, float("inf"), float("-inf")):
                with self.subTest(column=column, broken=broken):
                    with self.s.db() as db:
                        db.execute("UPDATE recommendations SET " + column + "=? WHERE id=?", (broken, rid))
                    self.assertEqual(set(current()), {"demo:two"})
                    self.assertEqual(set(current("bob")), {"demo:one", "demo:two"})
                    view = self.s.recommendation_view("alice")
                    self.assertEqual(view["matching_state"], "ready")
                    self.assertEqual(view["shortlist_invalid_records"], 1)
                    self.assertNotIn("shortlist_invalid_records", self.s.recommendation_view("bob"))
                    json.dumps(view, allow_nan=False)
                    with self.assertRaises(CurrentRatingConflict):
                        self.s.feedback("alice", rating, current_rating=True)
                    with self.s.db() as db:
                        self.assertEqual(db.execute("SELECT COUNT(*) FROM ratings").fetchone()[0], 0)
                        self.assertEqual(db.execute("SELECT " + column + " FROM recommendations WHERE id=?",
                                                    (rid,)).fetchone()[0], broken)
                        db.execute("UPDATE recommendations SET base=?,score=? WHERE id=?",
                                   (baseline, final, rid))
                    self.assertEqual(current()["demo:one"], original)

        for value in (float("nan"), True, None):
            self.assertFalse(unit_score(value))
        for value in (0, 1, 0.5):
            self.assertTrue(unit_score(value))
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        self.assertEqual(restarted.recommendations("alice"), self.s.recommendations("alice"))
        self.assertEqual(restarted.feedback("alice", rating, current_rating=True), {"accepted": True})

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

    def test_source_revision_blocks_late_reopen_and_stale_freshness(self):
        start = 1700000000
        day = 86400
        with patch("agent.time.time", return_value=start):
            self.s.save_profile("alice", self.p)
            self.s.ingest("demo", [dict(self.j, source_revision=1)])
            self.s.refresh()
            old = self.s.recommendations("alice")[0]
            self.s.feedback("alice", {"recommendation_id": old["recommendation_id"], "rating": 1})
            self.s.ingest("demo", [dict(self.j, source_revision=2, active=False)])
            self.assertEqual(self.s.recommendations("alice"), [])
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        with patch("agent.time.time", return_value=start + day):
            self.assertEqual(restarted.ingest("demo", [dict(self.j, source_revision=1)]), 0)
            restarted.refresh()
            self.assertEqual(restarted.recommendations("alice"), [])
            self.assertEqual(restarted.ingest("demo", [dict(self.j, source_revision=3)]), 1)
            restarted.refresh()
            reopened = restarted.recommendations("alice")[0]
            self.assertEqual(reopened["recommendation_id"], old["recommendation_id"])
            self.assertNotIn("source_revision", reopened["job"])
            self.assertEqual(restarted.ingest("demo", [dict(self.j, source_revision=4)]), 1)
            self.assertEqual(restarted.recommendations("alice")[0]["recommendation_id"],
                             reopened["recommendation_id"])
        with patch("agent.time.time", return_value=start + 16 * day):
            self.assertEqual(restarted.ingest("demo", [dict(self.j, source_revision=3)]), 0)
            restarted.refresh()
            self.assertEqual(restarted.recommendations("alice"), [])
            with restarted.db() as db:
                self.assertEqual(db.execute("SELECT seen FROM jobs WHERE id='demo:one'").fetchone()[0],
                                 start + day)
                self.assertEqual(db.execute("SELECT rec FROM ratings WHERE user='alice'").fetchone()[0],
                                 old["recommendation_id"])
            self.assertEqual(restarted.ingest("demo", [dict(self.j, source_revision=4)]), 1)
            restarted.refresh()
            self.assertEqual(len(restarted.recommendations("alice")), 1)

    def test_source_revision_validation_isolation_and_atomic_conflicts(self):
        self.s.ingest("demo", [self.j])  # Legacy ingestion remains supported until opt-in.
        self.s.ingest("demo", [dict(self.j, source_revision=2, active=False)])
        self.s.ingest("other", [self.j])
        for bad in (None, False, 0, -1, 2**63, 1.5, "2"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.s.ingest("demo", [dict(self.j, id="invalid", source_revision=bad)])
        for conflict in (self.j, dict(self.j, source_revision=2, active=True)):
            with self.assertRaises(ValueError):
                self.s.ingest("demo", [dict(self.j, id="new", source_revision=1), conflict])
            with self.s.db() as db:
                self.assertIsNone(db.execute("SELECT id FROM jobs WHERE id='demo:new'").fetchone())
                self.assertIsNone(db.execute("SELECT id FROM job_source_revisions WHERE id='demo:new'").fetchone())
                self.assertIsNone(db.execute("SELECT id FROM jobs WHERE id='demo:invalid'").fetchone())
        self.assertEqual(self.s.ingest("demo", [dict(self.j, source_revision=2, active=False)]), 1)
        self.assertEqual(self.s.ingest("demo", [dict(self.j, source_revision=1),
                                               dict(self.j, id="new")]), 1)
        self.s.save_profile("alice", self.p)
        self.s.refresh()
        self.assertEqual({r["job"]["id"] for r in self.s.recommendations("alice")},
                         {"other:one", "demo:new"})

    def test_same_revision_repair_requires_recorded_payload_evidence(self):
        self.s.save_profile("alice", self.p)
        observed = 1700000000
        original = dict(self.j, source_revision=2, source_observed_at=observed)
        with patch("agent.time.time", return_value=observed):
            self.s.ingest("demo", [original])
            self.s.refresh()
            rec = self.s.recommendations("alice")[0]["recommendation_id"]
        with self.s.db() as db:
            payload = db.execute("SELECT payload FROM jobs WHERE id='demo:one'").fetchone()[0]
        for damaged in ("{", json.dumps(dict(json.loads(payload), active=False)), None):
            with self.subTest(damaged=damaged):
                with self.s.db() as db:
                    if damaged is None:
                        db.execute("DELETE FROM jobs WHERE id='demo:one'")
                    else:
                        db.execute("UPDATE jobs SET payload=? WHERE id='demo:one'", (damaged,))
                restarted = Store(self.s.path)
                with patch("agent.time.time", return_value=observed + 10):
                    # A conflict, missing observation or old observation cannot repair.
                    conflict = dict(original, active=False)
                    for invalid in (conflict, dict(original, source_observed_at=observed-1),
                                    dict(self.j, source_revision=2)):
                        with self.assertRaises(ValueError):
                            restarted.ingest("demo", [dict(original, id="rollback"), invalid])
                    self.assertEqual(restarted.ingest("demo", [dict(self.j, source_revision=1)]), 0)
                    report = restarted.ingest_report("demo", [original])
                    self.assertEqual(report, {"received": 1, "ingested": 1, "ignored_stale": 0,
                                              "unchanged": 0, "new_or_changed": 1})
                    restarted.refresh()
                    self.assertEqual(restarted.recommendations("alice")[0]["recommendation_id"], rec)
                    self.assertEqual(restarted.ingest_report("demo", [original])["unchanged"], 1)
                with restarted.db() as db:
                    self.assertIsNone(db.execute("SELECT id FROM jobs WHERE id='demo:rollback'").fetchone())
                    self.assertIsNone(db.execute(
                        "SELECT id FROM job_source_payload_digests WHERE id='demo:rollback'").fetchone())
                    self.assertEqual(db.execute("SELECT payload FROM jobs WHERE id='demo:one'").fetchone()[0], payload)
                    self.assertEqual(db.execute("SELECT observed_at FROM job_source_observations "
                                                "WHERE id='demo:one'").fetchone()[0], observed)

    def test_revision_payload_evidence_does_not_guess_legacy_or_rollback_content(self):
        original = dict(self.j, source_revision=2)
        self.s.ingest("demo", [original])
        # Simulate upgrade from an old schema without evidence.
        with self.s.db() as db:
            db.execute("DROP TABLE job_source_payload_digests")
            payload = db.execute("SELECT payload FROM jobs WHERE id='demo:one'").fetchone()[0]
            db.execute("UPDATE jobs SET payload='{' WHERE id='demo:one'")
        restarted = Store(self.s.path)
        with self.assertRaises(ValueError):
            restarted.ingest("demo", [original])
        with restarted.db() as db:
            db.execute("UPDATE jobs SET payload=? WHERE id='demo:one'", (payload,))
        self.assertEqual(restarted.ingest_report("demo", [original])["unchanged"], 1)
        # A rollback writer may legitimately advance the revision without a digest.
        closed_payload = json.dumps(dict(json.loads(payload), active=False),
                                    sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        with restarted.db() as db:
            db.execute("UPDATE jobs SET payload=? WHERE id='demo:one'", (closed_payload,))
            db.execute("UPDATE job_source_revisions SET revision=3 WHERE id='demo:one'")
        with self.assertRaises(ValueError):
            restarted.ingest("demo", [dict(original, source_revision=3)])
        closed = dict(original, source_revision=3, active=False)
        self.assertEqual(restarted.ingest_report("demo", [closed])["unchanged"], 1)
        # A locally modified but valid-shaped payload cannot authorize a conflict.
        with restarted.db() as db:
            db.execute("UPDATE jobs SET payload=? WHERE id='demo:one'", (payload,))
        with self.assertRaises(ValueError):
            restarted.ingest("demo", [dict(original, source_revision=3)])
        self.assertEqual(restarted.ingest("demo", [closed]), 1)
        self.assertEqual(restarted.ingest("demo", [dict(original, source_revision=4)]), 1)

    def test_ingest_report_distinguishes_empty_stale_and_mixed_batches(self):
        self.assertEqual(self.s.ingest_report("demo", []),
                         {"received": 0, "ingested": 0, "ignored_stale": 0, "unchanged": 0, "new_or_changed": 0})
        self.assertEqual(self.s.ingest("demo", [dict(self.j, source_revision=2)]), 1)
        stale = dict(self.j, source_revision=1, active=False)
        self.assertEqual(self.s.ingest_report("demo", [stale]),
                         {"received": 1, "ingested": 0, "ignored_stale": 1, "unchanged": 0, "new_or_changed": 0})
        self.assertEqual(self.s.ingest_report("demo", [
            stale, dict(self.j, id="new"), dict(self.j, id="versioned", source_revision=3)]),
            {"received": 3, "ingested": 2, "ignored_stale": 1, "unchanged": 0, "new_or_changed": 2})
        self.assertEqual(self.s.ingest_report("demo", [dict(self.j, source_revision=2)]),
                         {"received": 1, "ingested": 1, "ignored_stale": 0, "unchanged": 1, "new_or_changed": 0})
        with self.assertRaises(ValueError):
            self.s.ingest_report("demo", [
                dict(self.j, id="rollback"), dict(self.j, source_revision=2, active=False)])
        with self.s.db() as db:
            self.assertIsNone(db.execute("SELECT id FROM jobs WHERE id='demo:rollback'").fetchone())
        self.assertEqual(self.s.ingest("demo", [stale]), 0)

    def test_ingest_report_repeat_normalization_revision_and_restart(self):
        with patch("agent.time.time", return_value=100):
            self.assertEqual(self.s.ingest("demo", [dict(self.j, source_revision=2)]), 1)
            self.s.ingest("demo", [dict(self.j, id="legacy")])
        restarted = Store(self.s.path)
        normalized = dict(self.j, source_revision=3, skills=["SQL", "Python"],
                          title=" Product  Manager ")
        with patch("agent.time.time", return_value=200):
            report = restarted.ingest_report("demo", [
                normalized, dict(self.j, id="legacy"), dict(self.j, id="new"),
            ])
        self.assertEqual(report, {"received": 3, "ingested": 3, "ignored_stale": 0,
                                  "unchanged": 2, "new_or_changed": 1})
        with restarted.db() as db:
            self.assertEqual(db.execute("SELECT seen FROM jobs WHERE id='demo:one'").fetchone()["seen"], 200)
        report = restarted.ingest_report("demo", [
            dict(self.j, source_revision=2, active=False),
            dict(self.j, id="legacy", active=False),
            dict(self.j, id="new"),
        ])
        self.assertEqual(report, {"received": 3, "ingested": 2, "ignored_stale": 1,
                                  "unchanged": 1, "new_or_changed": 1})
        self.assertEqual(restarted.ingest_report("demo", [dict(self.j, source_revision=4, active=False)]),
                         {"received": 1, "ingested": 1, "ignored_stale": 0,
                          "unchanged": 0, "new_or_changed": 1})
        self.assertEqual(restarted.ingest_report("demo", [dict(self.j, source_revision=5)]),
                         {"received": 1, "ingested": 1, "ignored_stale": 0,
                          "unchanged": 0, "new_or_changed": 1})

    def test_equal_relevance_prefers_explicit_recent_observations_not_receipts(self):
        start = 1700000000
        with patch("agent.time.time", return_value=start):
            self.s.save_profile("alice", self.p)
            self.s.ingest("demo", [
                dict(self.j, id=f"a{i:02d}") for i in range(30)
            ] + [
                dict(self.j, id="z-old", source_observed_at=start - 100),
                dict(self.j, id="z-new", source_observed_at=start - 10),
                dict(self.j, id="z-same", source_observed_at=start - 10),
                dict(self.j, id="zz-strong", skills=["python"]),
                dict(self.j, id="zz-wrong-mode", mode="onsite"),
                dict(self.j, id="zz-stale", source_observed_at=start - 16 * 86400),
            ])
            self.s.refresh()
            current = self.s.recommendations("alice")
            ids = [r["job"]["id"] for r in current]
            self.assertEqual(len(ids), 30)
            self.assertEqual(ids[:4], ["demo:zz-strong", "demo:z-new",
                                      "demo:z-same", "demo:z-old"])
            self.assertEqual(ids[4:], [f"demo:a{i:02d}" for i in range(26)])
            self.assertEqual(len({r["score"] for r in current[1:]}), 1)
            original = {r["job"]["id"]: r["recommendation_id"] for r in current}
        restarted = Store(self.s.path)
        with patch("agent.time.time", return_value=start + 200):
            restarted.ingest("demo", [dict(self.j, id="a29"),
                                     dict(self.j, id="z-old", source_observed_at=start + 100)])
            restarted.refresh()
            new = restarted.recommendations("alice")
            self.assertEqual([r["job"]["id"] for r in new[:4]],
                             ["demo:zz-strong", "demo:z-old", "demo:z-new", "demo:z-same"])
            self.assertEqual({r["job"]["id"]: r["recommendation_id"] for r in new}, original)
            restarted.feedback("alice", {"recommendation_id": original["demo:z-old"], "rating": 0})
            restarted.refresh()
            self.assertNotIn("demo:z-old", [r["job"]["id"] for r in restarted.recommendations("alice")])

    def test_source_observation_replay_cannot_renew_freshness(self):
        start = 1700000000
        late = start + 16 * 86400
        explicit = dict(self.j, source_revision=1, source_observed_at=start)
        with patch("agent.time.time", return_value=start):
            self.s.save_profile("alice", self.p)
            self.s.ingest("demo", [explicit, dict(self.j, id="legacy")])
            self.s.refresh()
            original = next(r for r in self.s.recommendations("alice") if r["job"]["id"] == "demo:one")
            self.assertNotIn("source_observed_at", original["job"])
        restarted = Store(self.s.path)
        with patch("agent.time.time", return_value=late):
            self.assertEqual(restarted.ingest_report("demo", [explicit, dict(self.j, id="legacy")]),
                             {"received": 2, "ingested": 2, "ignored_stale": 0,
                              "unchanged": 2, "new_or_changed": 0})
            # Both read-time filtering and refreshed ranking must use observation, not receipt.
            self.assertEqual({r["job"]["id"] for r in restarted.recommendations("alice")}, {"demo:legacy"})
            restarted.refresh()
            self.assertEqual({r["job"]["id"] for r in restarted.recommendations("alice")}, {"demo:legacy"})
            with restarted.db() as db:
                self.assertEqual(db.execute("SELECT seen FROM jobs WHERE id='demo:one'").fetchone()[0], late)
                self.assertEqual(db.execute("SELECT observed_at FROM job_source_observations WHERE id='demo:one'").fetchone()[0], start)
            # Same revision and payload, but a genuinely newer source observation.
            restarted.ingest("demo", [dict(explicit, source_observed_at=late)])
            restarted.refresh()
            recovered = next(r for r in restarted.recommendations("alice") if r["job"]["id"] == "demo:one")
            self.assertEqual(recovered["recommendation_id"], original["recommendation_id"])
            # Opting a legacy job into a known old observation hides it immediately.
            restarted.ingest("demo", [dict(self.j, id="legacy", source_observed_at=start)])
            self.assertEqual({r["job"]["id"] for r in restarted.recommendations("alice")}, {"demo:one"})

    def test_candidate_source_freshness_is_live_not_snapshot_evidence(self):
        start = 1700000000
        explicit = dict(self.j, source_revision=1, source_observed_at=start - 60)
        with patch("agent.time.time", return_value=start):
            self.s.save_profile("alice", self.p)
            self.s.ingest("demo", [explicit, dict(self.j, id="legacy")])
            self.s.refresh()
            original = {r["job"]["id"]: r for r in self.s.recommendations("alice")}
            self.assertEqual(original["demo:one"]["source_freshness"],
                             {"basis": "source_reported_observation", "timestamp": start - 60,
                              "independently_verified": False})
            self.assertEqual(original["demo:legacy"]["source_freshness"],
                             {"basis": "receipt_only", "timestamp": start,
                              "independently_verified": False})
        restarted = Store(self.s.path)
        with patch("agent.time.time", return_value=start + 100):
            restarted.ingest("demo", [explicit, dict(self.j, id="legacy")])
            repeated = {r["job"]["id"]: r for r in restarted.recommendations("alice")}
            self.assertEqual(repeated["demo:one"], original["demo:one"])
            self.assertEqual(repeated["demo:legacy"]["source_freshness"]["timestamp"], start + 100)
            restarted.ingest("demo", [dict(explicit, source_observed_at=start + 90)])
            updated = next(r for r in restarted.recommendations("alice") if r["job"]["id"] == "demo:one")
            self.assertEqual(updated["source_freshness"]["timestamp"], start + 90)
            self.assertEqual({k: v for k, v in updated.items() if k != "source_freshness"},
                             {k: v for k, v in original["demo:one"].items() if k != "source_freshness"})
            with restarted.db() as db:
                stored = json.loads(db.execute("SELECT snapshot FROM recommendations WHERE id=?",
                                               (updated["recommendation_id"],)).fetchone()[0])
                self.assertNotIn("source_freshness", stored)
            self.assertEqual(restarted.recommendations("bob"), [])
        with patch("agent.time.time", return_value=start + 16 * 86400):
            self.assertEqual(restarted.recommendations("alice"), [])

    def test_source_observation_validation_and_atomicity(self):
        start = 1700000000
        current = dict(self.j, source_revision=2, source_observed_at=start)
        with patch("agent.time.time", return_value=start):
            self.s.ingest("demo", [current])
            for bad in (None, False, 0, -1, 1.5, str(start), start + 1):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    self.s.ingest("demo", [dict(self.j, id="invalid", source_observed_at=bad)])
        with patch("agent.time.time", return_value=start + 86400):
            for bad in (dict(self.j, source_revision=3),
                        dict(self.j, source_revision=3, source_observed_at=start - 1)):
                with self.assertRaises(ValueError):
                    self.s.ingest("demo", [dict(self.j, id="rollback", source_observed_at=start), bad])
            self.assertEqual(self.s.ingest_report("demo", [dict(current, source_revision=1,
                             source_observed_at=start - 1, active=False)])["ignored_stale"], 1)
            self.s.ingest("other", [self.j])
        with self.s.db() as db:
            self.assertEqual({r[0] for r in db.execute("SELECT id FROM jobs")}, {"demo:one", "other:one"})
            self.assertEqual([tuple(r) for r in db.execute("SELECT id, observed_at FROM job_source_observations")],
                             [("demo:one", start)])
            self.assertEqual(db.execute("SELECT revision FROM job_source_revisions WHERE id='demo:one'").fetchone()[0], 2)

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

    def test_retraction_invalidates_learned_incumbent_and_shortlist(self):
        self.s.save_profile("alice", self.p)
        self.s.save_profile("bob", self.p)
        # Exactly the minimum train/holdout counts; removing a training
        # label must make promotion impossible, not retain the old weights.
        counts = {False: 0, True: 0}
        items, labels = [], {}
        for i in range(200):
            jid = "demo:" + str(i)
            held = holdout(jid)
            if counts[held] >= (5 if held else 15):
                continue
            rating = counts[held] % 2
            counts[held] += 1
            items.append(dict(self.j, id=str(i), skills=["python"] if rating else ["sql"]))
            labels[jid] = rating
        self.assertEqual(counts, {False: 15, True: 5})
        self.s.ingest("demo", items)
        self.s.refresh()
        bob = self.s.recommendations("bob")
        baseline_version = self.s.status("bob")["model_version"]
        for rec in self.s.recommendations("alice"):
            jid = rec["job"]["id"]
            self.s.feedback("alice", {"recommendation_id": rec["recommendation_id"],
                                      "rating": labels[jid]})
        self.s.refresh()
        self.assertTrue(self.s.status("alice")["evaluation"]["promoted"])
        self.assertNotEqual(self.s.status("alice")["model_version"], baseline_version)
        self.assertTrue(any(r["match_explanation"]["personalization_adjustment"] != 0
                            for r in self.s.recommendations("alice")))
        target = next(jid for jid, rating in labels.items() if not rating and not holdout(jid))
        with self.s.db() as db:
            rid = db.execute("SELECT rec FROM ratings WHERE user=? AND job=?",
                             ("alice", target)).fetchone()[0]
        dismissed = next(r for r in self.s.dismissed_ratings("alice")["dismissed"]
                         if r["recommendation_id"] == rid)
        undo = {k: dismissed[k] for k in ("recommendation_id", "rating_version")}
        self.s.feedback("alice", {"recommendation_id": rid, "outcome": "interview"})
        self.assertEqual(self.s.retract_rating("alice", undo), {"retracted": True})
        self.assertIsNone(self.s.status("alice")["model_version"])
        self.assertEqual(self.s.recommendations("alice"), [])
        self.assertEqual(self.s.recommendations("bob"), bob)
        restarted = Store(self.s.path)
        restarted.refresh()
        status = restarted.status("alice")
        self.assertEqual(status["model_version"], baseline_version)
        self.assertEqual(status["evaluation"]["train"], 14)
        self.assertEqual(status["evaluation"]["holdout"], 5)
        self.assertFalse(status["evaluation"]["promoted"])
        self.assertEqual(status["outcomes"], {"interview": 1})
        restored = restarted.recommendations("alice")
        self.assertIn(target, {r["job"]["id"] for r in restored})
        self.assertTrue(all(r["match_explanation"]["personalization_adjustment"] == 0
                            for r in restored))
        self.assertEqual(restarted.recommendations("bob"), bob)
        with restarted.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM ratings WHERE user='alice'").fetchone()[0], 19)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM model_history WHERE user='alice'").fetchone()[0], 1)

    def test_damaged_rating_evidence_resets_learning_without_deleting_feedback(self):
        self.s.save_profile("alice", self.p)
        self.s.save_profile("bob", self.p)
        counts = {False: 0, True: 0}
        items, labels = [], {}
        for i in range(200):
            jid = "demo:" + str(i)
            held = holdout(jid)
            if counts[held] >= (5 if held else 15):
                continue
            rating = counts[held] % 2
            counts[held] += 1
            items.append(dict(self.j, id=str(i), skills=["python"] if rating else ["sql"]))
            labels[jid] = rating
        self.assertEqual(counts, {False: 15, True: 5})
        self.s.ingest("demo", items)
        self.s.refresh()
        baseline = self.s.status("bob")["model_version"]
        for user in ("alice", "bob"):
            for rec in self.s.recommendations(user):
                self.s.feedback(user, {"recommendation_id": rec["recommendation_id"],
                                       "rating": labels[rec["job"]["id"]]})
        self.s.refresh()
        learned = self.s.status("alice")["model_version"]
        self.assertNotEqual(learned, baseline)
        self.assertTrue(self.s.status("alice")["evaluation"]["promoted"])
        bob = self.s.recommendations("bob")
        target = next(jid for jid, rating in labels.items() if not rating and not holdout(jid))
        with self.s.db() as db:
            row = db.execute("SELECT r.id,r.snapshot,r.features,r.base FROM ratings f "
                             "JOIN recommendations r ON r.id=f.rec WHERE f.user=? AND f.job=?",
                             ("alice", target)).fetchone()
            rid, snapshot, evidence, base = tuple(row)
        for column, broken in (("features", "{"), ("features", "[2]"),
                               ("snapshot", "{"), ("base", "invalid")):
            with self.subTest(column=column, broken=broken):
                with self.s.db() as db:
                    db.execute("UPDATE recommendations SET " + column + "=? WHERE id=?", (broken, rid))
                restarted = Store(self.s.path)
                restarted.refresh()
                status = restarted.status("alice")
                self.assertEqual(status["model_version"], baseline)
                self.assertEqual(status["evaluation"], {"train": 14, "holdout": 5,
                                                        "promoted": False, "invalid_evidence": 1})
                self.assertTrue(restarted.recommendations("alice"))
                self.assertTrue(all(r["match_explanation"]["personalization_adjustment"] == 0
                                    for r in restarted.recommendations("alice")))
                self.assertEqual(restarted.recommendations("bob"), bob)
                with restarted.db() as db:
                    self.assertEqual(db.execute("SELECT COUNT(*) FROM ratings WHERE user='alice'").fetchone()[0], 20)
                    self.assertEqual(db.execute("SELECT " + column + " FROM recommendations WHERE id=?",
                                                (rid,)).fetchone()[0], broken)
                    db.execute("UPDATE recommendations SET snapshot=?,features=?,base=? WHERE id=?",
                               (snapshot, evidence, base, rid))
                restarted.refresh()
                self.assertEqual(restarted.status("alice")["model_version"], learned)
                self.assertTrue(restarted.status("alice")["evaluation"]["promoted"])
                self.assertEqual(restarted.recommendations("bob"), bob)

    def test_corrupt_model_recovers_from_baseline_without_affecting_other_candidates(self):
        for user in ("alice", "bob"):
            self.s.save_profile(user, self.p)
        self.s.ingest("demo", [self.j])
        self.s.refresh()
        baseline = self.s.status("alice")["model_version"]
        bob = self.s.recommendations("bob")
        alice = self.s.recommendations("alice")[0]
        rid = alice["recommendation_id"]
        self.s.feedback("alice", {"recommendation_id": rid, "rating": 1, "outcome": "interview"})
        self.s.refresh()
        for raw, version in (
                ("{", baseline), ("[]", baseline), ("null", baseline),
                ('{"bias":"bad"}', baseline), ('{"bias":true}', baseline),
                ('{"bias":NaN}', baseline), ('{"bias":Infinity}', baseline),
                ('{"bias":0.3}', digest({"bias": .3})),
                ('{"bias":0.2}', baseline), ('{"\\ud800":0.1}', baseline)):
            with self.subTest(raw=raw):
                with self.s.db() as db:
                    db.execute("UPDATE models SET weights=?,version=? WHERE user='alice'",
                               (raw, version))
                restarted = Store(self.s.path)
                status = restarted.status("alice")
                self.assertTrue(status["model_integrity_degraded"])
                self.assertIsNone(status["model_version"])
                self.assertIsNone(status["evaluation"])
                self.assertEqual(status["outcomes"], {"interview": 1})
                restarted.refresh()
                status = restarted.status("alice")
                self.assertEqual(status["model_version"], baseline)
                self.assertTrue(status["evaluation"]["recovered_invalid_model"])
                self.assertNotIn("model_integrity_degraded", status)
                self.assertEqual(restarted.recommendations("alice")[0]["recommendation_id"], rid)
                self.assertEqual(restarted.recommendations("bob"), bob)
                with restarted.db() as db:
                    self.assertEqual(db.execute("SELECT COUNT(*) FROM ratings WHERE user='alice'").fetchone()[0], 1)
                    self.assertEqual(db.execute("SELECT weights FROM models WHERE user='alice'").fetchone()[0], "{}")
        with self.s.db() as db:
            db.execute("UPDATE models SET report='{' WHERE user='alice'")
        self.assertTrue(self.s.status("alice")["model_integrity_degraded"])
        self.s.refresh()
        self.assertTrue(self.s.status("alice")["evaluation"]["recovered_invalid_model"])
        # Correcting a rating must commit even if the incumbent became corrupt.
        with self.s.db() as db:
            db.execute("UPDATE models SET weights='{' WHERE user='alice'")
        self.s.feedback("alice", {"recommendation_id": rid, "rating": 0})
        self.assertIsNone(self.s.status("alice")["model_version"])
        self.assertEqual(self.s.status("alice")["outcomes"], {"interview": 1})
        self.assertEqual(self.s.recommendations("bob"), bob)
        self.s.refresh()
        self.assertEqual(self.s.recommendations("alice"), [])
        self.assertEqual(self.s.recommendations("bob"), bob)

    def test_corrected_rating_invalidates_only_affected_learned_model(self):
        self.s.save_profile("alice", self.p)
        self.s.save_profile("bob", self.p)
        counts = {False: 0, True: 0}
        items, labels = [], {}
        for i in range(200):
            jid = "demo:" + str(i)
            held = holdout(jid)
            if counts[held] >= (5 if held else 15):
                continue
            rating = counts[held] % 2
            counts[held] += 1
            items.append(dict(self.j, id=str(i), skills=["python"] if rating else ["sql"]))
            labels[jid] = rating
        self.assertEqual(counts, {False: 15, True: 5})
        self.s.ingest("demo", items)
        self.s.refresh()
        baseline = self.s.status("bob")["model_version"]
        for user in ("alice", "bob"):
            for rec in self.s.recommendations(user):
                self.s.feedback(user, {"recommendation_id": rec["recommendation_id"],
                                      "rating": labels[rec["job"]["id"]]})
        self.s.refresh()
        self.assertTrue(self.s.status("alice")["evaluation"]["promoted"])
        self.assertTrue(self.s.status("bob")["evaluation"]["promoted"])
        version = self.s.status("alice")["model_version"]
        self.assertNotEqual(version, baseline)
        alice = self.s.recommendations("alice")
        bob = self.s.recommendations("bob")
        target = next(jid for jid, rating in labels.items() if rating and not holdout(jid))
        with self.s.db() as db:
            rid = db.execute("SELECT rec FROM ratings WHERE user=? AND job=?",
                             ("alice", target)).fetchone()[0]
        self.s.feedback("alice", {"recommendation_id": rid, "rating": 1})
        self.assertEqual(self.s.status("alice")["model_version"], version)
        self.assertEqual(self.s.recommendations("alice"), alice)
        self.s.feedback("alice", {"recommendation_id": rid, "rating": 0, "outcome": "interview"})
        self.assertIsNone(self.s.status("alice")["model_version"])
        self.assertEqual(self.s.recommendations("alice"), [])
        self.assertEqual(self.s.recommendations("bob"), bob)
        self.assertEqual(self.s.status("bob")["model_version"], version)
        restarted = Store(self.s.path)
        self.assertIsNone(restarted.status("alice")["model_version"])
        self.assertEqual(restarted.status("alice")["outcomes"], {"interview": 1})
        restarted.refresh()
        self.assertNotIn(target, {r["job"]["id"] for r in restarted.recommendations("alice")})
        self.assertEqual(restarted.recommendations("bob"), bob)
        with restarted.db() as db:
            self.assertEqual(db.execute("SELECT rating FROM ratings WHERE user=? AND job=?",
                                        ("alice", target)).fetchone()[0], 0)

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

    def test_interview_timing_uses_only_same_job_reported_dates(self):
        self.s.save_profile("alice", self.p)
        self.s.save_profile("bob", self.p)
        self.s.ingest("demo", [dict(self.j, id=str(i)) for i in range(5)])
        self.s.refresh()
        recs = {r["job"]["id"]: r["recommendation_id"] for r in self.s.recommendations("alice")}
        def report(i, stage, **extra):
            return self.s.feedback("alice", {"recommendation_id": recs["demo:" + str(i)],
                                             "outcome": stage, **extra})
        start = 1700000000
        # Two valid pairs: 1 and 3 days. Arrival order is irrelevant.
        report(0, "interview", outcome_at=start + 86400)
        report(0, "applied", outcome_at=start)
        report(0, "applied")  # A retry without a date preserves the explicit date.
        report(1, "applied", outcome_at=start)
        report(1, "interview", outcome_at=start + 259200)
        # Old-style records, impossible chronology and a different job's application.
        report(2, "applied")
        report(2, "interview")
        report(3, "applied", outcome_at=start + 100)
        report(3, "interview", outcome_at=start)
        report(4, "interview", outcome_at=start)
        bob = next(r for r in self.s.recommendations("bob") if r["job"]["id"] == "demo:4")
        self.s.feedback("bob", {"recommendation_id": bob["recommendation_id"],
                                "outcome": "applied", "outcome_at": start - 100})
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        timing = restarted.status("alice")["interview_timing"]
        self.assertEqual(timing, {"basis": "candidate_reported_event_time", "verified": False,
                                  "interviews_reported": 5, "paired_interviews": 2,
                                  "missing_event_times": 2, "invalid_event_times": 0, "out_of_order": 1,
                                  "median_applied_to_interview_seconds": 172800})
        self.assertIsNone(restarted.status("bob")["interview_timing"]["median_applied_to_interview_seconds"])
        # Explicit corrections are allowed and repeated submissions do not create events.
        report(3, "interview", outcome_at=start + 100)
        report(3, "interview", outcome_at=start + 100)
        timing = restarted.status("alice")["interview_timing"]
        self.assertEqual(timing["paired_interviews"], 3)
        self.assertEqual(timing["out_of_order"], 0)
        self.assertEqual(timing["median_applied_to_interview_seconds"], 86400)
        self.assertEqual(restarted.status("alice")["outcomes"]["interview"], 5)
        restarted.delete_profile("alice")
        self.assertEqual(restarted.status("alice")["interview_timing"]["interviews_reported"], 0)
        with restarted.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM outcome_event_times WHERE user='alice'").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM outcome_event_times WHERE user='bob'").fetchone()[0], 1)

    def test_offer_timing_uses_only_same_job_reported_dates(self):
        self.s.save_profile("alice", self.p)
        self.s.save_profile("bob", self.p)
        self.s.ingest("demo", [dict(self.j, id=str(i)) for i in range(5)])
        self.s.refresh()
        recs = {r["job"]["id"]: r["recommendation_id"] for r in self.s.recommendations("alice")}
        def report(i, stage, **extra):
            self.s.feedback("alice", {"recommendation_id": recs["demo:" + str(i)],
                                      "outcome": stage, **extra})
        start = 1700000000
        # Valid zero and two-day pairs, including reporting the offer first.
        report(0, "offer", outcome_at=start)
        report(0, "applied", outcome_at=start)
        report(1, "applied", outcome_at=start)
        report(1, "offer", outcome_at=start + 172800)
        report(1, "interview", outcome_at=start + 3600)
        report(2, "applied")
        report(2, "offer")
        report(3, "applied", outcome_at=start + 100)
        report(3, "offer", outcome_at=start)
        report(4, "offer", outcome_at=start)
        bob = next(r for r in self.s.recommendations("bob") if r["job"]["id"] == "demo:4")
        self.s.feedback("bob", {"recommendation_id": bob["recommendation_id"],
                                "outcome": "applied", "outcome_at": start - 100})
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        status = restarted.status("alice")
        self.assertEqual(status["offer_timing"],
                         {"basis": "candidate_reported_event_time", "verified": False,
                          "offers_reported": 5, "paired_offers": 2, "missing_event_times": 2,
                          "invalid_event_times": 0, "out_of_order": 1, "median_applied_to_offer_seconds": 86400})
        self.assertEqual(status["interview_timing"]["median_applied_to_interview_seconds"], 3600)
        self.assertIsNone(restarted.status("bob")["offer_timing"]["median_applied_to_offer_seconds"])
        report(3, "offer", outcome_at=start + 100)
        report(3, "offer")  # No duplicate event or loss of the explicit correction.
        timing = restarted.status("alice")["offer_timing"]
        self.assertEqual(timing["offers_reported"], 5)
        self.assertEqual(timing["paired_offers"], 3)
        self.assertEqual(timing["out_of_order"], 0)
        self.assertEqual(timing["median_applied_to_offer_seconds"], 0)
        restarted.delete_profile("alice")
        self.assertEqual(restarted.status("alice")["offer_timing"]["offers_reported"], 0)
        self.assertIsNone(restarted.status("alice")["offer_timing"]["median_applied_to_offer_seconds"])

    def test_reported_application_funnel_deduplicates_and_preserves_unknowns(self):
        self.s.save_profile("alice", self.p)
        self.s.save_profile("bob", self.p)
        self.s.ingest("demo", [dict(self.j, id=str(i)) for i in range(6)])
        self.s.refresh()
        recs = {r["job"]["id"]: r["recommendation_id"] for r in self.s.recommendations("alice")}

        def report(i, *stages):
            for stage in stages:
                self.s.feedback("alice", {"recommendation_id": recs["demo:" + str(i)],
                                          "outcome": stage})

        report(0, "applied")
        report(1, "applied", "reply", "interview", "interview")
        report(2, "offer", "applied")
        report(3, "rejected", "interview")
        report(4, "applied", "rejected", "withdrawn")
        # Job 5 was selected but has no outcome report.
        bob = next(r for r in self.s.recommendations("bob") if r["job"]["id"] == "demo:3")
        self.s.feedback("bob", {"recommendation_id": bob["recommendation_id"],
                                "outcome": "applied"})
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        funnel = restarted.status("alice")["reported_application_funnel"]
        self.assertFalse(funnel["verified"])
        self.assertEqual(funnel["applications_reported"], 4)
        self.assertEqual(funnel["no_followup_reported"], 1)
        stages = funnel["among_reported_applications"]
        for stage in ("reply", "interview", "offer", "rejected", "withdrawn"):
            self.assertEqual(stages[stage], {"reported_jobs": 1, "reported_share": .25,
                                            "not_reported_jobs": 3})
        self.assertEqual(funnel["stage_reports_without_application"],
                         {"reply": 0, "interview": 1, "offer": 0, "rejected": 1, "withdrawn": 0})
        self.assertEqual(restarted.status("bob")["reported_application_funnel"]
                         ["no_followup_reported"], 1)
        report(3, "applied")  # Late explicit backfill, not an inferred application.
        updated = restarted.status("alice")["reported_application_funnel"]
        self.assertEqual(updated["applications_reported"], 5)
        self.assertEqual(updated["among_reported_applications"]["interview"]["reported_share"], .4)
        self.assertEqual(updated["stage_reports_without_application"]["interview"], 0)
        restarted.delete_profile("alice")
        empty = restarted.status("alice")["reported_application_funnel"]
        self.assertEqual(empty["applications_reported"], 0)
        self.assertIsNone(empty["among_reported_applications"]["offer"]["reported_share"])
        self.assertEqual(restarted.status("bob")["reported_application_funnel"]
                         ["applications_reported"], 1)

    def test_application_cohort_fixed_window_and_date_corrections(self):
        day = 86400
        now = 1705000000
        start = now - 30 * day
        with patch("agent.time.time", return_value=now):
            self.s.save_profile("alice", self.p)
            self.s.save_profile("bob", self.p)
            self.s.ingest("demo", [dict(self.j, id=str(i)) for i in range(8)])
            self.s.refresh()
            recs = {r["job"]["id"]: r["recommendation_id"] for r in self.s.recommendations("alice")}

            def report(i, stage, stamp=None):
                data = {"recommendation_id": recs["demo:" + str(i)], "outcome": stage}
                if stamp is not None:
                    data["outcome_at"] = stamp
                self.s.feedback("alice", data)

            report(0, "applied", start)
            report(0, "interview", now)  # Exactly 30 days is eligible.
            report(0, "interview", now)
            report(0, "offer", start)  # Zero-day outcome is eligible.
            report(1, "applied", start - day)
            report(1, "interview", now)  # 31 days: outside the window.
            report(2, "applied", start)
            report(2, "interview")
            report(3, "applied", start)
            report(3, "interview", start - 1)
            report(4, "applied", start)
            report(5, "applied", start + 1)
            report(5, "interview", now)  # Recent application excluded even with a result.
            report(6, "applied")
            report(7, "interview", start)  # No explicit application.
            bob = next(r for r in self.s.recommendations("bob") if r["job"]["id"] == "demo:0")
            self.s.feedback("bob", {"recommendation_id": bob["recommendation_id"],
                                    "outcome": "applied", "outcome_at": start})
            reopened = Store(Path(self.tmp.name) / "data.sqlite")
            cohort = reopened.status("alice")["reported_application_cohort"]
            self.assertFalse(cohort["verified"])
            self.assertEqual(cohort["window_seconds"], 30 * day)
            self.assertEqual(cohort["as_of"], now)
            self.assertEqual((cohort["mature_applications"], cohort["recent_applications"],
                              cohort["undated_applications"], cohort["invalid_application_times"]),
                             (5, 1, 1, 0))
            self.assertEqual(cohort["among_mature_applications"]["interview"],
                             {"within_window": 1, "after_window": 1, "missing_event_time": 1,
                              "invalid_event_time": 1, "not_reported": 1,
                              "reported_within_window_share": .2})
            self.assertEqual(cohort["among_mature_applications"]["offer"]["within_window"], 1)
            self.assertEqual(cohort["among_mature_applications"]["offer"]["not_reported"], 4)
            self.assertEqual(reopened.status("bob")["reported_application_cohort"]
                             ["among_mature_applications"]["interview"]["not_reported"], 1)
            report(3, "interview", start)  # Explicit correction.
            self.assertEqual(reopened.status("alice")["reported_application_cohort"]
                             ["among_mature_applications"]["interview"]["within_window"], 2)
        with patch("agent.time.time", return_value=now + 1):
            self.assertEqual(reopened.status("alice")["reported_application_cohort"]
                             ["mature_applications"], 6)
        # A clock rollback must not treat future-dated applications or results as observed.
        with patch("agent.time.time", return_value=start - 1):
            rollback = reopened.status("alice")["reported_application_cohort"]
            self.assertEqual(rollback["invalid_application_times"], 5)
            self.assertEqual(rollback["mature_applications"], 0)
            self.assertIsNone(rollback["among_mature_applications"]["interview"]
                              ["reported_within_window_share"])
        reopened.delete_profile("alice")
        self.assertEqual(reopened.status("alice")["reported_application_cohort"]
                         ["mature_applications"], 0)
        self.assertEqual(reopened.status("bob")["reported_application_cohort"]
                         ["mature_applications"], 1)

    def test_timing_excludes_future_and_invalid_legacy_dates(self):
        now = 1705000000
        samples = (("good", now - 100, now), ("future", now - 100, now + 500),
                   ("both_future", now + 20, now + 100), ("zero", 0, now),
                   ("bad_type", "invalid", now), ("reverse", now, now - 1),
                   ("missing", None, now), ("same", now, now))
        # Synthetic legacy/corrupt rows exercise SQLite's dynamic typing and
        # timestamps once valid before a clock rollback. Never mutate on read.
        with self.s.db() as db:
            for job, start, end in samples:
                for stage, stamp in (("applied", start), ("interview", end), ("offer", end)):
                    db.execute("INSERT INTO outcomes VALUES(?,?,?,?)", ("alice", job, stage, now))
                    if stamp is not None:
                        db.execute("INSERT INTO outcome_event_times VALUES(?,?,?,?)",
                                   ("alice", job, stage, stamp))
            db.execute("INSERT INTO outcomes VALUES(?,?,?,?)", ("bob", "good", "interview", now))
        reopened = Store(Path(self.tmp.name) / "data.sqlite")
        with patch("agent.time.time", return_value=now):
            status = reopened.status("alice")
            for stage in ("interview", "offer"):
                timing = status[stage + "_timing"]
                self.assertEqual(timing[stage + "s_reported"], 8)
                self.assertEqual(timing["paired_" + stage + "s"], 2)
                self.assertEqual(timing["missing_event_times"], 5)
                self.assertEqual(timing["invalid_event_times"], 4)
                self.assertEqual(timing["out_of_order"], 1)
                self.assertEqual(timing["median_applied_to_" + stage + "_seconds"], 50)
            self.assertEqual(status["reported_application_cohort"]["invalid_application_times"], 3)
            self.assertEqual(reopened.status("bob")["interview_timing"]["paired_interviews"], 0)
        with patch("agent.time.time", return_value=now + 500):
            timing = reopened.status("alice")["offer_timing"]
            self.assertEqual(timing["paired_offers"], 4)
            self.assertEqual(timing["invalid_event_times"], 2)
        with reopened.db(readonly=True) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM outcome_event_times").fetchone()[0], 23)

    def test_orphaned_event_dates_cannot_supply_unreported_application(self):
        now = 1705000000
        with patch("agent.time.time", return_value=now):
            for user in ("alice", "bob"):
                self.s.save_profile(user, self.p)
            self.s.ingest("demo", [self.j])
            self.s.refresh()
            recs = {user: self.s.recommendations(user)[0]["recommendation_id"]
                    for user in ("alice", "bob")}
            for user in recs:
                for stage in ("interview", "offer"):
                    self.s.feedback(user, {"recommendation_id": recs[user],
                                           "outcome": stage, "outcome_at": now})
            self.s.feedback("bob", {"recommendation_id": recs["bob"],
                                    "outcome": "applied", "outcome_at": now - 50})
            with self.s.db() as db:
                db.execute("INSERT INTO outcome_event_times VALUES(?,?,?,?)",
                           ("alice", "demo:one", "applied", now - 20))
            reopened = Store(Path(self.tmp.name) / "data.sqlite")

            def check(user, pairs, missing, duration):
                status = reopened.status(user)
                for stage in ("interview", "offer"):
                    timing = status[stage + "_timing"]
                    self.assertEqual(timing[stage + "s_reported"], 1)
                    self.assertEqual(timing["paired_" + stage + "s"], pairs)
                    self.assertEqual(timing["missing_event_times"], missing)
                    self.assertEqual(timing["median_applied_to_" + stage + "_seconds"], duration)
                from progress_client import progress_lines
                self.assertTrue(progress_lines(status, "en"))

            check("alice", 0, 1, None)
            check("bob", 1, 0, 50)
            with reopened.db(readonly=True) as db:
                self.assertEqual(db.execute(
                    "SELECT event_at FROM outcome_event_times WHERE user=? AND job=? AND stage=?",
                    ("alice", "demo:one", "applied")).fetchone()[0], now - 20)
            data = {"recommendation_id": recs["alice"], "outcome": "applied"}
            reopened.feedback("alice", data)
            check("alice", 0, 1, None)
            self.assertEqual(reopened.status("alice")["reported_application_cohort"]
                             ["undated_applications"], 1)
            reopened.feedback("alice", dict(data, outcome_at=now - 30))
            check("alice", 1, 0, 30)
            reopened.feedback("alice", data)
            check("alice", 1, 0, 30)
            check("bob", 1, 0, 50)

    def test_outcome_stage_lifecycle_clears_dates_even_for_legacy_writers(self):
        now = 1705000000
        with self.s.db() as db:
            # Simulate an older schema, including valid dates and an orphan.
            for action in ("insert", "delete"):
                db.execute("DROP TRIGGER outcome_event_time_stage_" + action)
            keys = [("alice", "demo:one", "interview"),
                    ("alice", "demo:one", "applied"),
                    ("bob", "demo:one", "interview"),
                    ("alice", "demo:two", "interview")]
            for key in keys:
                db.execute("INSERT INTO outcomes VALUES(?,?,?,?)", (*key, now))
                db.execute("INSERT INTO outcome_event_times VALUES(?,?,?,?)", (*key, now - 10))
            orphan = ("alice", "demo:orphan", "offer")
            db.execute("INSERT INTO outcome_event_times VALUES(?,?,?,?)", (*orphan, now - 20))

        reopened = Store(Path(self.tmp.name) / "data.sqlite")
        key = keys[0]
        where = " WHERE user=? AND job=? AND stage=?"

        def date(db, key):
            row = db.execute("SELECT event_at FROM outcome_event_times" + where, key).fetchone()
            return row[0] if row else None

        def version(db, key):
            row = db.execute("SELECT token FROM outcome_date_versions" + where, key).fetchone()
            return row[0] if row else None

        with reopened.db() as db:
            original = version(db, key)
            self.assertIsNotNone(original)
            self.assertEqual(date(db, key), now - 10)
            db.execute("INSERT OR IGNORE INTO outcomes VALUES(?,?,?,?)", (*key, now))
            self.assertEqual(date(db, key), now - 10)
            self.assertEqual(version(db, key), original)
            db.execute("DELETE FROM outcomes" + where, key)
            self.assertIsNone(date(db, key))
            self.assertIsNone(version(db, key))
            db.execute("INSERT OR IGNORE INTO outcomes VALUES(?,?,?,?)", (*key, now))
            self.assertIsNone(date(db, key))
            self.assertNotEqual(version(db, key), original)
            db.execute("INSERT OR IGNORE INTO outcomes VALUES(?,?,?,?)", (*orphan, now))
            self.assertIsNone(date(db, orphan))
            for other in keys[1:]:
                self.assertEqual(date(db, other), now - 10)
            db.execute("INSERT INTO outcome_event_times VALUES(?,?,?,?)", (*key, now - 5))

        with Store(Path(self.tmp.name) / "data.sqlite").db(readonly=True) as db:
            self.assertEqual(date(db, key), now - 5)
            self.assertIsNone(date(db, orphan))
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")

    def test_outcome_date_validation_and_legacy_database(self):
        self.s.save_profile("alice", self.p)
        self.s.ingest("demo", [self.j])
        self.s.refresh()
        data = {"recommendation_id": self.s.recommendations("alice")[0]["recommendation_id"]}
        for value in (None, True, 0, -1, 1700000000.5, "1700000000", 2**62):
            with self.assertRaises(ValueError):
                self.s.feedback("alice", dict(data, outcome="interview", outcome_at=value))
        with self.assertRaises(ValueError):
            self.s.feedback("alice", dict(data, rating=1, outcome_at=1700000000))
        self.assertEqual(self.s.status("alice")["outcomes"], {})
        self.s.feedback("alice", dict(data, outcome="applied"))
        self.s.feedback("alice", dict(data, outcome="interview"))
        # Simulate upgrading an existing database with receipt-only outcomes.
        with self.s.db() as db:
            db.execute("DROP TABLE outcome_event_times")
        restarted = Store(Path(self.tmp.name) / "data.sqlite")
        timing = restarted.status("alice")["interview_timing"]
        self.assertEqual(timing["missing_event_times"], 1)
        self.assertIsNone(timing["median_applied_to_interview_seconds"])
        for stage in ("applied", "interview"):
            restarted.feedback("alice", dict(data, outcome=stage, outcome_at=1700000000))
        timing = restarted.status("alice")["interview_timing"]
        self.assertEqual(timing["paired_interviews"], 1)
        self.assertEqual(timing["median_applied_to_interview_seconds"], 0)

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


    @patch("agent.time.time", return_value=1800000000)
    def test_release_feedback_and_interview_timing_coexist_after_upgrade(self, _clock):
        # Compare identical observation times: reported_application_cohort.as_of
        # advances with the clock even when the profile and persisted data are unchanged.
        # Model the existing PR #1 database before the release-satisfaction table.
        self.s.save_profile("alice", self.p)
        self.s.save_profile("bob", self.p)
        self.s.ingest("demo", [self.j])
        self.s.refresh()
        for user in ("alice", "bob"):
            rec = self.s.recommendations(user)[0]["recommendation_id"]
            for stage, stamp in (("applied", 1700000000), ("interview", 1700000100)):
                self.s.feedback(user, {"recommendation_id": rec, "outcome": stage,
                                       "outcome_at": stamp})
        with self.s.db() as db:
            db.execute("DROP TABLE satisfaction")
        updated = Store(Path(self.tmp.name) / "data.sqlite", "release-1")
        for user in ("alice", "bob"):
            updated.satisfaction(user, {"release": "release-1", "area": "overall", "rating": 4})
            before = updated.status(user)
            self.assertEqual(before["release"], "release-1")
            self.assertEqual(before["reported_application_cohort"]["as_of"], 1800000000)
            self.assertEqual(before["interview_timing"]["median_applied_to_interview_seconds"], 100)
            self.assertFalse(before["interview_timing"]["verified"])
            self.assertEqual(before["outcomes"], {"applied": 1, "interview": 1})
            updated.save_profile(user, self.p)
            self.assertEqual(updated.status(user), before)
        restarted = Store(Path(self.tmp.name) / "data.sqlite", "release-1")
        restarted.delete_profile("alice")
        with restarted.db() as db:
            for table in ("satisfaction", "outcome_event_times"):
                self.assertEqual(db.execute("SELECT COUNT(*) FROM " + table + " WHERE user=?",
                                            ("alice",)).fetchone()[0], 0)
                self.assertGreater(db.execute("SELECT COUNT(*) FROM " + table + " WHERE user=?",
                                              ("bob",)).fetchone()[0], 0)
        self.assertEqual(restarted.status("bob")["interview_timing"]["paired_interviews"], 1)
        self.assertEqual(restarted.status("alice")["interview_timing"]["paired_interviews"], 0)
        self.assertEqual(restarted.satisfaction_report()["areas"]["overall"]["state"],
                         "insufficient_evidence")


if __name__ == "__main__":
    unittest.main()
