"""Synthetic contract tests; no live Telegram, candidate data, or outbound messages."""
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock

from agent import Store, handler
from resumetto_feedback_adapter import ShortlistFeedbackSession
from survey_client import CandidateAPI


class FeedbackAdapterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name) / "db.sqlite", "test-release")
        for user in ("a", "b"):
            self.store.save_profile(user, {"roles": ["product manager"]})
        self.store.ingest("demo", [{"id": "one", "title": "Product Manager",
                                   "company": "Synthetic", "url": "https://example.org/job"}])
        self.store.refresh()
        server = ThreadingHTTPServer(("127.0.0.1", 0),
            handler(self.store, "z" * 32, {"a": "a" * 32, "b": "b" * 32}, 300))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def stop():
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)
        self.addCleanup(stop)
        origin = f"http://127.0.0.1:{server.server_port}"
        self.a = CandidateAPI(origin, "a" * 32)
        self.b = CandidateAPI(origin, "b" * 32)

    def test_real_http_scoped_one_shot_and_no_source_quality_conflation(self):
        a, b = ShortlistFeedbackSession(self.a), ShortlistFeedbackSession(self.b)
        buttons = a.load()["cards"][0]["callbacks"]
        b.load()
        self.assertTrue(all(len(v.encode()) <= 64 for v in buttons.values()))
        self.assertNotIn("closed", buttons)
        self.assertNotIn("bad_contact", buttons)
        self.assertNotIn("salary", buttons)
        self.assertNotIn("level", buttons)
        self.assertEqual(b.submit(buttons["wrong_role"]), "reopen")
        self.assertEqual(a.submit("vf:good:" + "a" * 24), "invalid")
        self.assertEqual(a.submit(buttons["wrong_role"]), "saved")
        self.assertEqual(a.submit(buttons["good"]), "reopen")
        self.assertEqual(self.store.recommendations("a"), [])
        self.assertEqual(len(self.store.recommendations("b")), 1)
        with self.store.db() as db:
            self.assertEqual(tuple(db.execute("SELECT user,rating,reason FROM ratings").fetchone()),
                             ("a", 0, "wrong_role"))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0], 0)

    def test_all_invalid_shortlist_records_are_distinct_from_normal_empty(self):
        a, b = ShortlistFeedbackSession(self.a), ShortlistFeedbackSession(self.b)
        old = a.load()["cards"][0]["callbacks"]
        with self.store.db() as db:
            rid, score = db.execute("SELECT id,score FROM recommendations WHERE user='a'").fetchone()
            db.execute("UPDATE recommendations SET score=2 WHERE id=?", (rid,))
        degraded = a.load()
        self.assertEqual(degraded["cards"], [])
        self.assertEqual(degraded["shortlist_invalid_records"], 1)
        self.assertNotIn("shortlist_invalid_records", b.load())
        self.assertEqual(a.submit(old["good"]), "reopen")
        with self.store.db() as db:
            db.execute("UPDATE recommendations SET score=? WHERE id=?", (score, rid))
        restored = a.load()
        self.assertNotIn("shortlist_invalid_records", restored)
        self.assertEqual(a.submit(restored["cards"][0]["callbacks"]["wrong_role"]), "saved")
        empty = a.load()
        self.assertEqual(empty["cards"], [])
        self.assertNotIn("shortlist_invalid_records", empty)

    def test_conflict_reopen_does_not_overwrite_newer_rating(self):
        a, competing = ShortlistFeedbackSession(self.a), ShortlistFeedbackSession(self.a)
        old = a.load()["cards"][0]["callbacks"]
        new = competing.load()["cards"][0]["callbacks"]
        self.assertEqual(competing.submit(new["good"]), "saved")
        self.assertEqual(a.submit(old["wrong_skills"]), "reopen")
        with self.store.db() as db:
            self.assertEqual(tuple(db.execute("SELECT rating,reason FROM ratings").fetchone()),
                             (1, None))

    def test_wrong_skills_carries_current_version_and_is_one_shot(self):
        api = Mock(wraps=self.a)
        session = ShortlistFeedbackSession(api)
        # First establish a positive rating so the next card has a real version.
        self.assertEqual(session.submit(session.load()["cards"][0]["callbacks"]["good"]), "saved")
        rec = self.a.request("GET", "/recommendations")["recommendations"][0]
        self.assertIsNotNone(rec["rating_version"])
        buttons = session.load()["cards"][0]["callbacks"]
        api.reset_mock()
        self.assertEqual(session.submit(buttons["wrong_skills"]), "saved")
        self.assertEqual(session.submit(buttons["other"]), "reopen")
        api.request.assert_called_once_with("POST", "/feedback/current-rating", {
            "recommendation_id": rec["recommendation_id"],
            "expected_rating_version": rec["rating_version"],
            "rating": 0, "reason": "wrong_skills"})
        with self.store.db() as db:
            self.assertEqual(tuple(db.execute("SELECT user,rating,reason FROM ratings").fetchone()),
                             ("a", 0, "wrong_skills"))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0], 0)

    def test_dismissed_retraction_is_scoped_versioned_and_one_shot(self):
        a, b = ShortlistFeedbackSession(self.a), ShortlistFeedbackSession(self.b)
        old = a.load()["cards"][0]["callbacks"]
        self.assertEqual(a.submit(old["good"].replace("raf:good:", "raf:retract:")), "invalid")
        self.assertEqual(a.submit(old["wrong_skills"]), "saved")
        self.assertEqual(b.load_dismissed(), [])
        card = a.load_dismissed()[0]
        token = card["callback"]
        self.assertEqual(b.submit(token), "reopen")
        self.assertEqual(a.submit(token.replace("raf:retract:", "raf:good:")), "invalid")
        self.assertEqual(a.submit(token), "retracted")
        self.assertEqual(a.submit(token), "reopen")
        self.assertEqual(a.load_dismissed(), [])
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM ratings").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0], 0)

    def test_dismissed_stale_version_and_uncertain_write(self):
        a, competing = ShortlistFeedbackSession(self.a), ShortlistFeedbackSession(self.a)
        self.assertEqual(a.submit(a.load()["cards"][0]["callbacks"]["not_fit"]), "saved")
        old = a.load_dismissed()[0]["callback"]
        self.assertEqual(competing.submit(competing.load_dismissed()[0]["callback"]), "retracted")
        self.store.refresh()
        self.assertEqual(competing.submit(competing.load()["cards"][0]["callbacks"]["other"]), "saved")
        self.assertEqual(a.submit(old), "reopen")
        api = Mock()
        api.request.side_effect = [self.a.request("GET", "/feedback/dismissed"), OSError("lost reply")]
        session = ShortlistFeedbackSession(api)
        token = session.load_dismissed()[0]["callback"]
        self.assertEqual(session.submit(token), "unconfirmed")
        self.assertEqual(session.submit(token), "reopen")
        self.assertEqual(api.request.call_count, 2)
        self.assertEqual(api.request.call_args.args[:2], ("POST", "/feedback/retract-rating"))

    def test_expiry_refresh_and_restart_do_not_reuse_callbacks(self):
        stamp = [100]
        a = ShortlistFeedbackSession(self.a, clock=lambda: stamp[0])
        old = a.load()["cards"][0]["callbacks"]["good"]
        current = a.load()["cards"][0]["callbacks"]["good"]
        self.assertEqual(a.submit(old), "reopen")
        stamp[0] += 600
        self.assertEqual(a.submit(current), "reopen")
        current = a.load()["cards"][0]["callbacks"]["good"]
        restarted = ShortlistFeedbackSession(self.a)
        restarted.load()
        self.assertEqual(restarted.submit(current), "reopen")
        a.clear()
        self.assertEqual(a.submit(current), "reopen")
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM ratings").fetchone()[0], 0)

    def test_concurrent_uncertain_write_not_replayed(self):
        api = Mock()
        api.request.side_effect = [self.a.request("GET", "/recommendations"), OSError("lost reply")]
        a = ShortlistFeedbackSession(api)
        callbacks = a.load()["cards"][0]["callbacks"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [pool.submit(a.submit, callbacks[x]) for x in ("good", "not_fit")]
            self.assertEqual(sorted(f.result() for f in results), ["reopen", "unconfirmed"])
        self.assertEqual(api.request.call_count, 2)
        self.assertEqual(api.request.call_args.args[:2], ("POST", "/feedback/current-rating"))

    def test_optional_explanation_legacy_and_inconsistent_evidence(self):
        api = Mock()
        raw = self.a.request("GET", "/recommendations")
        rec = raw["recommendations"][0]
        session = ShortlistFeedbackSession(api)
        legacy = {k: v for k, v in rec.items() if k != "match_explanation"}
        api.request.return_value = dict(raw, recommendations=[legacy])
        card = session.load()["cards"][0]
        self.assertIn("legacy API", card["explanation"]["en"][0])
        malformed = dict(rec, matched_skills=["fabricated"])
        api.request.return_value = dict(raw, recommendations=[malformed])
        card = session.load()["cards"][0]
        self.assertEqual(card["explanation"]["en"], ["Match explanation unavailable."])
        self.assertEqual(card["explanation"]["ru"], ["Причина подбора недоступна."])
        self.assertIn("good", card["callbacks"])

    def test_source_context_provenance_and_malformed_optional_fields(self):
        api = Mock()
        raw = self.a.request("GET", "/recommendations")
        rec = raw["recommendations"][0]
        session = ShortlistFeedbackSession(api)
        job = dict(rec["job"], mode="remote", location="Germany",
                   remote_locations=["Germany"])
        evidence = dict(rec, job=job, source_freshness={
            "basis": "source_reported_observation", "timestamp": 1700000000,
            "independently_verified": False})
        api.request.return_value = dict(raw, recommendations=[evidence])
        card = session.load()["cards"][0]
        self.assertEqual(card["source_context"]["en"], [
            "Source work mode: remote", "Source location label: Germany",
            "Remote locations listed by source: Germany",
            "Source-reported observation: 2023-11-14T22:13:20+00:00"])
        self.assertIn("Формат по данным источника: удалённо", card["source_context"]["ru"])
        unknown = dict(job)
        del unknown["remote_locations"]
        receipt = dict(evidence, job=unknown, source_freshness={
            "basis": "receipt_only", "timestamp": 1700000000.5,
            "independently_verified": False})
        api.request.return_value = dict(raw, recommendations=[receipt])
        labels = session.load()["cards"][0]["source_context"]["en"]
        self.assertIn("Remote geographic restrictions unknown; not worldwide eligibility.", labels)
        self.assertIn("Receipt only: 2023-11-14T22:13:20+00:00", labels)
        malformed = dict(evidence, job=dict(job, remote_locations=[]))
        api.request.return_value = dict(raw, recommendations=[malformed])
        card = session.load()["cards"][0]
        self.assertEqual(card["source_context"]["en"][0], "Source work conditions unavailable.")
        self.assertIn("Source-reported observation", card["source_context"]["en"][1])
        self.assertIn("good", card["callbacks"])
        malformed = dict(evidence, source_freshness={"independently_verified": True})
        api.request.return_value = dict(raw, recommendations=[malformed])
        labels = session.load()["cards"][0]["source_context"]["en"]
        self.assertIn("Remote locations listed by source: Germany", labels)
        self.assertEqual(labels[-1], "Source freshness unknown.")
        legacy = {k: v for k, v in rec.items() if k != "source_freshness"}
        api.request.return_value = dict(raw, recommendations=[legacy])
        self.assertIn("Freshness unknown (legacy API)",
                      session.load()["cards"][0]["source_context"]["en"])

    def test_malformed_refresh_invalidates_previous_callbacks(self):
        api = Mock()
        raw = self.a.request("GET", "/recommendations")
        malformed = dict(raw, recommendations=raw["recommendations"] * 2)
        api.request.side_effect = [raw, malformed]
        a = ShortlistFeedbackSession(api)
        old = a.load()["cards"][0]["callbacks"]["good"]
        with self.assertRaises(ValueError):
            a.load()
        self.assertEqual(a.submit(old), "reopen")
        self.assertEqual(api.request.call_count, 2)
