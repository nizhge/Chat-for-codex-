"""Synthetic end-to-end reference-client tests against the actual HTTP handler."""
import tempfile
import threading
import unittest
from pathlib import Path
from http.server import ThreadingHTTPServer

from agent import Store, handler
from survey_client import CandidateAPI, SurveySession, run_interaction


class SurveyClientTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name) / "db.sqlite", "release-1")
        for user in ("a", "b"):
            self.store.save_profile(user, {"roles": ["product manager"]})
        self.server = ThreadingHTTPServer(("127.0.0.1", 0),
            handler(self.store, "z" * 32, {"a": "a" * 32, "b": "b" * 32}, 300))
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        def stop():
            self.server.shutdown()
            self.server.server_close()
            thread.join(timeout=3)
        self.addCleanup(stop)
        self.origin = f"http://127.0.0.1:{self.server.server_port}"
        self.a = SurveySession(CandidateAPI(self.origin, "a" * 32))
        self.b = SurveySession(CandidateAPI(self.origin, "b" * 32))

    def test_localized_interaction_saves_rating_and_reason(self):
        answers = iter(["y", "2", "1"])
        output = []
        run_interaction(self.a, "recommendations_viewed", ask=lambda _: next(answers), show=output.append)
        self.assertIn("Насколько тебе подходят эти вакансии?", output)
        self.assertTrue(any("Не та должность" in s for s in output))
        with self.store.db() as db:
            self.assertEqual(tuple(db.execute("SELECT user,area,rating FROM satisfaction").fetchone()),
                             ("a", "matching", 2))
            self.assertEqual(db.execute("SELECT reason FROM satisfaction_reasons").fetchone()[0], "wrong_role")
        self.assertIsNone(self.a.begin("product_used"))
        self.assertFalse(self.b.preferences())
        self.assertIsNone(self.b.begin("recommendations_viewed"))

    def test_decline_skip_opt_out_and_stale_callback(self):
        run_interaction(self.a, "product_used", ask=lambda _: "n", show=lambda _: None)
        self.assertFalse(self.a.preferences())
        self.a.consent(True)
        generation, _ = self.a.begin("product_used")
        self.a.skip()
        with self.assertRaises(ValueError):
            self.a.rate(generation, 5)
        self.b.consent(True)
        generation, _ = self.b.begin("draft_reviewed")
        self.store.satisfaction_preferences("b", {"enabled": False})
        with self.assertRaises(ValueError):
            self.b.rate(generation, 1)
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction").fetchone()[0], 0)

    def test_release_change_and_duplicate_reason_callback(self):
        self.a.consent(True)
        generation, _ = self.a.begin("product_used")
        self.store.release = "release-2"
        with self.assertRaises(ValueError):
            self.a.rate(generation, 5)
        self.b.consent(True)
        generation, _ = self.b.begin("recommendations_viewed")
        follow_generation, _ = self.b.rate(generation, 2)
        with self.assertRaises(ValueError):
            self.b.rate(generation, 2)
        self.b.reason(follow_generation, "wrong_role")
        with self.assertRaises(ValueError):
            self.b.reason(follow_generation, "wrong_skills")
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT reason FROM satisfaction_reasons").fetchone()[0], "wrong_role")

    def test_transport_rejects_insecure_origin_and_unexpected_routes(self):
        for origin in ("http://example.org", "https://user@example.org", "https://example.org/path"):
            with self.assertRaises(ValueError):
                CandidateAPI(origin, "a" * 32)
        with self.assertRaises(ValueError):
            self.a.api.request("GET", "/admin/satisfaction")
        with self.assertRaises(ValueError):
            CandidateAPI(self.origin, "abc\ninjected")
