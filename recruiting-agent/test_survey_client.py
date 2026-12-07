"""Synthetic end-to-end reference-client tests against the actual HTTP handler."""
import tempfile
import threading
import unittest
from pathlib import Path
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from concurrent.futures import ThreadPoolExecutor

from agent import Store, handler
from survey_client import CandidateAPI, SurveySession, run_interaction
from history_client import run_history, page, event_timestamp, safe_text
from shortlist_client import run_shortlist
from profile_client import run_recovery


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

    def assert_conflict(self, api, data):
        with self.assertRaises(HTTPError) as caught:
            api.request("POST", "/satisfaction", data)
        self.assertEqual(caught.exception.code, 409)

    def test_server_rejects_prompt_after_opt_out_even_if_reenabled(self):
        self.a.consent(True)
        _, prompt = self.a.begin("product_used")
        data = dict(release=prompt["release"], area=prompt["area"], rating=5,
                    interaction_token=prompt["interaction_token"])
        self.store.satisfaction_preferences("a", {"enabled": False})
        self.assert_conflict(self.a.api, data)
        self.store.satisfaction_preferences("a", {"enabled": True})
        self.assert_conflict(self.a.api, data)
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction").fetchone()[0], 0)
        # A deliberate voluntary answer is still allowed without an interaction token.
        self.a.api.request("POST", "/satisfaction", dict(release="release-1", area="overall", rating=4))

    def test_stale_followup_cannot_overwrite_newer_answer_even_after_aba(self):
        self.a.consent(True)
        generation, _ = self.a.begin("recommendations_viewed")
        follow_gen, follow = self.a.rate(generation, 2)
        data = dict(release=follow["release"], area=follow["area"], rating=2,
                    reason="wrong_role", interaction_token=follow["interaction_token"])
        self.assert_conflict(self.b.api, data)
        for rating in (5, 2):
            self.a.api.request("POST", "/satisfaction",
                               dict(release="release-1", area="matching", rating=rating))
        self.assert_conflict(self.a.api, data)
        with self.assertRaises(HTTPError) as caught:
            self.a.reason(follow_gen, "wrong_role")
        self.assertEqual(caught.exception.code, 409)
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT rating FROM satisfaction").fetchone()[0], 2)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction_reasons").fetchone()[0], 0)

    def test_prompt_callback_is_atomic_one_shot_and_survives_restart(self):
        self.a.consent(True)
        _, prompt = self.a.begin("draft_reviewed")
        data = dict(release=prompt["release"], area=prompt["area"], rating=3,
                    interaction_token=prompt["interaction_token"])
        reopened = Store(self.store.path, "release-1")
        def submit(_):
            try:
                return reopened.satisfaction("a", data)
            except Exception as exc:
                return type(exc).__name__
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(submit, range(2)))
        self.assertEqual(results.count("StaleInteraction"), 1)
        follow = next(x["follow_up"] for x in results if isinstance(x, dict))
        reason_data = dict(release=follow["release"], area=follow["area"], rating=3,
                           reason="generic_text", interaction_token=follow["interaction_token"])
        self.a.api.request("POST", "/satisfaction", reason_data)
        self.assert_conflict(self.a.api, reason_data)
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT reason FROM satisfaction_reasons").fetchone()[0],
                             "generic_text")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction_interactions").fetchone()[0], 0)

    def test_explicit_begin_retry_after_response_loss_and_skip(self):
        self.a.consent(True)
        original_request = self.a.api.request
        lost = []
        def request(method, path, data=None):
            result = original_request(method, path, data)
            if path == "/satisfaction/prompt" and not lost:
                lost.append((data, result))
                raise TimeoutError("synthetic response loss")
            return result
        self.a.api.request = request
        with self.assertRaises(TimeoutError):
            self.a.begin("product_used")
        generation, prompt = self.a.begin("product_used")
        self.assertEqual(prompt, lost[0][1]["prompt"])
        self.a.skip()
        self.assertIsNone(self.a.begin("product_used"))
        self.assertEqual(original_request("POST", "/satisfaction/prompt", lost[0][0]),
                         {"prompt": None})
        with self.assertRaises(ValueError):
            self.a.rate(generation, 4)
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction_prompts").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction_interactions").fetchone()[0], 0)

    def test_uncertain_answer_receipt_recovers_follow_up_without_replaying(self):
        self.a.consent(True)
        generation, prompt = self.a.begin("recommendations_viewed")
        original_request = self.a.api.request
        writes = []
        def request(method, path, data=None):
            result = original_request(method, path, data)
            if path == "/satisfaction":
                writes.append(data)
                raise TimeoutError("synthetic lost response")
            return result
        self.a.api.request = request
        with self.assertRaises(TimeoutError):
            self.a.rate(generation, 2)
        receipt = {key: prompt[key] for key in ("release", "area", "interaction_token")}
        self.assertEqual(self.b.api.request("POST", "/satisfaction/receipt", receipt),
                         {"accepted": False})
        reopened = Store(self.store.path, "release-1")
        self.assertTrue(reopened.satisfaction_receipt("a", receipt)["accepted"])
        confirmed, (follow_gen, _) = self.a.recover_answer()
        self.assertTrue(confirmed)
        self.assertEqual(len(writes), 1)
        with self.assertRaises(TimeoutError):
            self.a.reason(follow_gen, "wrong_role")
        self.assertEqual(self.a.recover_answer(), (True, None))
        self.assertEqual(len(writes), 2)
        self.assertNotIn("follow_up", reopened.satisfaction_receipt("a", receipt))
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT reason FROM satisfaction_reasons").fetchone()[0], "wrong_role")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction_receipts").fetchone()[0], 2)

    def test_receipt_expiry_and_invalidation(self):
        self.a.consent(True)
        generation, prompt = self.a.begin("product_used")
        receipt = {key: prompt[key] for key in ("release", "area", "interaction_token")}
        lookup = lambda: self.a.api.request("POST", "/satisfaction/receipt", receipt)
        self.assertEqual(lookup(), {"accepted": False})
        self.a.rate(generation, 2)
        self.assertTrue(lookup()["accepted"])
        self.a.skip()
        self.assertNotIn("follow_up", lookup())
        with self.store.db() as db:
            db.execute("UPDATE satisfaction_receipts SET created=0")
        self.assertEqual(lookup(), {"accepted": False})
        self.a.api.request("POST", "/satisfaction", dict(release="release-1", area="overall", rating=2))
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction_receipts").fetchone()[0], 0)
        self.b.consent(True)
        generation, prompt = self.b.begin("draft_reviewed")
        self.b.rate(generation, 5)
        receipt_b = {key: prompt[key] for key in ("release", "area", "interaction_token")}
        self.b.consent(False)
        self.b.consent(True)
        self.assertEqual(self.b.api.request("POST", "/satisfaction/receipt", receipt_b),
                         {"accepted": False})

    def test_cli_recovers_lost_rating_and_reason_responses_without_replay(self):
        original = self.a.api.request
        writes, lookups = [], []

        def request(method, path, data=None):
            result = original(method, path, data)
            if path == "/satisfaction":
                writes.append(dict(data))
                raise TimeoutError("synthetic response loss after commit")
            if path == "/satisfaction/receipt":
                lookups.append(dict(data))
            return result

        self.a.api.request = request
        answers = iter(["y", "2", "y", "1", "y"])
        output = []
        run_interaction(self.a, "recommendations_viewed", lang="en",
                        ask=lambda _: next(answers), show=output.append)
        self.assertIn("Thanks, rating saved.", output)
        self.assertIn("Thanks, reason saved.", output)
        self.assertEqual(len(writes), 2)
        self.assertEqual(len(lookups), 2)
        self.assertEqual([x["interaction_token"] for x in lookups],
                         [x["interaction_token"] for x in writes])
        self.assertNotEqual(writes[0]["interaction_token"], writes[1]["interaction_token"])
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT reason FROM satisfaction_reasons").fetchone()[0],
                             "wrong_role")

    def test_cli_reports_unknown_receipt_without_claiming_save_or_replaying(self):
        original = self.a.api.request
        writes, lookups = [], []

        def request(method, path, data=None):
            if path == "/satisfaction":
                writes.append(dict(data))
                raise TimeoutError("synthetic response loss before delivery")
            if path == "/satisfaction/receipt":
                lookups.append(dict(data))
            return original(method, path, data)

        self.a.api.request = request
        answers = iter(["y", "2", "y"])
        output = []
        run_interaction(self.a, "recommendations_viewed", lang="en",
                        ask=lambda _: next(answers), show=output.append)
        self.assertEqual(len(writes), 1)
        self.assertEqual(len(lookups), 1)
        self.assertIn("Save unconfirmed. No answer was resent.", output)
        self.assertNotIn("Thanks, rating saved.", output)
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction").fetchone()[0], 0)

    def test_cli_declined_or_failed_receipt_lookup_does_not_repeat_write(self):
        for session, choice in ((self.a, "n"), (self.b, "y")):
            with self.subTest(choice=choice):
                original = session.api.request
                writes, lookups = [], []

                def request(method, path, data=None):
                    if path == "/satisfaction":
                        result = original(method, path, data)
                        writes.append(dict(data))
                        raise TimeoutError("synthetic response loss after commit")
                    if path == "/satisfaction/receipt":
                        lookups.append(dict(data))
                        raise TimeoutError("synthetic receipt transport failure")
                    return original(method, path, data)

                session.api.request = request
                answers = iter(["y", "2", choice])
                output = []
                run_interaction(session, "recommendations_viewed", lang="en",
                                ask=lambda _: next(answers), show=output.append)
                self.assertEqual(len(writes), 1)
                self.assertEqual(len(lookups), int(choice == "y"))
                self.assertIn("Save unconfirmed. No answer was resent.", output)
                self.assertNotIn("Thanks, rating saved.", output)
                session.api.request = original
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction").fetchone()[0], 2)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction_reasons").fetchone()[0], 0)

    def test_cli_pre_submission_failure_does_not_offer_receipt(self):
        original = self.a.api.request
        asked = []
        output = []

        def request(method, path, data=None):
            if path == "/status" and asked.count("rating") == 1:
                raise TimeoutError("synthetic pre-submission failure")
            if path in ("/satisfaction", "/satisfaction/receipt"):
                self.fail("No write or receipt lookup expected")
            return original(method, path, data)

        def ask(prompt):
            if "Allow" in prompt:
                return "y"
            if "1–5" in prompt:
                asked.append("rating")
                return "2"
            self.fail("Unexpected receipt prompt")

        self.a.api.request = request
        with self.assertRaises(TimeoutError):
            run_interaction(self.a, "recommendations_viewed", lang="en",
                            ask=ask, show=output.append)
        self.assertIsNone(self.a.uncertain)
        self.assertNotIn("Thanks, rating saved.", output)

    def check_confirmed_rating_with_failed_followup(self, recover):
        for session, failing_path in ((self.a, "/satisfaction/preferences"),
                                      (self.b, "/status")):
            with self.subTest(recover=recover, failing_path=failing_path):
                original = session.api.request
                writes, receipts = [], []

                def request(method, path, data=None):
                    if path == "/satisfaction":
                        result = original(method, path, data)
                        writes.append(dict(data))
                        if recover:
                            raise TimeoutError("synthetic lost answer response")
                        return result
                    if path == "/satisfaction/receipt":
                        receipts.append(dict(data))
                        return original(method, path, data)
                    if path == failing_path and writes:
                        raise TimeoutError("synthetic optional read failure")
                    return original(method, path, data)

                session.api.request = request
                answers = iter(["y", "2", "y"] if recover else ["y", "2"])
                output = []
                run_interaction(session, "recommendations_viewed", lang="en",
                                ask=lambda _: next(answers), show=output.append)
                self.assertIn("Thanks, rating saved.", output)
                self.assertIn("Optional question unavailable. Your rating is saved.", output)
                self.assertNotIn("Save unconfirmed. No answer was resent.", output)
                self.assertEqual(len(writes), 1)
                self.assertEqual(len(receipts), int(recover))
                self.assertIsNone(session.uncertain)
                self.assertIsNone(session.pending)
                self.assertTrue(session.follow_up_unavailable)
                session.api.request = original
                session.clear()
                self.assertFalse(session.follow_up_unavailable)
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction").fetchone()[0], 2)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction_reasons").fetchone()[0], 0)

    def test_cli_confirmed_rating_survives_failed_optional_read(self):
        self.check_confirmed_rating_with_failed_followup(recover=False)

    def test_cli_recovered_rating_survives_failed_optional_read(self):
        self.check_confirmed_rating_with_failed_followup(recover=True)

    def test_followup_contract_rejects_unusable_optional_questions(self):
        self.a.consent(True)
        prompt = {"release": "release-1", "area": "matching"}
        valid = {**prompt, "rating": 2, "interaction_token": "a" * 48,
                 "reason_codes": ["wrong_role", "other"],
                 "question_key": "satisfaction.reason.matching",
                 "question": "What could we improve?"}
        cases = (
            ("valid", {}, True),
            ("missing token", {"interaction_token": None}, False),
            ("bad token", {"interaction_token": "x"}, False),
            ("empty reasons", {"reason_codes": []}, False),
            ("unknown reason", {"reason_codes": ["invalid"]}, False),
            ("duplicate reasons", {"reason_codes": ["other", "other"]}, False),
            ("nested reason", {"reason_codes": [{}]}, False),
            ("wrong question key", {"question_key": "wrong"}, False),
            ("missing question", {"question": None}, False),
            ("wrong area", {"area": "overall"}, False),
            ("bad reason shape", {"reason_codes": "other"}, False),
            ("float rating", {"rating": 2.0}, False),
        )
        for name, changes, accepted in cases:
            with self.subTest(name=name):
                self.a.clear()
                item = self.a.restore_follow_up(prompt, 2, {
                    "follow_up": {**valid, **changes}})
                self.assertEqual(item is not None, accepted)
                self.assertEqual(self.a.pending is not None, accepted)
                self.assertEqual(self.a.follow_up_unavailable, not accepted)
                self.assertIsNone(self.a.uncertain)

    def test_confirmed_rating_survives_missing_followup_token(self):
        self.a.consent(True)
        generation, _ = self.a.begin("recommendations_viewed")
        original = self.a.api.request

        def request(method, path, data=None):
            result = original(method, path, data)
            if path == "/satisfaction":
                del result["follow_up"]["interaction_token"]
            return result

        self.a.api.request = request
        self.assertIsNone(self.a.rate(generation, 2))
        self.assertTrue(self.a.follow_up_unavailable)
        self.assertIsNone(self.a.pending)
        self.assertIsNone(self.a.uncertain)
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction").fetchone()[0], 1)

    def test_mismatched_followup_is_not_rendered_after_confirmed_rating(self):
        self.a.consent(True)
        generation, _ = self.a.begin("recommendations_viewed")
        original = self.a.api.request

        def request(method, path, data=None):
            result = original(method, path, data)
            if path == "/satisfaction":
                result["follow_up"]["area"] = "overall"
            return result

        self.a.api.request = request
        self.assertIsNone(self.a.rate(generation, 2))
        self.assertTrue(self.a.follow_up_unavailable)
        self.assertIsNone(self.a.uncertain)
        self.assertIsNone(self.a.pending)
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction").fetchone()[0], 1)


    def seed_history(self, count=1):
        self.store.ingest("demo", [
            {"id": str(i), "title": "Product Manager", "company": "Synthetic",
             "url": f"https://example.org/{i}"} for i in range(count)])
        self.store.refresh()

    def test_history_client_reports_only_explicit_new_stage(self):
        self.seed_history()
        self.store.refresh()
        answers = iter(["1", "3", "2025-01-01T12:00+03:00", "y"])
        output = []
        run_history(self.a.api, "en", ask=lambda _: next(answers), show=output.append)
        self.assertIn("Stage saved (candidate-reported).", output)
        item = page(self.a.api)[0][0]
        self.assertEqual(item["reported_outcomes"], ["interview"])
        self.assertEqual(page(self.b.api)[0][0]["reported_outcomes"], [])
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT event_at FROM outcome_event_times").fetchone()[0],
                             1735722000)
        # A cancelled stage and an invalid time never write.
        for answers in (iter(["1", "1", "", "n"]), iter(["1", "1", "2025-01-01"])):
            run_history(self.a.api, "en", ask=lambda _: next(answers), show=output.append)
        self.assertEqual(page(self.a.api)[0][0]["reported_outcomes"], ["interview"])

    def test_history_client_stale_new_stage_does_not_overwrite(self):
        self.seed_history()
        item = page(self.a.api)[0][0]
        rid = item["recommendation_id"]
        metadata = item["history_metadata_token"]
        original = self.a.api.request
        writes, output = [], []

        def request(method, path, data=None):
            if method == "POST":
                writes.append((path, dict(data)))
                # A second device reports the stage after the first read its history.
                original("POST", "/feedback/new-outcome",
                         {"recommendation_id": rid, "outcome": "interview",
                          "outcome_at": 1700000000})
            return original(method, path, data)

        self.a.api.request = request
        answers = iter(["1", "3", "2025-01-01T09:00Z", "y"])
        run_history(self.a.api, "en", ask=lambda _: next(answers), show=output.append)
        self.assertEqual(writes, [("/feedback/new-outcome",
                         {"recommendation_id": rid, "outcome": "interview",
                          "outcome_at": 1735722000, "expected_history_metadata": metadata})])
        self.assertIn("Stage already reported. Reopen history before editing.", output)
        self.assertNotIn("Stage saved (candidate-reported).", output)
        self.assertEqual(page(self.a.api)[0][0]["outcome_event_times"],
                         {"interview": 1700000000})
        self.assertEqual(page(self.b.api)[0][0]["outcome_event_times"], {})
        reopened = Store(self.store.path, "release-1")
        self.assertEqual(reopened.recommendation_history("a")["history"][0]["outcome_event_times"],
                         {"interview": 1700000000})

    def test_new_outcome_route_rejects_duplicates_and_invalid_payloads(self):
        self.seed_history()
        rid = page(self.a.api)[0][0]["recommendation_id"]
        other = page(self.b.api)[0][0]["recommendation_id"]
        route = "/feedback/new-outcome"
        data = {"recommendation_id": rid, "outcome": "interview"}
        for invalid in (dict(data, rating=1), dict(data, outcome=None),
                        dict(data, outcome_at=None), dict(data, expected_outcome_at=None)):
            with self.subTest(invalid=invalid), self.assertRaises(HTTPError) as cm:
                self.a.api.request("POST", route, invalid)
            self.assertEqual(cm.exception.code, 400)
        with self.assertRaises(HTTPError) as cm:
            self.a.api.request("POST", route, dict(data, recommendation_id=other))
        self.assertEqual(cm.exception.code, 404)
        self.assertTrue(self.a.api.request("POST", route, data)["accepted"])
        for duplicate in (data, dict(data, outcome_at=1700000000)):
            with self.assertRaises(HTTPError) as cm:
                self.a.api.request("POST", route, duplicate)
            self.assertEqual(cm.exception.code, 409)
        self.assertEqual(page(self.a.api)[0][0]["outcome_event_times"], {"interview": None})
        # Explicit conditional correction remains available; legacy route remains compatible.
        self.a.api.request("POST", "/feedback/outcome-date",
                           dict(data, outcome_at=1700000000, expected_outcome_at=None))
        self.a.api.request("POST", "/feedback", dict(data, outcome_at=1700000100))
        self.assertEqual(page(self.a.api)[0][0]["outcome_event_times"],
                         {"interview": 1700000100})
        self.assertEqual(page(self.b.api)[0][0]["outcome_event_times"], {})

    def test_history_client_pagination_and_uncertain_write(self):
        self.seed_history(12)
        original = self.a.api.request
        writes = []

        def request(method, path, data=None):
            result = original(method, path, data)
            if method == "POST":
                writes.append(data)
                raise TimeoutError("synthetic response loss")
            return result

        first, cursor = page(self.a.api)
        self.assertEqual(len(first), 10)
        second, end = page(self.a.api, cursor)
        self.assertEqual(len(second), 2)
        self.assertIsNone(end)
        self.a.api.request = request
        answers = iter(["n", "1", "4", "", "y"])
        output = []
        run_history(self.a.api, "en", ask=lambda _: next(answers), show=output.append)
        self.assertEqual(writes, [{"recommendation_id": second[0]["recommendation_id"],
                                  "outcome": "offer",
                                  "expected_history_metadata": second[0]["history_metadata_token"]}])
        self.assertIn("Save unconfirmed. No write was retried. Reopen history to check.", output)
        self.assertNotIn("Stage saved (candidate-reported).", output)
        self.assertEqual(page(self.a.api, cursor)[0][0]["reported_outcomes"], ["offer"])
        with self.assertRaises(ValueError):
            self.a.api.request("GET", "/recommendations/history?limit=10&extra=1")
        with self.assertRaises(ValueError):
            page(self.a.api, "../admin")

    def test_history_client_explicit_date_backfill_and_correction(self):
        self.seed_history()
        rid = page(self.a.api)[0][0]["recommendation_id"]
        self.a.api.request("POST", "/feedback", {"recommendation_id": rid, "outcome": "interview"})
        self.assertEqual(page(self.a.api)[0][0]["outcome_event_times"], {"interview": None})
        self.assertEqual(page(self.b.api)[0][0]["outcome_event_times"], {})
        original = self.a.api.request
        writes = []

        def request(method, path, data=None):
            if method == "POST":
                writes.append(dict(data))
            return original(method, path, data)

        self.a.api.request = request
        output = []
        def run(*values):
            answers = iter(values)
            run_history(self.a.api, "en", ask=lambda _: next(answers), show=output.append)

        run("1", "c", "1", "2025-01-01T12:00+03:00", "y")
        self.assertIn("Date saved (candidate-reported).", output)
        self.assertEqual(page(self.a.api)[0][0]["outcome_event_times"], {"interview": 1735722000})
        self.assertTrue(any("interview | unknown" in line for line in output))
        run("1", "c", "1", "")
        run("1", "c", "1", "2025-01-01T09:00Z")
        run("1", "c", "1", "2025-01-02T09:00Z", "n")
        self.assertEqual(len(writes), 1)
        run("1", "c", "1", "2025-01-02T09:00Z", "y")
        self.assertEqual(len(writes), 2)
        self.assertEqual(page(self.a.api)[0][0]["outcome_event_times"], {"interview": 1735808400})
        self.assertEqual(page(self.b.api)[0][0]["outcome_event_times"], {})
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0], 1)
        reopened = Store(self.store.path, "release-1")
        self.assertEqual(reopened.recommendation_history("a")["history"][0]["outcome_event_times"],
                         {"interview": 1735808400})

    def test_history_client_explicit_clear_preserves_stage_and_receipt(self):
        self.seed_history()
        item = page(self.a.api)[0][0]
        rid = item["recommendation_id"]
        metadata = item["history_metadata_token"]
        original = self.a.api.request
        initial = 1700000000
        original("POST", "/feedback", {"recommendation_id": rid,
                 "outcome": "interview", "outcome_at": initial})
        version = page(self.a.api)[0][0]["outcome_date_versions"]["interview"]
        with self.store.db() as db:
            before = tuple(db.execute("SELECT * FROM outcomes").fetchone())
        writes, output, prompts = [], [], []

        def request(method, path, data=None):
            if method == "POST":
                writes.append((path, dict(data)))
            return original(method, path, data)

        self.a.api.request = request

        def run(*values, lang="en"):
            answers = iter(values)
            def ask(prompt):
                prompts.append(prompt)
                return next(answers)
            run_history(self.a.api, lang, ask=ask, show=output.append)

        run("1", "c", "1", "")
        run("1", "c", "1", "unknown", "n")
        run("1", "1", "unknown")
        self.assertEqual(writes, [])
        self.assertIn("Confirm clearing the date only? [y/N] ", prompts)
        run("1", "c", "1", "unknown", "y", lang="ru")
        self.assertIn("Дата удалена; этап сохранён.", output)
        self.assertIn("Подтвердить удаление только даты? [y/N] ", prompts)
        self.assertEqual(writes, [("/feedback/outcome-date", {
            "recommendation_id": rid, "outcome": "interview", "outcome_at": None,
            "expected_outcome_at": initial, "expected_outcome_version": version, "expected_history_metadata": metadata})])
        item = page(self.a.api)[0][0]
        self.assertEqual(item["reported_outcomes"], ["interview"])
        self.assertEqual(item["outcome_event_times"], {"interview": None})
        self.assertNotEqual(item["outcome_date_versions"]["interview"], version)
        self.assertEqual(page(self.b.api)[0][0]["outcome_event_times"], {})
        with self.store.db() as db:
            self.assertEqual(tuple(db.execute("SELECT * FROM outcomes").fetchone()), before)
        run("1", "c", "1", "unknown")
        self.assertIn("Date unchanged.", output)
        self.assertEqual(len(writes), 1)
        reopened = Store(self.store.path, "release-1")
        self.assertEqual(reopened.recommendation_history("a")["history"][0]["outcome_event_times"],
                         {"interview": None})

    def test_history_client_clear_conflict_and_uncertain_response_do_not_replay(self):
        self.seed_history()
        item = page(self.a.api)[0][0]
        rid = item["recommendation_id"]
        metadata = item["history_metadata_token"]
        original = self.a.api.request
        initial = 1700000000
        original("POST", "/feedback", {"recommendation_id": rid,
                 "outcome": "offer", "outcome_at": initial})
        version = page(self.a.api)[0][0]["outcome_date_versions"]["offer"]
        writes, output = [], []

        def request(method, path, data=None):
            if method != "POST":
                return original(method, path, data)
            writes.append((path, dict(data)))
            if len(writes) == 1:
                for date in (initial + 3600, initial):
                    original("POST", "/feedback", {"recommendation_id": rid,
                             "outcome": "offer", "outcome_at": date})
                return original(method, path, data)
            original(method, path, data)
            raise TimeoutError("synthetic response loss")

        self.a.api.request = request

        def run():
            answers = iter(["1", "c", "1", "unknown", "y"])
            run_history(self.a.api, "en", ask=lambda _: next(answers), show=output.append)

        run()
        self.assertIn("Date changed. Reopen history before editing.", output)
        self.assertEqual(page(self.a.api)[0][0]["outcome_event_times"], {"offer": initial})
        self.assertEqual(writes[0], ("/feedback/outcome-date", {
            "recommendation_id": rid, "outcome": "offer", "outcome_at": None,
            "expected_outcome_at": initial, "expected_outcome_version": version, "expected_history_metadata": metadata}))
        fresh_version = page(self.a.api)[0][0]["outcome_date_versions"]["offer"]
        self.assertNotEqual(fresh_version, version)
        run()
        self.assertEqual(len(writes), 2)
        self.assertEqual(writes[1], ("/feedback/outcome-date", {
            "recommendation_id": rid, "outcome": "offer", "outcome_at": None,
            "expected_outcome_at": initial, "expected_outcome_version": fresh_version, "expected_history_metadata": metadata}))
        self.assertIn("Save unconfirmed. No write was retried. Reopen history to check.", output)
        self.assertNotIn("Date cleared; stage retained.", output)
        self.assertEqual(page(self.a.api)[0][0]["reported_outcomes"], ["offer"])
        self.assertEqual(page(self.a.api)[0][0]["outcome_event_times"], {"offer": None})
        self.assertEqual(page(self.b.api)[0][0]["outcome_event_times"], {})

    def test_history_client_stale_correction_does_not_overwrite(self):
        self.seed_history()
        item = page(self.a.api)[0][0]
        rid = item["recommendation_id"]
        metadata = item["history_metadata_token"]
        original = self.a.api.request
        original("POST", "/feedback", {"recommendation_id": rid, "outcome": "interview"})
        version = page(self.a.api)[0][0]["outcome_date_versions"]["interview"]
        answers = iter(["1", "c", "1", "2025-01-01T09:00Z", "y"])
        output, writes = [], []

        def request(method, path, data=None):
            if method == "POST":
                writes.append((path, dict(data)))
                # Simulate a second device editing after the first displayed its date.
                original("POST", "/feedback", {"recommendation_id": rid,
                         "outcome": "interview", "outcome_at": 1700000000})
            return original(method, path, data)

        self.a.api.request = request
        run_history(self.a.api, "en", ask=lambda _: next(answers), show=output.append)
        self.assertEqual(writes, [("/feedback/outcome-date", {"recommendation_id": rid,
                         "outcome": "interview", "outcome_at": 1735722000,
                         "expected_outcome_at": None, "expected_outcome_version": version, "expected_history_metadata": metadata})])
        self.assertIn("Date changed. Reopen history before editing.", output)
        self.assertNotIn("Date saved (candidate-reported).", output)
        self.assertEqual(page(self.a.api)[0][0]["outcome_event_times"],
                         {"interview": 1700000000})
        self.assertNotEqual(page(self.a.api)[0][0]["outcome_date_versions"]["interview"], version)

    def test_history_client_rejects_aba_correction_with_original_version(self):
        self.seed_history()
        item = page(self.a.api)[0][0]
        rid = item["recommendation_id"]
        metadata = item["history_metadata_token"]
        original = self.a.api.request
        initial = 1700000000
        original("POST", "/feedback", {"recommendation_id": rid,
                 "outcome": "interview", "outcome_at": initial})
        version = page(self.a.api)[0][0]["outcome_date_versions"]["interview"]
        answers = iter(["1", "c", "1", "2025-01-01T09:00Z", "y"])
        output, writes = [], []

        def request(method, path, data=None):
            if method == "POST":
                writes.append((path, dict(data)))
                # The date returns to its original value, but its version must not.
                for date in (initial + 3600, initial):
                    original("POST", "/feedback", {"recommendation_id": rid,
                             "outcome": "interview", "outcome_at": date})
            return original(method, path, data)

        self.a.api.request = request
        run_history(self.a.api, "en", ask=lambda _: next(answers), show=output.append)
        self.assertEqual(writes, [("/feedback/outcome-date", {"recommendation_id": rid,
                         "outcome": "interview", "outcome_at": 1735722000,
                         "expected_outcome_at": initial, "expected_outcome_version": version, "expected_history_metadata": metadata})])
        self.assertIn("Date changed. Reopen history before editing.", output)
        self.assertNotIn("Date saved (candidate-reported).", output)
        item = page(self.a.api)[0][0]
        self.assertEqual(item["outcome_event_times"], {"interview": initial})
        self.assertNotEqual(item["outcome_date_versions"]["interview"], version)

    def test_history_client_lost_correction_response_is_readable_without_replay(self):
        self.seed_history()
        rid = page(self.a.api)[0][0]["recommendation_id"]
        self.a.api.request("POST", "/feedback", {"recommendation_id": rid, "outcome": "offer"})
        original = self.a.api.request
        writes = []
        def request(method, path, data=None):
            result = original(method, path, data)
            if method == "POST":
                writes.append(data)
                raise TimeoutError("synthetic response loss")
            return result
        self.a.api.request = request
        answers = iter(["1", "c", "1", "2025-01-01T09:00Z", "y"])
        output = []
        run_history(self.a.api, "en", ask=lambda _: next(answers), show=output.append)
        self.assertEqual(len(writes), 1)
        self.assertIn("Save unconfirmed. No write was retried. Reopen history to check.", output)
        self.assertNotIn("Date saved (candidate-reported).", output)
        self.assertEqual(page(self.a.api)[0][0]["outcome_event_times"], {"offer": 1735722000})

    def test_history_client_source_text_and_event_time(self):
        self.assertEqual(safe_text("A\x1b[31m\nB\u202e"), "A [31m B ")
        self.assertIsNone(event_timestamp(""))
        for value in ("2025-01-01", "2025-01-01T12:00", "9999-01-01T12:00Z"):
            with self.assertRaises(ValueError):
                event_timestamp(value)

    def test_history_client_rejects_normalized_invalid_offsets(self):
        invalid = ("2025-01-01T12:00+02:60", "2025-01-01T12:00-02:60",
                   "2025-01-01T12:00+00:99", "2025-01-01T12:00-00:60",
                   "2025-01-01T12:00+24:00")
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                event_timestamp(value)
        for value in ("2025-01-01T12:00+03:00", "2025-01-01T09:00Z",
                      "2025-01-01T04:00-05:00", "2025-01-01T14:30+05:30"):
            with self.subTest(value=value):
                self.assertEqual(event_timestamp(value), 1735722000)

    def test_history_client_invalid_offset_never_writes_outcome_or_correction(self):
        self.seed_history()
        rid = page(self.a.api)[0][0]["recommendation_id"]
        original = self.a.api.request
        original("POST", "/feedback", {"recommendation_id": rid, "outcome": "interview"})
        writes = []

        def request(method, path, data=None):
            if method == "POST":
                writes.append((path, data))
            return original(method, path, data)

        self.a.api.request = request
        for values in (("1", "1", "2025-01-01T12:00+02:60", "y"),
                       ("1", "c", "1", "2025-01-01T12:00-02:60", "y")):
            answers = iter(values)
            output = []
            run_history(self.a.api, "en", ask=lambda _: next(answers), show=output.append)
            self.assertIn("Invalid event time. Nothing was sent.", output)
        self.assertEqual(writes, [])
        self.assertEqual(page(self.a.api)[0][0]["outcome_event_times"], {"interview": None})

    def test_transport_rejects_insecure_origin_and_unexpected_routes(self):
        for origin in ("http://example.org", "https://user@example.org", "https://example.org/path"):
            with self.assertRaises(ValueError):
                CandidateAPI(origin, "a" * 32)
        with self.assertRaises(ValueError):
            self.a.api.request("GET", "/admin/satisfaction")
        with self.assertRaises(ValueError):
            CandidateAPI(self.origin, "abc\ninjected")

    def test_explicit_recovery_client_over_actual_http(self):
        with self.store.db() as db:
            db.execute("UPDATE profiles SET payload=? WHERE user=?", ("{broken", "a"))
        original_b = self.b.api.request("GET", "/profile")
        answers = iter(["Analyst", "-", "-", "remote", "n", "y"])
        out = []
        run_recovery(self.a.api, "en", ask=lambda _: next(answers), show=out.append)
        self.assertIn("Preferences recovered. Matching will update on the next cycle.", out)
        saved = self.a.api.request("GET", "/profile")["profile"]
        self.assertEqual(saved, {"roles": ["analyst"], "skills": [], "locations": [],
                                 "mode": "remote", "paused": False})
        self.assertEqual(self.b.api.request("GET", "/profile"), original_b)
        out.clear()
        run_recovery(self.a.api, "en", ask=lambda _: self.fail("Healthy profile prompted"),
                     show=out.append)
        self.assertEqual(out, ["Recovery unavailable. Reopen preferences."])

    def test_recovery_bridge_relink_and_truncated_receipt_over_http(self):
        import asyncio
        from unittest.mock import patch
        from resumetto_binding import BindingGrant, LinkedCandidateResolver
        from resumetto_bot_bridge import AsyncFeedbackBridge

        self.store.ingest("demo", [{"id": "one", "title": "Product Manager",
                                   "company": "Synthetic", "url": "https://example.org/one"}])
        self.store.refresh()
        rec = self.a.api.request("GET", "/recommendations")["recommendations"][0]["recommendation_id"]
        self.a.api.request("POST", "/feedback", {"recommendation_id": rec, "rating": 1})
        self.a.api.request("POST", "/feedback", {"recommendation_id": rec, "outcome": "interview"})
        original_b = self.b.api.request("GET", "/profile")
        with self.store.db() as db:
            db.execute("UPDATE profiles SET payload=? WHERE user=?", ("{broken", "a"))
        damaged = self.a.api.request("GET", "/profile/recovery")
        grants = {1: BindingGrant(1, "1" * 64, self.a.api),
                  2: BindingGrant(2, "2" * 64, self.b.api)}
        bridge = AsyncFeedbackBridge(LinkedCandidateResolver(grants.get), enabled=True)
        a = dict(actor_id=1, chat_id=1, chat_type="private")
        b = dict(actor_id=2, chat_id=2, chat_type="private")
        raw = "Analyst | Python | - | remote | n"
        sent = []
        cls = self.server.RequestHandlerClass
        send_header = cls.send_header

        def truncated_header(instance, key, value):
            if (instance.command == "PUT" and instance.path == "/profile/recovery"
                    and key.lower() == "content-length"):
                sent.append(1)
                # Real committed response, valid JSON bytes, missing declared tail.
                value = str(int(value) + 10)
            return send_header(instance, key, value)

        async def scenario():
            old = await bridge.preview_recovery(**a, raw=raw)
            self.assertEqual(old["status"], "recovery_preview")
            token = old["callback"]
            self.assertEqual(await bridge.dispatch_callback(**b, data=token),
                             {"status": "reopen_settings"})
            grants.pop(1)
            self.assertEqual(await bridge.dispatch_callback(**a, data=token),
                             {"status": "not_linked"})
            grants[1] = BindingGrant(1, "3" * 64, self.a.api)
            self.assertEqual(await bridge.dispatch_callback(**a, data=token),
                             {"status": "reopen_settings"})
            self.assertEqual(self.a.api.request("GET", "/profile/recovery"), damaged)
            fresh = await bridge.preview_recovery(**a, raw=raw)
            self.assertEqual(fresh["status"], "recovery_preview")
            with patch.object(cls, "send_header", truncated_header):
                self.assertEqual(await bridge.dispatch_callback(**a, data=fresh["callback"]),
                                 {"status": "recovery_unconfirmed"})
                self.assertEqual(await bridge.dispatch_callback(**a, data=fresh["callback"]),
                                 {"status": "reopen_settings"})
            self.assertEqual(sent, [1])
            saved = self.a.api.request("GET", "/profile")
            self.assertEqual(saved["profile"], fresh["profile"])
            self.assertNotEqual(saved["profile_version"], damaged["profile_version"])
            self.assertEqual(await bridge.preview_recovery(**a, raw=raw),
                             {"status": "recovery_unavailable"})

        asyncio.run(scenario())
        self.assertEqual(self.b.api.request("GET", "/profile"), original_b)
        with self.store.db(readonly=True) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM outcomes WHERE user='a' AND stage='interview'").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT count(*) FROM ratings WHERE user='a'").fetchone()[0], 1)

    def test_shortlist_client_reads_actual_candidate_http_contract(self):
        import time
        observed = int(time.time()) - 60
        self.store.save_profile("a", {"roles": ["product manager"], "skills": ["python"]})
        self.store.save_profile("b", {"roles": ["unrelated role"]})
        explicit = {"id": "observed", "title": "Product Manager", "company": "Synthetic",
                    "url": "https://example.org/observed", "source_observed_at": observed,
                    "skills": ["python", "sql"]}
        legacy = {"id": "legacy", "title": "Product Manager", "company": "Synthetic",
                  "url": "https://example.org/legacy"}
        self.store.ingest("demo", [explicit, legacy])
        self.store.refresh()
        out = []
        run_shortlist(self.a.api, "en", out.append)
        self.assertTrue(any(line.startswith("Source-reported observation: ") for line in out))
        self.assertTrue(any(line.startswith("Receipt only: ") for line in out))
        self.assertIn("Source link: https://example.org/observed", out)
        self.assertIn("Source link: https://example.org/legacy", out)
        self.assertIn("In your profile: python", out)
        self.assertIn("Not listed in your profile: sql", out)
        self.assertIn("Source did not list skills", out)
        other = []
        run_shortlist(self.b.api, "en", other.append)
        self.assertIn("No current recommendations.", other)
        self.assertFalse(any("Source link:" in line for line in other))
        self.store.ingest("demo", [dict(explicit, active=False)])
        out = []
        run_shortlist(self.a.api, "en", out.append)
        self.assertNotIn("Source link: https://example.org/observed", out)
        self.assertIn("Source link: https://example.org/legacy", out)

    def test_current_rating_end_to_end_stale_snapshot_and_isolation(self):
        job = {"id": "one", "title": "Product Manager", "company": "Synthetic",
               "url": "https://example.org/one"}
        self.store.ingest("demo", [job])
        self.store.refresh()
        old_snapshot = self.a.api.request("GET", "/recommendations")["recommendations"][0]
        old = old_snapshot["recommendation_id"]
        # Update the source while the candidate is deciding.
        answers = iter(["1", "1", "y"])
        def choose(prompt):
            answer = next(answers)
            if answer == "y":
                self.store.ingest("demo", [dict(job, company="Updated")])
            return answer
        out = []
        run_shortlist(self.a.api, "en", out.append, feedback=True, ask=choose)
        self.assertIn("Recommendation changed. Reopen the shortlist.", out)
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM ratings").fetchone()[0], 0)
        self.store.refresh()
        new_snapshot = self.a.api.request("GET", "/recommendations")["recommendations"][0]
        new = new_snapshot["recommendation_id"]
        self.assertNotEqual(old, new)
        path = "/feedback/current-rating"
        # Missing version is a malformed request, not an eligibility conflict.
        with self.assertRaises(HTTPError) as e:
            self.a.api.request("POST", path, {"recommendation_id": new, "rating": 1})
        self.assertEqual(e.exception.code, 400)
        e.exception.close()
        # Exercise actual eligibility/ownership checks using well-formed callbacks.
        for api, snapshot, status in ((self.b.api, new_snapshot, 404),
                                      (self.a.api, old_snapshot, 409)):
            with self.assertRaises(HTTPError) as e:
                api.request("POST", path, {"recommendation_id": snapshot["recommendation_id"],
                                           "rating": 1,
                                           "expected_rating_version": snapshot["rating_version"]})
            self.assertEqual(e.exception.code, status)
            e.exception.close()
        answers = iter(["1", "0", "3", "y"])
        out = []
        run_shortlist(self.a.api, "en", out.append, feedback=True, ask=lambda _: next(answers))
        self.assertIn("Rating saved.", out)
        self.assertEqual(self.a.api.request("GET", "/recommendations")["recommendations"], [])
        self.assertEqual(len(self.b.api.request("GET", "/recommendations")["recommendations"]), 1)
        reopened = Store(self.store.path, "release-1")
        reopened.refresh()
        self.assertEqual(reopened.recommendations("a"), [])
        self.assertEqual(len(reopened.recommendations("b")), 1)
        with self.assertRaises(HTTPError) as e:
            self.a.api.request("POST", path, {"recommendation_id": new, "rating": 1,
                                              "expected_rating_version": new_snapshot["rating_version"]})
        self.assertEqual(e.exception.code, 409)
        e.exception.close()
        with reopened.db() as db:
            self.assertEqual(tuple(db.execute("SELECT user,rec,rating,reason FROM ratings").fetchone()),
                             ("a", new, 0, "wrong_skills"))
        # Historical feedback remains available to legacy clients, without fallback in the CLI.
        self.a.api.request("POST", "/feedback", {"recommendation_id": new, "rating": 1})
        reopened.refresh()
        self.assertEqual(len(reopened.recommendations("a")), 1)
