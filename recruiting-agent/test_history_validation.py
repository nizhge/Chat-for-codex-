"""Synthetic malformed history responses must never enable outcome writes."""
import unittest

from history_client import (KIND, HistoryTraversal, HistoryTraversalError, page,
                            run_history, telegram_history_page)
from resumetto_feedback_adapter import ShortlistFeedbackSession


def item(key, stages=()):
    return {"recommendation_id": key * 64,
            "metadata_basis": "recommendation_snapshot",
            "title": "Synthetic role", "company": "Synthetic company",
            "reported_outcomes": list(stages)}


def response(items, cursor=None):
    return {"kind": KIND, "history": items, "next_cursor": cursor}


class FakeAPI:
    def __init__(self, *pages):
        self.pages = iter(pages)
        self.calls = []

    def request(self, method, path, data=None):
        self.calls.append((method, path, data))
        if method != "GET":
            raise AssertionError("Unexpected mutation")
        return next(self.pages)


class HistoryValidationTests(unittest.TestCase):
    def test_duplicate_and_malformed_pages_fail_before_any_selection(self):
        cases = [
            response([item("a"), item("a")]),
            response([item("a", ["interview", "interview"])]),
            {"kind": KIND, "history": []},
            [],
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                cli = FakeAPI(payload)
                with self.assertRaises(ValueError):
                    run_history(cli, "en", ask=lambda _: self.fail("Unexpected prompt"),
                                show=lambda _: None)
                self.assertEqual([call[0] for call in cli.calls], ["GET"])
                telegram = FakeAPI(payload)
                with self.assertRaises(ValueError):
                    telegram_history_page(telegram, include_items=True)
                self.assertEqual([call[0] for call in telegram.calls], ["GET"])

    def test_continuation_cannot_include_the_exclusive_cursor(self):
        cursor = "a" * 64
        first = response([item("a")], cursor)
        repeated = response([item("a"), item("b")])
        cli = FakeAPI(first, repeated)
        answers = iter(["n"])
        with self.assertRaises(ValueError):
            run_history(cli, "en", ask=lambda _: next(answers), show=lambda _: None)
        self.assertEqual([call[0] for call in cli.calls], ["GET", "GET"])
        telegram = FakeAPI(repeated)
        with self.assertRaises(ValueError):
            telegram_history_page(telegram, cursor, include_items=True)

    def test_malformed_metadata_token_prevents_selection(self):
        for token in (None, True, "invalid", "x"*64):
            with self.subTest(token=token), self.assertRaises(ValueError):
                page(FakeAPI(response([dict(item("a"), history_metadata_token=token)])))

    def test_metadata_token_sent_by_both_clients_and_conflict_requires_reopen(self):
        from urllib.error import HTTPError
        payload = response([dict(item("a"), history_metadata_token="b"*64)])

        class ConflictAPI(FakeAPI):
            def request(self, method, path, data=None):
                if method == "POST":
                    self.calls.append((method, path, data))
                    raise HTTPError(path, 412, "Metadata changed", {}, None)
                return super().request(method, path, data)

        cli = ConflictAPI(payload)
        output = []
        answers = iter(["1", "3", "", "y"])
        run_history(cli, "en", ask=lambda _: next(answers), show=output.append)
        self.assertIn("History metadata changed. Reopen history.", output)
        api = ConflictAPI(payload)
        session = ShortlistFeedbackSession(api)
        view = session.load_history()
        choices = session.history_action(view["actions"][0]["data"])
        confirm = session.history_action(choices["actions"][2]["data"])
        action = confirm["actions"][0]["data"]
        self.assertEqual(session.history_action(action), {"status": "reopen_history"})
        self.assertEqual(session.history_action(action), {"status": "reopen_history"})
        expected = ("POST", "/feedback/new-outcome", {"recommendation_id": "a"*64,
                    "outcome": "interview", "expected_history_metadata": "b"*64})
        self.assertEqual(cli.calls[-1], expected)
        self.assertEqual(api.calls[-1], expected)
        self.assertEqual(len(api.calls), 2)

    def test_valid_distinct_items_remain_selectable(self):
        payload = response([item("a", ["interview"]), item("b")])
        items, cursor = page(FakeAPI(payload))
        self.assertEqual(len(items), 2)
        self.assertIsNone(cursor)
        reports, cursor, items = telegram_history_page(FakeAPI(payload), include_items=True)
        self.assertIn("interview", reports["en"])
        self.assertEqual(len(items), 2)
        self.assertIsNone(cursor)

    def test_nonadjacent_duplicate_invalidates_traversal_in_both_clients(self):
        for repeated in (item("a"), dict(item("c"), source_job_id="demo:one")):
            with self.subTest(repeated=repeated):
                first = response([dict(item("a"), source_job_id="demo:one")], "a"*64)
                second = response([dict(item("b"), source_job_id="demo:two")], "b"*64)
                third = response([repeated])
                cli = FakeAPI(first, second, third)
                prompts, shown = [], []

                def ask(prompt):
                    prompts.append(prompt)
                    return "n"

                run_history(cli, "en", ask=ask, show=shown.append)
                self.assertEqual(len(prompts), 2)
                self.assertIn("Reopen history", shown[-1])
                self.assertEqual([call[0] for call in cli.calls], ["GET"]*3)

                api = FakeAPI(first, second, third, first)
                session = ShortlistFeedbackSession(api)
                first_view = session.load_history()
                second_view = session.load_history(first_view["next"])
                result = session.load_history(second_view["next"])
                self.assertEqual(result, {"status": "reopen_history"})
                self.assertEqual(session.history_action(second_view["actions"][0]["data"]),
                                 {"status": "reopen_history"})
                self.assertEqual(session.load_history(second_view["next"]),
                                 {"status": "reopen_history"})
                self.assertEqual(session.load_history()["status"], "history")
                self.assertEqual([call[0] for call in api.calls], ["GET"]*4)

    def test_history_job_identity_and_bounded_state(self):
        for jobs in (["demo:one", "demo:one"], ["invalid", "demo:two"]):
            with self.subTest(jobs=jobs):
                with self.assertRaises(ValueError):
                    page(FakeAPI(response([dict(item("a"), source_job_id=jobs[0]),
                                           dict(item("b"), source_job_id=jobs[1])])))
        traversal = HistoryTraversal()
        traversal.MAX_ITEMS = 1
        traversal.accept([item("a")])
        with self.assertRaises(HistoryTraversalError):
            traversal.accept([item("b")])
        self.assertEqual(traversal._ids, {"a"*64})

    def test_distinct_continuations_remain_available(self):
        first = response([item("a")], "a"*64)
        second = response([item("b")], "b"*64)
        third = response([item("c")])
        cli = FakeAPI(first, second, third)
        answers = iter(["n", "n", "q"])
        run_history(cli, "en", ask=lambda _: next(answers), show=lambda _: None)
        self.assertEqual([call[0] for call in cli.calls], ["GET"]*3)
        session = ShortlistFeedbackSession(FakeAPI(first, second, third))
        view = session.load_history()
        view = session.load_history(view["next"])
        view = session.load_history(view["next"])
        self.assertEqual(view["status"], "history")
        self.assertIsNone(view["next"])
        self.assertEqual(len(view["actions"]), 1)
