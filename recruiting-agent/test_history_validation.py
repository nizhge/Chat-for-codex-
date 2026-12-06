"""Synthetic malformed history responses must never enable outcome writes."""
import unittest

from history_client import KIND, page, run_history, telegram_history_page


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

    def test_valid_distinct_items_remain_selectable(self):
        payload = response([item("a", ["interview"]), item("b")])
        items, cursor = page(FakeAPI(payload))
        self.assertEqual(len(items), 2)
        self.assertIsNone(cursor)
        reports, cursor, items = telegram_history_page(FakeAPI(payload), include_items=True)
        self.assertIn("interview", reports["en"])
        self.assertEqual(len(items), 2)
        self.assertIsNone(cursor)
