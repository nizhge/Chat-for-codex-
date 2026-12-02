import unittest
from shortlist_client import run_shortlist, freshness_label, display_url


class FakeAPI:
    def __init__(self, items):
        self.items = items
        self.calls = []

    def request(self, method, path):
        self.calls.append((method, path))
        return {"recommendations": self.items}


def rec(basis, stamp):
    return {"job": {"title": "Synthetic\x1b[31m", "company": "Example",
                    "url": "https://example.org/job"},
            "source_freshness": {"basis": basis, "timestamp": stamp,
                                 "independently_verified": False}}


class ShortlistRenderTests(unittest.TestCase):
    def test_read_only_localized_and_legacy(self):
        legacy = {"job": {"title": "Old API", "url": "https://example.org/old"}}
        api = FakeAPI([rec("source_reported_observation", 1700000000),
                       rec("receipt_only", 1700000001.5), legacy])
        out = []
        run_shortlist(api, "en", out.append)
        self.assertEqual(api.calls, [("GET", "/recommendations")])
        self.assertIn("Source-reported observation: 2023-11-14T22:13:20+00:00", out)
        self.assertIn("Receipt only: 2023-11-14T22:13:21+00:00", out)
        self.assertIn("Freshness unknown (legacy API)", out)
        self.assertIn("Source link: https://example.org/job", out)
        self.assertTrue(all("\x1b" not in line for line in out))
        self.assertIn("Только получение данных", freshness_label(api.items[1], "ru"))

    def test_malformed_evidence_does_not_display_partial_page(self):
        for invalid in (rec("unknown", 1700000000), rec("receipt_only", True),
                        rec("receipt_only", float("nan")), rec("source_reported_observation", 1.5),
                        rec("receipt_only", -1), {"job": {}, "source_freshness": None},
                        {"job": {}, "source_freshness": {"independently_verified": True}}):
            with self.subTest(invalid=invalid):
                out = []
                with self.assertRaises(ValueError):
                    run_shortlist(FakeAPI([rec("receipt_only", 1700000000), invalid]), "en", out.append)
                self.assertEqual(out, [])

    def test_source_links_are_not_rewritten(self):
        for value in ("javascript:alert(1)", "https://user@example.org/job", "https://example.org/\njob",
                      "https://example.org/\u202ejob", "https://[bad", "http://example.org/job"):
            self.assertIsNone(display_url(value))
        self.assertEqual(display_url("https://example.org/job?a=1&b=2"), "https://example.org/job?a=1&b=2")

    def test_empty_and_oversized(self):
        out = []
        run_shortlist(FakeAPI([]), "en", out.append)
        self.assertIn("No current recommendations.", out)
        with self.assertRaises(ValueError):
            run_shortlist(FakeAPI([rec("receipt_only", 1)] * 31), "en", out.append)
