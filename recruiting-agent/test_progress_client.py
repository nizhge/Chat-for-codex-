"""Synthetic progress view tests against actual Store output."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from agent import Store
from progress_client import progress_lines, run_progress


class ProgressTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name) / "db.sqlite", "release-1")
        self.store.save_profile("a", {"roles": ["product manager"]})
        self.store.save_profile("b", {"roles": ["product manager"]})

    def test_empty_candidate_one_read_and_unknown_denominator(self):
        api = Mock()
        api.request.return_value = self.store.status("b")
        for lang, marker in (("en", "no denominator"), ("ru", "нет знаменателя")):
            with self.subTest(lang=lang):
                api.reset_mock()
                lines = []
                run_progress(api, lang, lines.append)
                api.request.assert_called_once_with("GET", "/status")
                self.assertTrue(any(marker in x for x in lines))
                self.assertFalse(any("0/0" in x for x in lines))
        self.assertEqual(self.store.status("b")["outcomes"], {})

    def test_funnel_timing_and_cohort(self):
        with patch("agent.time.time", return_value=1705000000):
            self.store.ingest("demo", [{"id": str(i), "title": "Product Manager",
                                       "company": "Synthetic", "url": "https://example.org/" + str(i)}
                                      for i in (1, 2)])
            self.store.refresh()
            recs = {x["job"]["id"]: x["recommendation_id"] for x in self.store.recommendations("a")}
            for job, stage, stamp in (("demo:1", "applied", 1700000000),
                                      ("demo:1", "interview", 1700007200),
                                      ("demo:1", "offer", None),
                                      ("demo:2", "offer", None)):
                data = {"recommendation_id": recs[job], "outcome": stage}
                if stamp is not None:
                    data["outcome_at"] = stamp
                self.store.feedback("a", data)
            lines = progress_lines(self.store.status("a"), "en")
        self.assertIn("interview: 1/1; without a reported application: 0", lines)
        self.assertIn("offer: 1/1; without a reported application: 1", lines)
        self.assertTrue(any("median from application (known pairs only): 2.00 h" in x
                            and "1 / 0 / 0" in x for x in lines))
        self.assertTrue(any("offer: within window 0/1" in x and "0 / 1 / 0 / 0" in x
                            for x in lines))
        self.assertIn("Applications (unique jobs): 0", progress_lines(self.store.status("b"), "en"))

    def test_timing_invalid_subset_and_legacy_response(self):
        status = self.store.status("a")
        for lang, marker in (("en", "of unusable, invalid dates: 0"),
                             ("ru", "из них с некорректной датой: 0")):
            self.assertTrue(any(marker in line for line in progress_lines(status, lang)))
        for stage in ("interview", "offer"):
            status[stage + "_timing"].pop("invalid_event_times")
        self.assertFalse(any("of unusable, invalid dates" in line
                             for line in progress_lines(status, "en")))

    def test_malformed_response_never_displays_partial_report(self):
        mutations = (
            lambda s: s.pop("reported_application_cohort"),
            lambda s: s["reported_application_funnel"].update(verified=True),
            lambda s: s["reported_application_funnel"].update(applications_reported=True),
            lambda s: s["reported_application_cohort"].update(mature_applications=1),
            lambda s: s["reported_application_cohort"]["among_mature_applications"]["offer"].update(not_reported=1),
            lambda s: s["offer_timing"].update(median_applied_to_offer_seconds=0),
            lambda s: s["offer_timing"].update(invalid_event_times=1),
            lambda s: s["offer_timing"].update(invalid_event_times=True),
        )
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                api = Mock()
                status = self.store.status("a")
                mutate(status)
                api.request.return_value = status
                lines = []
                with self.assertRaises((KeyError, ValueError)):
                    run_progress(api, "en", lines.append)
                self.assertEqual(lines, [])
                api.request.assert_called_once_with("GET", "/status")
