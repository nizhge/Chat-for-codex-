"""Frozen synthetic lifecycle/ranking benchmark v2; not a user holdout.

Run python3 test_lifecycle_benchmark.py --report in recruiting-agent/.
The v1 scoring regression and its labels remain unchanged. Here policy labels
and expected orders are fixed independently of observed ranking scores.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_ranking_benchmark import ranking_metrics

VERSION = "synthetic-lifecycle-v2"
START = 1800000000
FEEDS = {"bad": "https://example.org/a", "good": "https://example.org/b"}
PROFILE = {"roles": ["product manager"], "skills": ["python", "sql"],
           "locations": ["paris"], "mode": "remote"}
BEST = tuple("good:p%02d" % i for i in range(29))
TRANSFER = tuple("good:t%02d" % i for i in range(3))
INELIGIBLE = ("good:wrong-region", "good:wrong-mode", "good:closed")
PHASES = ("initial", "partial_at_cutoff", "partial_expired", "recovery")


def expectations(phase):
    # Relevance grades are authored policy labels: both skills + role = 3,
    # transferable skill-only = 2; closed, expired or hard-filtered = 0.
    grades = dict.fromkeys(BEST, 3) | dict.fromkeys(TRANSFER, 2) | dict.fromkeys(INELIGIBLE, 0)
    grades.update({"bad:a": 3 if phase in PHASES[:2] else 0,
                   "bad:b": 0 if phase == "partial_expired" else 3})
    # Independent oracle: exact-score ties use observed freshness then ID.
    orders = {"initial": ("bad:a", "bad:b") + BEST[:28],
              "partial_at_cutoff": BEST + ("bad:a",),
              "partial_expired": BEST + TRANSFER[:1],
              "recovery": ("bad:b",) + BEST}
    return grades, list(orders[phase])


def vacancy(key, now, *, version=1, **changes):
    return {"id": key, "title": "Product Manager", "company": "Synthetic",
            "url": "https://example.org/" + key, "skills": ["python", "sql"],
            "mode": "remote", "remote_locations": ["paris"],
            "source_revision": version, "source_observed_at": now, **changes}


def healthy(now, version):
    return ([vacancy(k.split(":")[1], now, version=version) for k in BEST]
            + [vacancy(k.split(":")[1], now, version=version,
                       title="Data Analyst", skills=["python"]) for k in TRANSFER]
            + [vacancy("wrong-region", now, version=version, remote_locations=["london"]),
               vacancy("wrong-mode", now, version=version, mode="onsite", location="paris",
                       remote_locations=None),
               vacancy("closed", now, version=version, active=False)])


def run_benchmark(*, reverse=False):
    from agent import FRESH_SECONDS, Store, poll

    def encode(rows):
        # Onsite sources must omit remote_locations, not send null.
        rows = [{k: v for k, v in row.items() if v is not None} for row in rows]
        return json.dumps(list(reversed(rows)) if reverse else rows).encode()

    report = {}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "lifecycle.sqlite"
        with patch("agent.time.time", return_value=START):
            store = Store(path)
            store.save_profile("synthetic", PROFILE)
        times = (START, START + FRESH_SECONDS, START + FRESH_SECONDS + 1,
                 START + FRESH_SECONDS + 2)
        for i, (phase, now) in enumerate(zip(PHASES, times)):
            bad = (encode([vacancy("a", now), vacancy("b", now)]) if i == 0 else
                   encode([vacancy("a", now, version=2, active=False),
                           vacancy("b", now, version=2)]) if i == 3 else
                   TimeoutError("synthetic outage"))
            good = encode(healthy(now, i + 1))
            with patch("agent.time.time", return_value=now), patch("agent.build_opener") as opener:
                response = opener.return_value.open.return_value.__enter__.return_value
                response.length = None  # Synthetic EOF-delimited response.
                response.read.side_effect = [bad, good]
                poll(store, FEEDS)
                store = Store(path)  # Verify durable state after every phase.
                view = store.recommendation_view("synthetic")
                with store.db(readonly=True) as db:
                    if db.execute("SELECT count(*) FROM ratings").fetchone()[0]:
                        raise AssertionError("Benchmark must not create feedback labels")
            ranked = [r["job"]["id"] for r in view["recommendations"]]
            grades, expected = expectations(phase)
            report[phase] = {"ranked": ranked, "expected_ranked": expected,
                             "feed_status": view["matching_cycle"]["feed_status"],
                             "eligible_relevant": sum(g >= 2 for g in grades.values()),
                             "ineligible_returned": sorted(k for k in ranked if grades[k] == 0),
                             **{"at_%d" % k: ranking_metrics(ranked, grades, k) for k in (1, 3, 30)}}
    return {"fixture_version": VERSION, "synthetic_only": True, "phases": report}


class LifecycleBenchmarkTests(unittest.TestCase):
    def test_frozen_policy_under_outage_expiry_and_recovery(self):
        result = run_benchmark()
        for phase, denominator in zip(PHASES, (34, 34, 32, 33)):
            with self.subTest(phase=phase):
                item = result["phases"][phase]
                self.assertEqual(item["ranked"], item["expected_ranked"])
                self.assertEqual(item["feed_status"], "partial_failure" if phase.startswith("partial")
                                 else "all_requests_succeeded")
                self.assertEqual(item["eligible_relevant"], denominator)
                self.assertEqual(item["ineligible_returned"], [])
                for k in (1, 3, 30):
                    metrics = item["at_%d" % k]
                    self.assertEqual(metrics["precision"], 1.0)
                    self.assertEqual(metrics["recall"], k / denominator)
                    self.assertAlmostEqual(metrics["ndcg"], 1.0)
        self.assertEqual(result, run_benchmark(reverse=True))


if __name__ == "__main__":
    if sys.argv[1:] == ["--report"]:
        print(json.dumps(run_benchmark(), indent=2, sort_keys=True))
    else:
        unittest.main()
