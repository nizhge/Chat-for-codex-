"""Frozen synthetic ranking regression v1, not a real candidate holdout.

Run `python3 test_ranking_benchmark.py --report` from recruiting-agent/.
No feeds, credentials, real user data, or feedback training are used. Grades
are authored policy expectations, not observed relevance or hiring outcomes.
Keep v1 fixtures fixed; add new independently designed cases in later versions.
"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


VERSION = "synthetic-ranking-v1"
SOURCE = "benchmark"


def vacancy(key, skills, grade, *, title="Product Manager", **extra):
    return ({"id": key, "title": title, "company": "Synthetic example",
             "url": "https://example.org/" + key, "skills": skills,
             "mode": "remote", **extra}, grade)


PROFILE = {"roles": ["product manager"], "skills": ["python", "café"],
           "locations": ["paris"], "mode": "remote"}
# Grade 3: desired role plus both declared skills; 2: transferable skill-only
# alternative; 1: desired role with one distinct skill; 0: ineligible.
# Labels do not derive from scores; all known ineligible jobs must stay out.
COMMON = (
    vacancy("transfer", ["python"], 2, title="Data Analyst"),
    vacancy("wrong-region", ["python", "café"], 0, remote_locations=["london"]),
    vacancy("wrong-mode", ["python", "café"], 0, mode="onsite", location="paris"),
    vacancy("closed", ["python", "café"], 0, active=False),
    vacancy("unrelated", ["rust"], 0, title="Welder"),
)
CASES = {
    "duplicate_matched": (
        vacancy("a-decoy", ["café", "cafe\u0301", "sql"], 1),
        vacancy("z-best", ["python", "café", "sql"], 3, remote_locations=["paris"]),
    ) + COMMON,
    "duplicate_unmatched": (
        vacancy("a-decoy", ["python", "sql"], 1),
        vacancy("z-best", ["python", "café", "résumé", "re\u0301sume\u0301"], 3,
                remote_locations=["paris"]),
    ) + COMMON,
}


def ranking_metrics(ranked, grades, k):
    """Binary relevance >=2; graded NDCG uses gains 2**grade-1.

    Missing ranks count as zero for precision; no-positive recall and zero
    ideal DCG are reported as zero. Duplicate/unknown IDs fail evaluation.
    """
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if len(set(ranked)) != len(ranked) or any(key not in grades for key in ranked):
        raise ValueError("Ranking contains duplicate or unknown IDs")
    if any(type(g) is not int or not 0 <= g <= 3 for g in grades.values()):
        raise ValueError("Grades must be integers from zero to three")
    observed = [grades[key] for key in ranked[:k]]
    hits = sum(g >= 2 for g in observed)
    positives = sum(g >= 2 for g in grades.values())

    def dcg(values):
        return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(values))

    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    return {"precision": hits / k, "recall": hits / positives if positives else 0.0,
            "ndcg": dcg(observed) / ideal if ideal else 0.0}


def legacy_duplicate_features(p, j):
    """Frozen historical scoring comparator (2e9cf8a); eligibility unchanged.

    Not a full historical checkout. Only replace the previous duplicate-count
    behavior while using current eligibility, persistence and sort machinery.
    """
    from agent import location_keys, matched_roles, matched_skills
    if p["mode"] != "any" and j["mode"] != p["mode"]:
        return None
    if p["locations"]:
        locations = location_keys(p["locations"])
        if j["mode"] == "remote":
            allowed = j.get("remote_locations")
            if allowed is not None and not locations.intersection(location_keys(allowed)):
                return None
        elif not locations.intersection(location_keys([j["location"]])):
            return None
    roles = matched_roles(p, j)
    matched = matched_skills(p, j)
    if not roles and not matched:
        return None
    f = ["role:" + r for r in roles] + ["skill:" + s for s in matched]
    coverage = len(matched) / max(1, len(j["skills"]))
    return f, min(.98, .25 + .4 * bool(roles) + .33 * coverage), matched


def run_case(case, *, legacy=False, reverse=False):
    from agent import Store
    rows = list(CASES[case])
    grades = {SOURCE + ":" + raw["id"]: grade for raw, grade in rows}
    if reverse:
        rows.reverse()
    with tempfile.TemporaryDirectory() as folder:
        store = Store(Path(folder) / "benchmark.sqlite")
        store.save_profile("synthetic", PROFILE)
        store.ingest(SOURCE, [raw for raw, _ in rows])
        if legacy:
            with patch("agent.features", legacy_duplicate_features):
                store.refresh()
        else:
            store.refresh()
        ranked = [rec["job"]["id"] for rec in store.recommendations("synthetic")]
        with store.db(readonly=True) as db:
            if db.execute("SELECT count(*) FROM ratings").fetchone()[0] != 0:
                raise AssertionError("Benchmark must not create feedback labels")
    return {"ranked": ranked, "at_1": ranking_metrics(ranked, grades, 1),
            "at_3": ranking_metrics(ranked, grades, 3),
            "ineligible_returned": sorted(key for key in ranked if grades[key] == 0)}


def report():
    cases = {name: {"historical_scoring": run_case(name, legacy=True),
                    "current": run_case(name)} for name in CASES}
    return {"fixture_version": VERSION, "synthetic_only": True, "cases": cases}


class RankingMetricTests(unittest.TestCase):
    def test_metrics_known_answer_and_missing_results(self):
        grades = {"a": 3, "b": 2, "c": 0}
        self.assertEqual(ranking_metrics(["a", "b", "c"], grades, 3),
                         {"precision": 2 / 3, "recall": 1.0, "ndcg": 1.0})
        result = ranking_metrics(["b"], grades, 3)
        self.assertEqual(result["precision"], 1 / 3)
        self.assertEqual(result["recall"], 0.5)
        self.assertAlmostEqual(result["ndcg"], 3 / (7 + 3 / math.log2(3)))
        self.assertEqual(ranking_metrics([], {"c": 0}, 1),
                         {"precision": 0.0, "recall": 0.0, "ndcg": 0.0})

    def test_invalid_evaluation_inputs(self):
        for ranked, grades, k in ((["a", "a"], {"a": 3}, 1),
                                  (["b"], {"a": 3}, 1),
                                  (["a"], {"a": 4}, 1),
                                  ([], {}, 0)):
            with self.subTest(ranked=ranked, grades=grades, k=k):
                with self.assertRaises(ValueError):
                    ranking_metrics(ranked, grades, k)


class FrozenRankingTests(unittest.TestCase):
    def test_historical_comparison_and_hard_filters(self):
        for name, result in report()["cases"].items():
            with self.subTest(case=name):
                old, new = result["historical_scoring"], result["current"]
                self.assertEqual(old["ranked"][0], SOURCE + ":a-decoy")
                self.assertEqual(new["ranked"][0], SOURCE + ":z-best")
                self.assertEqual(old["at_1"]["precision"], 0.0)
                self.assertEqual(new["at_1"]["precision"], 1.0)
                self.assertEqual(old["at_3"]["recall"], 1.0)
                self.assertEqual(new["at_3"]["recall"], 1.0)
                self.assertGreater(new["at_3"]["ndcg"], old["at_3"]["ndcg"])
                self.assertEqual(old["ineligible_returned"], [])
                self.assertEqual(new["ineligible_returned"], [])
                self.assertEqual(new, run_case(name, reverse=True))


if __name__ == "__main__":
    if sys.argv[1:] == ["--report"]:
        print(json.dumps(report(), indent=2, sort_keys=True))
    else:
        unittest.main()
