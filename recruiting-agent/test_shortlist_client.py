import unittest
from urllib.error import HTTPError
from shortlist_client import run_shortlist, freshness_label, display_url, undo_rating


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
    def test_empty_matching_states_are_distinct_and_localized(self):
        class StateAPI(FakeAPI):
            def __init__(self, state, items):
                super().__init__(items)
                self.state = state

            def request(self, method, path):
                return dict(super().request(method, path), matching_state=self.state)

        for state, phrase in (("profile_required", "Set up your candidate profile"),
                              ("paused", "Matching is paused"),
                              ("awaiting_refresh", "No completed matching cycle"),
                              ("no_current_matches", "A cycle completed")):
            api = StateAPI(state, [])
            out = []
            run_shortlist(api, "en", out.append, feedback=True,
                          ask=lambda _: self.fail("Empty list must not prompt"))
            self.assertTrue(any(line.startswith(phrase) for line in out))
            self.assertEqual(api.calls, [("GET", "/recommendations")])
        out = []
        run_shortlist(StateAPI("paused", []), "ru", out.append)
        self.assertTrue(any(line.startswith("Подбор приостановлен") for line in out))
        for state, items in ((None, []), ("unknown", []), ("ready", []),
                             ("paused", [rec("receipt_only", 1700000000)])):
            out = []
            with self.assertRaises(ValueError):
                run_shortlist(StateAPI(state, items), "en", out.append)
            self.assertEqual(out, [])
        out = []
        run_shortlist(FakeAPI([]), "en", out.append)
        self.assertEqual(out[-1], "No current recommendations.")

    def test_integrity_evidence_distinguishes_empty_and_partial_shortlists(self):
        class IntegrityAPI(FakeAPI):
            def request(self, method, path):
                return dict(super().request(method, path),
                            matching_state="ready" if self.items else "no_current_matches",
                            shortlist_invalid_records=self.count)

        for lang, warning in (("en", "Shortlist incomplete"), ("ru", "Подборка неполная")):
            for items in ([], [rec("receipt_only", 1700000000)]):
                api = IntegrityAPI(items)
                api.count = 1
                out = []
                run_shortlist(api, lang, out.append)
                self.assertTrue(any(line.startswith(warning) for line in out))
                self.assertFalse(any("Adjust preferences" in line or "изменить настройки" in line
                                     for line in out))
                self.assertEqual(any("Synthetic" in line for line in out), bool(items))
            for invalid in (True, None, 0, -1, 31, "1"):
                api = IntegrityAPI([])
                api.count = invalid
                out = []
                with self.assertRaises(ValueError):
                    run_shortlist(api, lang, out.append)
                self.assertEqual(out, [])


    def test_profile_integrity_warning_does_not_suggest_waiting_for_matching(self):
        from shortlist_client import integrity_labels

        class DamagedProfileAPI(FakeAPI):
            def request(self, method, path):
                return dict(super().request(method, path), matching_state="awaiting_refresh",
                            profile_integrity_degraded=True)

        for lang, phrase in (("en", "Recovery required"), ("ru", "Требуется восстановление")):
            out = []
            run_shortlist(DamagedProfileAPI([]), lang, out.append, feedback=True,
                          ask=lambda _: self.fail("Damaged profile must not prompt for rating"))
            self.assertTrue(any(phrase in line for line in out))
            self.assertFalse(any("No completed matching cycle" in line for line in out))
        for invalid in (False, 1, None, "true"):
            with self.assertRaises(ValueError):
                integrity_labels({"profile_integrity_degraded": invalid}, "awaiting_refresh", "en")
        with self.assertRaises(ValueError):
            integrity_labels({"profile_integrity_degraded": True}, "ready", "en")

    def test_source_integrity_warning_is_localized_and_validated(self):
        from shortlist_client import integrity_labels

        class SourceAPI(FakeAPI):
            def request(self, method, path):
                return dict(super().request(method, path), matching_state="no_current_matches",
                            source_integrity_degraded=True)

        for lang, phrase in (("en", "invalid source data"), ("ru", "повреждены данные источника")):
            out = []
            run_shortlist(SourceAPI([]), lang, out.append)
            self.assertTrue(any(phrase in line for line in out))
            self.assertFalse(any("Adjust preferences" in line or "изменить настройки" in line for line in out))
            both = integrity_labels({"source_integrity_degraded": True, "shortlist_invalid_records": 30},
                                    "ready", lang)
            self.assertEqual(len(both), 1)
            self.assertIn("30", both[0])
        for value in (False, None, 1, "true"):
            with self.assertRaises(ValueError):
                integrity_labels({"source_integrity_degraded": value}, "ready", "en")
        with self.assertRaises(ValueError):
            integrity_labels({"source_integrity_degraded": True}, "paused", "en")

    def test_cycle_evidence_warns_without_suggesting_profile_changes(self):
        class CycleAPI(FakeAPI):
            def __init__(self, cycle):
                super().__init__([])
                self.cycle = cycle
            def request(self, method, path):
                return dict(super().request(method, path), matching_state="no_current_matches",
                            matching_cycle=self.cycle)
        cycle = {"evaluated_at": 1700000000, "freshness": "recent", "feed_status": "all_failed"}
        for lang, phrase in (("en", "All configured feed requests failed"),
                             ("ru", "Все запросы к настроенным источникам")):
            out = []
            api = CycleAPI(cycle)
            run_shortlist(api, lang, out.append)
            self.assertTrue(any(line.startswith(phrase) for line in out))
            self.assertFalse(any("Adjust preferences" in line or "изменить настройки" in line for line in out))
            self.assertEqual(api.calls, [("GET", "/recommendations")])
        out = []
        run_shortlist(CycleAPI(dict(cycle, freshness="stale", feed_status="all_requests_succeeded")),
                      "en", out.append)
        self.assertTrue(any("cycle is stale" in line for line in out))
        for invalid in (dict(cycle, evaluated_at=True), dict(cycle, feed_status="healthy"),
                        dict(cycle, freshness="unknown"), dict(cycle, private_source="secret")):
            out = []
            with self.assertRaises(ValueError):
                run_shortlist(CycleAPI(invalid), "en", out.append)
            self.assertEqual(out, [])

    def test_automatic_attempt_warning_is_conservative_and_validated(self):
        class AttemptAPI(FakeAPI):
            def __init__(self, attempt):
                super().__init__([])
                self.attempt = attempt
            def request(self, method, path):
                return dict(super().request(method, path), matching_state="no_current_matches",
                            automatic_matching_attempt=self.attempt,
                            matching_cycle={"evaluated_at": 1700000000, "freshness": "recent",
                                            "feed_status": "all_requests_succeeded"})
        for state, phrase in (("running", "Automatic matching started"),
                              ("failed", "The latest automatic matching attempt failed"),
                              ("completion_unconfirmed", "The latest automatic matching attempt has no confirmed completion")):
            out = []
            run_shortlist(AttemptAPI({"started_at": 1700000001, "state": state}), "en", out.append)
            self.assertTrue(any(s.startswith(phrase) for s in out))
            self.assertFalse(any("Adjust preferences" in s for s in out))
        out = []
        run_shortlist(AttemptAPI({"started_at": 1700000001, "state": "failed"}), "ru", out.append)
        self.assertTrue(any(s.startswith("Последняя автоматическая попытка") for s in out))
        for bad in ({"started_at": True, "state": "failed"},
                    {"started_at": 1700000001, "state": "crashed"},
                    {"started_at": 1700000001, "state": "failed", "token": "private"}):
            out = []
            with self.assertRaises(ValueError):
                run_shortlist(AttemptAPI(bad), "en", out.append)
            self.assertEqual(out, [])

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

    def test_stored_match_evidence_visible_and_localized(self):
        item = rec("receipt_only", 1700000000)
        item["match_explanation"] = {
            "matched_role_phrases": ["product manager\x1b"],
            "matched_skill_count": 2, "listed_skill_count": 3,
            "score_kind": "heuristic_relevance_not_probability",
        }
        out = []
        api = FakeAPI([item])
        run_shortlist(api, "en", out.append)
        self.assertIn("Matched roles: product manager ", out)
        self.assertIn("Source-listed skills: 2/3 match your profile", out)
        self.assertTrue(all("\x1b" not in line for line in out))
        self.assertEqual(api.calls, [("GET", "/recommendations")])
        out.clear()
        run_shortlist(api, "ru", out.append)
        self.assertTrue(any(line.startswith("Совпадение ролей: ") for line in out))
        self.assertIn("Указанные в вакансии навыки: 2/3 совпадают с профилем", out)
        item["match_explanation"].update(matched_role_phrases=[], matched_skill_count=1)
        out.clear()
        run_shortlist(api, "en", out.append)
        self.assertIn("Skill-only match", out)
        item["match_explanation"].update(matched_role_phrases=["product manager"],
                                         matched_skill_count=0, listed_skill_count=0)
        out.clear()
        run_shortlist(api, "en", out.append)
        self.assertIn("Source did not list skills", out)
        del item["match_explanation"]
        out.clear()
        run_shortlist(api, "en", out.append)
        self.assertIn("Match explanation unavailable (legacy API)", out)

    def test_bad_match_evidence_does_not_render_or_prompt(self):
        good = dict(rec("receipt_only", 1700000000), recommendation_id="a" * 64,
                    rating_version=None)
        evidence = {"matched_role_phrases": ["analyst"], "matched_skill_count": 1,
                    "listed_skill_count": 2, "score_kind": "heuristic_relevance_not_probability"}
        for bad in (None, dict(evidence, matched_skill_count=True),
                    dict(evidence, matched_skill_count=3),
                    dict(evidence, matched_role_phrases=[{}]),
                    dict(evidence, score_kind="probability")):
            with self.subTest(bad=bad):
                item = dict(good, recommendation_id="b" * 64, match_explanation=bad)
                out = []
                api = FakeAPI([good, item])
                with self.assertRaises(ValueError):
                    run_shortlist(api, "en", out.append, feedback=True,
                                  ask=lambda _: self.fail("Must not prompt"))
                self.assertEqual(out, [])
                self.assertEqual(api.calls, [("GET", "/recommendations")])

    def test_skill_names_are_bounded_localized_and_not_qualification_claims(self):
        item = rec("receipt_only", 1700000000)
        item["matched_skills"] = ["python", "sql\x1b"]
        item["missing_or_unlisted_skills"] = ["go", "rust", "java", "c++", "c#", "r"]
        item["job"]["skills"] = item["matched_skills"] + item["missing_or_unlisted_skills"]
        item["match_explanation"] = {
            "matched_role_phrases": ["product manager"],
            "matched_skill_count": 2, "listed_skill_count": 8,
            "score_kind": "heuristic_relevance_not_probability",
        }
        out = []
        api = FakeAPI([item])
        run_shortlist(api, "en", out.append)
        self.assertIn("In your profile: python, sql ", out)
        self.assertIn("Not listed in your profile: go, rust, java, c++, c# (+1)", out)
        self.assertTrue(all("\x1b" not in line for line in out))
        out.clear()
        run_shortlist(api, "ru", out.append)
        self.assertIn("Совпадают с профилем: python, sql ", out)
        self.assertIn("Не указаны в профиле: go, rust, java, c++, c# (+1)", out)
        del item["matched_skills"]
        del item["missing_or_unlisted_skills"]
        out.clear()
        run_shortlist(api, "en", out.append)
        self.assertIn("Source-listed skills: 2/8 match your profile", out)
        self.assertFalse(any(line.startswith("In your profile: ") for line in out))
        self.assertFalse(any(line.startswith("Not listed in your profile: ") for line in out))

    def test_inconsistent_skill_partition_fails_before_render_or_prompt(self):
        good = dict(rec("receipt_only", 1700000000), recommendation_id="a" * 64,
                    rating_version=None)
        good["job"]["skills"] = ["python", "sql"]
        good["matched_skills"] = ["python"]
        good["missing_or_unlisted_skills"] = ["sql"]
        good["match_explanation"] = {
            "matched_role_phrases": ["analyst"], "matched_skill_count": 1,
            "listed_skill_count": 2, "score_kind": "heuristic_relevance_not_probability",
        }
        for change in ({"matched_skills": ["sql"]}, {"matched_skills": ["python", "python"]},
                       {"missing_or_unlisted_skills": ["go"]}, {"missing_or_unlisted_skills": None},
                       {"matched_skills": [{}]}, {"job": dict(good["job"], skills=["python"])},
                       {"match_explanation": dict(good["match_explanation"], matched_skill_count=0)}):
            with self.subTest(change=change):
                item = dict(good, recommendation_id="b" * 64, **change)
                out = []
                api = FakeAPI([good, item])
                with self.assertRaises(ValueError):
                    run_shortlist(api, "en", out.append, feedback=True,
                                  ask=lambda _: self.fail("Must not prompt"))
                self.assertEqual(out, [])
                self.assertEqual(api.calls, [("GET", "/recommendations")])

    def test_work_metadata_distinguishes_source_location_and_remote_restrictions(self):
        restricted = rec("receipt_only", 1700000000)
        restricted["job"].update(mode="remote", location="berlin",
                                 remote_locations=["germany", "france", "a", "b", "c", "d"])
        unknown = rec("receipt_only", 1700000000)
        unknown["job"].update(mode="remote", location="london\x1b")
        hybrid = rec("receipt_only", 1700000000)
        hybrid["job"].update(mode="hybrid", location="paris")
        legacy = rec("receipt_only", 1700000000)
        api = FakeAPI([restricted, unknown, hybrid, legacy])
        out = []
        run_shortlist(api, "en", out.append)
        self.assertIn("Source work mode: remote", out)
        self.assertIn("Source location label: berlin", out)
        self.assertIn("Remote locations listed by source: germany, france, a, b, c (+1)", out)
        self.assertIn("Source location label: london ", out)
        self.assertEqual(out.count("Remote geographic restrictions unknown; not worldwide eligibility."), 1)
        self.assertIn("Source work mode: hybrid", out)
        self.assertIn("Source location label: paris", out)
        self.assertIn("Source work mode: not specified", out)
        self.assertEqual(api.calls, [("GET", "/recommendations")])
        self.assertTrue(all("\x1b" not in line for line in out))
        out.clear()
        run_shortlist(api, "ru", out.append)
        self.assertIn("Формат по данным источника: удалённо", out)
        self.assertIn("Географические ограничения удалённой работы неизвестны.", out)
        self.assertIn("Удалённая работа: разрешённые локации по данным источника: germany, france, a, b, c (+1)", out)

    def test_bad_work_metadata_does_not_render_or_prompt(self):
        good = dict(rec("receipt_only", 1700000000), recommendation_id="a" * 64,
                    rating_version=None)
        for fields in ({"mode": {}}, {"location": None},
                       {"mode": "hybrid", "remote_locations": ["de"]},
                       {"mode": "remote", "remote_locations": []},
                       {"mode": "remote", "remote_locations": ["de", "de"]},
                       {"mode": "remote", "remote_locations": [{}]},
                       {"mode": "remote", "remote_locations": None}):
            with self.subTest(fields=fields):
                item = dict(good, recommendation_id="b" * 64,
                            job=dict(good["job"], **fields))
                out = []
                api = FakeAPI([good, item])
                with self.assertRaises(ValueError):
                    run_shortlist(api, "en", out.append, feedback=True,
                                  ask=lambda _: self.fail("Must not prompt"))
                self.assertEqual(out, [])
                self.assertEqual(api.calls, [("GET", "/recommendations")])

    def test_missing_source_link_is_explicit_without_extra_requests(self):
        items = [rec("receipt_only", 1700000000) for _ in range(4)]
        del items[0]["job"]["url"]
        items[1]["job"]["url"] = None
        items[2]["job"]["url"] = "https://example..org/job"
        items[3]["job"]["url"] = "https://example.org/job?a=1&b=2"
        for lang, missing, prefix in (
            ("en", "Source link unavailable.", "Source link: "),
            ("ru", "Ссылка источника недоступна.", "Ссылка источника: "),
        ):
            out = []
            api = FakeAPI(items)
            run_shortlist(api, lang, out.append)
            self.assertEqual(out.count(missing), 3)
            self.assertEqual([line for line in out if line.startswith(prefix)],
                             [prefix + items[3]["job"]["url"]])
            self.assertEqual(api.calls, [("GET", "/recommendations")])

    def test_source_links_are_not_rewritten(self):
        for value in ("javascript:alert(1)", "https://user@example.org/job", "https://example.org/\njob",
                      "https://example.org/\u202ejob", "https://[bad", "http://example.org/job"):
            self.assertIsNone(display_url(value))
        self.assertEqual(display_url("https://example.org/job?a=1&b=2"), "https://example.org/job?a=1&b=2")

    def test_source_link_authority_validation_preserves_shortlist(self):
        malformed = (
            "https://example.org:bad/job", "https://example.org:65536/job",
            "https://example.org:/job", "https://example.org:0/job",
            "https://example.org\\other/job", "https://example.org/a\\b",
            "https://example%2eorg/job", "https://[::1]example.org/job",
            "https://./job", "https://example..org/job", "https://-example.org/job",
            "https://example-.org/job", "https://example_org/job",
            "https://" + "a" * 64 + ".org/job",
            "https://" + ".".join(["a" * 63] * 4) + "/job",
        )
        valid = (
            "https://example.org/job?a=1&b=2",
            "https://example.org:8443/jobs/a%20b#details",
            "https://[2001:db8::1]:443/job", "https://пример.рф/job",
            "https://example.org./job", "https://127.0.0.1/job",
            "https://xn--e1afmkfd.xn--p1ai/job",
        )
        for url in malformed:
            with self.subTest(url=url):
                self.assertIsNone(display_url(url))
                item = rec("receipt_only", 1700000000)
                item["job"]["url"] = url
                out = []
                run_shortlist(FakeAPI([item]), "en", out.append)
                self.assertTrue(any("Synthetic" in line for line in out))
                self.assertFalse(any(line.startswith("Source link:") for line in out))
        for url in valid:
            with self.subTest(url=url):
                self.assertEqual(display_url(url), url)

    def test_empty_and_oversized(self):
        out = []
        run_shortlist(FakeAPI([]), "en", out.append)
        self.assertIn("No current recommendations.", out)
        with self.assertRaises(ValueError):
            run_shortlist(FakeAPI([rec("receipt_only", 1)] * 31), "en", out.append)


class ShortlistFeedbackTests(unittest.TestCase):
    class API(FakeAPI):
        def __init__(self, items, response=None):
            super().__init__(items)
            self.response = {"accepted": True} if response is None else response

        def request(self, method, path, data=None):
            if method == "GET":
                return super().request(method, path)
            self.calls.append((method, path, data))
            if isinstance(self.response, BaseException):
                raise self.response
            return self.response

    def run_case(self, choices, *, response=None, items=None):
        if items is None:
            items = [dict(rec("receipt_only", 1700000000), recommendation_id="a" * 64,
                          rating_version=None),
                     dict(rec("receipt_only", 1700000001), recommendation_id="b" * 64,
                          rating_version="c" * 64)]
        api = self.API(items, response)
        out = []
        answers = iter(choices)
        run_shortlist(api, "en", out.append, feedback=True, ask=lambda _: next(answers))
        return api.calls, out

    def test_rating_bound_to_selected_snapshot(self):
        calls, out = self.run_case(["2", "0", "3", "y"])
        self.assertEqual(calls, [("GET", "/recommendations"), ("POST", "/feedback/current-rating",
                         {"recommendation_id": "b" * 64, "rating": 0, "reason": "wrong_skills",
                          "expected_rating_version": "c" * 64})])
        self.assertIn("Rating saved.", out)
        calls, _ = self.run_case(["1", "1", "y"])
        self.assertEqual(calls[-1], ("POST", "/feedback/current-rating",
                                    {"recommendation_id": "a" * 64, "rating": 1, "expected_rating_version": None}))
        calls, _ = self.run_case(["1", "0", "", "y"])
        self.assertNotIn("reason", calls[-1][2])

    def test_cancel_invalid_choice_and_empty_never_write(self):
        for choices in ([""], ["3"], ["1", ""], ["1", "0", "9"],
                        ["1", "1", "n"], ["1", "0", "1", ""]):
            with self.subTest(choices=choices):
                calls, _ = self.run_case(choices)
                self.assertEqual(calls, [("GET", "/recommendations")])
        calls, _ = self.run_case([], items=[])
        self.assertEqual(calls, [("GET", "/recommendations")])

    def test_uncertain_write_never_replayed_or_claimed_saved(self):
        for response in (TimeoutError(), KeyboardInterrupt(), {"accepted": False}, {"accepted": 1}):
            with self.subTest(response=response):
                calls, out = self.run_case(["1", "1", "y"], response=response)
                self.assertEqual(len(calls), 2)
                self.assertIn("Save unconfirmed. No write was retried.", out)
                self.assertNotIn("Rating saved.", out)

    def test_conflict_requires_reopen_without_fallback(self):
        error = HTTPError('https://example.org', 409, 'Conflict', {}, None)
        calls, out = self.run_case(['1', '1', 'y'], response=error)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[-1][1], '/feedback/current-rating')
        self.assertIn('Recommendation changed. Reopen the shortlist.', out)
        self.assertNotIn('Rating saved.', out)

    def test_invalid_identity_fails_before_render_or_prompt(self):
        good = dict(rec("receipt_only", 1700000000), recommendation_id="a" * 64,
                    rating_version=None)
        missing = dict(rec("receipt_only", 1700000001), recommendation_id="b" * 64)
        for bad in (rec("receipt_only", 1700000000), dict(good, recommendation_id="bad"), good,
                    missing, dict(missing, rating_version="bad"), dict(missing, rating_version=True)):
            api = self.API([good, bad])
            out = []
            with self.assertRaises(ValueError):
                run_shortlist(api, "en", out.append, feedback=True,
                              ask=lambda _: self.fail("Must not prompt"))
            self.assertEqual(out, [])
            self.assertEqual(api.calls, [("GET", "/recommendations")])


class UndoRatingTests(unittest.TestCase):
    def test_explicit_versioned_retraction_and_no_retry(self):
        item = {"recommendation_id": "a" * 64, "rating_version": "b" * 64,
                "title": "Synthetic", "company": "Example"}
        class API:
            def __init__(self, response):
                self.response = response
                self.calls = []
            def request(self, method, path, data=None):
                self.calls.append((method, path, data))
                if method == "GET":
                    return {"kind": "negative_ratings_not_current_vacancies", "dismissed": [item]}
                if isinstance(self.response, BaseException):
                    raise self.response
                return self.response
        for choices, response, expected in (
                (["1", "n"], {}, None),
                (["1", "y"], {"retracted": True}, "Rating removed."),
                (["1", "y"], TimeoutError(), "Retraction unconfirmed."),
                (["1", "y"], HTTPError("https://example.org", 409, "Conflict", {}, None),
                 "Rating changed.")):
            with self.subTest(choices=choices, response=response):
                api = API(response)
                out = []
                answers = iter(choices)
                undo_rating(api, "en", ask=lambda _: next(answers), show=out.append)
                self.assertEqual(api.calls[0], ("GET", "/feedback/dismissed", None))
                self.assertEqual(len(api.calls), 1 if expected is None else 2)
                if expected is not None:
                    self.assertEqual(api.calls[1], ("POST", "/feedback/retract-rating",
                                      {"recommendation_id": "a" * 64, "rating_version": "b" * 64}))
                    self.assertTrue(any(line.startswith(expected) for line in out))
