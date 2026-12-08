"""Synthetic malformed history responses must never enable outcome writes."""
import unittest

from history_client import (KIND, HistoryTraversal, HistoryTraversalError, page,
                            history_reference, run_history, telegram_history_page)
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


    def test_same_title_and_company_show_distinct_source_identity_before_write(self):
        first = dict(item("a"), source_job_id="demo:123")
        second = dict(item("b"), source_job_id="demo:456")
        payload = response([first, second])
        reports, _, _ = telegram_history_page(FakeAPI(payload), include_items=True)
        for lang in ("ru", "en"):
            self.assertIn("Ref: demo:123", reports[lang])
            self.assertIn("Ref: demo:456", reports[lang])
        api = FakeAPI(payload)
        session = ShortlistFeedbackSession(api)
        view = session.load_history()
        choice = session.history_action(view["actions"][1]["data"])
        self.assertIn("Source job ID: demo:456", choice["reports"]["en"])
        self.assertNotIn("demo:123", choice["reports"]["en"])
        confirm = session.history_action(choice["actions"][2]["data"])
        self.assertIn("Source job ID: demo:456", confirm["reports"]["en"])
        self.assertIn("ID вакансии в источнике: demo:456", confirm["reports"]["ru"])
        self.assertEqual([call[0] for call in api.calls], ["GET"])
        self.assertTrue(all("demo:" not in button["data"] for button in confirm["actions"]))

        cli, output = FakeAPI(payload), []
        answers = iter(["2", "q"])
        run_history(cli, "en", ask=lambda _: next(answers), show=output.append)
        self.assertIn("Source job ID: demo:456", output)
        self.assertEqual([call[0] for call in cli.calls], ["GET"])

    def test_changed_source_identity_is_disclosed_before_outcome_selection(self):
        row = dict(item("a", ["applied"]), source_job_id="demo:one", source_identity_ambiguous=True)
        payload = response([row])
        api = FakeAPI(payload)
        session = ShortlistFeedbackSession(api)
        view = session.load_history()
        choice = session.history_action(view["actions"][0]["data"])
        for result in (view, choice):
            self.assertIn("grouped by source ID", result["reports"]["en"])
            self.assertIn("сгруппированы по ID источника", result["reports"]["ru"])
        output = []
        cli = FakeAPI(payload)
        answers = iter(["1", "q"])
        run_history(cli, "en", ask=lambda _: next(answers), show=output.append)
        self.assertTrue(any("grouped by source ID" in line for line in output))
        self.assertEqual([call[0] for call in cli.calls], ["GET"])
        self.assertEqual([call[0] for call in api.calls], ["GET"])
        with self.assertRaises(ValueError):
            page(FakeAPI(response([dict(row, source_identity_ambiguous="false")])))

    def test_long_source_references_and_legacy_ids_stay_bounded(self):
        from history_client import STAGES
        rows = []
        for i, key in enumerate("abcdef0123"):
            row = dict(item(key, STAGES), title="😀"*200, company="😀"*200,
                       source_job_id="s"*100 + ":" + "x"*99 + str(i),
                       source_identity_ambiguous=True,
                       outcome_event_times={stage: 1700000000 for stage in STAGES})
            rows.append(row)
        refs = [history_reference(row, compact=True) for row in rows]
        self.assertEqual(len(set(refs)), len(rows))
        self.assertTrue(all(len(ref) <= 24 for ref in refs))
        reports, _, _ = telegram_history_page(FakeAPI(response(rows)), include_items=True)
        for report in reports.values():
            self.assertLessEqual(len(report.encode("utf-16-le")) // 2, 4096)
            self.assertTrue(all(ref in report for ref in refs))
        legacy = item("a")
        legacy_ref = history_reference(legacy)
        self.assertRegex(legacy_ref, r"^rec-[0-9a-f]{16}$")
        self.assertEqual(legacy_ref, history_reference(legacy, compact=True))
        self.assertNotEqual(legacy_ref, history_reference(item("b")))
        session = ShortlistFeedbackSession(FakeAPI(response([legacy])))
        view = session.load_history()
        choice = session.history_action(view["actions"][0]["data"])
        confirm = session.history_action(choice["actions"][2]["data"])
        for result in (view, choice, confirm):
            for report in result["reports"].values():
                self.assertNotIn("a"*64, report)
                self.assertIn(legacy_ref, report)
            self.assertTrue(all("a"*64 not in button["data"] for button in result["actions"]))
        self.assertIn("Recommendation ref: " + legacy_ref, choice["reports"]["en"])
        self.assertIn("Метка рекомендации: " + legacy_ref, choice["reports"]["ru"])

    def test_selection_time_provenance_in_both_clients(self):
        for basis, en, ru in (
                ("last_selection", "Recorded recommendation time (UTC; may be snapshot creation)",
                 "Записанное время рекомендации (UTC; возможно создание снимка)"),
                ("snapshot_creation", "Snapshot creation (UTC)", "Создание снимка (UTC)")):
            with self.subTest(basis=basis):
                row = dict(item("a"), selected_at=1700000000.75, selection_time_basis=basis)
                payload = response([row])
                date = "2023-11-14T22:13:20+00:00"
                api = FakeAPI(payload)
                session = ShortlistFeedbackSession(api)
                view = session.load_history()
                choice = session.history_action(view["actions"][0]["data"])
                confirm = session.history_action(choice["actions"][2]["data"])
                for result in (choice, confirm):
                    self.assertIn(en + ": " + date, result["reports"]["en"])
                    self.assertIn(ru + ": " + date, result["reports"]["ru"])
                self.assertEqual([call[0] for call in api.calls], ["GET"])
                for lang, label in (("en", en), ("ru", ru)):
                    cli, output = FakeAPI(payload), []
                    answers = iter(["1", "q"])
                    run_history(cli, lang, ask=lambda _: next(answers), show=output.append)
                    self.assertIn(label + ": " + date, output)
                    self.assertEqual([call[0] for call in cli.calls], ["GET"])

    def test_explicit_selection_provenance_is_bilingual_and_backward_compatible(self):
        for provenance, basis, en, ru in (
                ("ranking_selection", "last_selection", "Last shortlist inclusion (UTC; not a view)",
                 "Последнее включение в подборку (UTC; не просмотр)"),
                ("unknown", "last_selection", "Recorded recommendation time (UTC; may be snapshot creation)",
                 "Записанное время рекомендации (UTC; возможно создание снимка)"),
                ("snapshot_creation", "snapshot_creation", "Snapshot creation (UTC)", "Создание снимка (UTC)")):
            with self.subTest(provenance=provenance):
                row = dict(item("a"), selected_at=1700000000, selection_time_basis=basis,
                           selection_time_provenance=provenance)
                session = ShortlistFeedbackSession(FakeAPI(response([row])))
                view = session.load_history()
                choice = session.history_action(view["actions"][0]["data"])
                self.assertIn(en, choice["reports"]["en"])
                self.assertIn(ru, choice["reports"]["ru"])
                for lang, label in (("en", en), ("ru", ru)):
                    api, output = FakeAPI(response([row])), []
                    answers = iter(["1", "q"])
                    run_history(api, lang, ask=lambda _: next(answers), show=output.append)
                    self.assertTrue(any(label in line for line in output))
                    self.assertEqual([call[0] for call in api.calls], ["GET"])

    def test_invalid_selection_time_pair_fails_before_selection(self):
        invalid = [{"selected_at": v, "selection_time_basis": "last_selection"}
                   for v in (True, None, "1700000000", float("nan"), float("inf"),
                             -1, 0, 253402300800)]
        invalid += [{"selected_at": 1700000000},
                    {"selection_time_basis": "snapshot_creation"},
                    {"selected_at": 1700000000, "selection_time_basis": "impression"},
                    {"selection_time_provenance": "ranking_selection"},
                    {"selected_at": 1700000000, "selection_time_basis": "last_selection",
                     "selection_time_provenance": "snapshot_creation"},
                    {"selected_at": 1700000000, "selection_time_basis": "snapshot_creation",
                     "selection_time_provenance": "unknown"},
                    {"selected_at": 1700000000, "selection_time_basis": "last_selection",
                     "selection_time_provenance": "impression"}]
        for fields in invalid:
            with self.subTest(fields=fields):
                payload = response([dict(item("a"), **fields)])
                with self.assertRaises(ValueError):
                    run_history(FakeAPI(payload), "en",
                                ask=lambda _: self.fail("Unexpected prompt"), show=lambda _: None)
                with self.assertRaises(ValueError):
                    telegram_history_page(FakeAPI(payload))
        self.assertEqual(page(FakeAPI(response([item("a")])))[0], [item("a")])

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
