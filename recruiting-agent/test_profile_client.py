"""Synthetic candidate preference UI tests."""
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from profile_client import main, run_profile, run_recovery, run_status

PROFILE = {"roles": ["product manager"], "skills": ["python"], "locations": ["germany"],
           "mode": "any", "paused": False}


class ProfileClientTests(unittest.TestCase):
    def run_case(self, answers, api, lang="en"):
        out = []
        it = iter(answers)
        run_profile(api, lang, ask=lambda _: next(it), show=out.append)
        return out

    def test_preserve_unedited_fields_and_require_confirmation(self):
        api = Mock()
        api.request.side_effect = [{"profile": PROFILE, "profile_version": "a" * 64},
                                   {"profile": dict(PROFILE, mode="remote"), "profile_version": "b" * 64}]
        out = self.run_case(["y", "", "", "", "remote", "", "y"], api)
        api.request.assert_called_with("PUT", "/profile/preferences",
            {"profile": dict(PROFILE, mode="remote"), "expected_profile_version": "a" * 64})
        self.assertIn("Preferences saved. Matching will update on the next cycle.", out)
        for answers in (["n"], ["y", "-",], ["y", "", "", "", "remote", "", "n"]):
            api = Mock()
            api.request.return_value = {"profile": PROFILE, "profile_version": "a" * 64}
            self.run_case(answers, api)
            api.request.assert_called_once_with("GET", "/profile")

    def test_conflict_or_lost_response_never_retries_write(self):
        for error in (HTTPError("https://example.org", 409, "conflict", {}, None),
                      OSError("lost response")):
            api = Mock()
            api.request.side_effect = [{"profile": PROFILE, "profile_version": "a" * 64}, error]
            out = self.run_case(["y", "", "", "", "remote", "", "y"], api, "ru")
            self.assertEqual(api.request.call_count, 2)
            self.assertNotIn("Предпочтения сохранены. Подбор обновится в следующем цикле.", out)

    def test_changed_preferences_require_rotated_receipt_version(self):
        for lang, expected in (("en", "Save unconfirmed. Use --status to check current preferences."),
                               ("ru", "Сохранение не подтверждено. Проверьте настройки через --status.")):
            with self.subTest(lang=lang):
                api = Mock()
                api.request.side_effect = [
                    {"profile": PROFILE, "profile_version": "a" * 64},
                    {"profile": dict(PROFILE, mode="remote"), "profile_version": "a" * 64},
                ]
                out = self.run_case(["y", "", "", "", "remote", "", "y"], api, lang)
                self.assertEqual(api.request.call_count, 2)
                self.assertEqual(out[-1], expected)


class ProfileStatusTests(unittest.TestCase):
    def test_status_reads_once_without_exposing_version(self):
        for lang in ("en", "ru"):
            with self.subTest(lang=lang):
                api = Mock()
                api.request.return_value = {"profile": PROFILE, "profile_version": "a" * 64}
                out = []
                self.assertEqual(run_status(api, lang, out.append), 0)
                api.request.assert_called_once_with("GET", "/profile")
                self.assertIn("product manager", " ".join(out))
                self.assertNotIn("a" * 64, " ".join(out))
                self.assertIn("not confirmation" if lang == "en" else "не подтверждение", out[-1])

    def test_status_errors_never_write_or_expose_details(self):
        for error, fragment in (
                (HTTPError("https://example.org", 409, "conflict", {}, None), "--recover"),
                (HTTPError("https://example.org", 404, "missing", {}, None), "not found"),
                (HTTPError("https://example.org", 401, "secret", {}, None), "Could not read"),
                (TimeoutError("secret"), "Could not read")):
            with self.subTest(error=type(error).__name__):
                api = Mock()
                api.request.side_effect = error
                out = []
                self.assertEqual(run_status(api, "en", out.append), 1)
                api.request.assert_called_once_with("GET", "/profile")
                self.assertIn(fragment, out[-1])
                self.assertNotIn("secret", " ".join(out))

    def test_status_rejects_malformed_profile(self):
        for response in ({}, {"profile": PROFILE, "profile_version": "bad"},
                         {"profile": dict(PROFILE, paused=1), "profile_version": "a" * 64}):
            with self.subTest(response=response):
                api = Mock()
                api.request.return_value = response
                out = []
                self.assertEqual(run_status(api, "en", out.append), 1)
                api.request.assert_called_once_with("GET", "/profile")
                self.assertNotIn("product manager", " ".join(out))

    def test_main_status_dispatch_and_mutually_exclusive_recovery(self):
        with patch("sys.argv", ["profile_client.py", "--status", "--lang", "en"]), \
                patch("profile_client.CandidateAPI") as factory, \
                patch("profile_client.os.environ.get", return_value="synthetic"), \
                patch("profile_client.run_status", return_value=1) as read, \
                patch("profile_client.run_profile") as edit, \
                patch("profile_client.run_recovery") as recover:
            self.assertEqual(main(), 1)
            read.assert_called_once_with(factory.return_value, "en")
            edit.assert_not_called()
            recover.assert_not_called()
        with patch("sys.argv", ["profile_client.py", "--status", "--recover"]), \
                patch("profile_client.CandidateAPI") as factory:
            with self.assertRaises(SystemExit):
                main()
            factory.assert_not_called()


class ProfileRecoveryTests(unittest.TestCase):
    state = {"profile_integrity_degraded": True, "profile_version": "a" * 64}
    proposed = {"roles": ["analyst"], "skills": [], "locations": [],
                "mode": "remote", "paused": False}
    answers = ["Analyst", "-", "-", "remote", "n", "y"]

    def run_case(self, api, answers=None, lang="en"):
        out = []
        it = iter(self.answers if answers is None else answers)
        run_recovery(api, lang, ask=lambda _: next(it), show=out.append)
        return out

    def test_explicit_recovery_previews_all_fields_and_writes_once(self):
        for lang in ("en", "ru"):
            with self.subTest(lang=lang):
                api = Mock()
                api.request.side_effect = [self.state, {"profile": self.proposed,
                                                        "profile_version": "b" * 64}]
                seen = []
                it = iter(self.answers)
                def ask(_):
                    answer = next(it)
                    self.assertEqual(api.request.call_count, 1)
                    return answer
                run_recovery(api, lang, ask=ask, show=seen.append)
                self.assertEqual(api.request.call_count, 2)
                api.request.assert_called_with("PUT", "/profile/recovery", {
                    "profile": self.proposed, "expected_profile_version": "a" * 64,
                    "confirm_recovery": True})
                self.assertEqual(len(seen), 7)
                self.assertIn("analyst", seen[1])
                self.assertNotIn("a" * 64, " ".join(seen))
                self.assertIn("recovered" if lang == "en" else "восстановлены", seen[-1])

    def test_missing_fields_invisible_terms_or_decline_never_write(self):
        for answers in ([""], ["-"], ["analyst", ""], ["analyst", "-", ""],
                        ["analyst", "-", "-", "", "n"], ["analyst", "-", "-", "remote", ""],
                        ["analyst", "-", "-", "remote", "n", "n"], ["analyst,"],
                        ["analyst", "\u202eabc"], ["analyst", "\x1b[2J"]):
            with self.subTest(answers=answers):
                api = Mock()
                api.request.return_value = self.state
                self.run_case(api, answers)
                api.request.assert_called_once_with("GET", "/profile/recovery")

    def test_recovery_state_must_be_exact_and_degraded(self):
        for state in ({}, dict(self.state, profile_integrity_degraded=False),
                      dict(self.state, profile_integrity_degraded=1),
                      dict(self.state, profile_version="bad"),
                      dict(self.state, profile={"roles": ["hidden"]})):
            api = Mock()
            api.request.return_value = state
            self.run_case(api, [])
            api.request.assert_called_once_with("GET", "/profile/recovery")

    def test_conflict_or_uncertain_receipt_does_not_retry(self):
        for response in (HTTPError("https://example.org", 409, "conflict", {}, None),
                         TimeoutError(), {"profile": self.proposed, "profile_version": "a" * 64},
                         {"profile": dict(self.proposed, paused=True), "profile_version": "b" * 64}):
            api = Mock()
            api.request.side_effect = [self.state, response]
            out = self.run_case(api)
            self.assertEqual(api.request.call_count, 2)
            self.assertNotIn("Preferences recovered. Matching will update on the next cycle.", out)

    def test_interrupted_confirmation_never_writes(self):
        api = Mock()
        api.request.return_value = self.state
        it = iter(self.answers[:-1])
        def ask(_):
            try:
                return next(it)
            except StopIteration:
                raise EOFError()
        run_recovery(api, ask=ask, show=lambda _: None)
        api.request.assert_called_once_with("GET", "/profile/recovery")
