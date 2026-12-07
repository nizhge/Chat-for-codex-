"""Synthetic candidate preference UI tests."""
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError

from profile_client import run_profile, run_recovery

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
        for lang, expected in (("en", "Save unconfirmed. Reopen preferences to check."),
                               ("ru", "Сохранение не подтверждено. Проверьте настройки заново.")):
            with self.subTest(lang=lang):
                api = Mock()
                api.request.side_effect = [
                    {"profile": PROFILE, "profile_version": "a" * 64},
                    {"profile": dict(PROFILE, mode="remote"), "profile_version": "a" * 64},
                ]
                out = self.run_case(["y", "", "", "", "remote", "", "y"], api, lang)
                self.assertEqual(api.request.call_count, 2)
                self.assertEqual(out[-1], expected)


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
