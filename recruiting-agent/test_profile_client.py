"""Synthetic candidate preference UI tests."""
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError

from profile_client import run_profile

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
