"""Synthetic settings actions; no Telegram service or candidate records."""
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError

from profile_actions import ProfileActions


class ProfileActionsTests(unittest.TestCase):
    def setUp(self):
        self.profile = {"roles": ["analyst"], "skills": ["python"], "locations": ["example"],
                        "mode": "remote", "paused": False}
        self.api = Mock()
        self.api.request.return_value = {"profile": self.profile, "profile_version": "a" * 64}
        self.now = 10
        self.actions = ProfileActions(self.api, clock=lambda: self.now)

    def test_explicit_single_change_preserves_other_fields_and_version(self):
        view = self.actions.open()
        self.api.request.assert_called_once_with("GET", "/profile")
        self.assertEqual(set(view["buttons"]), {"pause", "any", "hybrid", "onsite"})
        self.assertNotIn("profile_version", view)
        proposed = dict(self.profile, paused=True)
        self.api.request.return_value = {"profile": proposed, "profile_version": "b" * 64}
        self.assertEqual(self.actions.submit(view["buttons"]["pause"]), "settings_saved")
        self.api.request.assert_called_with("PUT", "/profile/preferences", {
            "profile": proposed, "expected_profile_version": "a" * 64})
        self.assertEqual(self.actions.submit(view["buttons"]["hybrid"]), "reopen_settings")
        self.assertEqual(self.api.request.call_count, 2)

    def test_expiry_supersession_restart_and_other_session(self):
        first = self.actions.open()["buttons"]["pause"]
        second = self.actions.open()["buttons"]["pause"]
        self.assertEqual(self.actions.submit(first), "reopen_settings")
        other = ProfileActions(self.api)
        self.assertEqual(other.submit(second), "reopen_settings")
        self.now += 600
        self.assertEqual(self.actions.submit(second), "reopen_settings")
        self.assertEqual(self.api.request.call_count, 2)

    def test_conflict_and_uncertain_receipt_never_retry(self):
        for error, expected in ((HTTPError("https://example.org", 409, "conflict", {}, None),
                                  "reopen_settings"), (TimeoutError(), "settings_unconfirmed")):
            self.api.request.side_effect = None
            view = self.actions.open()
            self.api.request.side_effect = error
            self.assertEqual(self.actions.submit(view["buttons"]["hybrid"]), expected)
            self.assertEqual(self.actions.submit(view["buttons"]["hybrid"]), "reopen_settings")
        self.assertEqual(self.api.request.call_count, 4)

    def test_mismatched_receipt_and_clear(self):
        view = self.actions.open()
        self.assertEqual(self.actions.submit(view["buttons"]["pause"]), "settings_unconfirmed")
        view = self.actions.open()
        self.actions.clear()
        self.assertEqual(self.actions.submit(view["buttons"]["pause"]), "reopen_settings")
        self.assertEqual(self.api.request.call_count, 3)

    def test_changed_profile_requires_rotated_receipt_version(self):
        for action, proposed in (("pause", dict(self.profile, paused=True)),
                                 ("hybrid", dict(self.profile, mode="hybrid"))):
            with self.subTest(action=action):
                self.api.request.return_value = {"profile": self.profile, "profile_version": "a" * 64}
                token = self.actions.open()["buttons"][action]
                self.api.request.return_value = {"profile": proposed, "profile_version": "a" * 64}
                self.assertEqual(self.actions.submit(token), "settings_unconfirmed")
                self.assertEqual(self.actions.submit(token), "reopen_settings")
        self.assertEqual(self.api.request.call_count, 4)

    def test_terms_preview_is_read_only_and_confirmed_once(self):
        view = self.actions.preview_terms("skills", " SQL, Python, sql ")
        self.assertEqual(view["terms"], ["python", "sql"])
        self.assertEqual(view["previous_count"], 1)
        self.assertNotIn("profile_version", view)
        self.api.request.assert_called_once_with("GET", "/profile")
        proposed = dict(self.profile, skills=["python", "sql"])
        self.api.request.return_value = {"profile": proposed, "profile_version": "b" * 64}
        self.assertEqual(self.actions.submit(view["callback"]), "settings_saved")
        self.api.request.assert_called_with("PUT", "/profile/preferences", {
            "profile": proposed, "expected_profile_version": "a" * 64})
        self.assertEqual(self.actions.submit(view["callback"]), "reopen_settings")
        self.assertEqual(self.api.request.call_count, 2)

    def test_terms_validation_noop_and_supersession(self):
        for field, raw in (("roles", "-"), ("skills", ","), ("skills", ""),
                           ("skills", "ß" * 51), ("skills", "\u202eabc"),
                           ("skills", ",".join(chr(65+i)*100 for i in range(31)))):
            self.assertEqual(self.actions.preview_terms(field, raw), {"status": "invalid_terms"})
        self.api.request.assert_not_called()
        self.assertEqual(self.actions.preview_terms("skills", "PYTHON"), {"status": "terms_unchanged"})
        old = self.actions.open()["buttons"]["pause"]
        view = self.actions.preview_terms("locations", "-")
        self.assertEqual(view["terms"], [])
        self.assertEqual(self.actions.submit(old), "reopen_settings")
        self.actions.preview_terms("roles", "-")
        self.assertEqual(self.actions.submit(view["callback"]), "reopen_settings")
        self.assertEqual(self.api.request.call_count, 3)

    def test_terms_cancel_consumes_preview_without_write(self):
        view = self.actions.preview_terms("skills", "sql")
        self.assertNotEqual(view["callback"], view["cancel_callback"])
        self.assertEqual(self.actions.submit(view["cancel_callback"]), "settings_cancelled")
        self.assertEqual(self.actions.submit(view["callback"]), "reopen_settings")
        self.assertEqual(self.actions.submit(view["cancel_callback"]), "reopen_settings")
        self.api.request.assert_called_once_with("GET", "/profile")

    def test_cancel_is_version_of_view_bound_and_expires(self):
        old = self.actions.preview_terms("skills", "sql")
        new = self.actions.preview_terms("skills", "analytics")
        self.assertEqual(self.actions.submit(old["cancel_callback"]), "reopen_settings")
        self.assertEqual(self.actions.submit(new["cancel_callback"]), "settings_cancelled")
        expired = self.actions.preview_terms("skills", "sql")
        self.now += 600
        self.assertEqual(self.actions.submit(expired["cancel_callback"]), "reopen_settings")
        self.assertEqual(self.actions.submit(expired["callback"]), "reopen_settings")
        self.assertEqual(self.api.request.call_count, 3)

    def test_recovery_explicit_preview_and_one_shot(self):
        self.api.request.return_value = {"profile_integrity_degraded": True, "profile_version": "a" * 64}
        view = self.actions.preview_recovery("Analyst | Python, SQL | - | remote | n")
        proposed = dict(self.profile, skills=["python", "sql"], locations=[])
        self.assertEqual(view["profile"], proposed)
        self.assertNotIn("profile_version", view)
        self.api.request.assert_called_once_with("GET", "/profile/recovery")
        self.api.request.return_value = {"profile": proposed, "profile_version": "b" * 64}
        self.assertEqual(self.actions.submit(view["callback"]), "recovery_saved")
        self.api.request.assert_called_with("PUT", "/profile/recovery", {
            "profile": proposed, "expected_profile_version": "a" * 64, "confirm_recovery": True})
        self.assertEqual(self.actions.submit(view["callback"]), "reopen_settings")
        self.assertEqual(self.api.request.call_count, 2)

    def test_recovery_invalid_healthy_cancel_expire_and_conflict(self):
        for raw in ("", "- | - | - | remote | n", "analyst | | - | remote | n",
                    "analyst | - | - | remote", "analyst | - | - | remote | maybe",
                    "ana\u202elyst | - | - | remote | n", "analyst | a,,b | - | remote | n"):
            self.assertEqual(self.actions.preview_recovery(raw), {"status": "invalid_recovery"})
        self.api.request.assert_not_called()
        raw = "analyst | - | - | remote | n"
        self.api.request.return_value = {"profile_integrity_degraded": False, "profile_version": "a" * 64}
        self.assertEqual(self.actions.preview_recovery(raw), {"status": "recovery_unavailable"})
        self.api.request.return_value["profile_integrity_degraded"] = True
        view = self.actions.preview_recovery(raw)
        self.assertEqual(self.actions.submit(view["cancel_callback"]), "settings_cancelled")
        self.assertEqual(self.actions.submit(view["callback"]), "reopen_settings")
        view = self.actions.preview_recovery(raw)
        self.now += 600
        self.assertEqual(self.actions.submit(view["callback"]), "reopen_settings")
        view = self.actions.preview_recovery(raw)
        self.api.request.side_effect = HTTPError("https://example.org", 409, "conflict", {}, None)
        self.assertEqual(self.actions.submit(view["callback"]), "recovery_unavailable")
        self.assertEqual(self.actions.submit(view["callback"]), "reopen_settings")
        self.assertEqual(sum(c.args[0] == "PUT" for c in self.api.request.call_args_list), 1)
