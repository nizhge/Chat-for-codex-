"""Synthetic PTB-shaped updates plus a real loopback agent HTTP integration."""
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import AsyncMock, Mock, patch
from urllib.error import HTTPError

from agent import Store, handler
from resumetto_binding import BindingGrant, LinkedCandidateResolver
from resumetto_bot_bridge import AsyncFeedbackBridge, CandidateBinding
from resumetto_feedback_adapter import ShortlistFeedbackSession
from resumetto_feedback_adapter import ACTIONS, DISMISSED_OPEN, explanation_labels
from resumetto_telegram import TelegramFeedbackHandlers, install, render_view, render_dismissed, render_profile
from survey_client import CandidateAPI


def button(text, **kwargs):
    return dict(text=text, **kwargs)


def update(actor=1, chat_type="private", chat_id=None, callback=None, accessible=True):
    user = Obj(id=actor, is_bot=False)
    chat = Obj(id=actor if chat_id is None else chat_id, type=chat_type)
    message = Obj(chat=chat, is_accessible=accessible, reply_text=AsyncMock())
    query = None if callback is None else Obj(data=callback, from_user=user,
                                              message=message, answer=AsyncMock())
    return Obj(effective_user=user, effective_chat=chat, message=message if query is None else None,
               callback_query=query), message


def view(n=1):
    cards = [{"title": "<b>Synthetic</b>", "company": "Example",
              "source_url": "https://example.org/job",
              "callbacks": {a: "raf:" + a + ":" + f"{i:024x}" for a in ACTIONS}}
             for i in range(n)]
    return {"matching_state": "ready" if n else "no_current_matches", "cards": cards,
            "matching_cycle": {"evaluated_at": 1700000000, "freshness": "stale",
                               "feed_status": "all_failed"},
            "automatic_matching_attempt": {"started_at": 1700000010, "state": "failed"}}


class TelegramHostTests(unittest.IsolatedAsyncioTestCase):
    def handlers(self, bridge):
        return TelegramFeedbackHandlers(bridge, lang="en", button=button, markup=list)

    async def test_private_recovery_preview_confirmation_and_session_isolation(self):
        api, other = Mock(), Mock()
        api.request.return_value = {"profile_integrity_degraded": True, "profile_version": "a" * 64}
        bindings = {1: CandidateBinding(1, ShortlistFeedbackSession(api)),
                    2: CandidateBinding(2, ShortlistFeedbackSession(other))}
        handlers = self.handlers(AsyncFeedbackBridge(bindings.get, enabled=True))
        ctx = Obj(args=["recover", "analyst", "|", "python", "|", "-", "|", "remote", "|", "n"])
        group, _ = update(chat_type="group")
        await handlers.open(group, ctx)
        api.request.assert_not_called()
        cmd, msg = update()
        await handlers.open(cmd, ctx)
        api.request.assert_called_once_with("GET", "/profile/recovery")
        reply = msg.reply_text.call_args
        self.assertIn("Roles: analyst", reply.args[0])
        self.assertIn("Paused: no", reply.args[0])
        self.assertNotIn("a" * 64, reply.args[0])
        token = reply.kwargs["reply_markup"][0][0]["callback_data"]
        foreign, _ = update(actor=2, callback=token)
        await handlers.callback(foreign, Obj())
        other.request.assert_not_called()
        proposed = {"roles": ["analyst"], "skills": ["python"], "locations": [],
                    "mode": "remote", "paused": False}
        api.request.return_value = {"profile": proposed, "profile_version": "b" * 64}
        confirm, result = update(callback=token)
        await handlers.callback(confirm, Obj())
        api.request.assert_called_with("PUT", "/profile/recovery", {
            "profile": proposed, "expected_profile_version": "a" * 64, "confirm_recovery": True})
        self.assertIn("Preferences recovered", result.reply_text.call_args.args[0])
        await handlers.callback(confirm, Obj())
        self.assertEqual(api.request.call_count, 2)

    async def test_uncertain_profile_writes_offer_read_only_reconciliation(self):
        current = {"roles": ["analyst"], "skills": ["python"], "locations": [],
                   "mode": "remote", "paused": False}
        for lang in ("ru", "en"):
            for recovery in (False, True):
                with self.subTest(lang=lang, recovery=recovery):
                    api = Mock()
                    binding = CandidateBinding(1, ShortlistFeedbackSession(api))
                    h = TelegramFeedbackHandlers(
                        AsyncFeedbackBridge(lambda actor: binding, enabled=True),
                        lang=lang, button=button, markup=list)
                    proposed = dict(current, paused=True)
                    initial = ({"profile_integrity_degraded": True, "profile_version": "a" * 64}
                               if recovery else {"profile": current, "profile_version": "a" * 64})
                    api.request.side_effect = [initial, OSError("synthetic lost receipt"),
                                               {"profile": proposed, "profile_version": "b" * 64}]
                    args = (["recover", "analyst", "|", "python", "|", "-", "|", "remote", "|", "y"]
                            if recovery else ["settings"])
                    u, m = update()
                    await h.open(u, Obj(args=args))
                    token = m.reply_text.call_args.kwargs["reply_markup"][0][0]["callback_data"]
                    u, m = update(callback=token)
                    await h.callback(u, None)
                    receipt = m.reply_text.call_args
                    self.assertIn("/agent_matches profile", receipt.args[0])
                    self.assertIn("не подтверждено" if lang == "ru" else "unconfirmed", receipt.args[0])
                    self.assertIsNone(receipt.kwargs["reply_markup"])
                    u, m = update()
                    await h.open(u, Obj(args=["profile"]))
                    read = m.reply_text.call_args
                    self.assertIn("не подтверждение предыдущей записи" if lang == "ru" else
                                  "not confirmation of an earlier write", read.args[0])
                    self.assertIn("Подбор приостановлен: да" if lang == "ru" else
                                  "Matching paused: yes", read.args[0])
                    self.assertNotIn("b" * 64, read.args[0])
                    self.assertIsNone(read.kwargs["reply_markup"])
                    self.assertIsNone(read.kwargs["parse_mode"])
                    u, _ = update(callback=token)
                    await h.callback(u, None)
                    self.assertEqual([c.args[:2] for c in api.request.call_args_list],
                                     [("GET", "/profile/recovery" if recovery else "/profile"),
                                      ("PUT", "/profile/recovery" if recovery else "/profile/preferences"),
                                      ("GET", "/profile")])

    async def test_profile_terms_pages_are_read_only_complete_and_bounded(self):
        roles = [f"synthetic role {i}" for i in range(50)]
        long_term = "😀" * 100
        current = {"roles": roles, "skills": [long_term], "locations": [],
                   "mode": "remote", "paused": False}
        for lang in ("ru", "en"):
            api = Mock()
            api.request.return_value = {"profile": current, "profile_version": "a" * 64}
            binding = CandidateBinding(1, ShortlistFeedbackSession(api))
            h = TelegramFeedbackHandlers(
                AsyncFeedbackBridge(lambda actor: binding, enabled=True),
                lang=lang, button=button, markup=list)
            for page in range(1, 6):
                u, m = update()
                await h.open(u, Obj(args=["profile", "roles", str(page)]))
                reply = m.reply_text.call_args
                lines = reply.args[0].splitlines()
                self.assertEqual(lines[1:11], [f"{i+1}. {roles[i]}"
                                                for i in range((page-1)*10, page*10)])
                self.assertIsNone(reply.kwargs["reply_markup"])
                self.assertNotIn("a" * 64, reply.args[0])
            for field, page, expected in (("skills", 1, long_term), ("locations", 1, "1/1"),
                                           ("skills", 2, "1")):
                u, m = update()
                await h.open(u, Obj(args=["profile", field, str(page)]))
                reply = m.reply_text.call_args
                self.assertIn(expected, reply.args[0])
                self.assertLessEqual(len(reply.args[0].encode("utf-16-le")) // 2, 4096)
                self.assertIsNone(reply.kwargs["reply_markup"])
            for args in (["profile", "unknown"], ["profile", "roles", "6"],
                         ["profile", "roles", "0"], ["profile", "roles", "1", "extra"]):
                u, m = update()
                await h.open(u, Obj(args=args))
                self.assertIn("/agent_matches profile", m.reply_text.call_args.args[0])
            self.assertEqual([c.args for c in api.request.call_args_list],
                             [("GET", "/profile")] * 8)

    async def test_profile_read_conflict_is_actionable_without_automatic_recovery(self):
        for lang in ("ru", "en"):
            for code in (409, 404, 401, 500):
                with self.subTest(lang=lang, code=code):
                    api = Mock()
                    api.request.side_effect = HTTPError("http://example.invalid", code,
                                                       "synthetic private detail", {}, None)
                    binding = CandidateBinding(1, ShortlistFeedbackSession(api))
                    h = TelegramFeedbackHandlers(
                        AsyncFeedbackBridge(lambda actor: binding, enabled=True),
                        lang=lang, button=button, markup=list)
                    u, m = update()
                    await h.open(u, Obj(args=["profile"]))
                    reply = m.reply_text.call_args
                    self.assertEqual("/agent_matches recover" in reply.args[0], code == 409)
                    self.assertNotIn("synthetic private detail", reply.args[0])
                    self.assertIsNone(reply.kwargs["reply_markup"])
                    api.request.assert_called_once_with("GET", "/profile")

    def test_disabled_and_scoped_registration(self):
        app, bridge = Mock(), Mock()
        app.handlers = {}
        with patch.dict(sys.modules, {"telegram": None, "telegram.ext": None}):
            self.assertIsNone(install(app, bridge))
        app.add_handler.assert_not_called()
        telegram = Obj(InlineKeyboardButton=button, InlineKeyboardMarkup=list)
        ext = Obj(CommandHandler=Mock(return_value="command"),
                  CallbackQueryHandler=Mock(return_value="callback"))
        with patch.dict(sys.modules, {"telegram": telegram, "telegram.ext": ext}):
            handlers = install(app, bridge, enabled=True)
        ext.CommandHandler.assert_called_once_with("agent_matches", handlers.open)
        ext.CallbackQueryHandler.assert_called_once_with(handlers.callback, pattern=r"^raf:")
        self.assertEqual([c.kwargs for c in app.add_handler.call_args_list],
                         [{"group": 0}, {"group": 0}])

    def test_late_registration_rejected_before_mutation(self):
        app, bridge = Mock(), Mock()
        existing = object()
        app.handlers = {0: [existing], 1: [object()]}
        before = {group: list(routes) for group, routes in app.handlers.items()}
        with patch.dict(sys.modules, {"telegram": None, "telegram.ext": None}):
            self.assertIsNone(install(app, bridge))
            with self.assertRaisesRegex(ValueError, "before any group 0 handlers"):
                install(app, bridge, enabled=True)
        self.assertEqual(app.handlers, before)
        app.add_handler.assert_not_called()

    def test_bounded_plain_view_and_feed_warnings(self):
        text, rows = render_view(view(30), "en", button, list)
        self.assertIn("Showing 1–5 of 30", text)
        self.assertIn("All configured feed requests failed", text)
        self.assertIn("latest automatic matching attempt failed", text)
        self.assertIn("<b>Synthetic</b>", text)
        self.assertEqual(len(rows), 22)
        self.assertTrue(all(len(b["callback_data"].encode()) <= 64
                            for row in rows for b in row if "callback_data" in b))
        empty, keyboard = render_view(view(0), "en", button, list)
        self.assertIn("No current recommendations", empty)
        self.assertIn("check again later", empty.lower())
        self.assertEqual(keyboard, [[{"text": "Rate the product", "callback_data": "raf:survey:open"}]])
        bad = view(6)
        bad["cards"][5]["callbacks"] = bad["cards"][0]["callbacks"]
        with self.assertRaises(ValueError):
            render_view(bad, "en", button, list)
        unsafe = view()
        unsafe["cards"][0]["source_url"] = "https://user:pass@example.org/job"
        _, rows = render_view(unsafe, "en", button, list)
        self.assertEqual(len(rows), 4)


    def test_profile_integrity_warning_is_candidate_scoped_empty_state(self):
        # A skipped, damaged profile has no completed matching-cycle evidence.
        # The global automatic-attempt state may still be present.
        value = dict(view(0), matching_state="awaiting_refresh", matching_cycle=None,
                     profile_integrity_degraded=True)
        for lang, phrase, empty in (
                ("en", "Recovery required", "No current recommendations"),
                ("ru", "Требуется восстановление", "Нет подходящих вакансий")):
            message, keyboard = render_view(value, lang, button, list)
            self.assertIn(phrase, message)
            self.assertNotIn(empty, message)
            self.assertNotIn("Last completed matching cycle" if lang == "en" else
                             "Последний завершённый подбор", message)
            self.assertFalse(any(b.get("callback_data", "").startswith("raf:good:")
                                 for row in keyboard for b in row))
            # Never accept stale completion evidence for a skipped profile.
            impossible = dict(value, matching_cycle=view(0)["matching_cycle"])
            with self.assertRaisesRegex(ValueError, "Invalid matching cycle evidence"):
                render_view(impossible, lang, button, list)

    def test_integrity_warning_empty_and_partial(self):
        for lang, warning in (("en", "Shortlist incomplete"), ("ru", "Подборка неполная")):
            for n in (0, 1):
                value = dict(view(n), shortlist_invalid_records=1)
                message, keyboard = render_view(value, lang, button, list)
                self.assertIn(warning, message)
                self.assertNotIn("No current recommendations", message)
                self.assertEqual("<b>Synthetic</b>" in message, bool(n))
                self.assertEqual(any(b.get("callback_data", "").startswith("raf:good:")
                                     for row in keyboard for b in row), bool(n))
            for invalid in (True, None, 0, -1, 31, "1"):
                with self.assertRaises(ValueError):
                    render_view(dict(view(0), shortlist_invalid_records=invalid), lang, button, list)

    def test_invalid_source_host_does_not_hide_cards_or_other_source_links(self):
        shortlist = view(5)
        urls = ("https://./job", "https://example.org/job?a=1&b=2",
                "https://example..org/job", "https://пример.рф/job",
                "https://[2001:db8::1]:443/job")
        for card, url in zip(shortlist["cards"], urls):
            card["source_url"] = url
        for lang in ("en", "ru"):
            message, rows = render_view(shortlist, lang, button, list)
            self.assertEqual(message.count("<b>Synthetic</b>"), 5)
            self.assertEqual([b["url"] for row in rows for b in row if "url" in b],
                             [urls[1], urls[3], urls[4]])
            self.assertEqual(sum(b.get("callback_data", "").startswith("raf:good:")
                                 for row in rows for b in row), 5)
            self.assertLessEqual(len(message.encode("utf-16-le")) // 2, 4096)

    def test_missing_source_status_is_visible_and_bounded_on_every_page(self):
        shortlist = dict(view(30), shortlist_invalid_records=1)
        urls = (None, "", "https://example..org/job",
                "https://пример.рф/job", "https://example.org/job?a=1&b=2")
        for i, card in enumerate(shortlist["cards"]):
            card["source_url"] = urls[i % 5]
            card["title"] = card["company"] = "😀" * 200
            card["source_context"] = {lang: ["😀" * 200] * 4 for lang in ("en", "ru")}
            card["explanation"] = {lang: ["😀" * 200] * 5 for lang in ("en", "ru")}
        for lang, suffix in (("en", " | No source link"), ("ru", " | Нет ссылки")):
            for page in range(1, 7):
                message, rows = render_view(shortlist, lang, button, list, page=page)
                headings = [line for line in message.splitlines() if line.split(". ", 1)[0].isdigit()]
                self.assertEqual(len(headings), 5)
                self.assertTrue(all(line.endswith(suffix) for line in headings[:3]))
                self.assertTrue(all(not line.endswith(suffix) for line in headings[3:]))
                self.assertTrue(all(len(line.encode("utf-16-le")) // 2 <= 137 for line in headings))
                self.assertEqual([b["url"] for row in rows for b in row if "url" in b],
                                 list(urls[3:]))
                self.assertEqual(sum(b.get("callback_data", "").startswith("raf:good:")
                                     for row in rows for b in row), 5)
                self.assertLessEqual(len(message.encode("utf-16-le")) // 2, 4096)

    def test_skill_reason_is_visible_on_every_page_in_both_languages(self):
        shortlist = view(30)
        for lang, label in (("en", "Wrong skills"), ("ru", "Не те навыки")):
            for page in range(1, 7):
                _, rows = render_view(shortlist, lang, button, list, page=page)
                displayed = [b for row in rows for b in row
                             if b.get("callback_data", "").startswith("raf:wrong_skills:")]
                expected = shortlist["cards"][(page - 1) * 5:page * 5]
                self.assertEqual(len(displayed), 5)
                self.assertEqual([b["callback_data"] for b in displayed],
                                 [card["callbacks"]["wrong_skills"] for card in expected])
                self.assertTrue(all(b["text"].endswith(label) for b in displayed))
                self.assertTrue(all(len(row) <= 2 for row in rows))
                self.assertTrue(all(len(b["callback_data"].encode()) <= 64 for b in displayed))

    def test_profile_preview_is_localized_and_bounded(self):
        profile = {key: ["😀" * 100] * 50 for key in ("roles", "skills", "locations")}
        profile.update(mode="remote", paused=True)
        for lang in ("ru", "en"):
            text = render_profile(profile, lang)
            self.assertLessEqual(len(text.encode("utf-16-le")) // 2, 4096)
            self.assertEqual(text.count("…"), 15)
            self.assertEqual(text.count("45"), 3)
            self.assertIn("Подбор приостановлен: да" if lang == "ru" else "Matching paused: yes", text)
        profile["roles"] = ["<b>synthetic</b>\u001b"]
        text = render_profile(profile, "en")
        self.assertNotIn("\u001b", text)
        self.assertIn("<b>synthetic</b>", text)

    def test_dismissed_render_is_bounded_and_rejects_forged_actions(self):
        cards = [{"title": "😀" * 200, "company": "😀" * 200,
                  "callback": "raf:retract:" + f"{i:024x}"} for i in range(30)]
        for lang in ("en", "ru"):
            message, rows = render_dismissed(cards, lang, button, list)
            self.assertLessEqual(len(message.encode("utf-16-le")) // 2, 4096)
            self.assertEqual(len(rows), 30)
            self.assertTrue(all(len(row[0]["callback_data"].encode()) <= 64 for row in rows))
        self.assertIsNone(render_dismissed([], "en", button, list)[1])
        with self.assertRaises(ValueError):
            render_dismissed(cards + cards[:1], "en", button, list)
        with self.assertRaises(ValueError):
            render_dismissed([dict(cards[0], callback="raf:good:" + "a" * 24)], "en", button, list)

    def test_explanations_are_localized_bounded_and_plain_text(self):
        cards = view(5)
        for card in cards["cards"]:
            card["title"] = card["company"] = "😀" * 200
            card["explanation"] = {
                "en": ["Matched roles: " + "😀" * 200,
                       "Source-listed skills: 1/2 match your profile",
                       "In your profile: <b>python</b>\x00\n" + "😀" * 200,
                       "Not listed in your profile: " + "😀" * 200],
                "ru": ["Совпадение ролей: продакт"],
            }
        message, rows = render_view(cards, "en", button, list)
        self.assertLessEqual(len(message.encode("utf-16-le")) // 2, 4096)
        self.assertEqual(message.count("Source-listed skills: 1/2"), 5)
        self.assertIn("<b>python</b>", message)
        self.assertNotIn("\x00", message)
        self.assertIn("…", message)
        self.assertEqual(len(rows), 21)
        message, _ = render_view(cards, "ru", button, list)
        self.assertIn("Совпадение ролей: продакт", message)
        self.assertNotIn("Source-listed skills", message)
        cards["cards"][0]["explanation"] = {"en": ["fabricated", None]}
        message, _ = render_view(cards, "en", button, list)
        self.assertIn("Match explanation unavailable.", message)
        self.assertNotIn("fabricated", message)

    def test_distinct_skill_explanations_survive_telegram_rendering(self):
        evidence = {
            "job": {"skills": ["déploiement", "de\u0301ploiement", "sql"]},
            "matched_skills": ["déploiement", "de\u0301ploiement"],
            "missing_or_unlisted_skills": ["sql"],
            "match_explanation": {
                "score_kind": "heuristic_relevance_not_probability",
                "matched_role_phrases": ["product manager"],
                "matched_skill_count": 2, "listed_skill_count": 3,
                "distinct_skill_scoring": {"matched": 1, "listed": 2},
            },
        }
        labels = explanation_labels(evidence)
        cards = view(30)
        for card in cards["cards"]:
            card["title"] = card["company"] = "😀" * 200
            card["explanation"] = labels
            card["source_context"] = {lang: ["😀" * 200] * 4 for lang in ("en", "ru")}
        for lang, prefixes in (
            ("en", ("Matched roles:", "Source-listed skills: 2/3",
                    "Scoring: 1/2 distinct skills", "In your profile:", "Not listed in your profile: sql")),
            ("ru", ("Совпадение ролей:", "Указанные в вакансии навыки: 2/3",
                    "Для оценки: 1/2 уникальных навыков", "Совпадают с профилем:", "Не указаны в профиле: sql")),
        ):
            self.assertEqual(len(labels[lang]), 5)
            for page in range(1, 7):
                message, rows = render_view(cards, lang, button, list, page=page)
                self.assertLessEqual(len(message.encode("utf-16-le")) // 2, 4096)
                for prefix in prefixes:
                    self.assertEqual(message.count(prefix), 5)
                self.assertEqual(sum(b.get("callback_data", "").startswith("raf:good:")
                                     for row in rows for b in row), 5)
            # Even five maximum-length labels must respect the existing budget.
            for card in cards["cards"]:
                card["explanation"] = {**labels, lang: [x + "😀" * 200 for x in labels[lang]]}
            message, _ = render_view(cards, lang, button, list)
            self.assertLessEqual(len(message.encode("utf-16-le")) // 2, 4096)
            for prefix in prefixes:
                self.assertEqual(message.count(prefix), 5)
            for card in cards["cards"]:
                card["explanation"] = labels
        cards["cards"][0]["explanation"] = {"en": labels["en"] + ["unexpected"]}
        message, _ = render_view(cards, "en", button, list)
        self.assertIn("Match explanation unavailable.", message)

    def test_source_context_bounded_with_full_explanations(self):
        cards = view(30)
        for card in cards["cards"]:
            card["title"] = card["company"] = "😀" * 200
            card["source_context"] = {
                "en": ["Source work mode: remote",
                       "Source location label: " + "😀" * 200,
                       "Remote locations listed by source: " + "😀" * 200,
                       "Receipt only: 2023-11-14T22:13:20+00:00"],
                "ru": ["Формат по данным источника: удалённо",
                       "Актуальность по источнику неизвестна."],
            }
            card["explanation"] = {lang: ["😀" * 200] * 4 for lang in ("ru", "en")}
        for page in range(1, 7):
            message, rows = render_view(cards, "en", button, list, page=page)
            self.assertLessEqual(len(message.encode("utf-16-le")) // 2, 4096)
            self.assertEqual(message.count("Receipt only: 2023-11-14T22:13:20+00:00"), 5)
            self.assertEqual(message.count("Source work mode: remote"), 5)
            self.assertIn("…", message)
            self.assertIn("not independently verified", message)
            self.assertEqual(len(rows), 22)
        message, _ = render_view(cards, "ru", button, list)
        self.assertIn("Формат по данным источника: удалённо", message)
        cards["cards"][0]["source_context"] = {"en": ["fabricated", None]}
        message, _ = render_view(cards, "en", button, list)
        self.assertIn("Source freshness unknown.", message)
        self.assertNotIn("fabricated", message)

    def test_every_page_and_invalid_page_rendering(self):
        all_cards = view(30)
        for i, card in enumerate(all_cards["cards"], 1):
            card["title"] = f"Synthetic card {i:02d}"
        for page in range(1, 7):
            text, rows = render_view(all_cards, "en", button, list, page=page)
            self.assertIn(f"Page {page}/6", text)
            for i in range(1, 31):
                self.assertEqual(f"Synthetic card {i:02d}" in text,
                                 (page - 1) * 5 < i <= page * 5)
            expected = ([f"raf:page:{page-1}"] if page > 1 else [])
            expected += ([f"raf:page:{page+1}"] if page < 6 else [])
            self.assertEqual([b["callback_data"] for b in rows[-1]], expected)
            self.assertEqual(rows[-2], [{"text": "Rate the product", "callback_data": "raf:survey:open"}])
        for invalid in (0, 7, True, "2"):
            with self.assertRaises(ValueError):
                render_view(all_cards, "en", button, list, page=invalid)
        with self.assertRaises(ValueError):
            render_view(view(0), "en", button, list, page=2)
        with self.assertRaises(ValueError):
            render_view(view(6), "en", button, list, page=3)
        bad = view(6)
        bad["cards"][0]["callbacks"] = {}
        with self.assertRaises(ValueError):
            render_view(bad, "en", button, list, page=2)

    async def test_terms_command_preview_confirmation_and_private_isolation(self):
        from resumetto_bot_bridge import CandidateBinding
        from resumetto_feedback_adapter import ShortlistFeedbackSession
        profile = dict(roles=["analyst"], skills=["python"], locations=["example"],
                       mode="remote", paused=False)
        api = Mock()
        api.request.return_value = {"profile": profile, "profile_version": "a" * 64}
        resolver = Mock(return_value=CandidateBinding(1, ShortlistFeedbackSession(api)))
        bridge = AsyncFeedbackBridge(resolver, enabled=True)
        h = self.handlers(bridge)
        u, m = update(chat_type="group")
        await h.open(u, Obj(args=["skills", "sql"]))
        m.reply_text.assert_not_awaited()
        resolver.assert_not_called()
        u, m = update()
        await h.open(u, Obj(args=["skills", "Python,", "SQL"]))
        reply = m.reply_text.call_args
        self.assertIn("replace entire list (1 → 2)", reply.args[0])
        self.assertIn("• python", reply.args[0])
        self.assertIn("• sql", reply.args[0])
        self.assertIsNone(reply.kwargs["parse_mode"])
        data = reply.kwargs["reply_markup"][0][0]["callback_data"]
        api.request.assert_called_once_with("GET", "/profile")
        u, m = update(actor=2, callback=data)
        await h.callback(u, None)
        self.assertEqual(api.request.call_count, 1)
        saved = dict(profile, skills=["python", "sql"])
        api.request.return_value = {"profile": saved, "profile_version": "b" * 64}
        u, m = update(callback=data)
        await h.callback(u, None)
        self.assertIn("Settings saved", m.reply_text.call_args.args[0])
        api.request.assert_called_with("PUT", "/profile/preferences", {
            "profile": saved, "expected_profile_version": "a" * 64})
        await h.callback(u, None)
        self.assertEqual(api.request.call_count, 2)

    async def test_navigation_reloads_without_rating_and_rejects_invalid_pages(self):
        bridge = Obj(open_private=AsyncMock(return_value={"status": "opened", "view": view(6)}),
                     dispatch_callback=AsyncMock())
        h = self.handlers(bridge)
        u, m = update()
        await h.open(u, Obj(args=["2"]))
        self.assertIn("Showing 6–6 of 6", m.reply_text.call_args.args[0])
        for args in (["0"], ["07"], ["2", "3"], ["-1"]):
            u, m = update()
            await h.open(u, Obj(args=args))
            self.assertIn("Use /agent_matches", m.reply_text.call_args.args[0])
        self.assertEqual(bridge.open_private.await_count, 1)
        u, m = update(callback="raf:page:1")
        async def fresh(**kwargs):
            u.callback_query.answer.assert_awaited_once()
            return {"status": "opened", "view": view(1)}
        bridge.open_private.side_effect = fresh
        await h.callback(u, None)
        self.assertIn("Showing 1–1 of 1", m.reply_text.call_args.args[0])
        bridge.open_private.side_effect = None
        bridge.open_private.return_value = {"status": "opened", "view": view(1)}
        u, m = update(callback="raf:page:2")
        await h.callback(u, None)
        self.assertIn("The shortlist changed", m.reply_text.call_args.args[0])
        self.assertIn("Showing 1–1 of 1", m.reply_text.call_args.args[0])
        self.assertIsNotNone(m.reply_text.call_args.kwargs["reply_markup"])
        for data in ("raf:page:0", "raf:page:02", "raf:page:7", "raf:page:2:extra"):
            u, m = update(callback=data)
            await h.callback(u, None)
            self.assertIn("Use /agent_matches", m.reply_text.call_args.args[0])
        u, m = update(callback="raf:page:1", chat_type="group")
        await h.callback(u, None)
        m.reply_text.assert_not_awaited()
        self.assertEqual(bridge.open_private.await_count, 3)
        bridge.dispatch_callback.assert_not_awaited()

    async def test_group_inaccessible_and_unrelated_routes_do_not_resolve(self):
        bridge = Obj(open_private=AsyncMock(), dispatch_callback=AsyncMock())
        h = self.handlers(bridge)
        for kwargs in ({"chat_type": "group"}, {"chat_id": 2}, {"accessible": False}):
            u, m = update(**kwargs)
            await h.open(u, None)
            m.reply_text.assert_not_awaited()
            u, m = update(callback="raf:good:" + "a"*24, **kwargs)
            await h.callback(u, None)
            u.callback_query.answer.assert_awaited_once()
            m.reply_text.assert_not_awaited()
        u, m = update(callback="vf:good:legacy")
        await h.callback(u, None)
        u.callback_query.answer.assert_not_awaited()
        u, m = update(callback="raf:good:" + "a"*24)
        u.effective_user = Obj(id=2, is_bot=False)
        await h.callback(u, None)
        m.reply_text.assert_not_awaited()
        bridge.open_private.assert_not_awaited()
        bridge.dispatch_callback.assert_not_awaited()

    async def test_acknowledgement_precedes_write_and_no_delivery_retry(self):
        u, m = update(callback="raf:good:" + "a"*24)
        async def dispatch(**kwargs):
            u.callback_query.answer.assert_awaited_once()
            return {"status": "saved"}
        bridge = Obj(dispatch_callback=AsyncMock(side_effect=dispatch))
        h = self.handlers(bridge)
        m.reply_text.side_effect = OSError("synthetic lost Telegram response")
        await h.callback(u, None)
        bridge.dispatch_callback.assert_awaited_once()
        m.reply_text.assert_awaited_once()
        self.assertIsNone(m.reply_text.call_args.kwargs["parse_mode"])
        u, m = update(callback="raf:good:" + "a"*24)
        u.callback_query.answer.side_effect = OSError("synthetic acknowledgement failure")
        await h.callback(u, None)
        self.assertEqual(bridge.dispatch_callback.await_count, 1)
        m.reply_text.assert_not_awaited()

    async def test_negative_rating_receipt_offers_read_only_undo_in_both_languages(self):
        for lang in ("en", "ru"):
            bridge = Obj(dispatch_callback=AsyncMock(), open_dismissed=AsyncMock())
            h = TelegramFeedbackHandlers(bridge, lang=lang, button=button, markup=list)
            for action, (rating, _) in ACTIONS.items():
                for status in ("saved", "unconfirmed", "reopen", "not_linked"):
                    bridge.dispatch_callback.return_value = {"status": status}
                    u, m = update(callback=f"raf:{action}:" + "a" * 24)
                    await h.callback(u, None)
                    receipt = m.reply_text.call_args
                    keyboard = receipt.kwargs["reply_markup"]
                    if rating == 0 and status == "saved":
                        self.assertEqual(keyboard[0][0]["callback_data"], DISMISSED_OPEN)
                        self.assertIn("скрыта" if lang == "ru" else "hidden", receipt.args[0])
                    else:
                        self.assertIsNone(keyboard)
            bridge.open_dismissed.assert_not_awaited()
            bridge.dispatch_callback.reset_mock()
            bridge.open_dismissed.return_value = {"status": "dismissed", "cards": []}
            for kwargs in ({"chat_type": "group"}, {"chat_id": 2}, {"accessible": False}):
                u, m = update(callback=DISMISSED_OPEN, **kwargs)
                await h.callback(u, None)
                m.reply_text.assert_not_awaited()
            u, m = update(callback=DISMISSED_OPEN)
            u.callback_query.answer.side_effect = OSError("synthetic acknowledgement failure")
            await h.callback(u, None)
            bridge.open_dismissed.assert_not_awaited()
            u, m = update(callback=DISMISSED_OPEN)
            await h.callback(u, None)
            bridge.open_dismissed.assert_awaited_once_with(actor_id=1, chat_id=1, chat_type="private")
            self.assertIn("Нет отрицательных оценок" if lang == "ru" else "No negative ratings",
                          m.reply_text.call_args.args[0])
            bridge.dispatch_callback.assert_not_awaited()
            # Preserve the original typed command as a second entry point.
            u, m = update()
            await h.open(u, Obj(args=["undo"]))
            self.assertEqual(bridge.open_dismissed.await_count, 2)

    async def test_real_http_private_route_rating_and_cross_actor_isolation(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = Store(Path(tmp.name) / "db.sqlite", "synthetic")
        store.save_profile("a", {"roles": ["product manager"], "skills": ["python"]})
        store.save_profile("b", {"roles": ["product manager"], "skills": ["sql"]})
        store.ingest("demo", [{"id": "one", "title": "Product Manager", "company": "Synthetic",
                              "skills": ["python", "sql"], "url": "https://example.org/job"}])
        store.refresh()
        server = ThreadingHTTPServer(("127.0.0.1", 0),
                                     handler(store, "z"*32, {"a": "a"*32, "b": "b"*32}, 300))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        def stop():
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)
        self.addCleanup(stop)
        origin = f"http://127.0.0.1:{server.server_port}"
        grants = {1: BindingGrant(1, "a"*64, CandidateAPI(origin, "a"*32)),
                  2: BindingGrant(2, "b"*64, CandidateAPI(origin, "b"*32))}
        h = self.handlers(AsyncFeedbackBridge(LinkedCandidateResolver(grants.get), enabled=True))
        before = {candidate: store.get_profile(candidate) for candidate in ("a", "b")}
        for actor, own, other in ((1, "python", "sql"), (2, "sql", "python")):
            u, m = update(actor=actor)
            await h.open(u, Obj(args=["profile"]))
            profile_text = m.reply_text.call_args.args[0]
            self.assertIn("Current preferences (read-only).", profile_text)
            self.assertIn(own, profile_text)
            self.assertNotIn(other, profile_text)
            self.assertNotIn(before["a"]["profile_version"], profile_text)
            self.assertNotIn(before["b"]["profile_version"], profile_text)
            self.assertIsNone(m.reply_text.call_args.kwargs["reply_markup"])
            self.assertIsNone(m.reply_text.call_args.kwargs["parse_mode"])
        self.assertEqual(before, {candidate: store.get_profile(candidate) for candidate in ("a", "b")})
        u, m = update(actor=3)
        await h.open(u, Obj(args=["profile"]))
        self.assertIn("No authorized link", m.reply_text.call_args.args[0])
        u, m = update()
        await h.open(u, None)
        m.reply_text.assert_awaited_once()
        message = m.reply_text.call_args.args[0]
        self.assertIn("Source work mode: not specified", message)
        self.assertIn("Receipt only:", message)
        self.assertIn("Matched roles: product manager", message)
        self.assertIn("Source-listed skills: 1/2 match your profile", message)
        self.assertIn("In your profile: python", message)
        self.assertIn("Not listed in your profile: sql", message)
        kwargs = m.reply_text.call_args.kwargs
        self.assertIsNone(kwargs["parse_mode"])
        rows = kwargs["reply_markup"]
        other, other_message = update(actor=2)
        await h.open(other, None)
        self.assertIn("In your profile: sql", other_message.reply_text.call_args.args[0])
        self.assertNotIn("In your profile: python", other_message.reply_text.call_args.args[0])
        self.assertEqual(rows[3][0]["url"], "https://example.org/job")
        token = rows[1][1]["callback_data"]
        self.assertTrue(token.startswith("raf:wrong_skills:"))
        u, m = update(actor=2, callback=token)
        await h.callback(u, None)
        self.assertIn("stale", m.reply_text.call_args.args[0])
        u, m = update(callback=token)
        await h.callback(u, None)
        self.assertIn("Rating saved. This vacancy version may be hidden.", m.reply_text.call_args.args[0])
        review = m.reply_text.call_args.kwargs["reply_markup"][0][0]["callback_data"]
        self.assertEqual(review, DISMISSED_OPEN)
        u, m = update(callback=token)
        await h.callback(u, None)
        self.assertIn("stale", m.reply_text.call_args.args[0])
        with store.db() as db:
            self.assertEqual([tuple(r) for r in db.execute("SELECT user,rating,reason FROM ratings")],
                             [("a", 0, "wrong_skills")])
            self.assertEqual(db.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0], 0)
        self.assertEqual(len(store.recommendations("b")), 1)
        # The receipt shortcut is a fresh read, scoped to the pressing actor.
        u, m = update(actor=2, callback=review)
        await h.callback(u, None)
        self.assertIn("No negative ratings", m.reply_text.call_args.args[0])
        self.assertIsNone(m.reply_text.call_args.kwargs["reply_markup"])
        u, m = update(callback=review)
        await h.callback(u, None)
        self.assertIn("not a list of open vacancies", m.reply_text.call_args.args[0])
        with store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM ratings").fetchone()[0], 1)
        undo = m.reply_text.call_args.kwargs["reply_markup"][0][0]["callback_data"]
        u, m = update(actor=2, callback=undo)
        await h.callback(u, None)
        self.assertIn("stale", m.reply_text.call_args.args[0])
        u, m = update(callback=undo)
        await h.callback(u, None)
        self.assertIn("Rating removed", m.reply_text.call_args.args[0])
        u, m = update(callback=undo)
        await h.callback(u, None)
        self.assertIn("stale", m.reply_text.call_args.args[0])
        with store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM ratings").fetchone()[0], 0)

        # Settings are a separate, explicit, version-bound action.
        u, m = update()
        await h.open(u, Obj(args=["settings"]))
        self.assertIn("Current matching settings.", m.reply_text.call_args.args[0])
        buttons = {row[0]["text"]: row[0]["callback_data"]
                   for row in m.reply_text.call_args.kwargs["reply_markup"]}
        self.assertIn("Save: pause matching", buttons)
        self.assertNotIn(before["a"]["profile_version"], m.reply_text.call_args.args[0])
        token = buttons["Save: remote"]
        u, m = update(actor=2, callback=token)
        await h.callback(u, None)
        self.assertIn("button expired", m.reply_text.call_args.args[0])
        self.assertEqual(store.get_profile("b"), before["b"])
        self.assertEqual(store.get_profile("a"), before["a"])
        # A concurrent profile write must invalidate this old screen.
        store.save_profile("a", dict(before["a"]["profile"], mode="hybrid"))
        concurrent = store.get_profile("a")
        u, m = update(callback=token)
        await h.callback(u, None)
        self.assertIn("Settings changed", m.reply_text.call_args.args[0])
        self.assertEqual(store.get_profile("a"), concurrent)
        u, m = update()
        await h.open(u, Obj(args=["settings"]))
        buttons = {row[0]["text"]: row[0]["callback_data"]
                   for row in m.reply_text.call_args.kwargs["reply_markup"]}
        u, m = update(callback=buttons["Save: pause matching"])
        await h.callback(u, None)
        self.assertIn("Settings saved", m.reply_text.call_args.args[0])
        self.assertEqual(store.get_profile("a")["profile"],
                         dict(concurrent["profile"], paused=True))
        self.assertEqual(store.get_profile("b"), before["b"])
        u, m = update(callback=buttons["Save: remote"])
        await h.callback(u, None)
        self.assertIn("button expired", m.reply_text.call_args.args[0])
        self.assertEqual(store.get_profile("a")["profile"]["mode"], "hybrid")

    async def test_http_progress_private_read_only_and_revocation(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = Store(Path(tmp.name) / "db.sqlite", "synthetic")
        for actor in ("a", "b"):
            store.save_profile(actor, {"roles": ["product manager"]})
        store.ingest("demo", [{"id": "one", "title": "Product Manager",
                              "company": "Synthetic", "url": "https://example.org/job"}])
        store.refresh()
        rec = store.recommendations("a")[0]["recommendation_id"]
        store.feedback("a", {"recommendation_id": rec, "outcome": "applied",
                             "outcome_at": 1700000000})
        store.feedback("a", {"recommendation_id": rec, "outcome": "interview",
                             "outcome_at": 1700007200})
        before = {actor: store.status(actor)["outcomes"] for actor in ("a", "b")}
        server = ThreadingHTTPServer(("127.0.0.1", 0),
                                     handler(store, "z"*32, {"a": "a"*32, "b": "b"*32}, 300))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def stop():
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

        self.addCleanup(stop)
        origin = f"http://127.0.0.1:{server.server_port}"
        a, b = CandidateAPI(origin, "a"*32), CandidateAPI(origin, "b"*32)
        grants = {1: BindingGrant(1, "a"*64, a), 2: BindingGrant(2, "b"*64, b)}
        resolver = LinkedCandidateResolver(grants.get)
        bridge = AsyncFeedbackBridge(resolver, enabled=True)
        with patch.object(a, "request", wraps=a.request) as request_a, \
                patch.object(b, "request", wraps=b.request) as request_b:
            for lang, actor, count_label, expected in (
                    ("en", 1, "Applications (unique jobs): 1", "2.00 h"),
                    ("ru", 2, "Отклики (уникальные вакансии): 0", "нет знаменателя")):
                h = TelegramFeedbackHandlers(bridge, lang=lang, button=button, markup=list)
                u, m = update(actor=actor)
                await h.open(u, Obj(args=["progress"]))
                m.reply_text.assert_awaited_once()
                text = m.reply_text.call_args.args[0]
                self.assertIn(count_label, text)
                self.assertIn(expected, text)
                if actor == 2:
                    self.assertNotIn("2.00", text)
                self.assertNotIn(rec, text)
                self.assertNotIn("a"*32, text)
                self.assertNotIn("b"*32, text)
                self.assertLessEqual(len(text.encode("utf-16-le")) // 2, 4096)
                self.assertIsNone(m.reply_text.call_args.kwargs["parse_mode"])
                self.assertIsNone(m.reply_text.call_args.kwargs["reply_markup"])
            h = self.handlers(bridge)
            for identity in ({"chat_type": "group"}, {"chat_id": 2}, {"accessible": False}):
                u, m = update(**identity)
                await h.open(u, Obj(args=["progress"]))
                m.reply_text.assert_not_awaited()
            grants.pop(1)
            u, m = update()
            await h.open(u, Obj(args=["progress"]))
            self.assertIn("No authorized link", m.reply_text.call_args.args[0])
            u, m = update(actor=2, callback="raf:progress:open")
            await h.callback(u, None)
            self.assertIn("Invalid button", m.reply_text.call_args.args[0])
            u, m = update(actor=2)
            await self.handlers(AsyncFeedbackBridge(resolver)).open(u, Obj(args=["progress"]))
            self.assertIn("disabled", m.reply_text.call_args.args[0])
            request_a.assert_called_once_with("GET", "/status")
            request_b.assert_called_once_with("GET", "/status")
        self.assertEqual(before, {actor: store.status(actor)["outcomes"] for actor in ("a", "b")})

    async def test_http_history_private_read_only_and_revocation(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = Store(Path(tmp.name) / "db.sqlite", "synthetic")
        for actor in ("a", "b"):
            store.save_profile(actor, {"roles": ["product manager"]})
        store.ingest("demo", [{"id": "one", "title": "Product Manager",
                              "company": "Synthetic", "url": "https://example.org/job"}])
        store.refresh()
        rec = store.recommendations("a")[0]["recommendation_id"]
        store.feedback("a", {"recommendation_id": rec, "outcome": "interview",
                             "outcome_at": 1700000000})
        store.feedback("a", {"recommendation_id": rec, "outcome": "offer"})
        before = {actor: store.status(actor)["outcomes"] for actor in ("a", "b")}
        server = ThreadingHTTPServer(("127.0.0.1", 0),
                                     handler(store, "z"*32, {"a": "a"*32, "b": "b"*32}, 300))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def stop():
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

        self.addCleanup(stop)
        origin = f"http://127.0.0.1:{server.server_port}"
        a, b = CandidateAPI(origin, "a"*32), CandidateAPI(origin, "b"*32)
        grants = {1: BindingGrant(1, "a"*64, a), 2: BindingGrant(2, "b"*64, b)}
        bridge = AsyncFeedbackBridge(LinkedCandidateResolver(grants.get), enabled=True)
        with patch.object(a, "request", wraps=a.request) as request_a, \
                patch.object(b, "request", wraps=b.request) as request_b:
            h = self.handlers(bridge)
            u, m = update()
            await h.open(u, Obj(args=["history"]))
            text = m.reply_text.call_args.args[0]
            self.assertIn("interview: 2023-11-14T22:13:20Z", text)
            self.assertIn("offer: unknown", text)
            self.assertNotIn(rec, text)
            self.assertNotIn("https://example.org", text)
            self.assertEqual(m.reply_text.call_args.kwargs["reply_markup"][0][0]["text"], "1. Report stage")
            self.assertIsNone(m.reply_text.call_args.kwargs["parse_mode"])
            h_ru = TelegramFeedbackHandlers(bridge, lang="ru", button=button, markup=list)
            u, m = update(actor=2)
            await h_ru.open(u, Obj(args=["history"]))
            self.assertNotIn("2023-11-14", m.reply_text.call_args.args[0])
            self.assertIn("Нет отмеченных этапов", m.reply_text.call_args.args[0])
            for identity in ({"chat_type": "group"}, {"chat_id": 2}, {"accessible": False}):
                u, m = update(**identity)
                await h.open(u, Obj(args=["history"]))
                m.reply_text.assert_not_awaited()
            grants.pop(1)
            u, m = update()
            await h.open(u, Obj(args=["history"]))
            self.assertIn("No authorized link", m.reply_text.call_args.args[0])
            u, m = update(actor=2, callback="raf:history:open")
            await h.callback(u, None)
            self.assertIn("Invalid button", m.reply_text.call_args.args[0])
            request_a.assert_called_once_with("GET", "/recommendations/history?limit=10")
            request_b.assert_called_once_with("GET", "/recommendations/history?limit=10")
        self.assertEqual(before, {actor: store.status(actor)["outcomes"] for actor in ("a", "b")})

    async def test_history_bounded_and_invalid_payload(self):
        api = CandidateAPI("http://127.0.0.1:8765", "a"*32)
        resolver = LinkedCandidateResolver(lambda actor: BindingGrant(actor, "b"*64, api))
        bridge = AsyncFeedbackBridge(resolver, enabled=True)
        stages = ["applied", "reply", "interview", "offer", "rejected", "withdrawn"]
        items = [{"recommendation_id": f"{i:064x}", "title": "😀"*200,
                  "company": "😀"*200, "metadata_basis": "latest_source_record_not_historical",
                  "reported_outcomes": stages, "outcome_event_times": dict.fromkeys(stages, 1700000000)}
                 for i in range(10)]
        payload = {"kind": "historical_selections_not_current_vacancies", "history": items,
                   "next_cursor": items[-1]["recommendation_id"]}
        for lang, more, marker in (("en", "More historical records exist", "Not historical metadata"),
                                   ("ru", "Есть более ранние записи", "Метаданные не исторические")):
            h = TelegramFeedbackHandlers(bridge, lang=lang, button=button, markup=list)
            with patch.object(api, "request", return_value=payload) as request:
                u, m = update()
                await h.open(u, Obj(args=["history"]))
                text = m.reply_text.call_args.args[0]
                self.assertIn(more, text)
                self.assertIn(marker, text)
                self.assertLessEqual(len(text.encode("utf-16-le")) // 2, 4096)
                self.assertNotIn(items[-1]["recommendation_id"], text)
                request.assert_called_once_with("GET", "/recommendations/history?limit=10")
        h = self.handlers(bridge)
        malformed = dict(payload, history=[items[0], items[0]], next_cursor=None)
        with patch.object(api, "request", return_value=malformed):
            u, m = update()
            await h.open(u, Obj(args=["history"]))
            self.assertIn("temporarily unavailable", m.reply_text.call_args.args[0])
            self.assertNotIn("😀", m.reply_text.call_args.args[0])

    async def test_history_navigation_private_opaque_one_shot_and_expired_cursor(self):
        api = CandidateAPI("http://127.0.0.1:8765", "a"*32)
        other = CandidateAPI("http://127.0.0.1:8765", "b"*32)
        grants = {1: BindingGrant(1, "a"*64, api), 2: BindingGrant(2, "b"*64, other)}
        resolver = LinkedCandidateResolver(grants.get)
        bridge = AsyncFeedbackBridge(resolver, enabled=True)
        h = self.handlers(bridge)
        h_ru = TelegramFeedbackHandlers(bridge, lang="ru", button=button, markup=list)
        cursor = "c"*64
        def item(key, title):
            return {"recommendation_id": key, "title": title, "company": "Example",
                    "metadata_basis": "recommendation_snapshot", "reported_outcomes": []}
        first = {"kind": "historical_selections_not_current_vacancies",
                 "history": [item(cursor, "First synthetic selection")], "next_cursor": cursor}
        last = dict(first, history=[item("d"*64, "Earlier synthetic selection")], next_cursor=None)
        path = "/recommendations/history?limit=10"
        def response(method, url):
            self.assertEqual(method, "GET")
            return first if url == path else last
        with patch.object(api, "request", side_effect=response) as request, \
                patch.object(other, "request") as foreign:
            u, m = update()
            await h.open(u, Obj(args=["history"]))
            btn = m.reply_text.call_args.kwargs["reply_markup"][0][0]
            token = btn["callback_data"]
            self.assertEqual(btn["text"], "Earlier records")
            self.assertLessEqual(len(token.encode()), 64)
            self.assertNotIn(cursor, token)
            self.assertNotIn(cursor, m.reply_text.call_args.args[0])
            # Forged/cross-actor clicks must not reach either API.
            for actor, data in ((2, token), (1, "raf:history:next:" + "0"*24)):
                u, m = update(actor=actor, callback=data)
                await h.callback(u, None)
                self.assertIn("Reopen /agent_matches history", m.reply_text.call_args.args[0])
            foreign.assert_not_called()
            request.assert_called_once_with("GET", path)
            u, m = update(callback=token, chat_type="group")
            await h.callback(u, None)
            m.reply_text.assert_not_awaited()
            u, m = update(callback=token)
            await h.callback(u, None)
            u.callback_query.answer.assert_awaited_once()
            self.assertIn("Earlier synthetic selection", m.reply_text.call_args.args[0])
            self.assertNotIn("First synthetic selection", m.reply_text.call_args.args[0])
            self.assertEqual(m.reply_text.call_args.kwargs["reply_markup"][0][0]["text"], "1. Report stage")
            self.assertEqual(request.call_args.args, ("GET", path + "&after=" + cursor))
            u, m = update(callback=token)
            await h.callback(u, None)
            self.assertEqual(request.call_count, 2)
            self.assertIn("Reopen /agent_matches history", m.reply_text.call_args.args[0])
            # Fresh command supersedes old tokens; localized navigation is still available.
            u, m = update()
            await h_ru.open(u, Obj(args=["history"]))
            btn = m.reply_text.call_args.kwargs["reply_markup"][0][0]
            self.assertEqual(btn["text"], "Более ранние записи")
            old = btn["callback_data"]
            u, m = update()
            await h.open(u, Obj(args=["history"]))
            new = m.reply_text.call_args.kwargs["reply_markup"][0][0]["callback_data"]
            u, m = update(callback=old)
            await h.callback(u, None)
            self.assertEqual(request.call_count, 4)
            # Server-side cursor expires: do not retry or silently start over.
            request.side_effect = HTTPError(path, 404, "expired", {}, None)
            u, m = update(callback=new)
            await h.callback(u, None)
            self.assertIn("Reopen /agent_matches history", m.reply_text.call_args.args[0])
            self.assertEqual(request.call_count, 5)
            u, m = update(callback=new)
            await h.callback(u, None)
            self.assertEqual(request.call_count, 5)
            request.side_effect = response
            u, m = update()
            await h.open(u, Obj(args=["history"]))
            token = m.reply_text.call_args.kwargs["reply_markup"][0][0]["callback_data"]
            session = resolver(1).session
            with patch.object(session, "_clock", return_value=session._clock() + 601):
                u, m = update(callback=token)
                await h.callback(u, None)
                self.assertIn("Reopen /agent_matches history", m.reply_text.call_args.args[0])
            self.assertEqual(request.call_count, 6)
            grants.pop(1)
            u, m = update(callback=token)
            await h.callback(u, None)
            self.assertIn("No authorized link", m.reply_text.call_args.args[0])
            self.assertEqual(request.call_count, 6)

    async def test_history_new_stage_explicit_confirmation_unknown_date(self):
        api = CandidateAPI("http://127.0.0.1:8765", "a"*32)
        other = CandidateAPI("http://127.0.0.1:8765", "b"*32)
        grants = {1: BindingGrant(1, "a"*64, api), 2: BindingGrant(2, "b"*64, other)}
        resolver = LinkedCandidateResolver(grants.get)
        h = self.handlers(AsyncFeedbackBridge(resolver, enabled=True))
        rid = "c"*64
        payload = {"kind": "historical_selections_not_current_vacancies", "next_cursor": None,
                   "history": [{"recommendation_id": rid, "title": "Synthetic role",
                                "company": "Example", "metadata_basis": "recommendation_snapshot",
                                "reported_outcomes": ["applied"]}]}
        path = "/recommendations/history?limit=10"
        def response(method, url, data=None):
            if method == "GET":
                self.assertEqual(url, path)
                return payload
            self.assertEqual((method, url, data), ("POST", "/feedback/new-outcome",
                             {"recommendation_id": rid, "outcome": "interview"}))
            return {"accepted": True}
        async def click(token, actor=1, chat_type="private"):
            u, m = update(actor=actor, callback=token, chat_type=chat_type)
            await h.callback(u, None)
            return m
        def action(m, label):
            return next(b["callback_data"] for row in m.reply_text.call_args.kwargs["reply_markup"]
                        for b in row if b["text"] == label)
        async def preview():
            u, m = update()
            await h.open(u, Obj(args=["history"]))
            pick = action(m, "1. Report stage")
            self.assertNotIn(rid, pick)
            m = await click(pick)
            self.assertNotIn("applied", [b["text"] for row in m.reply_text.call_args.kwargs["reply_markup"]
                                         for b in row])
            m = await click(action(m, "interview"))
            self.assertIn("Synthetic role", m.reply_text.call_args.args[0])
            self.assertIn("Event date unknown", m.reply_text.call_args.args[0])
            self.assertNotIn(rid, m.reply_text.call_args.args[0])
            return action(m, "Confirm"), action(m, "Cancel")
        with patch.object(api, "request", side_effect=response) as request, patch.object(other, "request") as foreign:
            confirm, cancel = await preview()
            request.assert_called_once_with("GET", path)
            await click(confirm, actor=2)
            await click(confirm, chat_type="group")
            foreign.assert_not_called()
            request.assert_called_once_with("GET", path)
            m = await click(cancel)
            self.assertIn("Nothing was saved", m.reply_text.call_args.args[0])
            await click(confirm)
            self.assertEqual(request.call_count, 1)
            confirm, _ = await preview()
            m = await click(confirm)
            self.assertIn("stage saved", m.reply_text.call_args.args[0])
            self.assertEqual(request.call_count, 3)
            await click(confirm)
            self.assertEqual(request.call_count, 3)
            confirm, _ = await preview()
            request.side_effect = HTTPError(path, 409, "already reported", {}, None)
            m = await click(confirm)
            self.assertIn("Reopen /agent_matches history", m.reply_text.call_args.args[0])
            await click(confirm)
            self.assertEqual(request.call_count, 5)
            request.side_effect = response
            confirm, _ = await preview()
            session = resolver(1).session
            with patch.object(session, "_clock", return_value=session._clock() + 601):
                await click(confirm)
            self.assertEqual(request.call_count, 6)
            confirm, _ = await preview()
            grants.pop(1)
            await click(confirm)
            self.assertEqual(request.call_count, 7)

    async def test_http_history_new_stage_preserves_unknown_date_and_scope(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = Store(Path(tmp.name) / "db.sqlite", "synthetic")
        for actor in ("a", "b"):
            store.save_profile(actor, {"roles": ["product manager"]})
        store.ingest("demo", [{"id": "one", "title": "Product Manager",
                              "company": "Synthetic", "url": "https://example.org/job"}])
        store.refresh()
        server = ThreadingHTTPServer(("127.0.0.1", 0),
                                     handler(store, "z"*32, {"a": "a"*32, "b": "b"*32}, 300))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        def stop():
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)
        self.addCleanup(stop)
        api = CandidateAPI(f"http://127.0.0.1:{server.server_port}", "a"*32)
        resolver = LinkedCandidateResolver(lambda actor: BindingGrant(actor, "a"*64, api)
                                           if actor == 1 else None)
        h = TelegramFeedbackHandlers(AsyncFeedbackBridge(resolver, enabled=True),
                                     lang="ru", button=button, markup=list)
        u, m = update()
        await h.open(u, Obj(args=["history"]))
        for label in ("1. Отметить этап", "Интервью", "Подтвердить"):
            token = next(b["callback_data"] for row in m.reply_text.call_args.kwargs["reply_markup"]
                         for b in row if b["text"] == label)
            u, m = update(callback=token)
            await h.callback(u, None)
            if label != "Подтвердить":
                self.assertFalse(store.status("a")["outcomes"].get("interview"))
        self.assertIn("Этап сохранён", m.reply_text.call_args.args[0])
        self.assertEqual(store.status("a")["outcomes"].get("interview"), 1)
        self.assertFalse(store.status("b")["outcomes"].get("interview"))
        history = store.recommendation_history("a")["history"]
        self.assertIsNone(history[0]["outcome_event_times"]["interview"])

    async def test_history_explicit_date_bound_to_preview_and_candidate(self):
        api = CandidateAPI("http://127.0.0.1:8765", "a"*32)
        other = CandidateAPI("http://127.0.0.1:8765", "b"*32)
        grants = {1: BindingGrant(1, "a"*64, api), 2: BindingGrant(2, "b"*64, other)}
        resolver = LinkedCandidateResolver(grants.get)
        h = self.handlers(AsyncFeedbackBridge(resolver, enabled=True))
        rid = "c"*64
        payload = {"kind": "historical_selections_not_current_vacancies", "next_cursor": None,
                   "history": [{"recommendation_id": rid, "title": "Synthetic role",
                                "company": "Example", "metadata_basis": "recommendation_snapshot",
                                "reported_outcomes": []}]}
        path = "/recommendations/history?limit=10"

        def action(m, label):
            return next(b["callback_data"] for row in m.reply_text.call_args.kwargs["reply_markup"]
                        for b in row if b["text"] == label)

        async def click(token):
            u, m = update(callback=token)
            await h.callback(u, None)
            return m

        async def date(token, raw, actor=1, chat_type="private"):
            u, m = update(actor=actor, chat_type=chat_type)
            await h.open(u, Obj(args=["date", token, raw]))
            return m

        with patch.object(api, "request", side_effect=[payload, {"accepted": True}]) as request, \
                patch.object(other, "request") as foreign:
            u, m = update()
            await h.open(u, Obj(args=["history"]))
            m = await click(action(m, "1. Report stage"))
            m = await click(action(m, "interview"))
            old = action(m, "Confirm")
            self.assertIn("/agent_matches date " + old, m.reply_text.call_args.args[0])
            self.assertNotIn(rid, m.reply_text.call_args.args[0])
            raw = "2024-01-01T12:00+03:00"
            await date(old, raw, actor=2)
            await date(old, raw, chat_type="group")
            foreign.assert_not_called()
            for bad in ("2024-01-01T12:00+02:60", "2099-01-01T12:00Z", "2024-01-01"):
                invalid = await date(old, bad)
                self.assertIn("Invalid event time", invalid.reply_text.call_args.args[0])
            request.assert_called_once_with("GET", path)
            dated = await date(old, raw)
            self.assertIn("2024-01-01T09:00:00+00:00", dated.reply_text.call_args.args[0])
            fresh = action(dated, "Confirm")
            self.assertNotEqual(old, fresh)
            await click(old)
            await date(old, raw)
            request.assert_called_once_with("GET", path)
            result = await click(fresh)
            self.assertIn("stage and date saved", result.reply_text.call_args.args[0])
            self.assertEqual(request.call_args.args, ("POST", "/feedback/new-outcome",
                {"recommendation_id": rid, "outcome": "interview", "outcome_at": 1704099600}))
            await click(fresh)
            self.assertEqual(request.call_count, 2)

    async def test_history_date_correction_requires_changed_time_and_conditional_write(self):
        api = CandidateAPI("http://127.0.0.1:8765", "a"*32)
        resolver = LinkedCandidateResolver(lambda actor: BindingGrant(actor, "a"*64, api)
                                           if actor == 1 else None)
        h = self.handlers(AsyncFeedbackBridge(resolver, enabled=True))
        rid = "c"*64
        payload = {"kind": "historical_selections_not_current_vacancies", "next_cursor": None,
                   "history": [{"recommendation_id": rid, "title": "Synthetic role",
                                "company": "Example", "metadata_basis": "recommendation_snapshot",
                                "reported_outcomes": ["interview", "offer"],
                                "outcome_event_times": {"interview": 1704099600, "offer": None}}]}

        def action(m, label):
            return next(b["callback_data"] for row in m.reply_text.call_args.kwargs["reply_markup"]
                        for b in row if b["text"] == label)

        async def click(token, actor=1):
            u, m = update(callback=token, actor=actor)
            await h.callback(u, None)
            return m

        async def date(token, raw):
            u, m = update()
            await h.open(u, Obj(args=["date", token, raw]))
            return m

        async def preview(stage):
            u, m = update()
            await h.open(u, Obj(args=["history"]))
            m = await click(action(m, "1. Correct date"))
            m = await click(action(m, stage))
            msg = m.reply_text.call_args.args[0]
            self.assertIn("Previous time (UTC)", msg)
            self.assertNotIn(rid, msg)
            self.assertEqual(len(m.reply_text.call_args.kwargs["reply_markup"]), 1)
            return msg.split("/agent_matches date ")[1].split()[0]

        with patch.object(api, "request", side_effect=[
                payload, {"accepted": True}, payload,
                HTTPError("http://127.0.0.1", 409, "conflict", {}, None),
                payload]) as request:
            token = await preview("interview")
            same = await date(token, "2024-01-01T12:00+03:00")
            self.assertIn("Date unchanged", same.reply_text.call_args.args[0])
            self.assertEqual(request.call_count, 1)
            m = await date(token, "2024-01-02T12:00+03:00")
            self.assertIn("2024-01-02T09:00:00+00:00", m.reply_text.call_args.args[0])
            confirm = action(m, "Confirm")
            await click(token)
            await click(confirm, actor=2)
            self.assertEqual(request.call_count, 1)
            saved = await click(confirm)
            self.assertIn("date corrected", saved.reply_text.call_args.args[0])
            self.assertEqual(request.call_args.args, ("POST", "/feedback/outcome-date",
                {"recommendation_id": rid, "outcome": "interview", "outcome_at": 1704186000,
                 "expected_outcome_at": 1704099600}))
            await click(confirm)
            self.assertEqual(request.call_count, 2)
            token = await preview("offer")
            m = await date(token, "2024-01-02T12:00+03:00")
            confirm = action(m, "Confirm")
            conflict = await click(confirm)
            self.assertIn("Reopen /agent_matches history", conflict.reply_text.call_args.args[0])
            self.assertIsNone(request.call_args.args[2]["expected_outcome_at"])
            await click(confirm)
            self.assertEqual(request.call_count, 4)
            token = await preview("offer")
            await click(token)  # No date entered; command token alone cannot save.
            self.assertEqual(request.call_count, 5)

    async def test_http_history_date_correction_conflict_revert_and_unknown(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = Store(Path(tmp.name) / "db.sqlite", "synthetic")
        for actor in ("a", "b"):
            store.save_profile(actor, {"roles": ["product manager"]})
        store.ingest("demo", [{"id": "one", "title": "Product Manager",
                              "company": "Synthetic", "url": "https://example.org/job"}])
        store.refresh()
        server = ThreadingHTTPServer(("127.0.0.1", 0),
                                     handler(store, "z"*32, {"a": "a"*32, "b": "b"*32}, 300))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def stop():
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

        self.addCleanup(stop)
        base = f"http://127.0.0.1:{server.server_port}"
        api = CandidateAPI(base, "a"*32)
        device = CandidateAPI(base, "a"*32)
        foreign = CandidateAPI(base, "b"*32)
        resolver = LinkedCandidateResolver(lambda actor: BindingGrant(actor, "a"*64, api)
                                           if actor == 1 else None)
        h = self.handlers(AsyncFeedbackBridge(resolver, enabled=True))
        rid = store.recommendation_history("a")["history"][0]["recommendation_id"]
        original = 1704099600
        proposed = 1704186000
        concurrent = 1704272400
        device.request("POST", "/feedback/new-outcome",
                       {"recommendation_id": rid, "outcome": "interview", "outcome_at": original})
        device.request("POST", "/feedback/new-outcome",
                       {"recommendation_id": rid, "outcome": "offer"})

        def dates():
            return store.recommendation_history("a")["history"][0]["outcome_event_times"]

        def action(m, label):
            return next(b["callback_data"] for row in m.reply_text.call_args.kwargs["reply_markup"]
                        for b in row if b["text"] == label)

        async def click(token):
            u, m = update(callback=token)
            await h.callback(u, None)
            return m

        async def date(token, raw):
            u, m = update()
            await h.open(u, Obj(args=["date", token, raw]))
            return m

        def command_token(m):
            return m.reply_text.call_args.args[0].split("/agent_matches date ")[1].split()[0]

        async def preview(stage):
            u, m = update()
            await h.open(u, Obj(args=["history"]))
            m = await click(action(m, "1. Correct date"))
            return command_token(await click(action(m, stage)))

        token = await preview("interview")
        m = await date(token, "2024-01-02T12:00+03:00")
        obsolete = action(m, "Confirm")
        reverted = await date(obsolete, "2024-01-01T12:00+03:00")
        # Returning to the original date invalidates the previously visible save button.
        await click(obsolete)
        self.assertEqual(dates()["interview"], original)
        self.assertIn("Enter the corrected time", reverted.reply_text.call_args.args[0])
        self.assertEqual(len(reverted.reply_text.call_args.kwargs["reply_markup"]), 1)
        m = await date(command_token(reverted), "2024-01-02T12:00+03:00")
        confirm = action(m, "Confirm")
        self.assertEqual(dates()["interview"], original)
        # A different client changes the same candidate's date after preview.
        device.request("POST", "/feedback/outcome-date",
                       {"recommendation_id": rid, "outcome": "interview",
                        "expected_outcome_at": original, "outcome_at": concurrent})
        conflict = await click(confirm)
        self.assertIn("Reopen /agent_matches history", conflict.reply_text.call_args.args[0])
        await click(confirm)
        self.assertEqual(dates()["interview"], concurrent)
        self.assertIsNone(dates()["offer"])

        # ABA: a second device changes the date and restores it before the old
        # Telegram confirmation. Value-only CAS would accept that stale write.
        token = await preview("interview")
        m = await date(token, "2024-01-02T12:00+03:00")
        confirm = action(m, "Confirm")
        for before, after in ((concurrent, original), (original, concurrent)):
            device.request("POST", "/feedback/outcome-date",
                           {"recommendation_id": rid, "outcome": "interview",
                            "expected_outcome_at": before, "outcome_at": after})
        conflict = await click(confirm)
        self.assertIn("Reopen /agent_matches history", conflict.reply_text.call_args.args[0])
        self.assertEqual(dates()["interview"], concurrent)

        token = await preview("offer")
        m = await date(token, "2024-01-02T12:00+03:00")
        self.assertIsNone(dates()["offer"])
        confirm = action(m, "Confirm")
        saved = await click(confirm)
        self.assertIn("date corrected", saved.reply_text.call_args.args[0])
        await click(confirm)
        self.assertEqual(dates(), {"interview": concurrent, "offer": proposed})
        self.assertEqual(store.status("a")["outcomes"].get("offer"), 1)
        self.assertFalse(store.status("b")["outcomes"].get("offer"))
        with self.assertRaises(HTTPError) as error:
            foreign.request("POST", "/feedback/outcome-date",
                            {"recommendation_id": rid, "outcome": "offer",
                             "expected_outcome_at": proposed, "outcome_at": concurrent})
        self.assertEqual(error.exception.code, 404)
        error.exception.close()
        self.assertEqual(dates()["offer"], proposed)

        token = await preview("offer")
        m = await date(token, "unknown")
        clear = action(m, "Confirm")
        self.assertIn("Event date unknown", m.reply_text.call_args.args[0])
        self.assertEqual(dates()["offer"], proposed)
        # Reverting the proposal cancels the old clear confirmation.
        m = await date(clear, "2024-01-02T12:00+03:00")
        await click(clear)
        self.assertEqual(dates()["offer"], proposed)
        m = await date(command_token(m), "unknown")
        clear = action(m, "Confirm")
        saved = await click(clear)
        self.assertIn("date corrected", saved.reply_text.call_args.args[0])
        await click(clear)
        self.assertEqual(dates(), {"interview": concurrent, "offer": None})
        self.assertEqual(store.status("a")["outcomes"]["offer"], 1)
        self.assertFalse(store.status("b")["outcomes"].get("offer"))

    async def test_progress_invalid_payload_never_renders_partial_report(self):
        api = CandidateAPI("http://127.0.0.1:8765", "a"*32)
        resolver = LinkedCandidateResolver(lambda actor: BindingGrant(actor, "b"*64, api))
        h = self.handlers(AsyncFeedbackBridge(resolver, enabled=True))
        with patch.object(api, "request", return_value={"private": "SYNTHETIC SECRET"}) as request:
            u, m = update()
            await h.open(u, Obj(args=["progress"]))
            self.assertIn("temporarily unavailable", m.reply_text.call_args.args[0])
            self.assertNotIn("SYNTHETIC SECRET", m.reply_text.call_args.args[0])
            request.assert_called_once_with("GET", "/status")
        for lang in ("ru", "en"):
            message, _ = render_view(view(0), lang, button, list)
            self.assertIn("/agent_matches progress", message)
            message, _ = render_view(view(1), lang, button, list)
            self.assertIn("/agent_matches progress", message)

    async def test_http_terms_cancel_conflict_and_save(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = Store(Path(tmp.name) / "db.sqlite", "synthetic")
        for actor in ("a", "b"):
            store.save_profile(actor, {"roles": ["analyst"], "skills": ["python"]})
        server = ThreadingHTTPServer(("127.0.0.1", 0),
                                     handler(store, "z"*32, {"a": "a"*32, "b": "b"*32}, 300))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        def stop():
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)
        self.addCleanup(stop)
        origin = f"http://127.0.0.1:{server.server_port}"
        grants = {1: BindingGrant(1, "a"*64, CandidateAPI(origin, "a"*32)),
                  2: BindingGrant(2, "b"*64, CandidateAPI(origin, "b"*32))}
        h = self.handlers(AsyncFeedbackBridge(LinkedCandidateResolver(grants.get), enabled=True))
        before = {a: store.get_profile(a) for a in ("a", "b")}

        async def preview():
            u, m = update()
            await h.open(u, Obj(args=["skills", "SQL"]))
            self.assertIn("replace entire list", m.reply_text.call_args.args[0])
            return {row[0]["text"]: row[0]["callback_data"]
                    for row in m.reply_text.call_args.kwargs["reply_markup"]}

        async def press(token, actor=1):
            u, m = update(actor=actor, callback=token)
            await h.callback(u, None)
            return m.reply_text.call_args.args[0]

        buttons = await preview()
        self.assertIn("button expired", await press(buttons["Cancel"], actor=2))
        self.assertIn("Change cancelled", await press(buttons["Cancel"]))
        self.assertIn("button expired", await press(buttons["Save replacement"]))
        self.assertEqual(before, {a: store.get_profile(a) for a in ("a", "b")})
        buttons = await preview()
        store.save_profile("a", dict(before["a"]["profile"], mode="hybrid"))
        concurrent = store.get_profile("a")
        self.assertIn("Settings changed", await press(buttons["Save replacement"]))
        self.assertEqual(store.get_profile("a"), concurrent)
        buttons = await preview()
        self.assertIn("Settings saved", await press(buttons["Save replacement"]))
        saved = store.get_profile("a")
        self.assertEqual(saved["profile"], dict(concurrent["profile"], skills=["sql"]))
        self.assertNotEqual(saved["profile_version"], concurrent["profile_version"])
        self.assertIn("button expired", await press(buttons["Cancel"]))
        self.assertEqual(store.get_profile("a"), saved)
        self.assertEqual(store.get_profile("b"), before["b"])

    async def test_http_navigation_recovers_shrunk_page_and_invalidates_old_ratings(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = Store(Path(tmp.name) / "db.sqlite", "synthetic")
        for actor in ("a", "b"):
            store.save_profile(actor, {"roles": ["product manager"]})
        jobs = [{"id": f"job{i}", "title": "Product Manager", "company": f"Synthetic {i}",
                 "url": f"https://example.org/job{i}"} for i in range(6)]
        store.ingest("demo", jobs)
        store.refresh()
        server = ThreadingHTTPServer(("127.0.0.1", 0),
                                     handler(store, "z"*32, {"a": "a"*32, "b": "b"*32}, 300))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        def stop():
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)
        self.addCleanup(stop)
        origin = f"http://127.0.0.1:{server.server_port}"
        grants = {1: BindingGrant(1, "a"*64, CandidateAPI(origin, "a"*32)),
                  2: BindingGrant(2, "b"*64, CandidateAPI(origin, "b"*32))}
        h = self.handlers(AsyncFeedbackBridge(LinkedCandidateResolver(grants.get), enabled=True))
        u, m = update()
        await h.open(u, None)
        self.assertIn("Showing 1–5 of 6", m.reply_text.call_args.args[0])
        rows = m.reply_text.call_args.kwargs["reply_markup"]
        old_rating = rows[0][0]["callback_data"]
        next_page = rows[-1][0]["callback_data"]
        self.assertEqual(next_page, "raf:page:2")
        u, m = update(callback=next_page)
        await h.callback(u, None)
        self.assertIn("Showing 6–6 of 6", m.reply_text.call_args.args[0])
        page_two_rating = m.reply_text.call_args.kwargs["reply_markup"][0][0]["callback_data"]
        u, m = update(callback=old_rating)
        await h.callback(u, None)
        self.assertIn("stale", m.reply_text.call_args.args[0])
        # The source withdraws five vacancies while the candidate is browsing.
        store.ingest("demo", [dict(j, active=False) for j in jobs[1:]])
        store.refresh()
        u, m = update(callback=next_page)
        await h.callback(u, None)
        self.assertIn("The shortlist changed", m.reply_text.call_args.args[0])
        self.assertIn("Showing 1–1 of 1", m.reply_text.call_args.args[0])
        fresh_rating = m.reply_text.call_args.kwargs["reply_markup"][0][0]["callback_data"]
        for actor, token in ((1, page_two_rating), (2, fresh_rating)):
            u, m = update(actor=actor, callback=token)
            await h.callback(u, None)
            self.assertIn("stale", m.reply_text.call_args.args[0])
        with store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM ratings").fetchone()[0], 0)
        u, m = update(callback=fresh_rating)
        await h.callback(u, None)
        self.assertEqual(m.reply_text.call_args.args[0], "Rating saved.")
        with store.db() as db:
            self.assertEqual([tuple(row) for row in db.execute("SELECT user,rating FROM ratings")],
                             [("a", 1)])
            self.assertEqual(db.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0], 0)
        self.assertEqual(len(store.recommendations("b")), 1)
