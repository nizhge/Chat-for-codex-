"""Synthetic Telegram-shaped updates against the real satisfaction HTTP API."""
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace as Obj

from agent import Store, handler
from resumetto_binding import BindingGrant, LinkedCandidateResolver
from resumetto_bot_bridge import AsyncFeedbackBridge
from resumetto_telegram import TelegramFeedbackHandlers
from survey_client import CandidateAPI
from test_resumetto_telegram import button, update


class SurveyTelegramTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name) / "db.sqlite", "synthetic-release")
        for candidate in ("a", "b"):
            self.store.save_profile(candidate, {"roles": ["product manager"]})
        server = ThreadingHTTPServer(("127.0.0.1", 0),
            handler(self.store, "z"*32, {"a": "a"*32, "b": "b"*32}, 300))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        def stop():
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)
        self.addCleanup(stop)
        origin = f"http://127.0.0.1:{server.server_port}"
        self.grants = {1: BindingGrant(1, "a"*64, CandidateAPI(origin, "a"*32)),
                       2: BindingGrant(2, "b"*64, CandidateAPI(origin, "b"*32))}
        self.h = TelegramFeedbackHandlers(AsyncFeedbackBridge(
            LinkedCandidateResolver(self.grants.get), enabled=True),
            lang="en", button=button, markup=list)

    async def open(self, actor=1):
        u, m = update(actor=actor)
        await self.h.open(u, Obj(args=["survey"]))
        return self.read(m)

    @staticmethod
    def read(m):
        reply = m.reply_text.call_args
        rows = reply.kwargs["reply_markup"] or []
        return reply.args[0], {b["text"]: b["callback_data"] for row in rows for b in row}

    async def click(self, token, actor=1):
        u, m = update(actor=actor, callback=token)
        await self.h.callback(u, None)
        u.callback_query.answer.assert_awaited_once()
        return self.read(m)

    async def test_shortlist_entry_is_explicit_and_reauthorizes(self):
        # Empty results still offer a way to report dissatisfaction.
        u, m = update()
        await self.h.open(u, Obj(args=[]))
        _, entry = self.read(m)
        self.assertEqual(entry["Rate the product"], "raf:survey:open")
        self.assertFalse(self.store.satisfaction_preferences("a")["enabled"])
        text, consent = await self.click(entry["Rate the product"])
        self.assertIn("optional", text)
        self.assertFalse(self.store.satisfaction_preferences("a")["enabled"])
        text, _ = await self.click(consent["Allow"], actor=2)
        self.assertIn("stale", text)
        self.assertFalse(self.store.satisfaction_preferences("b")["enabled"])
        self.grants.pop(1)
        text, _ = await self.click(entry["Rate the product"])
        self.assertIn("No authorized link", text)
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM ratings").fetchone()[0], 0)
        self.assertFalse(self.store.satisfaction_preferences("a")["enabled"])

    async def test_repeat_survey_after_release_respects_cooldown_and_consent(self):
        _, consent = await self.open()
        _, rating = await self.click(consent["Allow"])
        text, off = await self.click(rating["4"])
        self.assertIn("rating saved", text)
        self.store.release = "synthetic-release-next"
        text, _ = await self.open()
        self.assertIn("No new question", text)
        # Age the synthetic reservation instead of sleeping seven days.
        with self.store.db() as db:
            db.execute("UPDATE satisfaction_prompts SET issued=0 WHERE user='a'")
        text, second = await self.open()
        self.assertIn("How satisfied", text)
        text, _ = await self.click(rating["4"])
        self.assertIn("stale", text)
        text, off = await self.click(second["5"])
        self.assertIn("rating saved", text)
        text, _ = await self.open()
        self.assertIn("No new question", text)
        # Another release must still honor a separately revoked survey preference.
        self.store.satisfaction_preferences("a", {"enabled": False})
        self.store.release = "synthetic-release-third"
        with self.store.db() as db:
            db.execute("UPDATE satisfaction_prompts SET issued=0 WHERE user='a'")
        text, consent = await self.open()
        self.assertIn("optional", text)
        self.assertIn("Not now", consent)
        with self.store.db() as db:
            self.assertEqual([tuple(row) for row in db.execute(
                "SELECT release,rating FROM satisfaction WHERE user='a' ORDER BY release")],
                [("synthetic-release", 4), ("synthetic-release-next", 5)])
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction_prompts").fetchone()[0], 2)

    async def test_stale_survey_links_to_survey_not_shortlist_without_replay(self):
        _, consent = await self.open()
        _, rating = await self.click(consent["Allow"])
        _, fresh = await self.open()
        for lang, expected in (("en", "This survey button is stale."),
                               ("ru", "Кнопка опроса устарела.")):
            self.h.lang = lang
            text, buttons = await self.click(rating["2"])
            self.assertIn(expected, text)
            self.assertIn("/agent_matches survey", text)
            self.assertEqual(buttons, {})
        self.h.lang = "en"
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction").fetchone()[0], 0)
        text, _ = await self.click(fresh["4"])
        self.assertIn("rating saved", text)
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction").fetchone()[0], 1)

    async def test_explicit_consent_rating_reason_and_isolation(self):
        _, consent = await self.open()
        self.assertFalse(self.store.satisfaction_preferences("a")["enabled"])
        text, _ = await self.click(consent["Allow"], actor=2)
        self.assertIn("stale", text)
        self.assertFalse(self.store.satisfaction_preferences("b")["enabled"])
        text, rating = await self.click(consent["Allow"])
        self.assertIn("How satisfied", text)
        self.assertTrue(self.store.satisfaction_preferences("a")["enabled"])
        _, fresh = await self.open()
        text, _ = await self.click(rating["2"])
        self.assertIn("stale", text)
        text, reason = await self.click(fresh["2"])
        self.assertIn("rating saved", text)
        text, _ = await self.click(fresh["5"])
        self.assertIn("stale", text)
        text, off = await self.click(reason["Missing feature"])
        self.assertIn("reason saved", text)
        text, _ = await self.click(off["Disable surveys"])
        self.assertIn("disabled", text)
        self.assertFalse(self.store.satisfaction_preferences("a")["enabled"])
        with self.store.db() as db:
            self.assertEqual([tuple(row) for row in db.execute(
                "SELECT user,area,rating FROM satisfaction")], [("a", "overall", 2)])
            self.assertEqual(db.execute("SELECT reason FROM satisfaction_reasons").fetchone()[0],
                             "missing_feature")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM ratings").fetchone()[0], 0)

    async def test_decline_revocation_and_cooldown(self):
        _, consent = await self.open()
        text, _ = await self.click(consent["Not now"])
        self.assertIn("not given", text)
        self.assertFalse(self.store.satisfaction_preferences("a")["enabled"])
        _, consent = await self.open()
        _, rating = await self.click(consent["Allow"])
        self.grants.pop(1)
        text, _ = await self.click(rating["5"])
        self.assertIn("No authorized link", text)
        self.store.satisfaction_preferences("b", {"enabled": True})
        _, rating_b = await self.open(2)
        text, _ = await self.click(rating_b["Skip"], actor=2)
        self.assertIn("dismissed", text)
        text, choices = await self.open(2)
        self.assertIn("No new question", text)
        self.assertIn("Disable surveys", choices)
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction").fetchone()[0], 0)

    async def test_lost_rating_and_reason_responses_recover_without_replay(self):
        api = self.grants[1].api
        request = api.request
        writes, receipts = [], []
        def flaky(method, path, data=None):
            if path == "/satisfaction":
                writes.append(dict(data))
                request(method, path, data)
                raise TimeoutError("synthetic lost answer response")
            if path == "/satisfaction/receipt":
                receipts.append(dict(data))
                if len(receipts) == 1:
                    raise TimeoutError("synthetic lost receipt response")
            return request(method, path, data)
        api.request = flaky
        _, consent = await self.open()
        _, rating = await self.click(consent["Allow"])
        text, check = await self.click(rating["2"])
        self.assertIn("unconfirmed", text)
        text, _ = await self.click(check["Check save"], actor=2)
        self.assertIn("stale", text)
        self.assertEqual(len(receipts), 0)
        _, reopened = await self.open()
        text, _ = await self.click(check["Check save"])
        self.assertIn("stale", text)
        text, retry = await self.click(reopened["Check save"])
        self.assertIn("unconfirmed", text)
        self.assertEqual(len(writes), 1)
        text, reason = await self.click(retry["Check save"])
        self.assertIn("rating saved", text)
        text, check = await self.click(reason["Missing feature"])
        self.assertIn("unconfirmed", text)
        text, _ = await self.click(check["Check save"])
        self.assertIn("reason saved", text)
        self.assertEqual(len(writes), 2)
        self.assertEqual(len(receipts), 3)
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction_reasons").fetchone()[0], 1)

    async def test_missing_receipt_stays_unknown_and_close_does_not_replay(self):
        api = self.grants[1].api
        request = api.request
        writes = []
        def lost(method, path, data=None):
            if path == "/satisfaction":
                writes.append(dict(data))
                raise TimeoutError("synthetic request not delivered")
            return request(method, path, data)
        api.request = lost
        _, consent = await self.open()
        _, rating = await self.click(consent["Allow"])
        _, check = await self.click(rating["5"])
        text, retry = await self.click(check["Check save"])
        self.assertIn("unconfirmed", text)
        text, _ = await self.click(retry["Close check"])
        self.assertIn("remains unconfirmed", text)
        self.assertEqual(len(writes), 1)
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction").fetchone()[0], 0)
