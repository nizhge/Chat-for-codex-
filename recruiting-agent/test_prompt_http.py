"""Synthetic HTTP integration tests for opt-in customer discovery."""
import http.client
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from agent import Store, handler, PROMPT_COOLDOWN


class PromptHTTPTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(Path(self.tmp.name) / "db.sqlite", "release-1")
        self.profile = {"roles": ["product manager"]}
        for user in ("a", "b"):
            self.store.save_profile(user, self.profile)
        self.tokens = {"a": "a" * 32, "b": "b" * 32}
        self.admin = "z" * 32
        self.server = ThreadingHTTPServer(("127.0.0.1", 0),
                                          handler(self.store, self.admin, self.tokens, 300))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_server)

    def stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)

    def request(self, method, path, data=None, user="a"):
        token = self.admin if user == "admin" else self.tokens.get(user)
        headers = {"Authorization": "Bearer " + token} if token else {}
        body = json.dumps(data) if data is not None else None
        with_connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port,
                                                      timeout=5)
        try:
            with_connection.request(method, path, body, headers)
            response = with_connection.getresponse()
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            return response.status, json.loads(response.read())
        finally:
            with_connection.close()

    def ask(self, context="recommendations_viewed", user="a"):
        return self.request("POST", "/satisfaction/prompt", {"context": context}, user)

    def enable(self, user="a", enabled=True):
        self.assertEqual(self.request("PUT", "/satisfaction/preferences",
                                      {"enabled": enabled}, user),
                         (200, {"enabled": enabled}))

    def test_consent_concurrency_retry_and_no_repeat(self):
        self.assertEqual(self.request("GET", "/satisfaction/preferences"),
                         (200, {"enabled": False}))
        self.assertEqual(self.ask(), (200, {"prompt": None}))
        self.enable()
        # Multiple simultaneous requests reserve at most one prompt.
        with ThreadPoolExecutor(max_workers=4) as pool:
            replies = list(pool.map(lambda _: self.ask(), range(4)))
        self.assertTrue(all(status == 200 for status, _ in replies))
        prompts = [body["prompt"] for _, body in replies if body["prompt"]]
        self.assertEqual(len(prompts), 1)
        self.assertEqual(prompts[0]["area"], "matching")
        self.assertEqual(prompts[0]["release"], "release-1")
        self.assertTrue(prompts[0]["skippable"])
        self.assertEqual(self.ask("product_used"), (200, {"prompt": None}))
        self.assertEqual(self.ask(user="b"), (200, {"prompt": None}))
        self.enable("b")
        self.assertIsNotNone(self.ask(user="b")[1]["prompt"])
        # Reservations alone must never count as survey answers.
        self.assertEqual(self.request("GET", "/admin/satisfaction", user="admin")[1]
                         ["areas"]["matching"], {"state": "insufficient_evidence"})

    def test_release_cooldown_skip_opt_out_and_deletion(self):
        self.enable()
        start = 1700000000
        with patch("agent.time.time", return_value=start):
            self.assertIsNotNone(self.ask()[1]["prompt"])
        newer = Store(Path(self.tmp.name) / "db.sqlite", "release-2")
        context = {"context": "recommendations_viewed"}
        with patch("agent.time.time", return_value=start + PROMPT_COOLDOWN - 1):
            self.assertIsNone(newer.satisfaction_prompt("a", context)["prompt"])
        with patch("agent.time.time", return_value=start + PROMPT_COOLDOWN):
            self.assertIsNone(self.ask()[1]["prompt"])  # skipped, same release and area
            self.assertIsNotNone(newer.satisfaction_prompt("a", context)["prompt"])
        self.enable(enabled=False)
        with patch("agent.time.time", return_value=start + 2 * PROMPT_COOLDOWN):
            self.assertIsNone(newer.satisfaction_prompt("a", {"context": "product_used"})["prompt"])
        self.enable()
        self.store.save_profile("a", dict(self.profile, paused=True))
        with patch("agent.time.time", return_value=start + 2 * PROMPT_COOLDOWN):
            self.assertEqual(self.ask("product_used"), (200, {"prompt": None}))
        self.store.save_profile("a", self.profile)
        # A voluntary answer works independently of the prompt and prevents re-asking.
        self.assertEqual(self.request("POST", "/satisfaction",
                                      {"release": "release-1", "area": "overall", "rating": 4})[0], 200)
        with patch("agent.time.time", return_value=start + 2 * PROMPT_COOLDOWN):
            self.assertEqual(self.ask("product_used"), (200, {"prompt": None}))
        self.enable("b")
        self.assertEqual(self.request("DELETE", "/profile"), (200, {"deleted": True}))
        self.assertEqual(self.ask(), (404, {"error": "Not found"}))
        self.store.save_profile("a", self.profile)
        self.assertEqual(self.request("GET", "/satisfaction/preferences"), (200, {"enabled": False}))
        with self.store.db() as db:
            for table in ("satisfaction", "satisfaction_prompts", "satisfaction_preferences"):
                self.assertEqual(db.execute("SELECT COUNT(*) FROM " + table + " WHERE user='a'").fetchone()[0], 0)
        self.assertEqual(self.request("GET", "/satisfaction/preferences", user="b"),
                         (200, {"enabled": True}))

    def test_http_authorization_and_strict_payloads(self):
        path = "/satisfaction/prompt"
        for user, status in [("invalid", 401), ("admin", 404)]:
            self.assertEqual(self.ask(user=user)[0], status)
        self.assertEqual(self.request("GET", "/admin/satisfaction")[0], 404)
        for data in ({"context": "product_used", "user": "b"}, {"context": []},
                     {"context": "raw text"}, {}):
            self.assertEqual(self.request("POST", path, data)[0], 400)
        self.assertEqual(self.request("PUT", "/satisfaction/preferences", {"enabled": 1})[0], 400)
        self.assertEqual(self.request("PUT", "/satisfaction/preferences",
                                      {"enabled": True, "user": "b"})[0], 400)
        self.assertEqual(self.request("GET", "/satisfaction/preferences", user="b"),
                         (200, {"enabled": False}))


if __name__ == "__main__":
    unittest.main()
