"""Synthetic HTTP integration tests for opt-in customer discovery."""
import http.client
import io
import json
import socket
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from agent import Store, handler, poll, PROMPT_COOLDOWN, PROMPT_RECOVERY_SECONDS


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

    def request(self, method, path, data=None, user="a", *, raw_body=None):
        token = self.admin if user == "admin" else self.tokens.get(user)
        headers = {"Authorization": "Bearer " + token} if token else {}
        body = raw_body if raw_body is not None else (json.dumps(data) if data is not None else None)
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


    def test_idle_connections_close_without_mutation_and_service_recovers(self):
        # Verify the production default; shorten only this server's timeout
        # to keep the actual loopback socket regression fast.
        handler_class = self.server.RequestHandlerClass
        self.assertEqual(handler_class.timeout, 10)
        prefix = (b"PUT /satisfaction/preferences HTTP/1.0\r\n"
                  b"Authorization: Bearer " + self.tokens["a"].encode() + b"\r\n"
                  b"Content-Length: 100\r\n")
        with patch.object(handler_class, "timeout", 0.25):
            for wire in (b"", prefix, prefix + b"\r\n" + b'{"enabled":true}'):
                with self.subTest(wire_length=len(wire)), socket.create_connection(
                        ("127.0.0.1", self.server.server_port), timeout=3) as client:
                    if wire:
                        client.sendall(wire)
                    # Keep the write side open; this is a stall, not EOF.
                    self.assertEqual(client.recv(1), b"")
                self.assertEqual(self.request("GET", "/satisfaction/preferences"),
                                 (200, {"enabled": False}))
            self.assertEqual(self.request("GET", "/satisfaction/preferences", user="b"),
                             (200, {"enabled": False}))
            self.enable()
            self.assertEqual(self.request("GET", "/satisfaction/preferences"),
                             (200, {"enabled": True}))
        reopened = Store(self.store.path, "release-1")
        self.assertEqual(reopened.satisfaction_preferences("a"), {"enabled": True})
        self.assertEqual(reopened.satisfaction_preferences("b"), {"enabled": False})

    def test_ambiguous_json_cannot_change_candidate_state(self):
        invalid = (400, {"error": "Invalid request"})
        path = "/satisfaction/preferences"
        for raw in ('{"enabled":false,"enabled":true}',
                    r'{"enabled":false,"\u0065nabled":true}',
                    '{"enabled":true,"enabled":true}'):
            with self.subTest(raw=raw):
                self.assertEqual(self.request("PUT", path, raw_body=raw), invalid)
                self.assertEqual(self.request("GET", path), (200, {"enabled": False}))
        self.enable()
        self.assertEqual(self.request("PUT", path, raw_body='{"enabled":true,"enabled":false}'),
                         invalid)
        self.assertEqual(self.request("GET", path), (200, {"enabled": True}))
        self.assertEqual(self.request("GET", path, user="b"), (200, {"enabled": False}))

        # Duplicate nested fields must be rejected even if the edit token is valid.
        status, snapshot = self.request("GET", "/profile")
        self.assertEqual(status, 200)
        other = self.request("GET", "/profile", user="b")
        edited = dict(snapshot["profile"], roles=["data analyst"])
        payload = {"profile": edited, "expected_profile_version": snapshot["profile_version"]}
        raw = json.dumps(payload).replace('"roles": ["data analyst"]',
                                         '"roles": ["product manager"], "roles": ["data analyst"]')
        self.assertNotEqual(raw, json.dumps(payload))
        self.assertEqual(self.request("PUT", "/profile/preferences", raw_body=raw), invalid)
        self.assertEqual(self.request("GET", "/profile"), (200, snapshot))
        self.assertEqual(self.request("GET", "/profile", user="b"), other)
        self.assertEqual(self.request("PUT", "/profile/preferences", payload)[0], 200)
        self.assertEqual(self.request("GET", "/profile")[1]["profile"], edited)
        self.assertEqual(Store(self.store.path, "release-1").get_profile("a")["profile"], edited)

    def test_ambiguous_json_job_batch_is_atomic(self):
        job = {"id": "one", "title": "Product Manager", "company": "Synthetic",
               "url": "https://example.org/one"}
        second = dict(job, id="two")
        payload = {"source": "demo", "jobs": [job, second]}
        raw = json.dumps(payload).replace('"id": "two"', '"id": "three", "id": "two"')
        self.assertNotEqual(raw, json.dumps(payload))
        self.assertEqual(self.request("POST", "/jobs", user="admin", raw_body=raw),
                         (400, {"error": "Invalid request"}))
        with self.store.db(readonly=True) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0], 0)
        # Repeated key names in different objects remain valid.
        self.assertEqual(self.request("POST", "/jobs", payload, "admin"), (200, {"ingested": 2}))
        with Store(self.store.path, "release-1").db(readonly=True) as db:
            self.assertEqual({row[0] for row in db.execute("SELECT id FROM jobs")},
                             {"demo:one", "demo:two"})

    def test_json_depth_limit_and_recovery(self):
        invalid = (400, {"error": "Invalid request"})
        path = "/satisfaction/preferences"
        for depth in (32, 1500):
            raw = '{"enabled":' + '[' * depth + 'true' + ']' * depth + '}'
            self.assertEqual(self.request("PUT", path, raw_body=raw), invalid)
            self.assertEqual(self.request("GET", path), (200, {"enabled": False}))
        self.enable()

        job = {"id": "one", "title": "Product Manager", "company": "Synthetic",
               "url": "https://example.org/one"}
        # Root object, jobs array, job object, then 29 nested arrays: depth 32.
        def nested(item, depth):
            return json.dumps(item)[:-1] + ',"extra":' + '[' * depth + '0' + ']' * depth + '}'

        def batch(items):
            return '{"source":"demo","jobs":[' + ','.join(items) + ']}'

        self.assertEqual(self.request("POST", "/jobs", user="admin",
                                      raw_body=batch([nested(job, 29)])),
                         (200, {"ingested": 1}))
        for depth in (30, 1500):
            raw = batch([json.dumps(dict(job, id="unexpected")), nested(dict(job, id="two"), depth)])
            self.assertEqual(self.request("POST", "/jobs", user="admin", raw_body=raw), invalid)
            with Store(self.store.path, "release-1").db(readonly=True) as db:
                self.assertEqual({row[0] for row in db.execute("SELECT id FROM jobs")}, {"demo:one"})
        # Brackets inside strings do not contribute to container depth.
        self.assertEqual(self.request("POST", "/jobs", {"source": "demo",
                         "jobs": [dict(job, id="two", extra="[" * 1500)]}, "admin"),
                         (200, {"ingested": 1}))

    def test_http_body_framing_rejects_ambiguous_and_incomplete_writes(self):
        path = "/satisfaction/preferences"
        payload = b'{"enabled":true}'
        length = str(len(payload))
        cl = "Content-Length: " + length

        def raw_request(headers, body):
            wire = ("PUT " + path + " HTTP/1.0\r\n"
                    "Authorization: Bearer " + self.tokens["a"] + "\r\n"
                    + headers + "\r\n\r\n").encode("ascii") + body
            with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=5) as sock:
                sock.sendall(wire)
                # A syntactically valid prefix is not a complete framed body.
                sock.shutdown(socket.SHUT_WR)
                response = http.client.HTTPResponse(sock)
                try:
                    response.begin()
                    return response.status, json.loads(response.read())
                finally:
                    response.close()

        invalid = (400, {"error": "Invalid request"})
        for headers, body in (
            ("X-Test: missing-length", payload),
            (cl + "\r\n" + cl, payload),
            (cl + "\r\nContent-Length: 0", payload),
            (cl + ", " + length, payload),
            ("Content-Length: +" + length, payload),
            (cl + "\r\nTransfer-Encoding: chunked", payload),
            (cl + "\r\nTransfer-Encoding:", payload),
            ("Content-Length: " + str(len(payload) + 5), payload),
            (cl, payload[:-1]),
        ):
            with self.subTest(headers=headers, body=body):
                self.assertEqual(raw_request(headers, body), invalid)
                self.assertEqual(self.request("GET", path), (200, {"enabled": False}))
        self.assertEqual(raw_request(cl + " \t", payload), (200, {"enabled": True}))
        self.assertEqual(self.request("GET", path, user="b"), (200, {"enabled": False}))
        self.assertEqual(Store(self.store.path, "release-1").satisfaction_preferences("a"),
                         {"enabled": True})
        self.enable(enabled=False)

    def test_health_rejects_future_cycle_after_clock_rollback_and_recovers(self):
        path = "/health"
        start = 1700000000
        unhealthy = (503, {"healthy": False})
        healthy = (200, {"healthy": True})
        self.assertEqual(self.request("GET", path, user="missing"), unhealthy)
        with patch("agent.time.time", return_value=start):
            self.store.refresh()
        for now, expected in ((start - 1, unhealthy), (start, healthy),
                              (start + 1019, healthy), (start + 1020, unhealthy)):
            with self.subTest(now=now), patch("agent.time.time", return_value=now):
                self.assertEqual(self.request("GET", path, user="missing"), expected)
        # The persisted state must not report readiness for invalid numeric
        # timestamps either. No real user data is involved.
        for value, now in (("0", 1), ("inf", start)):
            with self.store.db() as db:
                db.execute("UPDATE state SET value=? WHERE key='last_cycle'", (value,))
            with self.subTest(value=value), patch("agent.time.time", return_value=now):
                self.assertEqual(self.request("GET", path, user="missing"), unhealthy)
        # A newly committed cycle at the corrected clock restores readiness.
        with patch("agent.time.time", return_value=start - 1):
            self.store.refresh()
            self.assertEqual(self.request("GET", path, user="missing"), healthy)
        self.assertEqual(Store(self.store.path, "release-1").health()["last_cycle"], start - 1)

    def test_future_freshness_after_clock_rollback_is_not_current(self):
        start = 1700000000
        raw = {"title": "Product Manager", "company": "Synthetic",
               "url": "https://example.org/job"}
        with patch("agent.time.time", return_value=start - 60):
            self.store.ingest("demo", [dict(raw, id="past-receipt"),
                                       dict(raw, id="past-source", source_observed_at=start - 60)])
        with patch("agent.time.time", return_value=start):
            self.store.ingest("demo", [dict(raw, id="future-receipt"),
                                       dict(raw, id="future-source", source_observed_at=start)])
            self.store.refresh()
            status, original = self.request("GET", "/recommendations")
            self.assertEqual(status, 200)
            by_job = {r["job"]["id"]: r for r in original["recommendations"]}
            self.assertEqual(len(by_job), 4)

        valid = {"demo:past-receipt", "demo:past-source"}
        reopened = Store(self.store.path, "release-1")
        with patch("agent.time.time", return_value=start - 1):
            # Read-time eligibility must hold before the next matching cycle.
            status, view = self.request("GET", "/recommendations")
            self.assertEqual(status, 200)
            self.assertEqual({r["job"]["id"] for r in view["recommendations"]}, valid)
            for key in ("demo:future-receipt", "demo:future-source"):
                rec = by_job[key]
                body = {"recommendation_id": rec["recommendation_id"], "rating": 1,
                        "expected_rating_version": rec["rating_version"]}
                self.assertEqual(self.request("POST", "/feedback/current-rating", body)[0], 409)
            reopened.refresh()
            # Inspect persisted selection, not just the read-time filter.
            with reopened.db(readonly=True) as db:
                selected = {r[0] for r in db.execute(
                    "SELECT r.job FROM shortlist s JOIN recommendations r ON r.id=s.rec "
                    "WHERE s.user='a'")}
                self.assertEqual(selected, valid)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM ratings").fetchone()[0], 0)

        # Catching up to the timestamp restores eligibility on refresh without
        # mutating source records or historical recommendation identities.
        with patch("agent.time.time", return_value=start):
            reopened.refresh()
            status, recovered = self.request("GET", "/recommendations")
            self.assertEqual(status, 200)
            self.assertEqual(
                {r["job"]["id"]: r["recommendation_id"] for r in recovered["recommendations"]},
                {key: r["recommendation_id"] for key, r in by_job.items()})

    def test_private_release_comparison_pairs_only_later_same_area_ratings(self):
        # Synthetic cohorts: 10 matched, two unmatched and one reversed-time pair.
        for i in range(13):
            self.store.save_profile(f"fixture{i}", self.profile)
        with patch("agent.time.time", return_value=1000):
            for i in range(11):
                self.store.satisfaction(f"fixture{i}", {"release": "release-1",
                                                        "area": "overall", "rating": 2})
            self.store.satisfaction("fixture0", {"release": "release-1",
                                                  "area": "matching", "rating": 1})
        self.store.release = "release-2"
        with patch("agent.time.time", return_value=2000):
            for i in range(10):
                self.store.satisfaction(f"fixture{i}", {"release": "release-2",
                                                        "area": "overall", "rating": 4 if i < 6 else 1})
            self.store.satisfaction("fixture11", {"release": "release-2",
                                                   "area": "overall", "rating": 5})
            self.store.satisfaction("fixture0", {"release": "release-2",
                                                  "area": "matching", "rating": 5})
        with patch("agent.time.time", return_value=500):
            self.store.satisfaction("fixture10", {"release": "release-2",
                                                   "area": "overall", "rating": 5})
        path = "/admin/satisfaction-comparison"
        body = {"baseline_release": "release-1"}
        status, report = self.request("POST", path, body, "admin")
        self.assertEqual(status, 200)
        self.assertFalse(report["causal_effect_established"])
        self.assertEqual(report["areas"]["overall"], {
            "state": "descriptive_only", "paired_respondents": 10,
            "mean_rating_change": 0.8, "positive_share_change": 0.6})
        self.assertEqual(report["areas"]["matching"], {"state": "insufficient_evidence"})
        self.assertNotIn("fixture", json.dumps(report))
        self.assertEqual(self.request("POST", path, body, "a")[0], 404)
        self.assertEqual(self.request("POST", path, body, "unknown")[0], 401)
        for invalid in ({"baseline_release": "release-2"}, {"baseline_release": []},
                        {"baseline_release": "release-1", "user": "fixture0"}, {}):
            self.assertEqual(self.request("POST", path, invalid, "admin")[0], 400)
        self.assertEqual(self.request("POST", path, body, "admin"), (200, report))
        self.store.delete_profile("fixture0")
        status, report = self.request("POST", path, body, "admin")
        self.assertEqual(status, 200)
        self.assertEqual(report["areas"]["overall"], {"state": "insufficient_evidence"})

    def test_matching_readiness_lifecycle_and_isolation(self):
        def view(user="a"):
            status, payload = self.request("GET", "/recommendations", user=user)
            self.assertEqual(status, 200)
            return payload["matching_state"], len(payload["recommendations"])

        self.assertEqual(view(), ("awaiting_refresh", 0))
        self.store.save_profile("b", {"roles": ["unrelated role"]})
        self.store.ingest("demo", [{"id": "one", "title": "Product Manager", "company": "Synthetic",
                                    "url": "https://example.org/job"}])
        self.store.refresh()
        self.assertEqual(view(), ("ready", 1))
        self.assertEqual(view("b"), ("no_current_matches", 0))
        first = self.store.get_profile("a")
        self.store.edit_profile("a", {"profile": dict(first["profile"], paused=True),
                                     "expected_profile_version": first["profile_version"]})
        self.assertEqual(view(), ("paused", 0))
        self.store.refresh()
        self.assertEqual(view(), ("paused", 0))
        self.store.save_profile("a", first["profile"])
        self.assertEqual(view(), ("awaiting_refresh", 0))
        self.assertEqual(view("b"), ("no_current_matches", 0))
        self.store.refresh()
        self.assertEqual(view(), ("ready", 1))
        self.store.ingest("demo", [{"id": "one", "title": "Product Manager", "company": "Synthetic",
                                    "url": "https://example.org/job", "active": False}])
        self.assertEqual(view(), ("no_current_matches", 0))
        reopened = Store(self.store.path, "release-1")
        self.assertEqual(reopened.recommendation_view("a")["matching_state"], "no_current_matches")
        reopened.delete_profile("a")
        self.assertEqual(view(), ("profile_required", 0))
        with reopened.db(readonly=True) as db:
            self.assertIsNone(db.execute("SELECT token FROM matching_refresh_versions WHERE user='a'").fetchone())
        reopened.save_profile("a", first["profile"])
        self.assertEqual(view(), ("awaiting_refresh", 0))
        self.assertEqual(view("b"), ("no_current_matches", 0))

    def test_matching_cycle_evidence_tracks_feed_results_and_current_profile(self):
        start = 1800000000
        feeds = {"synthetic-source-a": "https://example.org/a",
                 "synthetic-source-b": "https://example.org/b"}
        def view(user="a"):
            status, payload = self.request("GET", "/recommendations", user=user)
            self.assertEqual(status, 200)
            self.assertNotIn("synthetic-source", json.dumps(payload))
            return payload["matching_cycle"]
        self.assertIsNone(view())
        with patch("agent.time.time", return_value=start):
            self.store.refresh()
            self.assertEqual(view(), {"evaluated_at": start, "freshness": "recent", "feed_status": "unknown"})
            with patch("agent.build_opener") as opener:
                response = opener.return_value.open.return_value.__enter__.return_value
                response.length = None
                response.read.side_effect = [b"[]", OSError("synthetic-secret")]
                poll(self.store, feeds)
            partial = {"evaluated_at": start, "freshness": "recent", "feed_status": "partial_failure"}
            self.assertEqual(view(), partial)
            self.assertEqual(view("b"), partial)
            self.assertNotIn("synthetic-secret", json.dumps(self.request("GET", "/recommendations")[1]))
            self.assertEqual(Store(self.store.path, "release-1").recommendation_view("a")["matching_cycle"], partial)
        with patch("agent.time.time", return_value=start + 1020):
            self.assertEqual(view()["freshness"], "stale")
            self.store.save_profile("a", {"roles": ["different role"]})
            self.assertIsNone(view())
            self.assertEqual(view("b")["freshness"], "stale")
            with patch("agent.build_opener") as opener:
                opener.return_value.open.side_effect = OSError("synthetic failure")
                poll(self.store, feeds)
            self.assertEqual(view()["feed_status"], "all_failed")
            with patch("agent.build_opener") as opener:
                response = opener.return_value.open.return_value.__enter__.return_value
                response.length = None
                response.read.return_value = b"[]"
                poll(self.store, feeds)
            self.assertEqual(view()["feed_status"], "all_requests_succeeded")
            poll(self.store, {})
            self.assertEqual(view()["feed_status"], "no_configured_feeds")
            self.store.save_profile("a", {"roles": ["different role"], "paused": True})
            self.assertIsNone(view())
        with patch("agent.time.time", return_value=start):
            self.assertIsNone(view("b"))

    def test_ambiguous_feed_preserves_cached_jobs_and_other_source_progress(self):
        from agent import FRESH_SECONDS
        start = 1800000000
        feeds = {"bad": "https://example.org/a", "good": "https://example.org/b"}
        raw = {"id": "one", "title": "Product Manager", "company": "Synthetic",
               "url": "https://example.org/job"}

        def run_poll(now, bad, good):
            with patch("agent.time.time", return_value=now), patch("agent.build_opener") as opener:
                response = opener.return_value.open.return_value.__enter__.return_value
                response.length = None
                response.read.side_effect = [bad, good]
                poll(self.store, feeds)
                reopened = Store(self.store.path, "release-1")
                status, view = self.request("GET", "/recommendations")
                self.assertEqual(status, 200)
                self.assertEqual(view, reopened.recommendation_view("a"))
                return view, reopened.health()["feeds"]

        valid = json.dumps([raw]).encode()
        first, _ = run_poll(start, valid, b"[]")
        original = first["recommendations"][0]
        self.assertEqual(original["job"]["id"], "bad:one")
        # A valid first record must not commit if a later object is ambiguous.
        prefix = json.dumps(dict(raw, id="unexpected"))
        for i, duplicate in enumerate(('"active":true,"active":false',
                                       r'"active":true,"\u0061ctive":false',
                                       '"id":"one","id":"different"',
                                       '"extra":{"x":1,"x":2}')):
            with self.subTest(duplicate=duplicate):
                malformed = ("[" + prefix + "," + json.dumps(raw)[:-1] + "," + duplicate + "}]").encode()
                # Valid JSON syntax under the legacy permissive parser.
                self.assertEqual(len(json.loads(malformed)), 2)
                view, results = run_poll(start + i + 1, malformed, valid)
                self.assertEqual(results["bad"], {"error": "ValueError"})
                self.assertEqual(results["good"]["ingested"], 1)
                self.assertEqual(view["matching_cycle"]["feed_status"], "partial_failure")
                items = {r["job"]["id"]: r for r in view["recommendations"]}
                self.assertEqual(set(items), {"bad:one", "good:one"})
                self.assertEqual(items["bad:one"], original)
        for i, depth in enumerate((31, 1500)):
            malformed = ("[" + prefix + "," + json.dumps(raw)[:-1] + ',"extra":' +
                         "[" * depth + "0" + "]" * depth + "}]").encode()
            view, results = run_poll(start + 5 + i, malformed, valid)
            self.assertEqual(results["bad"], {"error": "ValueError"})
            self.assertEqual(results["good"]["ingested"], 1)
            self.assertEqual(view["matching_cycle"]["feed_status"], "partial_failure")
            items = {r["job"]["id"]: r for r in view["recommendations"]}
            self.assertEqual(set(items), {"bad:one", "good:one"})
            self.assertEqual(items["bad:one"], original)
        # Failures cannot extend the old receipt's lifetime; a healthy source
        # still produces recommendations after the unavailable one expires.
        expired, _ = run_poll(start + FRESH_SECONDS + 1, malformed, valid)
        self.assertEqual([r["job"]["id"] for r in expired["recommendations"]], ["good:one"])
        recovered, results = run_poll(start + FRESH_SECONDS + 2, valid, valid)
        self.assertEqual(recovered["matching_cycle"]["feed_status"], "all_requests_succeeded")
        self.assertEqual(results["bad"]["ingested"], 1)
        items = {r["job"]["id"]: r for r in recovered["recommendations"]}
        self.assertEqual(items["bad:one"]["recommendation_id"], original["recommendation_id"])

    def test_truncated_feed_response_cannot_apply_valid_json_prefix(self):
        from agent import FRESH_SECONDS

        class WireSocket:
            def __init__(self, wire):
                self.wire = wire

            def makefile(self, *args, **kwargs):
                return io.BytesIO(self.wire)

        def response(rows, extra=0, *, length=True):
            body = json.dumps(rows).encode()
            headers = (f"Content-Length: {len(body) + extra}\r\n".encode()
                       if length else b"Connection: close\r\n")
            stream = http.client.HTTPResponse(
                WireSocket(b"HTTP/1.1 200 OK\r\n" + headers + b"\r\n" + body))
            stream.begin()
            return stream

        start = 1800000000
        feeds = {"bad": "https://example.org/a", "good": "https://example.org/b"}
        job = {"id": "one", "title": "Product Manager", "company": "Synthetic",
               "url": "https://example.org/job"}

        def run(now, bad, good):
            with patch("agent.time.time", return_value=now), patch("agent.build_opener") as opener:
                opener.return_value.open.side_effect = [bad, good]
                poll(self.store, feeds)
                reopened = Store(self.store.path, "release-1")
                view = reopened.recommendation_view("a")
                self.assertEqual(view, self.request("GET", "/recommendations")[1])
                return view, reopened.health()["feeds"]

        initial, _ = run(start, response([job]), response([]))
        original = initial["recommendations"][0]
        self.assertEqual(original["job"]["id"], "bad:one")

        # Complete JSON syntax is insufficient when the transport says more
        # bytes were expected. A closure or a new job must not be applied.
        prefix = [dict(job, active=False), dict(job, id="unexpected")]
        view, results = run(start + 1, response(prefix, extra=20), response([job], length=False))
        self.assertEqual(results["bad"], {"error": "ValueError"})
        self.assertEqual(results["good"]["ingested"], 1)
        self.assertEqual(view["matching_cycle"]["feed_status"], "partial_failure")
        items = {r["job"]["id"]: r for r in view["recommendations"]}
        self.assertEqual(set(items), {"bad:one", "good:one"})
        self.assertEqual(items["bad:one"], original)
        with self.store.db(readonly=True) as db:
            self.assertIsNone(db.execute("SELECT id FROM jobs WHERE id='bad:unexpected'").fetchone())

        expired, _ = run(start + FRESH_SECONDS + 1, response([job], extra=10), response([job]))
        self.assertEqual([r["job"]["id"] for r in expired["recommendations"]], ["good:one"])
        recovered, results = run(start + FRESH_SECONDS + 2, response([job]), response([job]))
        self.assertEqual(results["bad"]["ingested"], 1)
        self.assertEqual(recovered["matching_cycle"]["feed_status"], "all_requests_succeeded")
        self.assertEqual({r["job"]["id"] for r in recovered["recommendations"]}, {"bad:one", "good:one"})

    def test_failed_matching_cycle_does_not_replace_committed_feed_evidence(self):
        import sqlite3
        start = 1800000000
        with patch("agent.time.time", return_value=start):
            self.store.refresh()
        with self.store.db() as db:
            db.execute("CREATE TRIGGER abort_matching BEFORE INSERT ON matching_refresh_versions "
                       "WHEN NEW.user='b' BEGIN SELECT RAISE(ABORT,'synthetic failure'); END")
        with patch("agent.time.time", return_value=start + 10), patch("agent.build_opener") as opener:
            opener.return_value.open.side_effect = OSError("synthetic failure")
            with self.assertRaises(sqlite3.IntegrityError):
                poll(self.store, {"demo": "https://example.org/feed"})
            self.assertEqual(self.store.health()["feeds"], {"demo": {"error": "OSError"}})
            for user in ("a", "b"):
                attempt = Store(self.store.path, "release-1").recommendation_view(user)["automatic_matching_attempt"]
                self.assertEqual(attempt, {"started_at": start + 10, "state": "failed"})
                self.assertEqual(self.store.recommendation_view(user)["matching_cycle"],
                                 {"evaluated_at": start, "freshness": "recent", "feed_status": "unknown"})
            with self.store.db() as db:
                db.execute("DROP TRIGGER abort_matching")
                db.execute("DELETE FROM state WHERE key='matching_cycle_evidence'")
            self.assertIsNone(self.store.recommendation_view("a")["matching_cycle"])

    def test_superseded_poll_cannot_overwrite_newer_feed_or_shortlist(self):
        # Deterministic overlap: the older worker receives its response only
        # after a restarted worker has committed a newer automatic cycle.
        raw = {"id": "one", "title": "Product Manager", "company": "Synthetic",
               "url": "https://example.org/job"}
        feeds = {"demo": "https://example.org/feed"}
        for delayed_error in (False, True):
            with self.subTest(delayed_error=delayed_error):
                newer = Store(self.store.path, "release-1")
                evidence = {}

                def delayed_response(*args):
                    with patch("agent.build_opener") as fresh:
                        response = fresh.return_value.open.return_value.__enter__.return_value
                        response.length = None
                        response.read.return_value = (
                            json.dumps([raw]).encode())
                        poll(newer, feeds)
                    evidence["health"] = newer.health()
                    evidence["views"] = [newer.recommendation_view(u) for u in ("a", "b")]
                    if delayed_error:
                        raise OSError("synthetic delayed failure")
                    return json.dumps([dict(raw, active=False),
                                       dict(raw, id="stale-only")]).encode()

                with patch("agent.build_opener") as old:
                    response = old.return_value.open.return_value.__enter__.return_value
                    response.length = None
                    response.read.side_effect = delayed_response
                    with self.assertRaisesRegex(RuntimeError, "superseded"):
                        poll(self.store, feeds)
                reopened = Store(self.store.path, "release-1")
                self.assertEqual(reopened.health(), evidence["health"])
                self.assertEqual([reopened.recommendation_view(u) for u in ("a", "b")],
                                 evidence["views"])
                for view in evidence["views"]:
                    self.assertEqual(view["automatic_matching_attempt"]["state"], "completed")
                    self.assertEqual([r["job"]["id"] for r in view["recommendations"]], ["demo:one"])
                with reopened.db(readonly=True) as db:
                    self.assertEqual([r[0] for r in db.execute("SELECT id FROM jobs")], ["demo:one"])
        # Manual ingestion has no automatic-attempt token and stays supported.
        self.assertEqual(self.store.ingest("manual", [raw]), 1)

    def test_automatic_attempt_survives_restart_and_recovers(self):
        start = 1800000000
        def view(user="a"):
            status, result = self.request("GET", "/recommendations", user=user)
            self.assertEqual(status, 200)
            return result
        self.assertIsNone(view()["automatic_matching_attempt"])
        with patch("agent.time.time", return_value=start):
            poll(self.store, {})
            completed = view()["matching_cycle"]
            self.assertEqual(view()["automatic_matching_attempt"],
                             {"started_at": start, "state": "completed"})
        with patch("agent.time.time", return_value=start + 1):
            token = self.store.begin_automatic_attempt()
            # Simulate a process that ended after the durable start, before commit.
            reopened = Store(self.store.path, "release-1")
            self.assertEqual(reopened.recommendation_view("a")["automatic_matching_attempt"],
                             {"started_at": start + 1, "state": "running"})
            self.assertEqual(view()["matching_cycle"], completed)
            self.assertNotIn(token, json.dumps(view()))
            self.store.save_profile("b", {"roles": ["product manager"], "paused": True})
            self.assertIsNone(view("b")["automatic_matching_attempt"])
        with patch("agent.time.time", return_value=start + 1021):
            self.assertEqual(view()["automatic_matching_attempt"],
                             {"started_at": start + 1, "state": "completion_unconfirmed"})
            newer = reopened.begin_automatic_attempt()
            # A superseded worker cannot mark the latest attempt failed or completed.
            self.store.fail_automatic_attempt(token)
            with self.assertRaises(RuntimeError):
                self.store.refresh(attempt_token=token)
            self.assertEqual(view()["automatic_matching_attempt"]["state"], "running")
            reopened.refresh(attempt_token=newer, feed_results={})
            self.assertEqual(view()["automatic_matching_attempt"]["state"], "completed")
            self.assertEqual(view()["matching_cycle"]["evaluated_at"], start + 1021)
            self.store.fail_automatic_attempt(newer)
            self.assertEqual(view()["automatic_matching_attempt"]["state"], "completed")
        with patch("agent.time.time", return_value=start):
            self.assertIsNone(view()["automatic_matching_attempt"])

    def test_matching_readiness_legacy_and_failed_refresh(self):
        self.store.refresh()
        with self.store.db() as db:
            db.execute("DROP TABLE matching_refresh_versions")
        reopened = Store(self.store.path, "release-1")
        self.assertEqual(reopened.recommendation_view("a")["matching_state"], "awaiting_refresh")
        with reopened.db() as db:
            db.execute("CREATE TRIGGER fail_refresh BEFORE INSERT ON matching_refresh_versions "
                       "WHEN NEW.user='b' BEGIN SELECT RAISE(ABORT,'synthetic failure'); END")
        import sqlite3
        with self.assertRaises(sqlite3.IntegrityError):
            reopened.refresh()
        for user in ("a", "b"):
            self.assertEqual(reopened.recommendation_view(user)["matching_state"], "awaiting_refresh")
        with reopened.db() as db:
            db.execute("DROP TRIGGER fail_refresh")
        reopened.refresh()
        self.assertEqual(reopened.recommendation_view("a")["matching_state"], "no_current_matches")

    def test_profile_edit_is_scoped_versioned_and_changes_matching(self):
        self.store.ingest("demo", [
            {"id": "remote", "title": "Product Manager", "company": "Synthetic",
             "url": "https://example.org/remote", "mode": "remote"},
            {"id": "office", "title": "Product Manager", "company": "Synthetic",
             "url": "https://example.org/office", "mode": "onsite"}])
        self.store.refresh()
        status, first = self.request("GET", "/profile")
        self.assertEqual(status, 200)
        self.assertEqual(len(self.request("GET", "/recommendations")[1]["recommendations"]), 2)
        self.assertEqual(self.request("GET", "/profile", user="admin")[0], 404)
        self.assertEqual(self.request("GET", "/profile", user="missing")[0], 401)
        self.assertEqual(self.request("GET", "/profile", user="b")[1]["profile"], first["profile"])
        self.assertNotEqual(self.request("GET", "/profile", user="b")[1]["profile_version"],
                            first["profile_version"])
        data = {"profile": dict(first["profile"], mode="remote"),
                "expected_profile_version": first["profile_version"]}
        self.assertEqual(self.request("PUT", "/profile/preferences", data, user="b")[0], 409)
        self.assertEqual(self.request("PUT", "/profile/preferences",
                                      dict(data, profile={"roles": ["product manager"]}))[0], 400)
        status, saved = self.request("PUT", "/profile/preferences", data)
        self.assertEqual(status, 200)
        self.assertNotEqual(saved["profile_version"], first["profile_version"])
        self.assertEqual(self.request("GET", "/recommendations")[1]["recommendations"], [])
        self.store.refresh()
        current = self.request("GET", "/recommendations")[1]["recommendations"]
        self.assertEqual([r["job"]["mode"] for r in current], ["remote"])
        self.assertEqual(len(self.request("GET", "/recommendations", user="b")[1]["recommendations"]), 2)
        self.assertEqual(self.request("PUT", "/profile/preferences", data)[0], 409)
        noop = {"profile": saved["profile"], "expected_profile_version": saved["profile_version"]}
        self.assertEqual(self.request("PUT", "/profile/preferences", noop), (200, saved))
        self.assertEqual(self.request("GET", "/recommendations")[1]["recommendations"], current)
        reopened = Store(self.store.path, "release-1")
        self.assertEqual(reopened.get_profile("a"), saved)
        # Legacy writes rotate the edit version on actual changes, including ABA.
        reopened.save_profile("a", first["profile"])
        reopened.save_profile("a", saved["profile"])
        self.assertEqual(self.request("PUT", "/profile/preferences", noop)[0], 409)
        newest = reopened.get_profile("a")
        reopened.delete_profile("a")
        self.assertEqual(self.request("GET", "/profile")[0], 404)
        reopened.save_profile("a", newest["profile"])
        self.assertEqual(self.request("PUT", "/profile/preferences",
                                      {"profile": newest["profile"],
                                       "expected_profile_version": newest["profile_version"]})[0], 409)

    def test_profile_edit_migration_and_concurrent_writers(self):
        with self.store.db() as db:
            for trigger in ("profile_edit_version_insert", "profile_edit_version_update",
                            "profile_edit_version_delete"):
                db.execute("DROP TRIGGER " + trigger)
            db.execute("DROP TABLE profile_edit_versions")
        migrated = Store(self.store.path, "release-1")
        original = migrated.get_profile("a")
        self.assertEqual(original["profile"]["roles"], ["product manager"])
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(self.request, "PUT", "/profile/preferences",
                       {"profile": dict(original["profile"], mode=mode),
                        "expected_profile_version": original["profile_version"]})
                       for mode in ("remote", "onsite")]
            self.assertEqual(sorted(f.result()[0] for f in futures), [200, 409])
        self.assertIn(migrated.get_profile("a")["profile"]["mode"], ("remote", "onsite"))
        self.assertEqual(migrated.get_profile("b")["profile"]["mode"], "any")

    def test_profile_recovery_is_explicit_scoped_and_preserves_history(self):
        self.store.ingest("demo", [{"id": "one", "title": "Product Manager",
                                   "company": "Synthetic", "url": "https://example.org/one"}])
        self.store.refresh()
        before = self.request("GET", "/profile")[1]
        other = self.request("GET", "/profile", user="b")
        other_shortlist = self.request("GET", "/recommendations", user="b")[1]["recommendations"]
        rec = self.request("GET", "/recommendations")[1]["recommendations"][0]["recommendation_id"]
        self.assertEqual(self.request("POST", "/feedback",
                                      {"recommendation_id": rec, "rating": 1})[0], 200)
        self.assertEqual(self.request("POST", "/feedback",
                                      {"recommendation_id": rec, "outcome": "interview"})[0], 200)
        with self.store.db() as db:
            db.execute("UPDATE profiles SET payload=? WHERE user='a'", ("synthetic-broken-json",))
        path = "/profile/recovery"
        self.assertEqual(self.request("GET", "/profile")[0], 409)
        status, state = self.request("GET", path)
        self.assertEqual(status, 200)
        self.assertEqual(set(state), {"profile_integrity_degraded", "profile_version"})
        self.assertIs(state["profile_integrity_degraded"], True)
        self.assertNotEqual(state["profile_version"], before["profile_version"])
        self.assertEqual(self.request("GET", path, user="b")[0], 409)
        self.assertEqual(self.request("GET", path, user="admin")[0], 404)
        self.assertEqual(self.request("GET", path, user="missing")[0], 401)
        data = {"profile": dict(before["profile"], mode="remote"),
                "expected_profile_version": state["profile_version"], "confirm_recovery": True}
        ordinary = {k: v for k, v in data.items() if k != "confirm_recovery"}
        self.assertEqual(self.request("PUT", "/profile/preferences", ordinary)[0], 409)
        self.assertEqual(self.request("PUT", path, ordinary)[0], 400)
        self.assertEqual(self.request("PUT", path, dict(data, confirm_recovery=1))[0], 400)
        self.assertEqual(self.request("PUT", path, dict(data, profile={"roles": ["pm"]}))[0], 400)
        self.assertEqual(self.request("PUT", path, dict(data, expected_profile_version=
                                                       before["profile_version"]))[0], 409)
        self.assertEqual(self.request("PUT", path, data, user="b")[0], 409)
        self.assertEqual(self.request("PUT", path, data, user="admin")[0], 404)
        self.assertEqual(self.request("PUT", path, data, user="missing")[0], 401)
        status, saved = self.request("PUT", path, data)
        self.assertEqual(status, 200)
        self.assertEqual(saved["profile"], data["profile"])
        self.assertNotEqual(saved["profile_version"], state["profile_version"])
        self.assertEqual(self.request("PUT", path, data)[0], 409)
        self.assertEqual(self.request("GET", path)[0], 409)
        self.assertEqual(self.request("GET", "/profile", user="b"), other)
        self.assertEqual(self.request("GET", "/recommendations", user="b")[1]["recommendations"],
                         other_shortlist)
        self.assertEqual(Store(self.store.path, "release-1").get_profile("a"), saved)
        with self.store.db(readonly=True) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM outcomes WHERE user='a' AND stage='interview'").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT count(*) FROM ratings WHERE user='a'").fetchone()[0], 1)

    def test_profile_recovery_rechecks_damage_and_version_under_concurrency(self):
        before = self.store.get_profile("a")
        with self.store.db() as db:
            db.execute("UPDATE profiles SET rev='synthetic-invalid-revision' WHERE user='a'")
        path = "/profile/recovery"
        status, state = self.request("GET", path)
        self.assertEqual(status, 200)
        data = {"profile": before["profile"], "expected_profile_version": state["profile_version"],
                "confirm_recovery": True}
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(self.request, "PUT", path,
                        dict(data, profile=dict(before["profile"], mode=mode)))
                       for mode in ("remote", "onsite")]
            self.assertEqual(sorted(f.result()[0] for f in futures), [200, 409])
        self.assertEqual(self.request("GET", path)[0], 409)
        self.assertEqual(self.request("GET", "/profile")[0], 200)
        self.assertEqual(self.request("DELETE", "/profile")[0], 200)
        self.assertEqual(self.request("PUT", path, data)[0], 409)
        self.assertEqual(self.request("GET", path)[0], 404)

    def test_negative_rating_retraction_is_versioned_and_isolated(self):
        job = {"id": "one", "title": "Product Manager", "company": "Synthetic",
               "url": "https://example.org/job"}
        self.store.ingest("demo", [job])
        self.store.refresh()
        rec = self.request("GET", "/recommendations")[1]["recommendations"][0]["recommendation_id"]
        rating = {"recommendation_id": rec, "rating": 0, "reason": "wrong_role"}
        current_rating = dict(rating, expected_rating_version=None)
        self.assertEqual(self.request("POST", "/feedback/current-rating", current_rating)[0], 200)
        self.assertEqual(self.request("POST", "/feedback", {"recommendation_id": rec,
                                                            "outcome": "interview"})[0], 200)
        path = "/feedback/dismissed"
        undo = "/feedback/retract-rating"
        first = self.request("GET", path)[1]["dismissed"][0]
        data = {k: first[k] for k in ("recommendation_id", "rating_version")}
        self.assertEqual(self.request("GET", path, user="b")[1]["dismissed"], [])
        self.assertEqual(self.request("POST", undo, data, user="b")[0], 404)
        self.assertEqual(self.request("GET", path, user="admin")[0], 404)
        self.assertEqual(self.request("GET", path, user="missing")[0], 401)
        self.assertEqual(self.request("POST", undo, dict(data, extra=True))[0], 400)
        reopened = Store(self.store.path, "release-1")
        self.assertEqual(reopened.dismissed_ratings("a")["dismissed"][0], first)
        # Identical legacy retries preserve the token; actual corrections rotate it.
        self.assertEqual(self.request("POST", "/feedback", rating)[0], 200)
        self.assertEqual(self.request("GET", path)[1]["dismissed"][0], first)
        self.assertEqual(self.request("POST", "/feedback", dict(rating, reason="other"))[0], 200)
        corrected = self.request("GET", path)[1]["dismissed"][0]
        self.assertNotEqual(corrected["rating_version"], first["rating_version"])
        self.assertEqual(self.request("POST", undo, data)[0], 409)
        data = {k: corrected[k] for k in data}
        self.assertEqual(self.request("POST", undo, data), (200, {"retracted": True}))
        self.assertEqual(self.request("POST", undo, data)[0], 409)
        reopened.refresh()
        self.assertEqual(len(reopened.recommendations("a")), 1)
        self.assertEqual(len(reopened.recommendations("b")), 1)
        with reopened.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM ratings").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT stage FROM outcomes").fetchone()[0], "interview")
        new_item = reopened.recommendations("a")[0]
        self.assertEqual(self.request("POST", "/feedback/current-rating",
                                      dict(rating, recommendation_id=new_item["recommendation_id"],
                                           expected_rating_version=new_item["rating_version"]))[0], 200)
        second = self.request("GET", path)[1]["dismissed"][0]
        self.assertNotEqual(second["rating_version"], first["rating_version"])
        self.assertEqual(self.request("POST", undo, data)[0], 409)
        self.store.ingest("demo", [dict(job, active=False)])
        self.assertEqual(self.request("POST", undo, {k: second[k] for k in data})[0], 200)
        reopened.refresh()
        self.assertEqual(reopened.recommendations("a"), [])
        self.assertEqual(reopened.recommendations("b"), [])

    def test_current_rating_compare_and_swap_survives_undo_and_restart(self):
        self.store.ingest("demo", [{"id": "one", "title": "Product Manager",
                                    "company": "Synthetic", "url": "https://example.org/job"}])
        self.store.refresh()
        def item(user="a"):
            return self.request("GET", "/recommendations", user=user)[1]["recommendations"][0]
        route = "/feedback/current-rating"
        first, other = item(), item("b")
        self.assertIsNone(first["rating_version"])
        data = {"recommendation_id": first["recommendation_id"], "rating": 1,
                "expected_rating_version": None}
        self.assertEqual(self.request("POST", route, {"recommendation_id": data["recommendation_id"],
                                                       "rating": 1})[0], 400)
        # Two independently displayed copies of a still-visible job race.
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(self.request, "POST", route, dict(data, reason="other"))
            b = pool.submit(self.request, "POST", route, dict(data, reason="wrong_skills"))
            self.assertEqual(sorted([a.result(timeout=10)[0], b.result(timeout=10)[0]]), [200, 409])
        positive = item()
        self.assertRegex(positive["rating_version"], r"^[0-9a-f]{64}$")
        self.assertEqual(self.request("POST", route, dict(data, rating=0))[0], 409)
        self.assertEqual(self.request("POST", route, dict(data, rating=0,
                         expected_rating_version=positive["rating_version"]))[0], 200)
        dismissed = self.request("GET", "/feedback/dismissed")[1]["dismissed"][0]
        undo = {k: dismissed[k] for k in ("recommendation_id", "rating_version")}
        self.assertEqual(self.request("POST", "/feedback/retract-rating", undo)[0], 200)
        reopened = Store(self.store.path, "release-1")
        reopened.refresh()
        restored = item()
        self.assertEqual(restored["recommendation_id"], first["recommendation_id"])
        self.assertRegex(restored["rating_version"], r"^[0-9a-f]{64}$")
        self.assertNotEqual(restored["rating_version"], positive["rating_version"])
        self.assertNotEqual(restored["rating_version"], dismissed["rating_version"])
        self.assertEqual(self.request("POST", route, data)[0], 409)
        self.assertEqual(self.request("POST", route, dict(data,
                         expected_rating_version=restored["rating_version"]), user="b")[0], 404)
        self.assertEqual(item("b"), other)
        self.assertEqual(self.request("POST", route, dict(data,
                         expected_rating_version=restored["rating_version"]))[0], 200)
        self.assertEqual(self.request("DELETE", "/profile")[0], 200)
        with reopened.db(readonly=True) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM rating_versions WHERE user='a'").fetchone()[0], 0)

    def test_candidate_source_freshness_http_contract(self):
        start = 1700000000
        job = {"id": "one", "title": "Product Manager", "company": "Synthetic",
               "url": "https://example.org/job", "source_observed_at": start - 60}
        with patch("agent.time.time", return_value=start):
            self.assertEqual(self.request("POST", "/jobs", {"source": "demo", "jobs": [job]},
                                          user="admin"), (200, {"ingested": 1}))
            self.store.refresh()
            status, payload = self.request("GET", "/recommendations")
            self.assertEqual(status, 200)
            rec = payload["recommendations"][0]
            self.assertEqual(rec["source_freshness"], {"basis": "source_reported_observation",
                                                       "timestamp": start - 60,
                                                       "independently_verified": False})
            self.assertNotIn("source_observed_at", rec["job"])
            self.assertNotIn("source_freshness", rec["job"])
            self.assertEqual(self.request("GET", "/recommendations", user="missing")[0], 401)
            self.assertEqual(self.request("DELETE", "/profile", user="b")[0], 200)
            self.assertEqual(self.request("GET", "/recommendations", user="b")[1]["recommendations"], [])
        with patch("agent.time.time", return_value=start + 16 * 86400):
            self.assertEqual(self.request("POST", "/jobs", {"source": "demo", "jobs": [job]},
                                          user="admin"), (200, {"ingested": 1}))
            self.assertEqual(self.request("GET", "/recommendations")[1]["recommendations"], [])

    def test_feed_ingestion_counts_are_admin_only_and_survive_restart(self):
        j = {"id": "synthetic-one", "title": "Product Manager", "company": "Synthetic",
             "url": "https://example.org/private-fixture", "source_revision": 2}
        self.assertEqual(self.request("POST", "/jobs", {"source": "demo", "jobs": [j]},
                                      user="admin"), (200, {"ingested": 1}))
        feeds = {"demo": "https://example.org/feed"}
        stale = dict(j, source_revision=1)
        cases = [
            ([], {"received": 0, "ingested": 0, "ignored_stale": 0, "unchanged": 0, "new_or_changed": 0}),
            ([stale], {"received": 1, "ingested": 0, "ignored_stale": 1, "unchanged": 0, "new_or_changed": 0}),
            ([stale, dict(j, id="new")], {"received": 2, "ingested": 1, "ignored_stale": 1, "unchanged": 0, "new_or_changed": 1}),
            ([j, dict(j, id="new")], {"received": 2, "ingested": 2, "ignored_stale": 0,
                                       "unchanged": 2, "new_or_changed": 0}),
            ([dict(j, id="rollback"), dict(j, active=False)], {"error": "ValueError"}),
        ]
        for batch, expected in cases:
            with self.subTest(expected=expected), patch("agent.build_opener") as opener:
                response = opener.return_value.open.return_value.__enter__.return_value
                response.length = None
                response.read.return_value = json.dumps(batch).encode()
                poll(self.store, feeds)
                status, payload = self.request("GET", "/admin/status", user="admin")
                self.assertEqual(status, 200)
                self.assertEqual(payload["feeds"], {"demo": expected})
                self.assertEqual(Store(self.store.path, "release-1").health()["feeds"],
                                 {"demo": expected})
        with self.store.db() as db:
            self.assertIsNone(db.execute("SELECT id FROM jobs WHERE id='demo:rollback'").fetchone())
        self.assertEqual(self.request("GET", "/admin/status", user="a")[0], 404)
        self.assertEqual(self.request("GET", "/admin/status", user="missing")[0], 401)
        self.assertEqual(self.request("GET", "/health", user="missing"),
                         (200, {"healthy": True}))
        self.assertNotIn("feeds", self.request("GET", "/status")[1])

    def test_conditional_outcome_date_concurrent_writers_and_scope(self):
        self.store.ingest("demo", [{"id": "one", "title": "Product Manager",
                                    "company": "Synthetic", "url": "https://example.org/one"}])
        self.store.refresh()
        rid = self.store.recommendations("a")[0]["recommendation_id"]
        self.store.feedback("a", {"recommendation_id": rid, "outcome": "interview"})
        route = "/feedback/outcome-date"
        data = {"recommendation_id": rid, "outcome": "interview",
                "outcome_at": 1700000000, "expected_outcome_at": None}
        self.assertEqual(self.request("POST", route, data, user="b")[0], 404)
        self.assertEqual(self.request("POST", route, data, user="admin")[0], 404)
        self.assertEqual(self.request("POST", route, data, user="missing")[0], 401)
        self.assertEqual(self.request("POST", route, dict(data, outcome="offer"))[0], 409)
        for invalid in (dict(data, expected_outcome_at=True), dict(data, rating=1),
                        dict(data, outcome_at=None),
                        {k: v for k, v in data.items() if k != "expected_outcome_at"}):
            self.assertEqual(self.request("POST", route, invalid)[0], 400)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda stamp: self.request(
                "POST", route, dict(data, outcome_at=stamp))[0], (1700000000, 1700000001)))
        self.assertEqual(sorted(results), [200, 409])
        winner = 1700000000 + results.index(200)
        self.assertEqual(self.request("POST", route, data)[0], 409)
        reopened = Store(self.store.path, "release-1")
        self.assertEqual(reopened.recommendation_history("a")["history"][0]["outcome_event_times"],
                         {"interview": winner})
        self.assertEqual(self.request("POST", route, dict(data, expected_outcome_at=winner,
                                                          outcome_at=1700000002))[0], 200)
        self.assertEqual(self.store.status("a")["outcomes"], {"interview": 1})
        self.assertEqual(self.store.recommendation_history("a")["history"][0]["outcome_event_times"],
                         {"interview": 1700000002})

    def test_versioned_outcome_date_rejects_aba_and_preserves_idempotence(self):
        self.store.ingest("demo", [{"id": "one", "title": "Product Manager",
                                    "company": "Synthetic", "url": "https://example.org/one"}])
        self.store.refresh()
        rid = self.store.recommendations("a")[0]["recommendation_id"]
        legacy = {"recommendation_id": rid, "outcome": "interview"}
        route = "/feedback/outcome-date"
        self.store.feedback("a", legacy)

        def token():
            item = self.request("GET", "/recommendations/history")[1]["history"][0]
            return item["outcome_date_versions"]["interview"]

        initial = token()
        self.assertRegex(initial, r"^[0-9a-f]{64}$")
        self.store.feedback("a", legacy)
        self.assertEqual(token(), initial)
        self.store.feedback("a", dict(legacy, outcome_at=1700000000))
        known = token()
        self.assertNotEqual(known, initial)
        self.store.feedback("a", dict(legacy, outcome_at=1700000000))
        self.assertEqual(token(), known)
        clear = dict(legacy, expected_outcome_at=1700000000, outcome_at=None,
                     expected_outcome_version=known)
        self.assertEqual(self.request("POST", route, clear, user="b")[0], 404)
        self.assertEqual(self.request("POST", route,
                                      dict(clear, expected_outcome_version=None))[0], 400)
        self.assertEqual(self.request("POST", route, clear)[0], 200)
        unknown = token()
        self.assertNotIn(unknown, (initial, known))
        stale = dict(legacy, expected_outcome_at=None, outcome_at=1700000001,
                     expected_outcome_version=initial)
        self.assertEqual(self.request("POST", route, stale)[0], 409)
        self.assertEqual(token(), unknown)
        self.assertEqual(self.request("POST", route,
                                      dict(stale, expected_outcome_version=unknown))[0], 200)
        self.store.feedback("a", dict(legacy, outcome_at=1700000000))
        self.assertEqual(self.request("POST", route, clear)[0], 409)
        self.assertEqual(self.store.status("a")["outcomes"], {"interview": 1})
        reopened = Store(self.store.path, "release-1")
        self.assertEqual(reopened.recommendation_history("a")["history"][0]
                         ["outcome_date_versions"]["interview"], token())
        self.store.delete_profile("a")
        with self.store.db(readonly=True) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM outcome_date_versions WHERE user='a'")
                             .fetchone()[0], 0)

    def test_offer_timing_status_is_candidate_scoped(self):
        self.store.ingest("demo", [{"id": "one", "title": "Product Manager",
                                    "company": "Synthetic", "url": "https://example.org/one"}])
        self.store.refresh()
        rid = self.store.recommendations("a")[0]["recommendation_id"]
        for stage, stamp in (("applied", 1700000000), ("offer", 1700007200)):
            self.assertEqual(self.request("POST", "/feedback",
                                         {"recommendation_id": rid, "outcome": stage,
                                          "outcome_at": stamp})[0], 200)
        status, payload = self.request("GET", "/status")
        self.assertEqual(status, 200)
        self.assertEqual(payload["offer_timing"]["median_applied_to_offer_seconds"], 7200)
        self.assertEqual(payload["offer_timing"]["paired_offers"], 1)
        self.assertFalse(payload["offer_timing"]["verified"])
        self.assertEqual(payload["interview_timing"]["interviews_reported"], 0)
        self.assertEqual(self.request("GET", "/status", user="b")[1]["offer_timing"]["offers_reported"], 0)
        self.assertEqual(self.request("GET", "/status", user="admin")[0], 404)
        self.assertEqual(self.request("GET", "/status", user="missing")[0], 401)
        self.assertEqual(self.request("POST", "/feedback/outcome-date",
                                     {"recommendation_id": rid, "outcome": "offer",
                                      "outcome_at": 1700003600,
                                      "expected_outcome_at": 1700007200})[0], 200)
        self.assertEqual(self.request("GET", "/status")[1]["offer_timing"]
                         ["median_applied_to_offer_seconds"], 3600)
        clear = {"recommendation_id": rid, "outcome": "offer",
                 "outcome_at": None, "expected_outcome_at": 1700003600}
        # Explicit null is guarded; legacy and create-only endpoints still reject it.
        self.assertEqual(self.request("POST", "/feedback",
                                      {k: v for k, v in clear.items() if k != "expected_outcome_at"})[0], 400)
        self.assertEqual(self.request("POST", "/feedback/new-outcome",
                                      {k: v for k, v in clear.items() if k != "expected_outcome_at"})[0], 400)
        self.assertEqual(self.request("POST", "/feedback/outcome-date", clear, user="b")[0], 404)
        self.assertEqual(self.request("POST", "/feedback/outcome-date",
                                      dict(clear, expected_outcome_at=1700007200))[0], 409)
        self.assertEqual(self.request("POST", "/feedback/outcome-date", clear)[0], 200)
        self.assertEqual(self.request("POST", "/feedback/outcome-date", clear)[0], 409)
        timing = self.request("GET", "/status")[1]["offer_timing"]
        self.assertEqual(timing["offers_reported"], 1)
        self.assertEqual(timing["paired_offers"], 0)
        self.assertIsNone(timing["median_applied_to_offer_seconds"])
        reopened = Store(self.store.path, "release-1")
        self.assertEqual(reopened.recommendation_history("a")["history"][0]["outcome_event_times"],
                         {"applied": 1700000000, "offer": None})

    def test_reported_application_funnel_status_is_candidate_scoped(self):
        self.store.ingest("demo", [{"id": str(i), "title": "Product Manager",
                                    "company": "Synthetic", "url": "https://example.org/" + str(i)}
                                   for i in range(3)])
        self.store.refresh()
        recs = {r["job"]["id"]: r["recommendation_id"] for r in self.store.recommendations("a")}
        for i, stage in ((0, "applied"), (0, "interview"), (0, "interview"),
                         (1, "applied"), (2, "offer")):
            self.assertEqual(self.request("POST", "/feedback",
                                         {"recommendation_id": recs["demo:" + str(i)],
                                          "outcome": stage})[0], 200)
        status, payload = self.request("GET", "/status")
        self.assertEqual(status, 200)
        funnel = payload["reported_application_funnel"]
        self.assertEqual(funnel["applications_reported"], 2)
        self.assertEqual(funnel["no_followup_reported"], 1)
        self.assertEqual(funnel["among_reported_applications"]["interview"]["reported_share"], .5)
        self.assertEqual(funnel["among_reported_applications"]["offer"]["reported_jobs"], 0)
        self.assertEqual(funnel["stage_reports_without_application"]["offer"], 1)
        self.assertEqual(payload["outcomes"]["offer"], 1)
        other = self.request("GET", "/status", user="b")[1]["reported_application_funnel"]
        self.assertEqual(other["applications_reported"], 0)
        self.assertIsNone(other["among_reported_applications"]["interview"]["reported_share"])
        self.assertEqual(self.request("GET", "/status", user="admin")[0], 404)
        self.assertEqual(self.request("GET", "/status", user="missing")[0], 401)

    def test_application_cohort_http_scope_and_unknown_dates(self):
        now = 1705000000
        with patch("agent.time.time", return_value=now):
            self.store.ingest("demo", [{"id": "one", "title": "Product Manager",
                                        "company": "Synthetic", "url": "https://example.org/one"}])
            self.store.refresh()
            rid = self.store.recommendations("a")[0]["recommendation_id"]
            for stage, stamp in (("applied", now - 30 * 86400), ("interview", now)):
                self.assertEqual(self.request("POST", "/feedback",
                                             {"recommendation_id": rid, "outcome": stage,
                                              "outcome_at": stamp})[0], 200)
            self.assertEqual(self.request("POST", "/feedback",
                                         {"recommendation_id": rid, "outcome": "offer"})[0], 200)
            cohort = self.request("GET", "/status")[1]["reported_application_cohort"]
            self.assertEqual(cohort["mature_applications"], 1)
            self.assertEqual(cohort["among_mature_applications"]["interview"]
                             ["reported_within_window_share"], 1)
            self.assertEqual(cohort["among_mature_applications"]["offer"]["missing_event_time"], 1)
            other = self.request("GET", "/status", user="b")[1]["reported_application_cohort"]
            self.assertEqual(other["mature_applications"], 0)
            self.assertIsNone(other["among_mature_applications"]["interview"]
                              ["reported_within_window_share"])
            self.assertEqual(self.request("GET", "/status", user="admin")[0], 404)
            self.assertEqual(self.request("GET", "/status", user="missing")[0], 401)

    def test_history_pagination_dedup_and_candidate_scope(self):
        path = "/recommendations/history"
        start = 1700000000
        day = 86400
        vacancy = {"id": "one", "title": "Product Manager", "company": "Synthetic",
                   "url": "https://example.org/one", "mode": "remote"}
        other = dict(vacancy, id="two", url="https://example.org/two")
        with patch("agent.time.time", return_value=start):
            self.store.ingest("demo", [vacancy, other])
            self.store.refresh()
            original = self.store.recommendations("a")[0]["recommendation_id"]
            self.store.feedback("a", {"recommendation_id": original, "outcome": "applied"})
            self.assertEqual(self.request("GET", path, user="missing")[0], 401)
            self.assertEqual(self.request("GET", path, user="admin")[0], 404)
            for suffix in ("?limit=0", "?limit=101", "?limit=1&limit=2",
                           "?after=", "?extra=1", "?limit=1.0"):
                self.assertEqual(self.request("GET", path + suffix)[0], 400)
            status, first = self.request("GET", path + "?limit=1")
            self.assertEqual(status, 200)
            self.assertEqual(first["kind"], "historical_selections_not_current_vacancies")
            self.assertEqual(len(first["history"]), 1)
            cursor = first["next_cursor"]
            self.assertIsNotNone(cursor)
            status, second = self.request("GET", path + "?limit=1&after=" + cursor)
            self.assertEqual(status, 200)
            self.assertIsNone(second["next_cursor"])
            self.assertNotEqual(first["history"][0]["source_job_id"],
                                second["history"][0]["source_job_id"])
            self.assertEqual(self.request("GET", path + "?after=" + cursor, user="b")[0], 404)
            self.assertEqual({i["recommendation_id"] for i in first["history"] + second["history"]},
                             {i["recommendation_id"] for i in self.store.recommendations("a")})
        with patch("agent.time.time", return_value=start + day):
            self.store.ingest("demo", [dict(vacancy, company="Updated"), other])
            self.store.refresh()
            history = self.request("GET", path)[1]["history"]
            self.assertEqual(len(history), 2)
            by_job = {i["source_job_id"]: i for i in history}
            self.assertEqual(by_job["demo:one"]["company"], "Updated")
            self.assertEqual(by_job["demo:one"]["metadata_basis"], "recommendation_snapshot")
            reported = next(i for i in history if i["reported_outcomes"])
            self.assertEqual(reported["reported_outcomes"], ["applied"])
            self.assertNotIn("draft", reported)
            self.assertNotIn("url", reported)
            self.assertTrue(all(not i["reported_outcomes"] for i in
                                self.request("GET", path, user="b")[1]["history"]))

    def test_history_recovers_expired_snapshot_and_respects_deletion(self):
        path = "/recommendations/history"
        start, day = 1700000000, 86400
        vacancy = {"id": "one", "title": "Product Manager", "company": "Synthetic",
                   "url": "https://example.org/one"}
        with patch("agent.time.time", return_value=start):
            self.store.ingest("demo", [vacancy])
            self.store.refresh()
            rid = self.store.recommendations("a")[0]["recommendation_id"]
            # Legacy database has snapshots but no compact keys yet.
            with self.store.db() as db:
                db.execute("DELETE FROM outcome_attribution WHERE user='a'")
            legacy = self.request("GET", path)[1]["history"][0]
            self.assertEqual(legacy["selection_time_basis"], "snapshot_creation")
        with patch("agent.time.time", return_value=start + 100 * day):
            self.store.refresh()
            self.assertEqual(self.request("GET", "/recommendations")[1]["recommendations"], [])
            self.store.ingest("demo", [dict(vacancy, active=False, company="Renamed")])
            history = self.request("GET", path)[1]["history"]
            self.assertEqual(len(history), 1)
            item = history[0]
            self.assertEqual(item["recommendation_id"], rid)
            self.assertEqual(item["metadata_basis"], "recommendation_snapshot")
            self.assertEqual(item["company"], "Synthetic")
            self.assertEqual(item["history_metadata_token"], legacy["history_metadata_token"])
            # Deletion and later reuse of the source record must not relabel a
            # historical recommendation or invalidate its displayed identity.
            with self.store.db() as db:
                db.execute("DELETE FROM jobs WHERE id='demo:one'")
                self.assertIsNone(db.execute("SELECT id FROM recommendations WHERE id=?", (rid,)).fetchone())
                self.assertEqual(tuple(db.execute(
                    "SELECT title,company FROM outcome_attribution_display WHERE id=?", (rid,)).fetchone()),
                    ("Product Manager", "Synthetic"))
            self.assertEqual(self.request("GET", path)[1]["history"][0], item)
            self.store.ingest("demo", [dict(vacancy, company="Another", active=True)])
            self.assertEqual(self.request("GET", path)[1]["history"][0], item)
            self.assertNotIn("url", item)
            self.assertNotIn("active", item)
            self.assertEqual(self.request("POST", "/feedback/new-outcome",
                                          {"recommendation_id": rid, "outcome": "interview",
                                           "expected_history_metadata": legacy["history_metadata_token"]})[0], 200)
            self.assertEqual(self.request("GET", path)[1]["history"][0]["reported_outcomes"],
                             ["interview"])
            reopened = Store(self.store.path, "release-1")
            self.assertEqual(reopened.recommendation_history("a")["history"][0]["company"], "Synthetic")
            self.assertEqual(self.request("DELETE", "/profile", user="b")[0], 200)
            self.assertEqual(self.request("GET", path, user="b")[1]["history"], [])
            with reopened.db(readonly=True) as db:
                self.assertEqual([tuple(row) for row in db.execute(
                    "SELECT id,user FROM outcome_attribution_display")], [(rid, "a")])
        with patch("agent.time.time", return_value=start + 366 * day):
            self.assertEqual(self.request("GET", path)[1]["history"], [])
            self.assertEqual(self.request("POST", "/feedback",
                                          {"recommendation_id": rid, "outcome": "offer"})[0], 404)
            self.assertEqual(self.store.status("a")["outcomes"], {"interview": 1})
            self.store.refresh()
            with self.store.db(readonly=True) as db:
                self.assertIsNone(db.execute("SELECT id FROM outcome_attribution_display WHERE id=?",
                                             (rid,)).fetchone())
            self.assertEqual(self.request("DELETE", "/profile")[0], 200)
            self.assertEqual(self.request("GET", path)[1]["history"], [])

    def test_history_metadata_guard_preserves_attribution_and_rejects_stale_display(self):
        path = "/recommendations/history"
        start, day = 1700000000, 86400
        vacancy = {"id": "one", "title": "Product Manager", "company": "Synthetic",
                   "url": "https://example.org/one"}
        with patch("agent.time.time", return_value=start):
            self.store.ingest("demo", [vacancy])
            self.store.refresh()
            item = self.request("GET", path)[1]["history"][0]
            rid = item["recommendation_id"]
            old = item["history_metadata_token"]
            create = {"recommendation_id": rid, "outcome": "interview",
                      "expected_history_metadata": old}
            self.assertEqual(self.request("POST", "/feedback/new-outcome",
                                         dict(create, expected_history_metadata=None))[0], 400)
            self.assertEqual(self.request("POST", "/feedback/new-outcome", create, user="b")[0], 404)
        with patch("agent.time.time", return_value=start + 100 * day):
            self.store.refresh()
            # Emulate a compact key already pruned by a pre-archive release.
            # Such historical metadata cannot be reconstructed from live jobs.
            with self.store.db() as db:
                db.execute("DELETE FROM outcome_attribution_display WHERE id=?", (rid,))
            self.store.ingest("demo", [dict(vacancy, company="Renamed", active=False)])
            current = self.request("GET", path)[1]["history"][0]
            self.assertEqual(current["metadata_basis"], "latest_source_record_not_historical")
            self.assertEqual(current["recommendation_id"], rid)
            self.assertNotEqual(current["history_metadata_token"], old)
            self.assertEqual(self.request("POST", "/feedback/new-outcome", create)[0], 412)
            self.assertEqual(self.store.status("a")["outcomes"], {})
            create["expected_history_metadata"] = current["history_metadata_token"]
            self.assertEqual(self.request("POST", "/feedback/new-outcome", create)[0], 200)
            correction = dict(create, outcome_at=start, expected_outcome_at=None)
            self.store.ingest("demo", [dict(vacancy, company="Renamed again", active=False)])
            self.assertEqual(self.request("POST", "/feedback/outcome-date", correction)[0], 412)
            latest = self.request("GET", path)[1]["history"][0]
            self.assertEqual(latest["outcome_event_times"], {"interview": None})
            correction["expected_history_metadata"] = latest["history_metadata_token"]
            self.assertEqual(self.request("POST", "/feedback/outcome-date", correction)[0], 200)
            self.assertEqual(self.request("GET", path)[1]["history"][0]["outcome_event_times"],
                             {"interview": start})
            self.assertEqual(self.store.status("b")["outcomes"], {})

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

    def test_prompt_recovery_and_explicit_skip(self):
        self.enable()
        path = "/satisfaction/prompt"
        data = {"context": "recommendations_viewed", "request_id": "1" * 48}
        status, original = self.request("POST", path, data)
        self.assertEqual(status, 200)
        self.assertIsNotNone(original["prompt"])
        reopened = Store(self.store.path, "release-1")
        self.assertEqual(reopened.satisfaction_prompt("a", data), original)
        with ThreadPoolExecutor(max_workers=3) as pool:
            replies = list(pool.map(lambda _: self.request("POST", path, data), range(3)))
        self.assertEqual(replies, [(200, original)] * 3)
        self.assertEqual(self.request("POST", path, dict(data, request_id="2" * 48)),
                         (200, {"prompt": None}))
        self.assertEqual(self.request("POST", path, dict(data, context="product_used")),
                         (200, {"prompt": None}))
        self.enable("b")
        other = self.request("POST", path, data, "b")[1]["prompt"]
        self.assertNotEqual(other["interaction_token"], original["prompt"]["interaction_token"])
        skip = {k: original["prompt"][k] for k in ("release", "area", "interaction_token")}
        self.assertEqual(self.request("POST", "/satisfaction/skip", skip, "b"),
                         (200, {"skipped": False}))
        self.assertEqual(self.request("POST", "/satisfaction/skip", skip),
                         (200, {"skipped": True}))
        self.assertEqual(self.request("POST", "/satisfaction/skip", skip),
                         (200, {"skipped": False}))
        self.assertEqual(self.request("POST", path, data), (200, {"prompt": None}))
        self.assertEqual(self.request("POST", "/satisfaction", dict(skip, rating=5))[0], 409)
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction_prompts WHERE user='a'").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction").fetchone()[0], 0)
        self.store.delete_profile("a")
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction_prompt_requests WHERE user='a'").fetchone()[0], 0)

    def test_recovery_window_consent_and_consumed_rating(self):
        self.enable()
        self.enable("b")
        data = {"context": "product_used", "request_id": "3" * 48}
        start = 1700000000
        with patch("agent.time.time", return_value=start):
            original = self.store.satisfaction_prompt("a", data)
            other = self.store.satisfaction_prompt("b", data)["prompt"]
        with patch("agent.time.time", return_value=start + PROMPT_RECOVERY_SECONDS - 1):
            self.assertEqual(self.store.satisfaction_prompt("a", data), original)
        with patch("agent.time.time", return_value=start + PROMPT_RECOVERY_SECONDS):
            self.assertEqual(self.store.satisfaction_prompt("a", data), {"prompt": None})
        with patch("agent.time.time", return_value=start + 1):
            self.enable(enabled=False)
            self.enable()
            self.assertEqual(self.store.satisfaction_prompt("a", data), {"prompt": None})
            result = self.store.satisfaction("b", {**{k: other[k] for k in
                ("release", "area", "interaction_token")}, "rating": 2})
            self.assertIn("follow_up", result)
            self.assertEqual(self.store.satisfaction_prompt("b", data), {"prompt": None})
            follow = result["follow_up"]
            skip = {k: follow[k] for k in ("release", "area", "interaction_token")}
            self.assertTrue(self.store.skip_satisfaction("b", skip)["skipped"])
            self.assertEqual(self.request("POST", "/satisfaction",
                dict(skip, rating=2, reason="missing_feature"), "b")[0], 409)
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT rating FROM satisfaction WHERE user='b'").fetchone()[0], 2)
        self.assertEqual(self.request("POST", "/satisfaction/prompt", dict(data, request_id="bad"))[0], 400)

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

    def test_improvement_candidates_private_threshold_and_priorities(self):
        route = "/admin/improvement-candidates"
        for user, status in [("a", 404), ("b", 404), ("invalid", 401)]:
            self.assertEqual(self.request("GET", route, user=user)[0], status)
        empty = self.request("GET", route, user="admin")[1]
        self.assertEqual(empty["state"], "insufficient_evidence")
        self.assertEqual(empty["candidates"], [])
        for i in range(10):
            user = "synthetic-private-" + str(i)
            self.store.save_profile(user, self.profile)
            for area, rating in [("matching", 5 if i < 3 else 1),
                                 ("usability", 5 if i < 6 else 2),
                                 ("overall", 5)]:
                self.store.satisfaction(user, {"release": "release-1", "area": area, "rating": rating})
            if i < 9:
                self.store.satisfaction(user, {"release": "release-1", "area": "reliability", "rating": 1})
            if i == 8:
                self.assertEqual(self.request("GET", route, user="admin")[1]["candidates"], [])
        result = self.request("GET", route, user="admin")[1]
        self.assertEqual(result["state"], "review_required")
        self.assertEqual([c["area"] for c in result["candidates"]], ["matching", "usability"])
        first = result["candidates"][0]
        self.assertEqual(first["private_evidence"]["positive_share"], .3)
        self.assertEqual(first["dedup_key"], "recruiting-satisfaction:matching")
        self.assertNotIn("synthetic-private-", json.dumps(result))
        self.assertNotIn("release-1", json.dumps(first["issue_draft"]))
        self.assertNotIn("positive_share", json.dumps(first["issue_draft"]))
        self.assertEqual(result, self.request("GET", route, user="admin")[1])
        restarted = Store(Path(self.tmp.name) / "db.sqlite", "release-1")
        self.assertEqual(result, restarted.improvement_candidates())
        # A correction does not inflate sample size. Exactly 80% meets the target.
        for i in range(3, 8):
            restarted.satisfaction("synthetic-private-" + str(i),
                                   {"release": "release-1", "area": "matching", "rating": 5})
        self.assertEqual([c["area"] for c in restarted.improvement_candidates()["candidates"]], ["usability"])
        newer = Store(Path(self.tmp.name) / "db.sqlite", "release-2")
        self.assertEqual(newer.improvement_candidates()["state"], "insufficient_evidence")
        self.assertEqual(newer.improvement_candidates()["candidates"], [])
        # Deletion suppresses a now undersized cohort rather than retaining a task.
        restarted.delete_profile("synthetic-private-0")
        self.assertEqual(restarted.improvement_candidates()["candidates"], [])

    def test_improvement_candidates_all_targets_require_all_areas(self):
        for i in range(10):
            user = "fixture-" + str(i)
            self.store.save_profile(user, self.profile)
            for area in ("overall", "matching", "usability", "application_drafts"):
                self.store.satisfaction(user, {"release": "release-1", "area": area, "rating": 5})
        self.assertEqual(self.store.improvement_candidates()["state"], "insufficient_evidence")
        for i in range(10):
            self.store.satisfaction("fixture-" + str(i),
                                    {"release": "release-1", "area": "reliability", "rating": 4})
        result = self.store.improvement_candidates()
        self.assertEqual(result["state"], "targets_met_in_reported_cohort")
        self.assertEqual(result["candidates"], [])

    def test_structured_reason_followup_retry_correction_and_validation(self):
        path = "/satisfaction"
        data = {"release": "release-1", "area": "matching", "rating": 2}
        status, answer = self.request("POST", path, data)
        self.assertEqual(status, 200)
        self.assertTrue(answer["follow_up"]["skippable"])
        self.assertIn("wrong_role", answer["follow_up"]["reason_codes"])
        self.assertNotIn("slow_response", answer["follow_up"]["reason_codes"])
        for bad in (dict(data, reason="slow_response"), dict(data, reason="arbitrary text"),
                    dict(data, reason=[]), dict(data, rating=5, reason="wrong_role"),
                    dict(data, user="b")):
            self.assertEqual(self.request("POST", path, bad)[0], 400)
        self.assertNotIn("follow_up", self.request("POST", path, dict(data, reason="wrong_role"))[1])
        self.assertNotIn("follow_up", self.request("POST", path, data)[1])
        self.assertIn("follow_up", self.request("POST", path, dict(data, reason=None))[1])
        self.request("POST", path, dict(data, reason="wrong_role"))
        self.assertIn("follow_up", self.request("POST", path, dict(data, rating=3))[1])
        self.request("POST", path, dict(data, reason="wrong_location"))
        self.assertNotIn("follow_up", self.request("POST", path, dict(data, rating=5))[1])
        with self.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction_reasons").fetchone()[0], 0)
        # A separate candidate has a separate response; prompt opt-in is not needed for voluntary feedback.
        self.assertIn("follow_up", self.request("POST", path, data, user="b")[1])
        self.assertEqual(self.request("GET", "/satisfaction/preferences", user="b")[1], {"enabled": False})

    def test_reason_privacy_threshold_release_restart_and_deletion(self):
        for i in range(12):
            user = "synthetic-reason-" + str(i)
            self.store.save_profile(user, self.profile)
            self.store.satisfaction(user, {"release": "release-1", "area": "matching",
                                          "rating": 2, "reason": "wrong_role" if i < 9 else "wrong_skills"})
        report = self.store.satisfaction_report()
        self.assertNotIn("reported_reasons", report["areas"]["matching"])
        data = {"release": "release-1", "area": "matching", "rating": 2, "reason": "wrong_role"}
        for _ in range(3):
            self.store.satisfaction("synthetic-reason-9", data)
        expected = [{"code": "wrong_role", "respondents": 10}]
        restarted = Store(Path(self.tmp.name) / "db.sqlite", "release-1")
        self.assertEqual(restarted.satisfaction_report()["areas"]["matching"]["reported_reasons"], expected)
        queue = self.request("GET", "/admin/improvement-candidates", user="admin")[1]
        candidate = queue["candidates"][0]
        self.assertEqual(candidate["private_evidence"]["reported_reasons"], expected)
        self.assertNotIn("wrong_role", json.dumps(candidate["issue_draft"]))
        self.assertNotIn("synthetic-reason-", json.dumps(queue))
        self.assertEqual(self.request("GET", "/admin/improvement-candidates")[0], 404)
        newer = Store(Path(self.tmp.name) / "db.sqlite", "release-2")
        self.assertEqual(newer.satisfaction_report()["areas"]["matching"], {"state": "insufficient_evidence"})
        restarted.delete_profile("synthetic-reason-0")
        self.assertNotIn("reported_reasons", restarted.satisfaction_report()["areas"]["matching"])
        with restarted.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM satisfaction_reasons WHERE user=?",
                                        ("synthetic-reason-0",)).fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
