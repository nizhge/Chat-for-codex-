"""Synthetic async bot boundary tests; no Telegram or live account."""
import asyncio
import threading
import unittest
from unittest.mock import Mock

from resumetto_bot_bridge import AsyncFeedbackBridge, CandidateBinding
from resumetto_feedback_adapter import ShortlistFeedbackSession


def update(user=1, **changes):
    return dict({"actor_id": user, "chat_id": user, "chat_type": "private"}, **changes)


def fake_api():
    api = Mock()
    api.request.side_effect = lambda method, path, *args: (
        {"matching_state": "ready", "recommendations": [{
            "recommendation_id": "a" * 64, "rating_version": None,
            "job": {"title": "Synthetic Role", "company": "Example"}}]}
        if method == "GET" else {"accepted": True})
    return api


class AsyncBridgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_disabled_nonprivate_and_other_namespaces_never_resolve(self):
        resolver = Mock()
        disabled = AsyncFeedbackBridge(resolver)
        self.assertEqual(await disabled.open_private(**update()), {"status": "disabled"})
        bridge = AsyncFeedbackBridge(resolver, enabled=True)
        for identity in (update(chat_type="group"), update(chat_id=2), update(True),
                         update(-1), update(chat_id=True)):
            self.assertEqual(await bridge.open_private(**identity), {"status": "forbidden"})
            self.assertEqual(await bridge.dispatch_callback(
                **identity, data="raf:good:" + "a" * 24), {"status": "forbidden"})
        for data in ("vf:good:example", "va:save:example", None):
            self.assertIsNone(await bridge.dispatch_callback(**update(), data=data))
        self.assertEqual(await bridge.dispatch_callback(
            **update(), data="raf:closed:" + "a" * 24), {"status": "invalid"})
        self.assertEqual(await bridge.dispatch_callback(
            **update(), data="raf:" + "x" * 1000), {"status": "invalid"})
        resolver.assert_not_called()

    async def test_private_binding_and_one_shot_isolation(self):
        a, b = fake_api(), fake_api()
        bindings = {1: CandidateBinding(1, ShortlistFeedbackSession(a)),
                    2: CandidateBinding(2, ShortlistFeedbackSession(b))}
        bridge = AsyncFeedbackBridge(bindings.get, enabled=True)
        opened = await bridge.open_private(**update())
        token = opened["view"]["cards"][0]["callbacks"]["good"]
        await bridge.open_private(**update(2))
        self.assertEqual(await bridge.dispatch_callback(**update(2), data=token),
                         {"status": "reopen"})
        # Revocation or a wrong binding must not invoke the old candidate API.
        original = bindings.pop(1)
        self.assertEqual(await bridge.dispatch_callback(**update(), data=token),
                         {"status": "not_linked"})
        bindings[1] = bindings[2]
        self.assertEqual(await bridge.dispatch_callback(**update(), data=token),
                         {"status": "not_linked"})
        bindings[1] = original
        self.assertEqual(await bridge.dispatch_callback(**update(), data=token),
                         {"status": "saved"})
        self.assertEqual(await bridge.dispatch_callback(**update(), data=token),
                         {"status": "reopen"})
        self.assertEqual(a.request.call_count, 2)
        self.assertEqual(b.request.call_count, 1)
        self.assertEqual(a.request.call_args.args[:2], ("POST", "/feedback/current-rating"))

    async def test_rotated_binding_does_not_accept_previous_callbacks(self):
        a, b = fake_api(), fake_api()
        binding = [CandidateBinding(1, ShortlistFeedbackSession(a))]
        bridge = AsyncFeedbackBridge(lambda _: binding[0], enabled=True)
        old = (await bridge.open_private(**update()))["view"]["cards"][0]["callbacks"]["good"]
        binding[0] = CandidateBinding(1, ShortlistFeedbackSession(b))
        self.assertEqual(await bridge.dispatch_callback(**update(), data=old),
                         {"status": "reopen"})
        self.assertEqual(a.request.call_count, 1)
        b.request.assert_not_called()

    async def test_thread_offload_and_bounded_admission(self):
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()
        api = fake_api()
        binding = CandidateBinding(1, ShortlistFeedbackSession(api))

        def resolve(actor):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(5):
                raise RuntimeError("Test release timed out")
            return binding

        bridge = AsyncFeedbackBridge(resolve, enabled=True, max_in_flight=1)
        task = asyncio.create_task(bridge.open_private(**update()))
        try:
            await asyncio.wait_for(started.wait(), 2)
            # The event loop remains responsive while resolver I/O is blocked.
            self.assertEqual(await bridge.open_private(**update()), {"status": "busy"})
            self.assertEqual(await bridge.open_private(**update(2)), {"status": "busy"})
        finally:
            release.set()
        self.assertEqual((await asyncio.wait_for(task, 2))["status"], "opened")

    async def test_handler_cancellation_does_not_replay_inflight_rating(self):
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()
        api = fake_api()
        original = api.request.side_effect
        writes = []

        def request(method, path, *args):
            if method == "POST":
                writes.append(path)
                loop.call_soon_threadsafe(started.set)
                if not release.wait(5):
                    raise RuntimeError("Test release timed out")
            return original(method, path, *args)

        api.request.side_effect = request
        binding = CandidateBinding(1, ShortlistFeedbackSession(api))
        bridge = AsyncFeedbackBridge(lambda _: binding, enabled=True)
        opened = await bridge.open_private(**update())
        token = opened["view"]["cards"][0]["callbacks"]["good"]
        task = asyncio.create_task(bridge.dispatch_callback(**update(), data=token))
        try:
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(await bridge.dispatch_callback(**update(), data=token),
                             {"status": "busy"})
        finally:
            release.set()
        # Wait for actual worker completion, not a fixed sleep or handler task.
        async def retry_after_worker():
            while True:
                result = await bridge.dispatch_callback(**update(), data=token)
                if result["status"] != "busy":
                    return result
                await asyncio.sleep(.01)
        self.assertEqual(await asyncio.wait_for(retry_after_worker(), 2),
                         {"status": "reopen"})
        self.assertEqual(writes, ["/feedback/current-rating"])
