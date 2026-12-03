"""Synthetic authorization lifecycle through the async bridge."""
import unittest
from unittest.mock import Mock

from resumetto_binding import BindingGrant, LinkedCandidateResolver
from resumetto_bot_bridge import AsyncFeedbackBridge
from survey_client import CandidateAPI


def identity(actor=1):
    return {"actor_id": actor, "chat_id": actor, "chat_type": "private"}


def api(token):
    client = CandidateAPI("https://example.org", token * 32)
    client.request = Mock(side_effect=lambda method, path, *args: (
        {"matching_state": "ready", "recommendations": [{
            "recommendation_id": "a" * 64, "rating_version": None,
            "job": {"title": "Synthetic role", "company": "Example"}}]}
        if method == "GET" else {"accepted": True}))
    return client


class BindingLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def open_token(self, bridge, actor=1):
        result = await bridge.open_private(**identity(actor))
        self.assertEqual(result["status"], "opened")
        return result["view"]["cards"][0]["callbacks"]["good"]

    async def submit(self, bridge, token, actor=1):
        return (await bridge.dispatch_callback(**identity(actor), data=token))["status"]

    async def test_authoritative_lookup_every_action_and_stable_session(self):
        client = api("a")
        lookup = Mock(side_effect=lambda actor: BindingGrant(actor, "a" * 64, client))
        resolver = LinkedCandidateResolver(lookup)
        disabled = AsyncFeedbackBridge(resolver)
        self.assertEqual(await disabled.open_private(**identity()), {"status": "disabled"})
        lookup.assert_not_called()
        bridge = AsyncFeedbackBridge(resolver, enabled=True)
        token = await self.open_token(bridge)
        self.assertEqual(await self.submit(bridge, token), "saved")
        self.assertEqual(await self.submit(bridge, token), "reopen")
        self.assertEqual(lookup.call_count, 3)
        self.assertEqual(client.request.call_count, 2)

    async def test_revocation_and_lookup_failure_invalidate_old_buttons(self):
        client = api("a")
        grant = BindingGrant(1, "a" * 64, client)
        lookup = Mock(return_value=grant)
        bridge = AsyncFeedbackBridge(LinkedCandidateResolver(lookup), enabled=True)
        old = await self.open_token(bridge)
        lookup.return_value = None
        self.assertEqual(await self.submit(bridge, old), "not_linked")
        lookup.return_value = grant
        self.assertEqual(await self.submit(bridge, old), "reopen")
        token = await self.open_token(bridge)
        lookup.side_effect = OSError("synthetic authorization lookup failure")
        self.assertEqual(await self.submit(bridge, token), "unconfirmed")
        lookup.side_effect = None
        self.assertEqual(await self.submit(bridge, token), "reopen")
        self.assertEqual(client.request.call_count, 2)  # Only two GETs.

    async def test_generation_and_credential_rotation_without_observed_revocation(self):
        a, b = api("a"), api("b")
        lookup = Mock(return_value=BindingGrant(1, "a" * 64, a))
        bridge = AsyncFeedbackBridge(LinkedCandidateResolver(lookup), enabled=True)
        old = await self.open_token(bridge)
        lookup.return_value = BindingGrant(1, "b" * 64, a)
        self.assertEqual(await self.submit(bridge, old), "reopen")
        token = await self.open_token(bridge)
        # Even a host that forgets to rotate the version on credential change
        # cannot submit the previous view against the replacement credential.
        lookup.return_value = BindingGrant(1, "b" * 64, b)
        self.assertEqual(await self.submit(bridge, token), "reopen")
        b.request.assert_not_called()
        new = await self.open_token(bridge)
        self.assertEqual(await self.submit(bridge, new), "saved")
        self.assertEqual(a.request.call_count, 2)
        self.assertEqual(b.request.call_count, 2)

    async def test_mutated_client_identity_invalidates_previous_callbacks(self):
        client = api("a")
        lookup = Mock(return_value=BindingGrant(1, "a" * 64, client))
        bridge = AsyncFeedbackBridge(LinkedCandidateResolver(lookup), enabled=True)
        old = await self.open_token(bridge)
        # Same object and generation, changed credential: the old resolver
        # compared the object with itself and submitted the rating.
        client.token = "b" * 32
        self.assertEqual(await self.submit(bridge, old), "reopen")
        self.assertEqual(client.request.call_count, 1)
        old = await self.open_token(bridge)
        client.origin = "https://example.net"
        self.assertEqual(await self.submit(bridge, old), "reopen")
        self.assertEqual(client.request.call_count, 2)
        new = await self.open_token(bridge)
        self.assertEqual(await self.submit(bridge, new), "saved")
        self.assertEqual(client.request.call_count, 4)

    async def test_mutated_cached_client_not_reused_with_fresh_original_grant(self):
        client, fresh = api("a"), api("a")
        lookup = Mock(return_value=BindingGrant(1, "a" * 64, client))
        bridge = AsyncFeedbackBridge(LinkedCandidateResolver(lookup), enabled=True)
        old = await self.open_token(bridge)
        client.token = "b" * 32
        lookup.return_value = BindingGrant(1, "a" * 64, fresh)
        self.assertEqual(await self.submit(bridge, old), "reopen")
        self.assertEqual(client.request.call_count, 1)
        fresh.request.assert_not_called()
        new = await self.open_token(bridge)
        self.assertEqual(await self.submit(bridge, new), "saved")
        self.assertEqual(fresh.request.call_count, 2)

    async def test_mismatched_grants_and_lru_eviction_never_reuse_callbacks(self):
        a, b = api("a"), api("b")
        grants = {1: BindingGrant(1, "a" * 64, a), 2: BindingGrant(2, "b" * 64, b)}
        lookup = Mock(side_effect=grants.get)
        bridge = AsyncFeedbackBridge(LinkedCandidateResolver(lookup, max_sessions=1), enabled=True)
        old = await self.open_token(bridge)
        second = await self.open_token(bridge, 2)
        self.assertEqual(await self.submit(bridge, second, 2), "saved")
        self.assertEqual(await self.submit(bridge, old), "reopen")
        new = await self.open_token(bridge)
        grants[1] = grants[2]
        self.assertEqual(await self.submit(bridge, new), "not_linked")
        grants[1] = BindingGrant(1, "invalid", a)
        self.assertEqual(await self.submit(bridge, new), "not_linked")
        self.assertEqual(a.request.call_count, 2)
        self.assertEqual(b.request.call_count, 2)
