"""Synthetic tests for the opt-in host consent composition boundary."""
import unittest
from unittest.mock import Mock, patch

from resumetto_binding import BindingGrant
from resumetto_host import HostCandidateLink, install_linked
from test_resumetto_binding import api, identity


class HostConsentTests(unittest.IsolatedAsyncioTestCase):
    async def test_disabled_is_noop_and_enabled_requires_authority(self):
        lookup = Mock()
        with patch("resumetto_host.install") as register:
            self.assertIsNone(install_linked(None, lookup))
            lookup.assert_not_called()
            register.assert_not_called()
            with self.assertRaises(ValueError):
                install_linked(None, enabled="true")
            with self.assertRaises(ValueError):
                install_linked(None, enabled=True)
            register.assert_not_called()

    async def test_fresh_explicit_consent_and_revocation(self):
        client = api("a")
        grant = BindingGrant(1, "a" * 64, client)
        lookup = Mock()
        with patch("resumetto_host.install") as register:
            app = object()
            install_linked(app, lookup, enabled=True, lang="en")
            args, kwargs = register.call_args
            self.assertIs(args[0], app)
            self.assertEqual(kwargs, {"enabled": True, "lang": "en"})
            bridge = args[1]
        lookup.assert_not_called()
        for invalid in (None, grant, HostCandidateLink(grant, False, True),
                        HostCandidateLink(grant, True, False),
                        HostCandidateLink(grant, True, 1),
                        HostCandidateLink(BindingGrant(2, "a" * 64, client), True, True)):
            lookup.return_value = invalid
            self.assertEqual(await bridge.open_private(**identity()), {"status": "not_linked"})
        client.request.assert_not_called()
        lookup.return_value = HostCandidateLink(grant, True, True)
        opened = await bridge.open_private(**identity())
        token = opened["view"]["cards"][0]["callbacks"]["good"]
        lookup.return_value = HostCandidateLink(grant, True, False)
        self.assertEqual(await bridge.dispatch_callback(**identity(), data=token),
                         {"status": "not_linked"})
        client.request.assert_called_once()
        lookup.return_value = HostCandidateLink(BindingGrant(1, "b" * 64, client), True, True)
        self.assertEqual(await bridge.dispatch_callback(**identity(), data=token),
                         {"status": "reopen"})
        opened = await bridge.open_private(**identity())
        fresh = opened["view"]["cards"][0]["callbacks"]["good"]
        self.assertEqual(await bridge.dispatch_callback(**identity(), data=fresh),
                         {"status": "saved"})
        self.assertEqual(client.request.call_count, 3)
        self.assertEqual(lookup.call_count, 11)
