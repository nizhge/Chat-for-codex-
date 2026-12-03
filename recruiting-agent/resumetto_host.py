"""Opt-in composition boundary for the host's authoritative consent lookup.

The host owns account linking, credential issuance, and consent storage. This
module provisions none of them and never infers a link from Telegram identity.
"""
from dataclasses import dataclass

from resumetto_binding import BindingGrant, LinkedCandidateResolver
from resumetto_bot_bridge import AsyncFeedbackBridge
from resumetto_telegram import install


@dataclass(frozen=True, repr=False)
class HostCandidateLink:
    """Fresh server-side record, never a callback or client-supplied payload."""
    grant: BindingGrant
    active: bool
    integration_consent: bool


def install_linked(application, lookup=None, *, enabled=False, lang="ru",
                   max_sessions=128, max_in_flight=4):
    """Install one consent-gated resolver/bridge pair before group 0 routes.

    The synchronous lookup must read the authoritative current link on each
    action; None, invalid records, inactive links or absent consent deny access.
    The host rotates the grant version on relinking or reauthorizing and must
    never return stale grants. This is separate from survey consent.
    """
    if type(enabled) is not bool:
        raise ValueError("Invalid enable flag")
    if not enabled:
        return None
    if not callable(lookup):
        raise ValueError("Authoritative host lookup required")

    def authorized(actor):
        link = lookup(actor)
        if (not isinstance(link, HostCandidateLink)
                or link.active is not True or link.integration_consent is not True):
            return None
        return link.grant  # Resolver independently checks actor and grant shape.

    resolver = LinkedCandidateResolver(authorized, max_sessions=max_sessions)
    bridge = AsyncFeedbackBridge(resolver, enabled=True, max_in_flight=max_in_flight)
    return install(application, bridge, enabled=True, lang=lang)
