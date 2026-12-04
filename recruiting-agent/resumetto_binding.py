"""Reference binding lifecycle for an approved, authoritative host lookup.

No identity derivation, login, persistent registry, or credential provisioning.
Use one resolver with one AsyncFeedbackBridge; the bridge serializes actions
per actor. The lookup is trusted and must check authorization and consent on
every call, including when a cached session exists.
"""
from collections import OrderedDict
from dataclasses import dataclass
import hmac
import re
import threading

from resumetto_bot_bridge import CandidateBinding
from resumetto_feedback_adapter import ShortlistFeedbackSession
from survey_client import CandidateAPI
from resumetto_survey import SurveyButtons


@dataclass(frozen=True, repr=False)
class BindingGrant:
    user_id: int
    # Host-issued opaque generation; rotate on relinking or renewed authorization.
    version: str
    api: CandidateAPI


class LinkedCandidateResolver:
    """Bounded ephemeral sessions; authoritative lookup on every explicit action.

    Only the host can establish that its credential belongs to the given actor.
    Lookup must return None for revocation, deletion, opt-out or no approved link,
    and must not return stale grants from an authorization cache.
    """
    def __init__(self, lookup, *, max_sessions=128):
        if (not callable(lookup) or type(max_sessions) is not int
                or not 1 <= max_sessions <= 1024):
            raise ValueError("Invalid resolver configuration")
        self._lookup = lookup
        self._limit = max_sessions
        self._cache = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _valid(grant, actor):
        return (isinstance(grant, BindingGrant) and type(grant.user_id) is int
                and grant.user_id == actor and isinstance(grant.version, str)
                and re.fullmatch(r"[0-9a-f]{64}", grant.version) is not None
                and isinstance(grant.api, CandidateAPI))

    def __call__(self, actor):
        if type(actor) is not int or actor <= 0:
            return None
        # Never hold the cache lock during host I/O. One bridge serializes
        # lookups and actions for the same actor; unrelated actors may proceed.
        try:
            grant = self._lookup(actor)
            valid = self._valid(grant, actor)
        except Exception:
            with self._lock:
                self._cache.pop(actor, None)
            raise
        with self._lock:
            if not valid:
                self._cache.pop(actor, None)
                return None
            old = self._cache.pop(actor, None)
            if old is not None:
                version, origin, token, cached_api, binding = old
                # Snapshot the identity rather than compare a mutable grant
                # with itself. Reject reuse if either client has drifted.
                if (version == grant.version
                        and origin == grant.api.origin == cached_api.origin
                        and hmac.compare_digest(token, grant.api.token)
                        and hmac.compare_digest(token, cached_api.token)):
                    self._cache[actor] = old
                    return binding
            binding = CandidateBinding(actor, ShortlistFeedbackSession(grant.api), SurveyButtons(grant.api))
            self._cache[actor] = (grant.version, grant.api.origin, grant.api.token,
                                  grant.api, binding)
            # Dropped sessions can no longer be reached by subsequent actions.
            # Do not acquire another session's lock here: another actor may have
            # an authorized in-flight operation. Eviction cannot undo that write.
            while len(self._cache) > self._limit:
                self._cache.popitem(last=False)
            return binding
