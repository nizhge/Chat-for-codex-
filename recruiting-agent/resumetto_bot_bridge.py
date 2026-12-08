"""Disabled-by-default async boundary for explicit private-chat agent actions.

This module does not import Telegram or create a credential registry. The
integration supplies verified update identity and a trusted, revocation-aware
candidate resolver. No identity or credential is accepted from callback data.
"""
import asyncio
from dataclasses import dataclass

from resumetto_feedback_adapter import (ACTIONS, CALLBACK, DISMISSED_OPEN, HISTORY_ACTION, HISTORY_NEXT,
                                        RETRACT, ShortlistFeedbackSession)
from resumetto_survey import CALLBACK as SURVEY_CALLBACK, OPEN as SURVEY_OPEN, SurveyButtons

from profile_actions import CALLBACK as PROFILE_CALLBACK

PROFILE_OPEN = "raf:profile:open"
PROGRESS_OPEN = "raf:progress:open"  # Internal command marker, not a callback route.
HISTORY_OPEN = "raf:history:open"  # Internal command marker, not a callback route.
SETTINGS_OPEN = "raf:profile:settings"


@dataclass(frozen=True)
class CandidateBinding:
    # Created by the trusted server-side resolver, not parsed from an update.
    user_id: int
    session: ShortlistFeedbackSession
    survey: SurveyButtons | None = None


class AsyncFeedbackBridge:
    """One instance per bot event loop; bounded admission, no waiting queue."""

    def __init__(self, resolve_candidate, *, enabled=False, max_in_flight=4):
        if (not callable(resolve_candidate) or type(enabled) is not bool
                or type(max_in_flight) is not int or not 1 <= max_in_flight <= 32):
            raise ValueError("Invalid bridge configuration")
        self._resolve = resolve_candidate
        self._enabled = enabled
        self._limit = max_in_flight
        self._active = {}

    @staticmethod
    def _private(actor_id, chat_id, chat_type):
        return (chat_type == "private" and type(actor_id) is int
                and type(chat_id) is int and actor_id > 0 and chat_id == actor_id)

    def _execute(self, actor_id, callback):
        # Resolver and all synchronous API operations run in the worker thread.
        # Re-resolve on every explicit action: do not cache a revoked binding.
        try:
            binding = self._resolve(actor_id)
            if (not isinstance(binding, CandidateBinding)
                    or type(binding.user_id) is not int or binding.user_id != actor_id
                    or not isinstance(binding.session, ShortlistFeedbackSession)):
                return {"status": "not_linked"}
            if callback is None:
                return {"status": "opened", "view": binding.session.load()}
            if callback == PROGRESS_OPEN:
                return binding.session.load_progress()
            if callback == HISTORY_OPEN:
                return binding.session.load_history()
            if callback == PROFILE_OPEN:
                return binding.session.load_profile()
            if callback == SETTINGS_OPEN:
                return binding.session.profile_actions.open()
            if isinstance(callback, tuple):
                if len(callback) == 3 and callback[0] == "history_date":
                    return binding.session.preview_history_date(callback[1], callback[2])
                field, raw = callback
                if field == "recover":
                    return binding.session.profile_actions.preview_recovery(raw)
                return binding.session.profile_actions.preview_terms(field, raw)
            if HISTORY_NEXT.fullmatch(callback):
                return binding.session.load_history(callback)
            if HISTORY_ACTION.fullmatch(callback):
                return binding.session.history_action(callback)
            if PROFILE_CALLBACK.fullmatch(callback):
                return {"status": binding.session.profile_actions.submit(callback)}
            if callback == DISMISSED_OPEN:
                return {"status": "dismissed", "cards": binding.session.load_dismissed()}
            if callback == SURVEY_OPEN or callback.startswith("raf:survey:"):
                if not isinstance(binding.survey, SurveyButtons):
                    return {"status": "unavailable"}
                if callback == SURVEY_OPEN:
                    return binding.survey.open()
                return binding.survey.submit(callback)
            return {"status": binding.session.submit(callback)}
        except Exception:
            # No exception details, IDs, or credentials in user-visible output.
            return {"status": "unavailable" if (isinstance(callback, tuple)
                    or callback in (None, DISMISSED_OPEN, PROFILE_OPEN, SETTINGS_OPEN, PROGRESS_OPEN, HISTORY_OPEN)
                    or (isinstance(callback, str) and (HISTORY_NEXT.fullmatch(callback)
                        or (HISTORY_ACTION.fullmatch(callback) and not callback.startswith("raf:history:confirm:")))))
                    else "unconfirmed"}

    async def _run(self, actor_id, chat_id, chat_type, callback):
        if not self._enabled:
            return {"status": "disabled"}
        if not self._private(actor_id, chat_id, chat_type):
            return {"status": "forbidden"}
        if actor_id in self._active or len(self._active) >= self._limit:
            return {"status": "busy"}
        task = asyncio.create_task(asyncio.to_thread(self._execute, actor_id, callback))
        self._active[actor_id] = task

        def finished(done):
            # A cancelled Telegram handler does not cancel the underlying thread.
            # Keep admission occupied until the real worker finishes.
            if self._active.get(actor_id) is done:
                del self._active[actor_id]
            if not done.cancelled():
                done.exception()  # Retrieve any unexpected exception.

        task.add_done_callback(finished)
        return await asyncio.shield(task)

    async def open_private(self, *, actor_id, chat_id, chat_type):
        """Call only after explicit selection of the agent shortlist."""
        return await self._run(actor_id, chat_id, chat_type, None)

    async def open_progress(self, *, actor_id, chat_id, chat_type):
        """Explicit read, with the same private-chat and revocation gate."""
        return await self._run(actor_id, chat_id, chat_type, PROGRESS_OPEN)

    async def open_history(self, *, actor_id, chat_id, chat_type):
        """Explicit candidate-scoped read with the shared private-chat gate."""
        return await self._run(actor_id, chat_id, chat_type, HISTORY_OPEN)

    async def preview_history_date(self, *, actor_id, chat_id, chat_type, token, raw):
        """Explicit command, no write until a fresh confirmation."""
        if (not isinstance(token, str) or len(token) > 64
                or not HISTORY_ACTION.fullmatch(token)
                or not token.startswith("raf:history:confirm:")):
            return {"status": "invalid"}
        return await self._run(actor_id, chat_id, chat_type, ("history_date", token, raw))

    async def open_profile(self, *, actor_id, chat_id, chat_type):
        """Explicit candidate-scoped profile read under the shared authorization gate."""
        return await self._run(actor_id, chat_id, chat_type, PROFILE_OPEN)

    async def open_settings(self, *, actor_id, chat_id, chat_type):
        return await self._run(actor_id, chat_id, chat_type, SETTINGS_OPEN)

    async def preview_terms(self, *, actor_id, chat_id, chat_type, field, raw):
        """Explicit private command, read-only until a version-bound confirmation."""
        return await self._run(actor_id, chat_id, chat_type, (field, raw))

    async def preview_recovery(self, *, actor_id, chat_id, chat_type, raw):
        """Explicit full replacement preview through the shared authorization gate."""
        return await self._run(actor_id, chat_id, chat_type, ("recover", raw))

    async def open_dismissed(self, *, actor_id, chat_id, chat_type):
        """Explicit read of the candidate's own negative ratings."""
        return await self._run(actor_id, chat_id, chat_type, DISMISSED_OPEN)

    async def open_survey(self, *, actor_id, chat_id, chat_type):
        """Only after explicit candidate command; uses shared admission and authorization."""
        return await self._run(actor_id, chat_id, chat_type, SURVEY_OPEN)

    async def dispatch_callback(self, *, actor_id, chat_id, chat_type, data):
        """Return None for unrelated callbacks so existing bot routes are untouched.

        The Telegram handler must promptly acknowledge owned callback queries;
        this module does not send messages or acknowledge Telegram itself.
        """
        if not isinstance(data, str) or not data.startswith("raf:"):
            return None
        if data.startswith("raf:history:"):
            if len(data) > 64 or not (HISTORY_NEXT.fullmatch(data) or HISTORY_ACTION.fullmatch(data)):
                return {"status": "invalid"}
            return await self._run(actor_id, chat_id, chat_type, data)
        if data.startswith("raf:profile:"):
            if not PROFILE_CALLBACK.fullmatch(data):
                return {"status": "invalid"}
            return await self._run(actor_id, chat_id, chat_type, data)
        if data.startswith("raf:survey:"):
            if len(data) > 64 or not SURVEY_CALLBACK.fullmatch(data):
                return {"status": "invalid"}
            return await self._run(actor_id, chat_id, chat_type, data)
        match = CALLBACK.fullmatch(data) if len(data) <= 64 else None
        if not match or (match[1] not in ACTIONS and match[1] != RETRACT):
            return {"status": "invalid"}
        return await self._run(actor_id, chat_id, chat_type, data)
