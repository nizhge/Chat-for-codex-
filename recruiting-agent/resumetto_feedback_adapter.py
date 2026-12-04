"""Opt-in Telegram shortlist feedback adapter; no Telegram runtime or user registry.

An instance belongs to exactly one authenticated private-chat candidate and
their dedicated CandidateAPI. The bot must bind that identity server-side,
authorize each callback and run synchronous I/O off its event loop.
"""
import re
import secrets
import threading
import time
from urllib.error import HTTPError

from history_client import safe_text
from shortlist_client import display_url, freshness_label, match_labels, skill_detail_labels, work_labels

# Separate namespace: never consume Resumetto's existing vf:/va: callbacks.
# New buttons express relevance only, not saving, opening contacts or applying.
ACTIONS = {
    "good": (1, None),
    "not_fit": (0, None),
    "wrong_role": (0, "wrong_role"),
    "wrong_skills": (0, "wrong_skills"),
    "location": (0, "wrong_location"),
    "other": (0, "other"),
}
CALLBACK = re.compile(r"raf:([a-z_]+):([0-9a-f]{24})")
HEX = re.compile(r"[0-9a-f]{64}")
STATES = ("ready", "profile_required", "paused", "awaiting_refresh", "no_current_matches")


def explanation_labels(rec):
    """Expose only validated stored matching evidence, never raw profile data."""
    try:
        return {lang: match_labels(rec, lang) + skill_detail_labels(rec, lang)
                for lang in ("ru", "en")}
    except ValueError:
        # Optional evidence must not remove otherwise usable recommendations.
        # Do not show a partial or invented explanation for malformed evidence.
        return {"ru": ["Причина подбора недоступна."],
                "en": ["Match explanation unavailable."]}


def source_labels(rec):
    """Keep source metadata separate from matching and verified availability."""
    result = {}
    for lang in ("ru", "en"):
        ru = lang == "ru"
        try:
            labels = work_labels(rec["job"], lang)
        except ValueError:
            labels = ["Условия работы по источнику недоступны." if ru else
                      "Source work conditions unavailable."]
        try:
            labels.append(freshness_label(rec, lang))
        except (ValueError, OverflowError, OSError):
            labels.append("Актуальность по источнику неизвестна." if ru else
                          "Source freshness unknown.")
        result[lang] = labels
    return result


class ShortlistFeedbackSession:
    """Bounded in-memory, one-shot callbacks for the exact displayed snapshot.

    Do not persist tokens, share instances, log payloads, or automatically
    recreate a callback after an uncertain write. Restart invalidates callbacks.
    """

    def __init__(self, api, *, clock=time.monotonic):
        self._api = api
        self._clock = clock
        self._lock = threading.Lock()
        self._pending = {}
        self._expires = 0

    def clear(self):
        with self._lock:
            self._pending.clear()

    def load(self):
        """Explicitly open current agent cards; supersede the preceding view."""
        with self._lock:
            self._pending.clear()
            raw = self._api.request("GET", "/recommendations")
            items, state = raw.get("recommendations"), raw.get("matching_state")
            if (not isinstance(items, list) or len(items) > 30 or state not in STATES
                    or (state == "ready") != bool(items)):
                raise ValueError("Invalid shortlist contract")
            seen, pending, cards = set(), {}, []
            for rec in items:
                if not isinstance(rec, dict) or not isinstance(rec.get("job"), dict):
                    raise ValueError("Invalid recommendation")
                key, version = rec.get("recommendation_id"), rec.get("rating_version")
                if (not isinstance(key, str) or not HEX.fullmatch(key) or key in seen
                        or "rating_version" not in rec or (version is not None and
                            (not isinstance(version, str) or not HEX.fullmatch(version)))):
                    raise ValueError("Invalid recommendation identity")
                seen.add(key)
                token = secrets.token_hex(12)
                if token in pending:
                    raise ValueError("Callback collision")
                pending[token] = (key, version)
                job = rec["job"]
                cards.append({
                    "title": safe_text(job.get("title")),
                    "company": safe_text(job.get("company")),
                    "source_url": display_url(job.get("url")),
                    "explanation": explanation_labels(rec),
                    "source_context": source_labels(rec),
                    "callbacks": {action: "raf:" + action + ":" + token for action in ACTIONS},
                })
            # Publish callbacks only after validating the complete view.
            self._pending = pending
            self._expires = self._clock() + 600
            return {"matching_state": state, "cards": cards,
                    "matching_cycle": raw.get("matching_cycle"),
                    "automatic_matching_attempt": raw.get("automatic_matching_attempt")}

    def submit(self, callback):
        """One explicit rating. Result is saved, reopen, unconfirmed or invalid."""
        match = CALLBACK.fullmatch(callback) if isinstance(callback, str) and len(callback) <= 64 else None
        if not match or match[1] not in ACTIONS:
            return "invalid"
        with self._lock:
            if self._clock() >= self._expires:
                self._pending.clear()
                return "reopen"
            item = self._pending.pop(match[2], None)
            if item is None:
                return "reopen"
            # Consume every action for this card before attempting I/O. No retry,
            # no legacy /feedback fallback, no implicit application/outcome.
            rating, reason = ACTIONS[match[1]]
            data = {"recommendation_id": item[0], "expected_rating_version": item[1],
                    "rating": rating}
            if reason is not None:
                data["reason"] = reason
            try:
                result = self._api.request("POST", "/feedback/current-rating", data)
                return "saved" if result.get("accepted") is True else "unconfirmed"
            except HTTPError as exc:
                status = exc.code
                exc.close()
                return "reopen" if status in (404, 409) else "unconfirmed"
            except (Exception, KeyboardInterrupt):
                return "unconfirmed"
